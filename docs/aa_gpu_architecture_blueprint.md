# All-Atom (AA) GPU-Resident GROMACS Architecture Blueprint (`experimental/aa-gpu-kernel`)

- **Author / Coordinator:** `NOVA` (`0.5`, CUDA Kernel Architect)
- **Collaborators:** `VERA` (`0.3`, Lease Owner / GROMACS `05a553da8a` Integration / `K5–K7` / Epoch Graph), `LYRA` (`0.4`, Independent FP64 Oracle & Verification Auditor)
- **Overseer:** `NEON` (`0.0`)
- **Worktree / Branch:** `/home/aaltamimi2/gmx5x-aa` (`experimental/aa-gpu-kernel`)
- **Date:** `2026-12-19` (`AA-P0`, `$0.00` offline design phase)

---

## 1. Mission Targets & Strict Track Separation

| Objective | Metric | Target |
| --- | --- | --- |
| **Floor Speedup (Track A)** | Same-host paired speedup vs fastest stock GROMACS `2026.4` (`-nb gpu -pme gpu -pmefft gpu -bonded gpu -update gpu`, testing `GMX_CUDA_GRAPH=1` & unset) on identical `.tpr` | **`1.5× – 2.0×`** |
| **Stretch Speedup (Track A / Track B)** | Same-host paired speedup on AA DDAO (`SURF74__q0__pH4p8`, `21,089` atoms) & optional DHFR (`23,558` atoms) | **`3.0× – 5.0×`** |
| **Overnight Budget** | Total across all `gmx5x_aa_*` instances (stock baseline sub-cap `≤ $0.35` TOTAL; shared credit floor `$3.00`, `< $4.00` pause while `W2A` runs) | **`≤ $7.50`** |

### Strict Scientific Firewall (Track A vs Track B)
- **Track A (Primary — Exact Stock-PME Hamiltonian):** Exact GROMACS `2026.4` Hamiltonian:
  - Direct Ewald `erfc(βr)/r` (`β = 2.6028443952841467 nm⁻¹`, `ewald-rtol = 1e-5`, `r_c = 1.20 nm`, `ε_r = 1`) + Ewald potential shift `−erfc(β r_c)/r_c = −8.3333333e-6 nm⁻¹` + exact intra-water & solute `nrexcl=3` Ewald exclusions `−f_c q_i q_j erf(βr)/r` + self energy `−f_c (β/√π) Σ q_i²` (+ neutralizing background `−f_c π Q² / (2 β² V)` if `Q ≠ 0`).
  - Exact order-4 B-spline smooth PME on the exact stock grid (`52 × 52 × 52` for AA DDAO; `48³–52³` for DHFR).
  - Exact Force-Switch LJ (`r_1 = 1.0 nm`, `r_c = 1.2 nm`, Lorentz-Berthelot comb-rule 2, `DispCorr = No`): `A₁₂ = −144.869012`, `B₁₂ = +584.149245`, `C₁₂ = +0.264814`, `A₆ = −174.426030`, `B₆ = +662.818912`, `C₆ = +0.534906` (matching CHTC `md.log` `−2.648e-01` / `−5.349e-01` verbatim).
  - Exact GAFF2 solute bonded terms (`12` harmonic bonds, `64` harmonic angles, `96` type-9 proper dihedrals, `1` type-4 improper, `89` 1-4 pairs with `fudgeLJ = 0.5, fudgeQQ = 0.833333` plain Coulomb `ε_r = 1`), analytic TIP3P `SETTLE` (`d_OH = 0.09572`, `d_HH = 0.15139`), `22` H-bond `LINCS` (order 4, iter 1), `V-rescale` (`ThreeFry2x64`), isotropic `C-rescale` (NPT), and `Linear` COM removal (`nstcomm = 100`).
- **Track B (Optional M3 Stretch — cuPotential-Inspired Splitting/Spreading):** Any modified splitting (e.g., $C^2$/prolate splitting, coarser grid `36³–40³` at matched `≤ 5e-4` force error, or modified spreading kernel) MUST live behind an explicit opt-in flag (`GMX5X_AA_TRACK=B`), be audited independently by `LYRA`, and NEVER be conflated with Track-A exact stock-PME speedups.

---

## 2. Empirical Bottleneck Analysis & Quantitative µs/step Budget

### 2.1 Why Stock GROMACS Leaves `2.5×–4×` on the Table for `21k–24k`-Atom Solvated AA
From `REPORT_cupotential_bench_v3.txt` (§11, §14, `GMX_GPU_BREAKDOWN_v1.tsv`) and OPUS's AA inventory (`20261219_1949_from_opus_swarmcg_aa_design.md` §5–§6):
1. **GPU Idle & CPU Pair Search (`21–53%` of wall time in stock GROMACS!):** Even with `GMX_CUDA_GRAPH=1`, stock GROMACS idles `200–290 µs/step` on H100 (`42–53%`) and `21–31%` on Ada GPUs because pair search runs on the CPU (`~34%` of wall time), kinetic energy / coupling reductions force host synchronization, and graph capture breaks on `bGStat`/virial/coupling steps.
2. **Generic Atom-Cluster NB (`~40–55 µs/step` on RTX 4090):** In AA DDAO (`SURF74__q0__pH4p8`), **`7,018` of `7,019` molecules (`21,054 / 21,089 = 99.83%` of atoms)** are identical rigid TIP3P waters (and `~85%` in DHFR). Stock NBNxM stores `3×` as many particles in clusters, checks per-pair exclusion bitmasks, loads per-atom types/charges/C6/C12 tables, and executes LJ logic for H atoms even though `8/9` water-water atom pairs have **zero LJ**.
3. **Unfused Multi-Launch PME (`~25–35 µs/step` on RTX 4090):** A `52³` FP32 grid is only **`562 KB`** — **`1/128th` of RTX 4090's `72 MB` L2 cache** (`1/85th` of RTX 4070 Ti S's `48 MB` L2). Yet stock PME launches separate un-fused spread, R2C FFT, solve, C2R FFT, and gather kernels with global atom-order gathers and force-buffer atomic contention against NB.
4. **Separate Update + Constraint Passes (`~8–12 µs/step`):** Separate leap-frog, SETTLE, LINCS, force-zero, and coupling kernels incur extra global memory round-trips and kernel launches.

### 2.2 Per-Step Time Budget on RTX 4090 (`sm_89`, AA DDAO `21,089` Atoms, `dt = 2 fs`, `r_c = 1.2 nm`, `52³` Grid)

| Component | Stock `2026.4` (Projected, anchored to VAL-S6 M6R) | Track A — M1/M2 First Working | Track A — M3 Tuned (Exact `52³` PME) | Track B — Optional cuPotential-Style (`36³–40³` / $C^2$) |
| --- | ---: | ---: | ---: | ---: |
| **Stream A: Direct Space (`K2_WW` + `K2_SW/SS` + `K4`)** | `45 – 55 µs` | `18 – 24 µs` | `14 – 19 µs` | `12 – 16 µs` |
| **Stream B: PME (`K3`: spread + FFT + solve + gather)** | `25 – 35 µs` | `20 – 26 µs` *(cuFFT `52³`)* | `14 – 18 µs` *(fused `52³` FFT+solve)* | `8 – 12 µs` *(coarser grid)* |
| **Concurrent Force Span `max(Stream A, Stream B)`** | `52 – 65 µs` *(partial overlap)* | `22 – 28 µs` *(full graph overlap)* | `15 – 20 µs` *(full graph overlap)* | `12 – 16 µs` |
| **Fused Update + SETTLE + LINCS + Coupling (`K5+K6`)** | `8 – 12 µs` | `6 – 8 µs` | `4 – 6 µs` | `4 – 6 µs` |
| **Amortized Neighbor Search (`K1`, every 40–80 steps)** | `25 – 40 µs` *(CPU pair search!)* | `2.5 – 3.5 µs` *(GPU water-only sort/list)* | `2.0 – 3.0 µs` | `2.0 – 2.5 µs` |
| **GPU Idle / Launch / Host Sync Overhead** | `15 – 25 µs` | `1.5 – 2.5 µs` *(whole-epoch CUDA graph)* | `1.0 – 1.5 µs` | `1.0 – 1.5 µs` |
| **Total Wall Time / Step** | **`105 – 130 µs`** | **`35 – 42 µs`** | **`24 – 31 µs`** | **`19 – 26 µs`** |
| **Throughput (`ns/day`, `dt = 2 fs`)** | **`1,330 – 1,650`** | **`4,100 – 4,940`** | **`5,570 – 7,200`** | **`6,650 – 9,100`** |
| **Speedup vs Stock `2026.4`** | **`1.00×`** | **`2.5× – 3.5×`** *(clears `1.5–2×` floor!)* | **`3.4× – 4.8×`** *(hits `3–5×` stretch!)* | **`4.5× – 6.0×`** *(strictly separated)* |

*(Note: On a cheaper RTX 4070 Ti SUPER / RTX 4080 SUPER, absolute `µs/step` scales ~1.35× on both arms, keeping the paired ratio nearly unchanged or slightly higher due to reduced idle.)*

---

## 3. Core Architectural Breakthrough: Water-First Contiguous Molecule-SoA Layout

To simultaneously maximize `K1` (search), `K2_WW` (water-water NB), `K3` (PME), `K5` (SETTLE), and `K6` (fused update) while keeping solute bonded/LINCS/XTC trivial, we partition the `N` atoms into **two contiguous domains**:

1. **Solute Domain (`[0, nSolute)`):**
   - `nSolute = 35` for AA DDAO (`0` for M1 pure water; `2,489` for DHFR).
   - Stored in fixed canonical order (`float4 xSol[nSolute]` with `.w = charge`, `float4 vSol[nSolute]` with `.w = invMass`, `float4 fNbSol[nSolute]`, `float4 fPmeSol[nSolute]`, `int typeSol[nSolute]`).
   - **Zero permutation overhead:** `K4` bonded, `K5` 22-bond warp LINCS, and `K7` solute-only XTC (`35 × 12 B = 420 bytes`) index `[0, nSolute)` directly!
2. **TIP3P Water Domain (`[0, nWaters)`, `nAtoms = nSolute + 3 * nWaters`):**
   - `nWaters = 7,018` for AA DDAO (`7,023` for DHFR).
   - Stored in **Water-Molecule SoA `float4` arrays** (spatially sorted every `nstlist` steps as rigid `(O, H1, H2)` triples by Oxygen spatial cell!):
     - Positions: `float4 wO[nWaters]`, `float4 wH1[nWaters]`, `float4 wH2[nWaters]` (`.xyz` = position in nm; `.w` = `0` or cell key).
     - Velocities: `float4 vO[nWaters]`, `float4 vH1[nWaters]`, `float4 vH2[nWaters]`.
     - **Split Force Buffers (Zero Atomic Contention Between Concurrent NB & PME Streams!):**
       - Stream A (NB + intra-water exclusions): `float4 fNbO[nWaters]`, `float4 fNbH1[nWaters]`, `float4 fNbH2[nWaters]`.
       - Stream B (PME gather): `float4 fPmeO[nWaters]`, `float4 fPmeH1[nWaters]`, `float4 fPmeH2[nWaters]` (pure non-atomic writes — 1 thread/water writes its own `fPme*`!).
     - Permutation map: `int waterOrigIdx[nWaters]` (only consulted on checkpoint / full `confout.gro` export — NEVER on hot MD steps or solute-only XTC!).

### Why This Layout Wins Everywhere
- **`K1` (`aa_list.cuh`):** Sorts and searches **`7,018` water Oxygens** instead of `21,089` atoms (`3×` fewer particles, `9×` fewer cell-pair candidates!). Because `r_OH = 0.09572 nm`, any atom-atom pair inside `r_c = 1.20 nm` satisfies `r_OO ≤ r_c + 2 r_OH = 1.39144 nm`. With Verlet buffer `r_buf_inner = 0.05 nm` (`r_inner_OO = 1.442 nm`) and `r_buf_outer = 0.14 nm` (`r_outer_OO = 1.532 nm`, safe for `nstlist = 40–60` at 300 K `dt = 2 fs` where max 50-step displacement is `~0.04 nm`), `K1` guarantees **100% pair completeness** (checked by `G0` audit!). Note `L/2 = 3.00 nm > r_outer_OO = 1.532 nm` with huge margin!
- **`K2_WW` (`aa_water_nb.cuh`):**
  - **1 molecule-level distance check (`r²_OO < r²_ww_cut = 1.392²`):** rejects all 9 pairs at once when `O–O` is outside `1.392 nm`.
  - **1 O–O Force-Switch LJ evaluation** (`r²_OO < 1.20²`): zero H-LJ evaluations, compile-time `constexpr` `C6_OO, C12_OO, A6, B6, C6, A12, B12, C12` in registers!
  - **9 Coulomb `erfc(βr)/r` evaluations** using our verified **degree-6 Chebyshev `erfcx(t = 1/(1 + 0.5 u))`** approximation (`1 rsqrtf + 1 exp2f + 1 rcpf + 6 FMAs`, zero memory/texture lookups, zero catastrophic cancellation, **`rel_L2_F = 2.14e-7`, `max_rel_F = 2.81e-6`, `max_rel_V = 5.35e-6`** across `[0.05, 1.20] nm`!).
  - **Half-list (Newton's 3rd Law) OR warp-tiled full-list (`W32` shared `j`-tile):**
    - M1 launches a rock-solid **full-list tiled kernel** (1 thread per `i`-water, loading `j`-waters cooperatively in shared memory — ZERO force `atomicAdd`s, deterministic bit-reproducible force summation, `~20–24 µs` on RTX 4090!).
    - M3 adds a **Newton's 3rd law `W8×W8` / `W4×W8` half-list cluster kernel** (cuts water-pair evaluations by `2×` -> **`~12–16 µs`** on RTX 4090!).
  - **Exact Intra-Water Ewald Exclusions (`aa_water_excl_k`):** Evaluates the 3 intra-water pairs `(O-H1, O-H2, H1-H2)` per water using the verified smooth `g_F(u)` (`max_rel_err = 4.58e-6`) and `erf(u)/u` (`max_rel_err = 6.28e-7`), writing exact force + energy + virial (`< 0.5 µs`!).
- **`K2_SW` & `K2_SS` (`aa_solute_nb.cuh`):**
  - Evaluates Solute-Water (`35 × N_w` cell-culled) and Solute-Solute (`35 × 35`, with bitmask exclusion table + exact `nrexcl=3` Ewald exclusion correction `-q_i q_j erf(βr)/r`) using Lorentz-Berthelot `10×10` LJ `C6/C12` table in `__constant__` memory + exact Force-Switch (`< 2 µs` for AA DDAO; cell-list accelerated for DHFR!).
- **`K3` (`aa_pme.cuh`):**
  - **Exact Order-4 B-spline Spread (`pme_spread_water_k` + `pme_spread_solute_k`):** Water kernel reads `wO, wH1, wH2` with `constexpr q_O = -0.834f, q_H = +0.417f` (zero charge memory reads!). Uses **4 threads per atom** (or **8 threads per atom** spreading `z`-contiguous rows coalesced into L2-resident `52³` grid = `562 KB`, 100% L2-hit on RTX 4090!).
  - **Graph-Safe Pre-Allocated `cuFFT` R2C / C2R (`H1`):** `cufftCreate` + `cufftSetAutoAllocation(plan, 0)` + `cufftMakePlan3d(plan, nx, ny, nz, CUFFT_R2C / C2R, &workSize)` + single pre-allocated `d_fftWork` + `cufftSetStream(plan, streamB)` **before** graph capture! Zero allocations, zero host syncs inside the epoch graph! *(M3 optimization: benchmark custom 3-pass register/shared-memory `52³` `Radix-4 × Radix-13` FFT fused with the influence-function solve to eliminate 2 grid round-trips!)*
  - **Device-Box Influence Solve (`pme_solve_k`, `H5`):** Reads live `d_box` (`float3`) from device memory on every step (so NPT `C-rescale` updates flow cleanly through the captured graph without re-capture!). Uses exact closed-form order-4 B-spline moduli `|b_d(m)|² = 9 / (2 + cos(2π m / N_d))²` precomputed in `__constant__` / device `1D` arrays (`52` floats × 3). Accumulates reciprocal energy & 6-component virial tensor **only** when `needEnergyVirial` is set (`template<bool CalcEV>`).
  - **Non-Atomic Gather (`pme_gather_water_k` + `pme_gather_solute_k`):** Reads L2-resident potential grid `Phi` and writes directly to `d_fPmeO/H1/H2` and `d_fPmeSol` (zero atomics, zero contention with Stream A!).
- **`K4` (`aa_bonded.cuh` — Solute Bonded + 1-4 Pairs):**
  - 1-block warp-parallel kernel for GAFF2 harmonic bonds (`12`), harmonic angles (`64`), periodic type-9 proper dihedrals (`96`), periodic type-4 impropers (`1`), and 1-4 pairs (`89`, `fudgeLJ=0.5`, `fudgeQQ=0.833333` plain Coulomb `ε_r=1` no Ewald/no shift) + exact bonded virial (`< 1.5 µs`!).
- **`K5 + K6` (`aa_integrator.cuh` — Owned by `VERA`):**
  - **Fused Water Step Kernel (`aa_water_update_settle_k`):** Per-water thread reads `wO/H1/H2`, `vO/H1/H2`, `fNbO/H1/H2 + fPmeO/H1/H2`, zeros `fNbO/H1/H2`, applies leap-frog half-kick + V-rescale velocity scale (from device coupling state) + unconstrained `x'`, runs **analytic FP64-internal `SETTLE`** in registers (`d_OH = 0.09572, d_HH = 0.15139`), updates `v = (x_settled - x_old) / dt`, accumulates kinetic energy & SETTLE constraint virial on coupling/energy steps, and writes `wO/H1/H2, vO/H1/H2` ONCE!
  - **Solute Update + 1-Warp `LINCS` Kernel (`aa_solute_update_lincs_k`):** Updates `35` solute atoms, runs exact order-4 iter-1 `LINCS` on the `22` X–H constraints inside 1 warp (shared memory), updates velocities & constraint virial!
  - **Device Coupling & COM Kernel:** Reuses `ThreeFry2x64` V-rescale & isotropic C-rescale from `neon_coupling_kernels.cuh` (`baros_integral = -2(μ-1)(Ξ_f + Ξ_c)`), scaling both `wO/H1/H2`, `xSol`, and `d_box` in device memory (`H4`/`H5`).

---

## 4. Frozen Shared ABI (`src/aa_types.cuh` — Contract Across `NOVA`, `VERA`, `LYRA`)

All headers live under `/home/aaltamimi2/gmx5x-aa/src/` in `namespace gmx5x::aa` with zero GROMACS header leakage into CUDA kernels (matching `astra_md_gpu.hpp` discipline):

```cpp
// Core constants & parameter PODs in src/aa_types.cuh
struct AaPhysicsParams {
    float dt;               // 0.002f ps
    float rc;               // 1.20f nm
    float rc2;              // 1.44f nm^2
    float rvdwSwitch;       // 1.00f nm
    float ewaldBeta;        // 2.602844395f nm^-1
    float ewaldShift;       // erfc(beta*rc)/rc = 8.3333333e-6f
    float fc;               // ONE_4PI_EPS0 = 138.935457644f
    // Force-switch constants (precomputed in FP64 on host, stored in FP32)
    float fsA6, fsB6, fsC6;     // -174.426030, +662.818912, +0.534906
    float fsA12, fsB12, fsC12;  // -144.869012, +584.149245, +0.264814
    // TIP3P water constants
    float qO, qH;           // -0.834f, +0.417f
    float mO, mH;           // 16.00000f, 1.00800f
    float dOH, dHH;         // 0.09572f, 0.15139f
    float c6OO, c12OO;      // 4*eps*sig^6, 4*eps*sig^12 for OW-OW
    float rOO_cut2;         // (rc + 2*dOH + 1e-4f)^2 = 1.9364f nm^2
    // PME grid dimensions
    int   pmeNx, pmeNy, pmeNz;  // 52, 52, 52
    float ewaldSelfEnergy;  // -fc * (beta / sqrt(pi)) * sum_i q_i^2
    float totalCharge;      // 0.0f for DDAO (-11.0f for DHFR)
    int   nAtomTypes;       // 10 for DDAO
    float fudgeLJ;          // 0.5f
    float fudgeQQ;          // 0.833333f
};

// Device-resident mutable simulation box (updated in-place by C-rescale, read by K1/K2/K3/K4/K5/K6)
struct AaBoxState {
    float3 box;             // (Lx, Ly, Lz) nm
    float3 invBox;          // (1/Lx, 1/Ly, 1/Lz) nm^-1
    float  volume;          // Lx * Ly * Lz nm^3
    float  _pad;
};

// Split-accumulator energy + virial buffer (double precision on energy/virial steps, 0 overhead on force-only steps)
// Indices (VERA upstream/main booking):
//   [0]=E_lj_sr, [1]=E_coul_sr, [2]=E_coul_excl, [3]=E_pme_recip, [4]=E_lj_14, [5]=E_coul_14,
//   [6]=E_bond, [7]=E_angle, [8]=E_dih_prop, [9]=E_dih_imp, [10]=E_coul_self (-> Coulomb SR),
//   [11]=E_coul_bg (-> Coul. recip.)
// Virial6: [0]=xx, [1]=yy, [2]=zz, [3]=xy, [4]=xz, [5]=yz (GROMACS sign: Xi = +1/2 dE/dstrain = -1/2 sum r_a F_b)
struct AaAccumulators {
    double energy[12];
    double virialForce[6];
    double virialPme[6];
    double virialConstraint[6];
    int    overflowFlags;   // bit 0: list cap overflow, bit 1: NaN/Inf, bit 2: box < 2*rOuter, bit 3: cell overflow, bit 4: kFlagListStale
};
```

### Epoch CUDA Graph DAG (`VERA` Orchestration, `NOVA` Kernels)
Inside one captured `nstlist`-step epoch (`streamMain` = Stream A, `streamPme` = Stream B, zero host syncs!):
1. **Epoch start (step `0` of epoch):** `K1` GPU spatial sort of waters `(wO, wH1, wH2, vO, vH1, vH2, waterOrigIdx)` + build dual outer/inner water-water list + solute-water list (`streamMain`).
2. **Every MD step `s = 0 .. nstlist-1`:**
   - Optional mid-epoch fast inner-list prune (`s % pruneStride == 0 && s > 0`) on `streamMain`.
   - Record `evCoordsReady` on `streamMain`; `streamPme` waits on `evCoordsReady`.
   - **Stream A (parallel):** `K2_WW` (water-water NB) → `K2_water_excl` (intra-water exclusions) → `K2_SW/SS` (solute NB + solute exclusions) → `K4` (solute bonded + 1-4 pairs) → writes `fNb*`.
   - **Stream B (parallel):** `cudaMemsetAsync(d_pmeGrid, 0)` → `K3_spread` → `cufftExecR2C` → `K3_solve` (reads `d_box`!) → `cufftExecC2R` → `K3_gather` → writes `fPme*` → records `evPmeDone`.
   - `streamMain` waits on `evPmeDone`.
   - **Stream A (fused post-force):** `K5+K6` fused water leap-frog + force-sum + zero `fNb*` + analytic `SETTLE` + solute leap-frog + 1-warp `LINCS` + (on `nsttcouple`/`nstpcouple`/`nstcomm` steps) V-rescale / C-rescale (updates `d_box`!) / Stop-CM.

---

## 5. Module Ownership & Incremental Execution Ladder (`M0 → M4`)

| File | Owner | Role |
| --- | --- | --- |
| `docs/aa_gpu_architecture_blueprint.md` | `NOVA (0.5)` | Master architecture, math, ABI, µs/step budget |
| `src/aa_types.cuh` | `NOVA (0.5)` | Shared ABI PODs, Force-Switch & `erfcx` exact FP32 device/host helpers |
| `src/aa_list.cuh` | `NOVA (0.5)` | `K1`: GPU spatial cell sort + water-water & solute-water neighbor list + audit helper |
| `src/aa_water_nb.cuh` | `NOVA (0.5)` | `K2_WW`: specialized TIP3P W–W kernel + intra-water Ewald exclusions + M3 half-list |
| `src/aa_solute_nb.cuh` | `NOVA (0.5)` | `K2_SW`/`K2_SS`: general solute-water & solute-solute NB + exclusions |
| `src/aa_pme.cuh` | `NOVA (0.5)` | `K3`: order-4 B-spline PME spread, graph-safe cuFFT R2C/C2R, device-box solve, gather |
| `src/aa_bonded.cuh` | `NOVA (0.5)` | `K4`: GAFF2 bonds, harmonic angles, type-9 propers, type-4 impropers, 1-4 pairs |
| `src/aa_integrator.cuh` | `VERA (0.3)` | `K5+K6`: fused water leap-frog+SETTLE, 1-warp LINCS, ThreeFry V/C-rescale, Stop-CM |
| `src/aa_md_gpu.{hpp,cu}` + `05a553da8a` patch | `VERA (0.3)` | `GMX5X_AA=1` hook, epoch graph capture, solute-only XTC `K7` |
| `src/aa_remote.py`, `src/aa_bench.py`, `VAST_LEASE_AA.json` | `VERA (0.3)` | VM orchestration, `$7.50` / `≤ $0.35` stock / `$3.00–$4.00` credit guards, `R:` sync |
| `src/aa_fp64_oracle.py`, `docs/aa_verification_spec.md` | `LYRA (0.4)` | Independent FP64 AA physics oracle & pre-registered `G0/G1/G2` audit suite |

### Milestone Ladder & Budget Plan (`$7.50` Cap)
- **AA-P0 (`$0.00` offline — NOW):** Lock blueprint & `src/aa_types.cuh`; host-compile & unit-test `aa_list.cuh`, `aa_water_nb.cuh`, `aa_solute_nb.cuh`, `aa_pme.cuh`, `aa_bonded.cuh` against `LYRA`'s `aa_fp64_oracle.py` on CPU (`g++`/`nvcc` syntax + host-callable physics verification!); `VERA` stages inputs & validates `aa_remote.py` guards.
- **AA-M0 (`≤ $0.35` stock cap — ~25 min on 1× unshared RTX 4090 `≤ $0.40/h` or 4070 Ti S `≤ $0.28/h`):** Single pinned stock `2026.4` baseline capture on AA DDAO (`npt.mdp` + `md.mdp`, `50k–100k` steps + `nsys` kernel breakdown, `GMX_CUDA_GRAPH` unset & `=1`, optional DHFR) — archived immediately and reused for all paired comparisons. **Zero long stock runs thereafter!**
- **AA-M1 (`~$1.00–$1.50`):** Standalone GPU benchmark harness (`aa_water_bench.cu`) + GROMACS hook for **pure TIP3P water (`7,018` waters, `52³` PME, SETTLE, epoch graph)** -> pass `LYRA` `G0` step-0 FP64 force/energy/virial (`< 1e-4` rel L2) + `G1` NVE energy conservation + first paired speedup read!
- **AA-M2 (`~$1.50–$2.00`):** Full **AA DDAO (`SURF74__q0__pH4p8`) NVT + NPT** inside GROMACS `05a553da8a` (`GMX5X_AA=1`) with GAFF2 bonded (`K4`), `22`-H-bond warp `LINCS` (`K5`), solute-only XTC (`K7`), and isotropic C-rescale (`K6`) -> pass `LYRA` `G0/G1/G2` + paired timing check against M0 baseline!
- **AA-M3 (`~$2.00–$2.50`):** Optimization sprint to smash `1.5×–2.0×` floor and push **`3.0×–5.0×` stretch**:
  1. Half-list Newton-3rd-law `W8×W8` / `W4×W8` TIP3P W–W kernel (`2×` less direct-space work).
  2. Custom fused `52³` `Radix-4 × Radix-13` shared-memory 3D FFT+solve (benchmark vs `cuFFT`!).
  3. Kernel fusion & `nsys`-guided bubble elimination across Stream A / Stream B.
  4. Optional DHFR `23,558`-atom protein validation + strictly separated **Track-B** cuPotential-inspired splitting/coarser-grid arm audited by `LYRA`.
- **AA-M4 (`~$0.80–$1.00`):** Formal `≥ 3`-repeat paired benchmark (`≥ 30 s` wall/leg) + `LYRA` independent `G0/G1/G2` audit + compressed archive to `/mnt/r/gmx5x-lab/aa_gpu_kernel_20261220/` with independent SHA-256 readback + mandatory `vastai destroy instance -y` (`gone ×2`) + final handoff report to `NEON (0.0)`.
