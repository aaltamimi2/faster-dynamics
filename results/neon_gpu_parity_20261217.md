# L2 GPU Parity, `libgromacs` Linkage & `sm_89` Microbenchmark Receipt (`[NEON]`, 2026-12-17 13:15 CST)

- **Host / GPU:** Vast `66462082` (`gmx5x_dev_g1`), `NVIDIA GeForce RTX 4070 Ti SUPER` (SM 8.9, `66` SMs), CUDA `12.8.93`, `build/main` (`05a553da8a`).
- **Slot used:** `13:07–13:15 CST` (8 min used; released 10 min early). All `.work/neon` deleted on VM; `35 GB` free; GPU idle (`0%`, `10 MiB`, 0 compute apps).
- **Synced SHA-256s (verified local == remote `/workspace/gmx5x-lab/src/`):**
  - `src/neon_coupling_kernels.cuh`: `f925b0725fd6a7ccfb9c0fdaeea4516b006e52d9cca5514b8d0a5f395b9c77e1`
  - `src/neon_epoch_scheduler.hpp`: `b2949cd1e6759de4181081abd2dc7a25702597e6634e549ebed9a2572a27b1de`
  - `src/neon_energy_replay.hpp`: `905a8ed37f35b003d4e5abb5e3d47c1dd5f01ad8f352a4fb4618babba9c00250`
  - `src/neon_gpu_parity_bench.cu`: `2a7ca44d8ee3d7454de10649ac34d242a934eb41bc948d28b1c1b6a47b142999`

## 1. Parity & Compile Results — **ALL PASS**
| Check | Result | Key Metrics |
|---|---|---|
| `src/neon_test_coupling.cpp` (`g++ -O3 -Wall -Wextra -Werror`) | **PASS (0 fail)** | `GammaKAT = 0.000e+00`, `StopCM |v_cm| = 5.17e-9 nm/ps`, short runs `0..100` + cont |
| `src/neon_energy_replay.hpp` (`g++ -fsyntax-only` vs `build/main` `md.cpp` flags, `-Wall -Wextra -Wpedantic -Wshadow -Wundef`) | **PASS (`rc=0`, 0 warnings)** | All helpers compiled (`importInitialCouplingState`, `replayRawEnergySamples`, `flushTrailingNonEnergySteps`, `syncCouplingStateToGromacs`) |
| Linked `libgromacs.so` parity (20 steps, `SysB-iso`) | **PASS (0 fail)** | `maxMu = 0.00e+00`, `maxLam = 1.19e-7`, `maxPres = 1.65e-4 bar`, `maxBox = 3.22e-6 nm`, `maxBaros = 2.15e-4`, `maxTherm = 3.12e-2` (`1.2e-7` rel), `maxNpt = 3.13e-2` |
| Linked `libgromacs.so` parity (20 steps, `SysA-semi`, 2 TC) | **PASS (0 fail)** | `maxMu = 0.00e+00`, `maxLam = 1.19e-7`, `maxPres = 1.18e-4 bar`, `maxBox = 2.19e-6 nm`, `maxBaros = 4.55e-5`, `maxTherm = 9.77e-4`, `maxNpt = 9.47e-4` |
| GPU PARITY 1 (H/D `ThreeFry2x64` + V/C-rescale, 200 steps) | **PASS** | `dLamIso = 0.00e+00`, `dBoxSemi = 1.58e-9 nm` (`1.9e-10` rel, 1-ULP libm vs libdevice) |
| GPU PARITY 2 (Sys A `N=5,259`, 2 TC, 480 vsites, `blocks=1..21`) | **PASS** | Pre-TC `RecordRawEnergy` order, `prevThermIntegral`, `.w`, self-zero, `|v_cm| ≤ 1e-7`, `unpermuteState` |
| GPU PARITY 3 (Sys B `N=67,566`, `0..100` incl., `CgSlots`) | **PASS** | `fSlot`/`forceVir6`/`potTerms6`/`retireCount` self-zero, `.w`, `precomputedTcForStep=91`, `NONWATER` XTC |
| GPU PARITY 4 (Prefetch RNG vs on-the-fly, 100 steps) | **PASS** | `dLam = 0.00e+00`, `dBox = 0.00e+00`, `dTherm = 0.00e+00`, `dBaros = 0.00e+00` (**bit-exact**) |
| `nvcc -arch=sm_89 --ptxas-options=-v` | **0 spills** | `0` spill stores/loads across all kernels; plain/r4 `40` regs (`0 B` stack) |

## 2. `sm_89` CUDA-Graph Microbenchmark (`µs/step` amortized)
### System B (`N=67,566`, 50-step steady graph: leap-frog + `f=0` + Ekin + C-rescale + precomputed V-rescale + `postCoupleScale` + `advanceEpoch`)
| `blocks` (`256` thr) | Before (on-the-fly RNG, FP64 `locEk`) | **After (prefetch RNG + FP32 per-thread `locEk` / `__frcp_rn`)** |
|---:|---:|---:|
| `33` | `9.174 µs/step` | `6.731 µs/step` |
| **`66` (1 blk/SM)** | `7.670 µs/step` | **`6.530 µs/step`** (`326.50 µs` / 50 steps) |
| `99` | — | `7.339 µs/step` |
| `132` | `8.642 µs/step` | `7.465 µs/step` |
| `264` (`ceil(N/256)`) | `10.752 µs/step` | `9.866 µs/step` |

*(Per-kernel diagnostic before optimization at `blocks=66`: `plain = 3.316 µs` [`3.032 µs` at `99`], `postScale = 2.321 µs`; `r4_KE` dropped from `8.565 µs` [FP64 div] → `7.659 µs` [`massOrig` gather] → `7.164 µs` [FP32 thread accum + gather] → `6.067 µs` [FP32 thread accum + `__frcp_rn`]. Note: `partialAccum` lock-free buffer was slower (`9.728 µs`) than Ada's native hardware L2 FP64 `atomicAdd` (`8.322 µs`), so kept `atomicAdd`.)*

### System A (`N=5,259`, 25-step steady graph, L2-only `fusedReduce` + `postCoupleScale` + `advanceEpoch`)
| `blocks` | `advanceEpochKernel<<<1,1>>>` | `advanceEpochAndPrefetchRngKernel<<<1,64>>>` |
|---:|---:|---:|
| **`21`** | **`2.715 µs/step`** (`67.88 µs` / 25 steps) | `2.797 µs/step` (`69.92 µs` / 25 steps) |

---

## L2 v2 `sm_89` Verification & Benchmark (`2026-12-17 13:57:56–13:58:49 CST`, `53 s`)

- **Device:** NVIDIA GeForce RTX 4070 Ti SUPER (`SM 8.9`, `66` SMs), idle start (`0%`, `10 MiB`), idle end (`0%`, `10 MiB`, `0` compute apps, `33 GB` free, `.work/neon` deleted via `trap EXIT`).
- **Live Vast.ai credit:** `$8.5014` (`66462082` `1.95 h` at `$0.20444/hr` = `~$0.40` spent of `$1.20` cap).
- **Synced & verified SHA-256s (VM == local):**
  - `src/neon_coupling_kernels.cuh`: `14fe842bd9d34850fcc5d145e1d1bffe4dbbb5b02371722728a70e44a698d5a9`
  - `src/neon_epoch_scheduler.hpp`: `dc924df72a35eebfc0b9bdd4c8481fa153fe24083d64b9ba42dd3587249a094a`
  - `src/neon_energy_replay.hpp`: `905a8ed37f35b003d4e5abb5e3d47c1dd5f01ad8f352a4fb4618babba9c00250`
  - `src/neon_gpu_parity_bench.cu`: `4416d72e16378713afc36f738625440a911043add55735483ed150cd19fc755d` *(1-line `PARITY 2` off-diagonal tol update `1e-8 * |ref| → 1e-6 * trace_g` for FP32 per-atom `0.5f * mf * vi * vj` vs FP64 `refEk`; worst observed diff was `1.55e-5` on `-103.9` = `~1 FP32 ULP` / `~5e-9` of diagonal scale)*
  - `src/neon_struct_metrics.py`: `fd310726fc3e2e5497b41183b6b95f1b80a6ca8359d65c192950356ca3a8f174`
- **Build & replay:** `nvcc -std=c++17 -O3 -arch=sm_89 --ptxas-options=-v -Xcompiler -Wall,-Wextra,-Werror`: **`rc = 0`, `0` warnings**. `neon_energy_replay.hpp` `-fsyntax-only` against `build/main` `md.cpp` flags: **`REPLAY_RC = 0`, `0` bytes stderr**.
- **`sm_89` `ptxas`:** `48 bytes cumulative stack size` (v1) **completely eliminated (`0 B` stack frame, `0` spills)** on every hot steady-state v2 kernel (`r4/r5/r10/stopCM/plain/Diag3/reduceEkinOnly`; only the 1/1000-step `RecordRawEnergy=true` `CachedRngOnly` kernel had `8 B` spill at `64` regs).
  - Sys B `CachedRngOnly, Trace1`: `r4_KE` `28 regs / 64 B smem`, `r5_PC` `62 regs / 64 B smem`, `r10_PC+TC` `64 regs / 64 B smem`, `reduceEkinOnly<1, Trace1>` `22 regs / 64 B smem`.
  - Sys A `CachedRngOnly, Diag3`: `r9_KE` `32 regs / 384 B smem`, `r10_PC+TC` `64 regs / 384 B smem` (down from `72 regs / 768 B smem` + `96 B` stack frame in v1).
- **Parity (`ALL GPU PARITY CHECKS PASSED, 0 failures`):**
  - `PARITY 1` (H/D `ThreeFry2x64` + V/C-rescale, 200 steps): `dLamIso = 0.00e+00`, `dBoxSemi = 1.58e-09`
  - `PARITY 2` (Sys A, `N = 5259`, 2 TC, 480 vsites, `blocks = 1..21`): `OK`
  - `PARITY 3` (Sys B, `N = 67566`, `0..100` incl., `CgSlots`, self-zero, XTC): `OK`
  - `PARITY 4` (prefetch RNG vs on-the-fly, 100 steps): `dLam = 0.00e+00`, `dBox = 0.00e+00`, `dTherm = 0.00e+00`, `dBaros = 0.00e+00`
  - `PARITY 5` (Sys B L2 v2 `Trace1/Full6` crossing `s = 999 → 1000 → 1004 → 1005`): `dBox = 1.46e-11`, `dLam = 0.00e+00`, `dPresXY = 2.21e-12`, `dBaros = 4.26e-09`
  - `PARITY 6` (Sys B L2 v2 async `reduceEkinOnlyFloat4Kernel` `r4_KE` vs v1): `dBox = 1.46e-11`, `dLam = 0.00e+00`, `dPresXY = 2.21e-12`
  - `PARITY 7` (Sys A L2 v2 `Diag3/Full6` crossing `s = 99 → 100 → 109 → 110`): `dBoxX = 0.00e+00`, `dBoxZ = 0.00e+00`, `dLam0 = 0.00e+00`, `dPresXY = 0.00e+00`
- **Graph microbenchmarks (`sm_89`, RTX 4070 Ti SUPER):**

| Workload | Best v0/v1 | v2-compat (`Full6`, no caller edit) | **v2 (`CachedRngOnly` + `Trace1`/`Diag3`)** | Best `blocks` |
|---|---:|---:|---:|---:|
| **Sys B** 50-step graph (update+`f=0`+L2+PC+prefetchRNG) | `10.752` (v0) → `6.530` (v1) (`7.89` in `native03f`) | `5.540 µs/step` (`bl=66`) | **`4.261 µs/step`** (`213.04 µs/epoch`; run 1: `4.260`) | `99` |
| **Sys A** 25-step graph (L2+PC+prefetchRNG) | `2.715` (v1) (`3.49` in `native03`) | `2.445 µs/step` (`bl=21`) | **`1.823–1.946 µs/step`** (`45.58–48.64 µs/epoch`) | `21` |

*(Recommend `reduceBlocks = 99` on System B and `blocks = 21` on System A when opting into `CachedRngOnly = true` + `Trace1`/`Diag3` + `massOrig = nullptr`.)*
