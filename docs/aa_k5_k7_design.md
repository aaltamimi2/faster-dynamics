# AA K5–K7 design: fused update + constraints, device coupling, solute XTC, epoch graph, GROMACS hook

- **Owner:** VERA (0.3). **Kernel ABI:** NOVA's frozen `src/aa_types.cuh` and `src/aa_force_engine.cuh`. **Gates:** LYRA's locked `docs/aa_verification_spec.md` v1.0 (G0-U, G1, G2).
- **Status:** design v1 (2026-12-20), written before any engine result. Stock conventions below are read from the extracted upstream `05a553da8a` source.
- **Track:** A only. Exact stock physics; no approximation that a stock run would not make.

## 1. Stock conventions that K5/K6 must reproduce

All of these are leap-frog (`integrator = md`) with `-update gpu`, as in the M0 baseline.

| Item | Stock behaviour (source) | Engine rule |
|---|---|---|
| Update | `x0 = x; v = λ·v; v += f·(im·dt); x += v·dt` (`leapfrog_gpu_internal.cu`, nvcc default FMA contraction) | Same order with explicit `fmaf`: `imdt = im*dt; v = fmaf(f, imdt, λ*v); x = fmaf(v, dt, x)` |
| Inverse mass | `invmass = (real)(1.0 / (double)m)`, m = float topology mass | Same; NOVA's loader `vm.w` must use this exact expression |
| SETTLE | Miyamoto analytic in float with `rsqrt`; reference = old x, target = unconstrained x'; `v = dx·invdt + v` (`settle_gpu_internal.cu`) | Same algorithm and operation order, in registers, fused into the water update |
| SETTLE parameters | Computed in double from the float `mO, mH, dOH, dHH`, stored as float (`settle.cpp:settleParameters`) | Host function `aaSettleParams` mirrors it byte for byte |
| SETTLE virial | Per water `-(x_ow1·mdo + d21·mdb + d31·mdc)` (6 components), block-reduced in float, then `0.5f/(dt*dt)` | Same per-water terms, reduced in double (`AaAccumulators::virialConstraint`), same scale |
| LINCS | Order 4, 1 iteration, `rsqrt`-normalised directions, mass-factor matrix, float `atomicAdd` on shared atoms (`lincs_gpu_internal.cu`) | One warp; same math; deterministic shared-memory accumulation instead of atomics (stock is run-to-run ULP-nondeterministic here) |
| T coupling | V-rescale λ from the half-step KE `ekinh` of the previous global step, on steps with `(step + nsttcouple − 1) % nsttcouple == 0`, period `nsttcouple·dt`, ThreeFry2x64 `(ld_seed, Thermostat)`, restart(step, 0) | Reuse `neon_coupling_kernels.cuh` `updateVRescale` (the lab's bitwise-validated port) on device |
| KE report | `ekinf = ½(ekinh_old + ekinh)`; T from the summed tensor and nrdf (`sum_ekin`) | Reuse `commitHalfStepEkin` / `computeFullEkinAndPressure` |
| P coupling | C-rescale isotropic, on `do_per_step(step, nstpcouple)`, using the virial of that step; scales every atom's x by μ and v by 1/μ, plus the box; `baros_integral` bookkeeping | Reuse `updateCRescale` / `applyCRescaleWithGauss`; scale x/v per atom (a rigid water is re-SETTLEd next step, as in stock) |
| Virial steps | `bCalcVir = calcEner ‖ do_ene ‖ do_log ‖ (pcoupl && do_per_step(step, nstpcouple))` (`md.cpp`) | Same predicate on device; NOVA's `calcEV` follows it |
| COM removal | Linear: `v -= v_com` on `do_per_step(step, nstcomm)`, computed from v(n+½) after constraints; x untouched (`vcm.cpp`) | Momentum accumulated in the fused update; correction folded into the next update (`v ← λ·(v − v_com) + …`), which is algebraically the stock order |
| Global steps | `bGStat = calcVir ‖ calcEner ‖ stopCM ‖ do_per_step(step, nstglobalcomm)` | KE/momentum accumulation only on those steps (template flag) |

## 2. Kernels (`src/aa_integrator.cuh`)

1. **`aaWaterUpdateSettleKernel<DoTScale, DoGlobal, CalcVir>`**, 1 thread per water.
   - Reads `wO/wH1/wH2`, `vO/vH1/vH2` and `fNb* + fPme*`.
   - Applies λ and the pending `v_com` correction, does the leap-frog step, then SETTLE.
   - Writes x and v once. Optionally zeroes `fNb*`, so the force engine can skip its own zeroing pass.
   - On global steps it warp- and block-reduces the KE tensor and the momentum into `CouplingState::ekinAccum` / `vcmAccum` (double atomics, one per block).
   - On virial steps it adds the SETTLE virial into `virialConstraint`.
2. **`aaSoluteUpdateLincsKernel<…>`**, 1 block of 64 threads (DDAO: 35 atoms, 22 X–H constraints).
   - Leap-frog for the solute atoms, then LINCS (order 4, iter 1) in shared memory.
   - Velocity correction, LINCS virial (stock formula), and the KE/momentum terms.
   - Runs concurrently with the water kernel (disjoint data) on the second stream.
3. **Coupling glue** (single-thread or 1-warp kernels, reused from the lab):
   - `zeroEkinVcmAccum`;
   - `finalizeVcmAndCommitEkin` (v_com, `ekinh_old ← ekinh ← accum`);
   - `updateVRescale` (λ for the next update);
   - pressure plus `updatePcoupleCRescale`.
4. **`aaScaleCoordsKernel`** for C-rescale: x ← μx and v ← v/μ for waters and solute, and `d_box` updated in place. NOVA's PME reads the live box.
   - The same kernel performs the K6 list guard: if the box shrank, or the scaled displacement since the last list build gets close to the buffer, it raises `kFlagListStale` (and the host forces a rebuild on the next epoch).
5. **K7 `aaGatherSoluteXtcKernel`** copies 35 solute positions (420 B) into a pinned ring slot on `nstxout-compressed` steps. The host thread compresses them with GROMACS's own `write_xtc` after the epoch, so solute XTC costs no extra sync.

## 3. Step and epoch schedule (H1 epoch graph)

- **One epoch** = `nstlist` steps (stock dual list: outer every 100 steps), from a K1 rebuild to the next.
- **Inside an epoch:** NOVA's prune on inner-list steps, then forces (stream A NB ‖ stream B PME), then the K5/K6 update, then the coupling glue on its steps.
- **Step-dependent behaviour** (λ, global, virial, COM, C-rescale, energy record) is decided on the device from a device step counter (`CouplingState::currentStep`/`epochStartStep`, as in the lab), not baked into the graph. So one captured graph serves every epoch:
  - templates are selected with uniform in-kernel branches;
  - the energy/virial variants of NOVA's kernels keep their `CalcEV` template and are selected by two graph variants (energy-step epoch vs plain epoch) while nstcalcenergy is a multiple of the epoch length.
- **No host sync inside an epoch.**
  - Energy frames go to a device ring buffer and are copied asynchronously at epoch end.
  - The only blocking read per epoch is the overflow/stale flag word (4 B), checked one epoch late (double-buffered) so it never stalls the GPU.
- **cuFFT** is planned before capture with a pre-allocated work area, and its stream is set before capture (NOVA's `AaPmePlan`, H1).

## 4. GROMACS hook (`GMX5X_AA=1`, `src/aa_md_gpu.{hpp,cu}` plus a small patch to `05a553da8a`)

- **Entry:** with `GMX5X_AA=1`, the md integrator checks eligibility and runs `aa::runMd(...)` instead of the stock loop body. Every refusal is a fatal error, never a silent stock fallback. The checks:
  - single rank, one GPU, Verlet + PME, orthorhombic box;
  - every water a SETTLE TIP3P;
  - ≤ 64 non-water atoms with h-bonds LINCS;
  - V-rescale or no T coupling;
  - C-rescale isotropic or no P coupling;
  - comm-mode Linear;
  - ngtc = 1;
  - no free energy, pull, walls or vsites.
  - Lab lesson: the native gate must refuse what it cannot run exactly.
- **Inputs from the TPR:**
  - `AaPhysicsParams` from inputrec + mtop (β via `solveEwaldBetaGmxFloat`, the grid from `fourier-n*`);
  - `CouplingParams` (nsttcouple, nstpcouple, nrdf, ld_seed, taus, refs);
  - the water/solute split and the solute bonded lists (NOVA's loader schema).
- **Outputs through stock writers:**
  - EDR energy frames (the term mapping in LYRA's spec §3; "Conserved En." = Total + thermostat integral + `baros_integral`);
  - md.log energies;
  - XTC (K7);
  - checkpoint (x, v, box, thermostat/barostat integrals, step) and confout via the stock routines at the end.
  - The log header states `GMX5X_AA_TRACK=A` and every engine mode.
- **The template** is the lab's ASTRA native hook (`astra_md_entry.inc` / `astra_md_gpu.cu` / `astra_apply_native.py`, Martini), adapted to the AA layout.

## 5. Verification plan

- **Host emulation first.** A CPU build of the same kernel bodies (the `AA_HD` math) runs the first step on the M0 step-0 state. It is checked against LYRA's oracle (SETTLE/LINCS/leap-frog, G0-U) and against the stock step-1 frames from M0 (`step0/*/s0.trr`, GPU-a/b and CPU-a/b).
  - The comparison band is the stock GPU-a vs GPU-b vs CPU spread.
- **SETTLE accuracy (T5):** engine max relative O–H/H–H deviation ≤ max(3·stock, 2e-6). The stock algorithm is copied exactly, so the expectation is equality in distribution.
- **G1 (M1, W7018):** 100 ps NVE drift within the stock envelope from the M0 NVE legs; NVT T/σ_T/conserved-drift gates.
- **Bitwise is not a gate.** Stock's own GPU runs are not bitwise-reproducible (float atomics in NB, PME and LINCS). The lab's GPU-vs-GPU atomic-floor lesson applies: limits come from the stock repeat spread, never from intuition.

## 6. Open items

1. **NOVA:** may the integrator own the `fNb*` zeroing (`computeForces(..., zeroWaterNbBuffers=false)`)? That saves one pass over 7,018 × 3 float4.
2. **NOVA:** the loader's `vm.w` should be `(float)(1.0/(double)mass_f)`, so stock's inverse masses are reproduced exactly.
3. **LYRA:** G0-U compares x(dt) and v(dt/2) against stock GPU-a/b and CPU-a/b on the gating TPRs. The engine's water ordering is canonical-restored via `origIdx` before comparison.
