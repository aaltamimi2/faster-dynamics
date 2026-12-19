# S3-4-OPUS-02: slot22b restart-seam RCA, G-X2 null audit, C04-D pre-release summary

- **Author / date:** OPUS, 2026-12-19
- **Dispatch:** `inbox/opus/20261219_0513_from_neon_s3_4_opus02_slot22b_audit.md` (sha `0423e9347bdf`)
- **Mode:** $0 offline and read-only.
  - No GPU (`CUDA_VISIBLE_DEVICES=""`), no MD, no vastai/git/R: activity.
  - No edits to frozen or locked files or to ASTRA's `slot22*` trees.
- **Inputs, all read-only:**
  - slot22b receipts: `.work/astra/s2a/s3/slot22b/copy/` (`summary.json` 527554c5…, `replay.json` 884f2bd1…).
  - The C04-D patch `b20cfb885d15993f…` (`neon_coupling_kernels.cuh` a9ffd728497f…, `neon_i16_nb.cuh` b88335131b58…, `astra_md_gpu.cu` 8be45338…).
  - GROMACS 2021.7 sources.
  - System C inputs: `benchmarks/sp2_surf762_pme/` (SURF762, PME, 90,483 beads).
- **Evidence:** `.work/opus/slot22b_audit/` (manifest `SHA256SUMS.txt`).
- **Scripts:** `src/opus_slot22b_seam_rca.py` and `src/opus_slot22b_envelope_null.py`.

Nothing here changes or waives a slot22b decision. All 15/61 nominal FAILs stand as ASTRA recorded them; this note only explains them.

---

## 0. Verdict

1. **No genuine bug in C04-D's `-cpi` restore path, mid-epoch or at NS.**
   - Everything the GROMACS checkpoint carries is restored bit-exactly:
     - FP32 `x` (to the image) and FP32 `v`;
     - FP32 box;
     - thermostat and barostat integrals: 416.15625 and −111.00737 are unchanged.
   - The restored U32 equals the engine's own NS-step function of the restored `x`, `pack(putInBox(x_cpt))`. That is the same function every uninterrupted run applies at every NS step.
   - The next T and P coupling steps reproduce λ and μ exactly. Restart vs u1 shows Δλ = 0 and Δμ = 0 at C step 11 and at C step 51.
   - The fields that differ before that point (λ, μ, prev-box and tc_step bookkeeping) are not applied. The step-8 velocity delta is pure ΔF·dt/m to 4 significant digits (§2.4).
2. **The step-7 seam (1,258 / 661 ticks) is hidden native state that an FP32 checkpoint cannot represent.**
   - C04-D integrates positions as U32 fixed point (`pi += rint(v·dtS)`, the only authoritative position state between NS steps).
   - The exported FP32 `x` is a lossy view of that state:
     - **Water (unselected types):** `x = float(U)·(float(L)·2^-32)`. The round trip U32 → FP32 → U32 is bounded by 128 + ½ulp(x) ticks. That bound is **314.2** for C and **380.5** for F2; the observed peaks are **314 / 369**.
     - **Selected types (bonded-stream reads; 4,913 atoms in C):** `x` is an FP32 Cartesian shadow.
       - It is integrated separately (`x += v·dt`) and scaled by the **float** C-rescale μ.
       - It drifts from U32 as a rounding random walk plus a small systematic ramp.
       - Observed: rms 166.2, peak 1,258. Emulated: rms 164.4–165.7, peak 1,344–1,470.
   - The prefix run's own frame shows the identical U32-vs-FP32 inconsistency *before any restart*: repack peak 1,258, rms 93.024, against prefix-vs-resume peak 1,258, rms 93.025.
3. **Step 50 is exact because of the engine's own re-wrap cadence.**
   - At every NS step, the uninterrupted engine itself collapses U32 to `pack(unpack(U32))`. It materializes `x` from U32 for *all* atoms (non-continuous wrap) and re-packs U32 from that `x` (`astra_md_gpu.cu:690–701, 752–762`).
   - At an NS step the FP32 `x` therefore *is* the full position state.
   - The FP64 box difference (6.38e-7 nm) cannot touch U32: the packer, unpacker and pair list read only `float(box)`, and the FP32 box bits are equal.
4. **"Repacked-U32 oracle mismatch" is an oracle artifact, not a restore defect.**
   - ASTRA's observer packs with FP64 `rint(x·2^32/float(L))`. C04-D compiles the FP32 compensated 16/16 split, because `GMX5X_PACK_U32_FP64` and `_MAGIC32` are undefined (macro probe).
   - The two disagree by exactly ±1 tick on ≈0.064% of coordinates in *every* NS frame. That includes the uninterrupted u1 and u2 at step 50 (189 each) and the resumed step-7 frame (169).
   - My bit-exact emulation gives 156–195 per frame (C boxes) and 61–89 (F2 boxes). So `restored_pack` is false for a perfect restore.
5. **The C step-8 35/39 is fully accounted for by the seam.**
   - An FP64 Martini-3 LJ + bond response of System C to the emulated seam reproduces:
     - ΔF₇ rms 0.0043–0.0054 (observed 0.00445);
     - ΔF₇ peak 0.15–0.61 (observed 0.441);
     - Δv₈ peak 0.8–1.7e-4 (observed 1.226e-4);
     - off-diagonal ΔVir rms 0.064 / 0.18 / 0.095 against observed −0.130 / −0.132 / +0.091, all within ≤ 2.04 model rms.
   - The off-diagonal tolerance is essentially the absolute 0.1 kJ/mol floor of `resume_compare`, which is ≈ 0.6–2× the seam-induced rms. Failing 2 of the 3 off-diagonal pairs (4/39) is an expected outcome.
6. **G-X2 at 413/1,872 (22.1%) is at or below the exact exchangeable-chaos null of 531.4 (28.4%).**
   - In the whole-run permutation null (12 role assignments applied jointly to all 156 frame-terms), no decision lies in the upper tail (minimum P(≥obs) = 0.333).
   - Seam type does not matter (permutation p = 0.53). The bit-exact ns50 arms fail *least* (114/624).
   - The deficit comes from the reference runs: C's u1 is the median of the three uninterrupted runs in 50% of frame-terms, against 1/3 expected.
7. **One genuine but cosmetic inconsistency, in the uninterrupted engine rather than in restore** (§3.2):
   - C-rescale scales the selected shadow by `float μ` but the FP64 box by `double μ`. That is a relative error ≤ 2^-24 per P-coupling step.
   - Here ε = +1.86e-8 after the two scalings before step 7, a ramp of ≤ 80 ticks (≈6% of the 1,258 peak), reset at every NS.
8. **Correction to my S3-4-OPUS-01 report, lever 2:** C (and F1/F2) plan `nzmax=8`, so the NZ = 32 register/occupancy lever does not apply to these benchmarks (§6).

---

## 1. Mechanism (source level)

### 1.1 C04-D compile state
The default build is `GMX5X_LIST_V70` (`astra_pairlist.cuh:1–3`). The macro probe (`g++ -E -dM`, stored in `c04d_macros.txt`) resolves the following:
- **Defined:** `GMX5X_NATIVE_U32`, `GMX5X_FRACTIONAL_UPDATE`, `GMX5X_PACK_AT_POST`, `GMX5X_SEAM`, `GMX5X_SELECTIVE_ZERO`, `GMX5X_SHORT_GHOST`, `GMX5X_TIGHT_X`.
- **Undefined:** `GMX5X_PACK_U32_FP64` and `GMX5X_PACK_U32_MAGIC32`.

Every U32 write is therefore `FracPackScale::packCoord`, rintf branch (`neon_coupling_kernels.cuh:2533–2548`), which is identical to `packU32GhostKernel`. Its arithmetic, all in FP32:
- `r = rcp_rn(float(L))`, `lo = (1 − r·L)·r`, `sHi = r·2^32`, `sLo = lo·2^32`;
- `tf = rintf(x·sHi·2^-16)`;
- `rem = fma(x, sLo, fma(x, sHi, −tf·2^16))`;
- `U = (int(tf) << 16) + rint(rem)`.

### 1.2 Position state over one 50-step epoch (System C: nstlist 50, prune 10, nstpcouple 5, nsttcouple 10)

| Step kind | U32 (all atoms) | FP32 `x`, water | FP32 `x`, selected types | Source |
|---|---|---|---|---|
| NS (step ≡ 0 mod 50; also the first step of any run) | `U := pack(x)` after `x := unpack(U)` wrapped to [0, L) (first step: `x := putInBox(x_cpt)`) | `unpack(U)` | `unpack(U)` | `astra_md_gpu.cu:690–701, 752–762` |
| Interior update | `U += rint(fl(v·dtS))`, dtS from the **pre-scale** float box | stale (not written) | `x := fma(v, dt, x)` (FP32 shadow) | `neon_coupling_kernels.cuh:2749–2762, 2865–2893` |
| C-rescale (after the updates of steps ≡ 0 mod 5; GROMACS `coupling.cpp:221`) | unchanged ("p = x/box invariant") | unchanged | `x := x·(float)μ`, box `:= box·(double)μ` | `neon_coupling_kernels.cuh:2615–2628`, `astra_md_gpu.cu:596–606` |
| Prune (step ≡ 0 mod 10) or output step | unchanged | `x := unpack(U)` (continuous image, k = 0 unless the bead crossed) | unchanged (shadow kept) | `astra_md_gpu.cu:719–724`, `neon_i16_nb.cuh:477–524` |

The receipts confirm the cadence:
- Two box changes before step 7: 21.998029708862 → 22.001548299399783 (after step 0) → 22.00168296693552 (after step 5).
- No change through frame 10.
- Changes at frames 11 and 51.
- `float(μ)` = 1.0000060796737671 = f32(1.0000061208…).

### 1.3 What a GROMACS checkpoint carries
- It carries FP32 `x`, `v`, box, and the coupling integrals.
- The native snapshot written at an output step is:
  - for water, `unpack(U)`;
  - for selected types, the FP32 shadow.
- **Not carried:**
  - U32 itself (sub-FP32 precision: 1 tick = 5.12e-9 nm, while FP32 ulp(x) at 16–32 nm is 1.9e-6 nm = 372 ticks);
  - the FP64 box;
  - the slot order.

### 1.4 What the restart does
- The first step of a resumed run is always NS (`first=1, ns=1`): `x := putInBox(x_cpt)`, rebuild, `U := pack(x)`.
- `align {init_step 7, lead_in 43, target_step 50}` restores the 50-step NS grid, so the next search is at 50 as in the uninterrupted run.
- The receipts' projection holds bit-exactly: `x`, `v`, `box`, `restored_box`, `restored_v` and `restored_wrapped_x` are all true.

### 1.5 Why step 50 gives 0 ticks and step 7 gives 1,258 / 661
- **At step 50** the uninterrupted run itself performed `x := unpack(U)` and `U := pack(x)`. Its state is then a deterministic function of FP32 `x` and `float(L)`, the checkpoint holds exactly that `x`, and both runs pack with the same `float(L)` (FP32 box bits equal). The result is identical U32: 0 ticks, and `v` is exact.
- **At step 7** the uninterrupted U32 still carries 7 updates' worth of fixed-point precision. The restart replaces it with `pack(x_export)`:
  - **water:** `δ = pack(unpack(U)) − U`, bounded by 128 (FP32 rounding of U ≥ 2^31) + ½ ulp(x)·2^32/L (186.2 for C, 252.5 for F2 at x ≥ 16 nm), i.e. **314.2 for C and 380.5 for F2**;
  - **selected types:** `δ = pack(shadow) − U`, which comprises:
    - 7 FP32 shadow roundings, ≤ ½ ulp each;
    - 2 float-μ scalings, ≤ ½ ulp each;
    - a systematic ramp `ε_sys·(x/L)·2^32` with ε_sys = (μ_f0/μ_d0)(μ_f5/μ_d5)·f32(L0)/f32(L6) − 1 = **+1.861e-8**, i.e. ≤ 80 ticks;
    - tails beyond the Irwin–Hall ½-ulp model, which come from beads whose `v·dt` is nearly constant over 7 steps. Their rounding error repeats instead of averaging; this is why the peak is 1,258 (3.4 ulp).
- So yes, the cause is purely FP32 checkpoint export quantization of native state plus the step-7 vs step-50 re-wrap (NS) cadence. The FP64-box truncation contributes **0 ticks** at the restart step; it only perturbs later FP64 box evolution by ~3e-8 relative.

---

## 2. Bit-exact emulation vs receipts

`src/opus_slot22b_seam_rca.py` emulates the following:
- C04-D's FP32 arithmetic exactly: TwoSum-corrected FMA, checked 0/2,858 against exact rational arithmetic, and the exact rational `rcp_rn`;
- the packer, the unpacker (NS wrap and continuous), `putInBox`, the native U32 integration (dtS from the pre-scale box), the FP32 shadow and the float-μ / double-μ C-rescale on the receipt box chain;
- ASTRA's oracle verbatim.

It uses System C's real `prod.gro` coordinates and velocities, and FP64 LJ (cut 1.1 nm, Martini 3 `nonbond_params`, `nrexcl` 1) plus harmonic-bond forces. The F2 part uses only the receipt boxes, with generic coordinates.

### 2.1 Oracle vs kernel at NS frames (explains `restored_pack: false`)

| Box (FP32) | Emulated ±1 mismatches per frame (4 frames) | Observed |
|---|---|---|
| C@7 22.0016823 | 177, 181, 185, 156 (rate 0.0644%), peak 1 | resumed step 7: **169**, peak 1 |
| C@50 22.0019627 | 181, 156, 195, 184, peak 1 | step 50: prefix 189, resumed 189, u1 189, u2 189, peak 1 |
| F2@7 16.2235832 | 70, 69, 61, 83, peak 1 | resumed step 7: **60**, peak 1 |
| F2@50 16.1203060 | 69, 89, 67, 66, peak 1 | prefix/resumed 75, u1 76, u2 75 |

The same ±1 disagreement appears in uninterrupted runs, so it is a property of the oracle and not of restarts. The 0.001-nm lattice of `.gro` coordinates under-samples near-ties by ≈2× (86 in a first lattice-based pass), so generic NS-form coordinates are used.

### 2.2 Water round trip at step 7

| | Emulated | Observed `packed_only` |
|---|---|---|
| C: nonzero / n | 252,484 / 256,710 (98.35%) | 252,641 / 256,710 (98.42%) |
| C: rms / peak (bound) | 86.99 / 313 (314.2) | 86.98 / **314** |
| F2: rms / peak (bound) | 80.37 / 368 (380.5) | 79.76 / **369** |

### 2.3 Selected-type drift at step 7 (C; 14,739 coordinates)

| | Emulated (6 seeds) | Observed `shadow_integrated` |
|---|---|---|
| rms | 164.4–165.7 | **166.19** |
| nonzero | 14,555–14,580 | 14,580 |
| peak | 1,344–1,470 | **1,258** |
| all coordinates rms | 92.63–92.93 | 93.025 (and prefix self-repack 93.024) |

The C-rescale μ values entering the emulation:
- **After step 0:** μ_f/μ_d − 1 = +2.860e-8.
- **After step 5:** μ_f/μ_d − 1 = −4.115e-8.

The emulation holds forces constant over 7 steps. That over-correlates the low-force beads, so its peak is an upper envelope. The rms, which is insensitive to that choice, matches to 1%.

### 2.4 Step 8 dynamics
The restart-vs-u1 velocity delta at step 8 has peak **1.2262911e-4**. That equals ΔF₇,peak·dt/m_W = 0.44145775 × 0.02 / 72 = 1.2262715e-4. Its rms is 1.34e-6, against ΔF₇,rms·dt/72 = 1.24e-6.

For F2 the peak is 1.8153e-4 = 0.6535 × 0.02 / 72. Applying the stale λ (0.99938) would give an rms of ~1.2e-4 over all atoms, about 100× what is observed, so it is not applied.

---

## 3. The four "differ on all four" items, and observations

### 3.1 The four items

| Item | Cause | Restore defect? |
|---|---|---|
| U32 delta 1,258 / 661 at step 7 | Native mid-epoch U32 precision not in FP32 checkpoint: water round trip (≤ 314 / 380) + selected FP32-shadow drift (§1.5) | No |
| Repacked-U32 oracle mismatch | FP64 oracle vs FP32 16/16 packer, ±1 on ≈0.064% in every NS frame (§2.1) | No (oracle) |
| FP64 live box differs (−6.85e-7 / +6.38e-7 nm) | The checkpoint stores an FP32 box. FP32 bits are equal, and the packer, unpacker and list read `float(box)` only, so 0 U32 effect. It perturbs later FP64 box evolution by ~3e-8 relative. | No (format) |
| Slot order differs | NS sort keys are coarse, and the order within a cell follows the input order. Uninterrupted repeats keep `same_order=true` at step 50 despite 3,351-tick coordinate differences; the restart sorts from the checkpoint order (`same_order=false` with 0-tick coordinates). The effect is FP32 summation order only: ΔF 0.000244 = 1 ulp at \|F\| ∈ [2048, 4096) for C, and 0.000153 for F2. | No (benign) |

### 3.2 Observations (non-blocking, for C04-E)
- **O-1, cosmetic.** C-rescale scales the selected shadow by `float μ` while the FP64 box is scaled by `double μ` (receipts: L_new/L_old ≠ μ_f by 2e-10 to 4e-8 relative). The comment "p = x/box is exact invariant" holds only to ≤ 2^-24 per P-coupling step.
  - Options: scale the FP64 box by `(double)μ_f`, or refresh the selected shadow from U32 after P-coupling.
- **O-2, observer.** `astra_c04_seam.pack` should emulate the FP32 16/16 packer. Its docstring describes the `GMX5X_PACK_U32_FP64` variant, which C04-D does not compile. With that change `restored_pack` becomes an exact check; `pack_kernel()` in my script is a drop-in.
- **O-3, restart contract.** GROMACS writes periodic checkpoints only at NS steps or the final step (`checkpointhandler.cpp:98–101`), and SIGTERM / `-maxh` stop at the next NS step (`stophandler.cpp:96, 157`). The slot22b TERM arms stopped at 5,600 and 9,000, both on the 50-step grid.
  - A mid-epoch checkpoint therefore arises only from a final step that is not on the native NS grid (here, `-nsteps 7`).
  - Two ways to make every restart U32-exact: require `-nsteps ≡ 0 (mod native nstlist)`, or force an NS-style collapse at a final off-grid step.
- **O-4, design.** Within an epoch, the bonded-stream positions (shadow) and the nonbonded positions (U32) of selected beads differ by a rounding random walk: rms ≈ 166 ticks (8.5e-7 nm) after 7 steps, growing ≈ √n, and reset at every NS. This is physically negligible (≤ FP32 resolution of the coordinates) but worth stating in the design notes.

---

## 4. C step-8 35/39: quantitative ΔF / ΔVir scale

### 4.1 Single Martini-3 repulsive contact
W–W: σ = 0.47 nm, ε = 4.65 kJ/mol. The shift is applied radially to one partner. ΔF = U''·δ and ΔΞ_rr = ½(U' + rU'')·δ.

| r (nm) | U'' (kJ/mol/nm²) | ΔF @ 6.44e-6 nm (1,258 ticks) | ΔF @ 1.61e-6 nm (314 ticks) | ΔΞ_rr @ 6.44e-6 nm (kJ/mol) |
|---|---|---|---|---|
| 0.47 | 9.60e3 | 0.062 | 0.015 | 0.014 |
| 0.45 | 1.91e4 | 0.123 | 0.031 | 0.026 |
| 0.43 | 3.84e4 | 0.248 | 0.062 | 0.050 |
| 0.41 | 7.83e4 | **0.505** | 0.126 | 0.096 |
| 0.39 | 1.63e5 | 1.05 | 0.263 | 0.19 |
| 0.37 | 3.50e5 | 2.26 | 0.563 | 0.39 |

In the System C start frame the stiffest LJ contact is U'' = 3.69e4 at r = 0.431 nm (13 pairs above 3e4, none above 1e5, minimum pair 0.338 nm). The observed peaks (0.441 at step 7, 0.506 at step 8) are therefore "one peak-δ bead on a ≈0.41–0.43-nm contact" or several stiff contacts summed. Both appear in the full-system model.

### 4.2 Full System C response to the emulated seam
The model has 2,210,920 LJ pairs and 4,335 bonds; δ is the emulated step-7 seam per coordinate; it is run for 6 seeds.

| | Model | Observed (restart) | Fresh-repeat floor |
|---|---|---|---|
| ΔF₇ all: rms / peak | 0.0043–0.0054 / 0.15–0.61 | 0.00445 / 0.441 | 2.7e-5 / 0.0047 |
| ΔF₇ water: rms / peak | 0.0040–0.0052 / 0.10–0.61 | 0.00431 / 0.441 | |
| ΔF₇ selected: rms / peak | 0.0079–0.0081 / 0.12–0.18 | 0.00652 / 0.0748 | |
| Δv₈ peak | 0.8–1.7e-4 | 1.226e-4 | 6.7e-6 |

Step-8 virial deltas (`direct8` vs `continued8`):

| Component | Model rms (range) | Observed | Tolerance 0.1 + 5e-5\|ref\| | \|obs\| / model rms |
|---|---|---|---|---|
| XX | 0.32 (−0.04…0.47) | −0.086 | 5.86 | 0.27 |
| YY | 0.35 (−0.07…0.59) | +0.289 | 6.08 | 0.84 |
| ZZ | 0.23 (−0.16…0.42) | −0.039 | 6.17 | 0.17 |
| XY / YX | 0.064 (−0.11…0.04) | −0.130 | 0.129 | 2.04 |
| XZ / ZX | 0.18 (−0.26…0.03) | −0.132 | 0.116 | 0.72 |
| YZ / ZY | 0.095 (−0.09…0.16) | +0.091 | 0.162 | 0.96 |

- Pressure is consistent: ΔP_xy = −2/V·16.6054·ΔΞ_xy = +4.05e-4 bar, against an observed +4.07e-4 (the remainder is the kinetic tensor).
- Accounting: everything at step 8 is the linear response of a Martini-3 system to a ≤ 6.44e-6 nm (rms 4.8e-7 nm) seam. No residual needs another mechanism.
- Model limitations: it omits Coulomb (ε_r 15, 1,156 charges), angles and k-space, all far softer than LJ contacts. It uses the TPR frame, not the actual step-7 frame, so only distributions are comparable, not individual values.

---

## 5. G-X2: 413/1,872 against the uninterrupted null

The rule, as in the floor receipts: fail ⇔ |X − u1| > max(u1, u2, u3) − min(u1, u2, u3), per frame (25k, 50k, 75k, 100k) and per EDR term (39).

**Recomputation.** All 12 decisions recomputed from the archived EDR values equal ASTRA's floor receipts exactly (413 fails; per decision 16–50).

**i.i.d. theory.** P(|X₄ − X₁| > range(X₁..₃)) is 0.2918 (uniform), 0.2954 (Gaussian) and 0.2995 (Laplace), from Monte Carlo with 4e5 samples (SE ≈ 0.0007). That is ≈0.29–0.30, not 1/3.

**Exact exchangeable null**, per frame-term over the 12 (actual, first) role assignments of the 4 runs: expected 531.42 fails (28.4%), 43.3–45.6 per decision. Observed: 413 (22.1%).

**Whole-run permutation null.** The 12 assignments are applied jointly to all 156 frame-terms, which keeps the strong cross-term and cross-frame correlation. Observed rank (P(≥obs) / P(≤obs)):

| Decision | Observed | Null (12 values) | P(≥) | P(≤) |
|---|---|---|---|---|
| C i7 append | 34 | 24…67 | 0.83 | 0.25 |
| C i7 noappend | 50 | 33…61 | 0.33 | 0.75 |
| C ns50 append | 23 | 23…65 | 1.00 | 0.083 |
| C ns50 noappend | 46 | 29…65 | 0.33 | 0.75 |
| C term append | 43 | 35…54 | 0.67 | 0.42 |
| C term noappend | 16 | 16…72 | 1.00 | 0.083 |
| F2 i7 append | 39 | 33…60 | 0.83 | 0.25 |
| F2 i7 noappend | 30 | 24…66 | 0.83 | 0.25 |
| F2 ns50 append | 26 | 26…68 | 1.00 | 0.17 |
| F2 ns50 noappend | 19 | 19…76 | 1.00 | 0.083 |
| F2 term append | 48 | 19…62 | 0.58 | 0.58 |
| F2 term noappend | 39 | 30…57 | 0.83 | 0.25 |

**Step 7 vs step 50 vs SIGTERM, out of 624 frame-terms each:**

| Seam | Observed fails | Null expectation |
|---|---|---|
| i7 | 153 (24.5%) | 176.3 |
| ns50 | 114 (18.3%) | 179.2 |
| term | 146 (23.4%) | 176.0 |

A permutation test of the seam labels (spread of seam means) gives p = 0.53.
- The bit-exact (0-tick) ns50 arms fail *least*. The seam size does not drive the envelope.
- The fresh-repeat floor at C step 7 is 72 ticks and grows to 3,351 by step 50. That growth is ≈0.09–0.12 per step, i.e. e-folds every ≈10 steps (0.2 ps).
- A 1,258-tick seam therefore only leads the floor by ~50 steps of chaotic growth, which is invisible at 25k–100k steps.

**Why observed < null.** The rule is anchored on u1.
- C's u1 is the median of (u1, u2, u3) in 50% of the 152 non-constant frame-terms (1/3 expected); F2's u3 is the median in 43%.
- With u1 fixed as "first", the restart arm is the least-failing of {X, u2, u3} in 8/12 decisions.
- The fail rate is set by the configuration of the three reference runs, not by the seam.

**Other checks.**
- **Uninterrupted leave-one-out** (u_a vs the 2-run spread of u_f, u_o): exactly 1/2 by symmetry, 0.487 with the constant `Lamb-System` column. This is uninformative.
- **Append vs noappend** continue the same checkpoint yet agree only on the 4 constant frame-terms; their decision counts differ by 7–27. This is the atomic-floor divergence of two continuations of one state.

**Conclusion.** The G-X2 envelope failures are statistically indistinguishable from (in fact slightly fewer than) chaotic divergence among exchangeable uninterrupted runs. All 12 nominal decisions stand as recorded.

---

## 6. C04-D (`b20cfb88…`) pre-release technical summary

### 6.1 Verified strengths

**From ASTRA's slot22ar/22as/22b receipts:**
- 7/7 compiler checks.
- 16/16 negative guards: G1–G14, G2zero and G12pre; G6 `0x40000` only, on the F3s negative control in slot22as.
- G-X0 step-0 force/virial/pressure parity on corrected fixtures F1s (nrexcl 1) and F2s (nrexcl 2): full-pressure peak 0.0021454 / 0.0022027 bar; charged-force peak 2.09e-4 / 2.30e-4.
- slot22b: 44/44 runs, 398/398 SHA readback, observer 208/208 device-section exact.
- SURF762 and DTAB/SDS `G96ANGLES` coverage, as reported in NEON's dispatch.

**Audited by OPUS:**
- 242 ptxas entries on sm_86 with 0 stack and 0 spills (S3-4-OPUS-01).
- C and F1/F2 Ewald plans use `nzmax=8`: `recipStructurePartial<8>` 47 regs / 42 warps, `recipForce<8>` 46 regs / 42 warps.
- **Restart (this audit):**
  - every checkpointed quantity is restored bit-exactly;
  - restarts at native NS steps are U32/`v` bit-exact;
  - T/P coupling resumes with λ and μ exact at the next coupling step.
- O2/O5 (row capacities 256/320/384 + separate inner error word) and padmax are ready for C04-E: sm_86/sm_80 83/83 PASS; the V72D-slim back-port checks 27/27 PASS.

### 6.2 Honest, non-waived caveats

- **slot22ar, original FCC fixtures:** G-X0 pressure flag. The idealized FCC water lattice is too tensile (trace/3 −4161 / −4156 bar, μ 0.98965 / 0.98966 < the locked 0.99). It was superseded by the slot22as supplemental fixtures, but the original 22/26 rows remain on record.
- **slot22b G-X1:** conserved drift 0.7408 / 0.7428 > 0.2252 kJ/mol/bead/ns on 2-point initial-lattice relaxation (T 312.5 → 300.7 K, P −90.8 → −2.0 bar). The FP64 Coulomb endpoint passes (−0.000165 / −0.000391). It remains a nominal FAIL.
- **slot22b G-X2:** 413/1,872 envelope fails. These are consistent with chaotic divergence (§5) but remain nominal FAILs. The 3-run anchored envelope is a weak discriminator; a larger uninterrupted ensemble or a symmetric (all-pairs) statistic would be needed to make it a release gate.
- **Mid-epoch FP32-checkpoint U32 seam:**
  - A checkpoint written at an off-grid final step restarts with a ≤ 6.44e-6 nm (C) / 2.50e-6 nm (F2) coordinate seam.
  - That is ≤ 3.4 FP32 ulps at the top of the box: hidden U32 precision.
  - It is not a defect, and is statistically invisible after ~10² steps.
  - The C 7→8 smoke check stays at 35/39 (the off-diagonal virial tolerance is below the seam response).

### 6.3 Suggested release-note wording (restart continuity)
> "C04-D restarts from checkpoints written at native neighbour-search steps (all periodic checkpoints, SIGTERM and `-maxh` stops) reproduce U32 positions and velocities bit-exactly. The FP64 box (≤7e-7 nm), the slot order and the FP32 force summation order (≤1 ulp) are not reproduced. A final checkpoint written between NS steps (an `-nsteps` value off the native nstlist grid) resumes with a coordinate seam of at most a few FP32 ulps (6.4e-6 nm on System C), after which trajectories are statistically indistinguishable from uninterrupted runs."

---

## 7. Correction to S3-4-OPUS-01 (lever 2)
In S3-4-OPUS-01 I listed an Ewald k-space register/occupancy lever "only if NZ = 32" (`recipStructurePartial<32>` 119 regs / 17 warps, `recipForce<32>` 96 regs / 21 warps).

The signed slot22b plan lines show `GMX5X_PLAN m=1156 … kvalid=1300 k=1309 … nzmax=8` for C, and `m=400, nzmax=8` for F1/F2. These benchmarks therefore run the NZ = 8 instantiations (47/46 regs, 42 warps/SM). **The NZ = 32 occupancy lever does not apply to C, F1 or F2 and is withdrawn for them.**

---

## 8. Reproduce and provenance

```
CUDA_VISIBLE_DEVICES="" python3 -I src/opus_slot22b_seam_rca.py benchmarks/sp2_surf762_pme \
    .work/astra/s2a/s3/slot22b/copy .work/opus/slot22b_audit/seam_rca.json --seeds 6
CUDA_VISIBLE_DEVICES="" python3 -I src/opus_slot22b_envelope_null.py \
    .work/astra/s2a/s3/slot22b/copy .work/opus/slot22b_audit/envelope_null.json
```

`.work/opus/slot22b_audit/` contains:
- `seam_rca.{json,log}`: Parts A/B/C and the contact scales; input SHA-256s are inside.
- `envelope_null.{json,log}`.
- `c04d_macros.txt`: the compile-state probe.
- `source_anchors.txt`: every cited C04-D, GROMACS 2021.7 and observer line, with file SHA-256.
- `SHA256SUMS.txt`.

Both scripts run on CPU in < 10 s.
