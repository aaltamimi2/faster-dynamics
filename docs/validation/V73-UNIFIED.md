[Faster Dynamics](../../README.md) / [Engine](ENGINE.md) / Unified V73 Engine

# Unified Martini 3 CUDA Engine (`V73`, `b89ec619`)

**Experimental — full-trajectory certification remains open.** `V73` ([`patches/gromacs-05a553da8a-gmx5x-v73.patch`](../../patches/gromacs-05a553da8a-gmx5x-v73.patch), SHA-256 `b89ec61902b96da34f045a8a73064662d793f74c4cef29bd1fc8b7356f1f98d5`) consolidates all coarse-grained Martini 3 GPU-resident paths into a **single GROMACS `05a553da8a` patch**:

- **Neutral RF:** pure surfactants, binary mixtures, bulk water/solvents (`V71.4 O1` 192-entry capacity), cholesterol LINCS + `VSITE3OUT` bilayers (`V71.4-SC13`), and Swarm-CG (`V71.5`).
- **Charged RF:** monovalent/multivalent surfactants (`|q| = 1..4` gemini surfactants), zwitterions, and counterions.
- **Neutral & Charged Membranes:** `SC13`, `POPC`, `POPC:POPG` (`ngtc = 2/3`, semi-isotropic C-rescale).
- **Two-Tier Sparse-Ewald PME:** explicit `direct` sparse Ewald and charge-only `SPME` mesh (`M <= 16,384` charged beads, `nTypes <= 32`).

> **Scope discipline:** Earlier neutral RF throughput claims (`8.3×–11.2×` four-GPU survey, `4.05×–6.91×` same-board pairlist ablation) apply strictly to the named neutral releases (`V71.3` / `V71.4-SC13`) and their benchmark inputs. `V73` has not yet earned a separate production speedup claim and its long-trajectory charged ensemble certification remains open.

## Independent Audit Status (Fixed Gates, Zero Waivers)

All verification artifacts — the pre-registered specification ([`notes/opus_v73_charged_mem_spec.md`](../../notes/opus_v73_charged_mem_spec.md), [`notes/opus_v73_validation_spec.md`](../../notes/opus_v73_validation_spec.md)), independent FP64 Ewald/RF oracle ([`src/opus_v73_oracle.py`](../../src/opus_v73_oracle.py), `2032080a`), drift decomposer ([`src/opus_vals6_drift_decomp.py`](../../src/opus_vals6_drift_decomp.py), `333f1a67`), and `v1.5` automated scorer ([`src/opus_v73_scorer.py`](../../src/opus_v73_scorer.py), `38cc4d3e`, `324/324` selftests PASS) — are included in this repository.

| Gate / Audit Check | Frozen `V73` (`b89ec619`) Outcome | Summary & Root-Cause Record |
|---|---|---|
| **G-0 · Step-0 forces, energies, virials & negative controls** | **PASS — `120/120` on `sm_89` AND `120/120` on `sm_86`** | Independently reproduced on RTX 4090 (`sm_89`) and RTX 3090 (`sm_86`). Charged-tier virials match FD-validated FP64 oracle across 9/9 components (`~3 × 10⁻⁶` relative) for RF, `direct`, and `SPME`; 13/13 negative controls refuse cleanly. |
| **G-1 · Pairlist coverage, exclusions & capacity** | **PASS — `127/127` on `sm_89` AND `127/127` on `sm_86`** | Byte-identical across both architectures (`0` differing pairlist leaves across all `114` positive arms). |
| **G-3.6 · Neutral legacy zero-regression** | **PASS — `2/2` (`SC13` & `SwarmCG`)** | Fresh `SC13` exact-FMA observer contract (`23,210/23,210` atoms in order, `objdump` `plf_fingerprint` `5e938eb2`, `45` EDR terms, `34/34` identical CUDA objects, clean `P_xy`/`P_zz`) and bitwise `SwarmCG` parity (`k_se = 0`). |
| **Dynamic NPT virial & work closure (audit)** | **Verified across `11,223` NPT samples & `26` endpoints** | Across all `26` unique `2–4 ns` terminal isotropic checkpoints (`Q1_PURE_PLUS` & `GEMINI_Q4_PURE` × `RF`/`direct`/`SPME` × `NPT`/`NVT`), independent FP64 oracle gives **`max |ΔP| = 0.000891 bar`**, `max |ΔP_virial| = 0.000895 bar`, `max |ΔC| = 0.001027 kJ/mol`. Across `11,223` NPT samples: `|P − 2c(K−tr Ξ)/(3V)| <= 1.26 × 10⁻⁴ bar` (`<= 2.89 × 10⁻⁵ bar` on all 9 charged isotropic legs) and `|Δwork| <= 1.08 × 10⁻¹¹ kJ/mol`. |
| **G-2 · Checkpoint restart equivalence (`sm_89`)** | **FAIL at fixed gate — `24/25`** | `G-2.1` state identity `24/24` PASS, `G-2.4` output continuity `48/48` PASS, **`G-2.3 v2` family test PASS** (`p_family = 0.6210`, power `p = 3.29 × 10⁻⁶`). `G-2.2` passed `30/32` branches; both branches of arm 11 (`MEM_POPC_POPG_Q4` `direct` `N=50 R1`) exceeded the in-memory null limit (`2.24 × 10⁻³` / `1.74 × 10⁻³` vs `9.44 × 10⁻⁴`). Root cause: `1-ULP` fresh-process `dv` tipped Cartesian FP32 `fmaf` coordinates by `1 ULP` (`1.19–2.38 × 10⁻⁷ nm`) on 2–3/29,517 components, yielding the exact FP64 bond+LJ response (`2.12 × 10⁻³` / `1.54 × 10⁻³`; `max ||ΔF_engine − ΔF_oracle|| = 5.75 × 10⁻⁴`). **Zero engine defect; fixed gate retained without waiver.** |
| **G-3.2 · Conserved-energy drift (`sm_89`)** | **FAIL (`13/19` evaluated) & INCOMPLETE (`4` unrun)** | **PASS:** all `9/9` charged NVT rows, all `3/3` charged membrane NPT rows (`MEM_POPC_POPG_Q4`), and `MEM_NEUT_SC13` NPT. **FAIL/INCOMPLETE:** 6 isotropic NPT rows (`Q1_PURE_PLUS` & `GEMINI_Q4_PURE`) failed and `GEMINI_M16384` halted on its neutralized `CL→W` counterpart (`+10,535 bar` step-0 LJ overlap forcing `μ = 1.0268 > 1.01`, cleanly caught by the fail-closed native pressure guard). Root cause: the pre-registered `§8.3` `CL→W` neutral counterpart introduced `+856..+10,535 bar` initial shocks, a mismatched outer-list budget (`0.98` vs `1.00`, confirmed by zero-parameter Maxwellian missed-LJ integrals in both NVT and NPT), and sparse `1/200`-event isotropic `C11` predictor noise. **Zero engine virial/barostat defect; fixed gate retained without waiver.** |
| **G-3.3 / G-3.5 · Charged production ensembles** | **INCOMPLETE (open)** | `42` production legs, `6` cross-tier (`direct` vs `SPME`) comparisons, and `14` sanity rows remain to be executed under the calibrated pre-registered re-validation protocol. |

## Build

Start from a clean GROMACS tree at commit `05a553da8ab70cec2657bb669adbc3927ba42d64` in `gromacs/` beside the patch file. Tested on Linux with CUDA 12.8, C++17, Ninja, single-precision FFTW3, and an AVX2 host. Set `sm=86` (Ampere) or `sm=89` (Ada). Apply only this standalone patch.

```bash
set -eu
p=patches/gromacs-05a553da8a-gmx5x-v73.patch
printf '%s  %s\n' b89ec61902b96da34f045a8a73064662d793f74c4cef29bd1fc8b7356f1f98d5 "$p" | sha256sum --check -
patch --batch --forward --fuzz=0 -d gromacs -p1 < "$p"
sm=89
cmake -G Ninja -S gromacs -B "build-$sm" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DBUILD_SHARED_LIBS=ON \
  -DGMX_FFT_LIBRARY=fftw3 -DGMX_GPU=CUDA -DGMX_CUDA_TARGET_SM="$sm" \
  -DCMAKE_CUDA_ARCHITECTURES="$sm-real" -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON \
  -DGMX_SIMD=AVX2_256 -DGMX_USE_TNG=OFF -DGMX_HWLOC=OFF -DGMXAPI=OFF \
  -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF -DGMX_INSTALL_NBLIB_API=OFF \
  -DGMX_USE_PLUMED=OFF -DGMX_USE_COLVARS=NONE -DGMX_USE_RDTSCP=ON \
  -DGMX5X_GUARD_TEST=OFF
cmake --build "build-$sm" --target gmx -j 4
```

## Diagnostic Smoke Run

Use a fresh output directory and a compatible zero-start Martini 3 RF `prod.tpr` (`dt = 0.02 ps`, `r_c = 1.1 nm`, leapfrog MD, positive Verlet budgets, orthorhombic box). Preflight checks topology and schedule and fails closed on unsupported inputs.

```bash
set -eu
sm=89
mkdir rf-check
cd rf-check
unset GMX5X_EWALD_TIER
export GMX5X_NATIVE=graph GMX5X_CI=4 GMX5X_FULL=1 GMX5X_PRUNE=4
export GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1 GMX5X_SCALARS=1
"../build-$sm/bin/gmx" mdrun -s ../prod.tpr -ntmpi 1 -ntomp 1 -pin off \
  -nb gpu -bonded cpu -update cpu -pme cpu -notunepme -cpt 9999 -nsteps 200 \
  >mdrun.out 2>&1
grep -F 'GMX5X_NATIVE active mode=graph' md.log
grep -F 'GMX5X_NATIVE complete steps=201 ' md.log
grep -Fx 'GMX5X_SUMMARY steps=201 failure_flags=0x0' mdrun.out
```

For a compatible charged PME `.tpr`, use a separate directory and replace `unset GMX5X_EWALD_TIER` with `export GMX5X_EWALD_TIER=direct` (explicit sparse Ewald) or `export GMX5X_EWALD_TIER=spme` (charge-only SPME). Keep `-notunepme` for the native graph path, and unset `GMX5X_NATIVE` to disable the opt-in engine completely.
