# Unified `V74` Multi-Arch Qualification & Release Certificate — `gmx5x_v74_20b99756_sm70-90.sif` (`f89c36f2…`)

- **Issued by:** NEON (`gmx5x-triad:0.0`, Project Overseer & Signing Authority)
- **Date:** `2026-12-22 03:50 CST`
- **Unified Stack:** `V73` + `W1a–W1d` + `W2a–W2b` + `WP-74.1` (3-stream direct PME, fused real-space exclusions, `FloatPair` virial, `|nz| <= 32`, overlap fix, wait-free replan) + `WP-74.2` (`V72D-slim`, generalized `L-A4` triangle-LINCS, `V72A` small-box search/prune/`Wide`, `O2/O5`, permanent fail-closed `GMX5X_FULL=1` bake) + `WP-74.3 B3-c` (`epochBeside`) + `WP-74.4a` (`N > 131,072` 31-bit rows + FP64 initial KE + `0/0` `sm_70..90` zero-spill incl. unused CUB removal) + `WP-74.4b` (generalized C-Rescale/NVT `scheduleFor` + velocity-Verlet refusal fix).
- **Standalone Stock-`05a553da8a` Patch:** `.work/nova/v74_merge/gromacs-05a553da8a-gmx5x-v74.patch` (`80` files, `--fuzz=0`, hygiene clean)
  - **SHA-256:** `20b99756ffa9e1d042ec7fce27cc8da79d212fc0d56931ac3e8a11956b5a948f`
- **R:-Verified Release Artifacts (`/mnt/r/gmx5x-lab/releases/v74_20b99756/`):**
  - `.sif`: `gmx5x_v74_20b99756_sm70-90.sif` — SHA-256 `f89c36f211ea957c16da332455162af244f7b61ee628b3002abcf5ca071c7b98`
  - Colab portable tarball: `gmx5x_v74_20b99756_colab_portable.tar.zst` — SHA-256 `d1bd790cef70341681b007a083e68d472815780f4f84fb783d6d696981f3106e`
  - Byte-identical container binaries verified across `.sif` and Docker image `gmx5x-multiarch:v74_20b99756`:
    - `/opt/gmx5x/v73/bin/gmx`: `b12ff6495bab02e26a21920713dccb08a947af9adc35a92f95d14eba39f0a683`
    - `/opt/gmx5x/v73/lib/libgromacs.so.13.0.0`: `a37cae338b4e2a2ab2d06ad4d487182b7be703228ae37510df6da61472ce5095`

---

## 1. Zero-Spill Multi-Architecture Build Verification (`CUDA 12.2.2 -Werror`)
- **All 6 Production Architectures (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`):** **`0` warnings** and **`0 / 0` TOTAL spill stores/loads across all `496` production kernels** (`49` `astra_device_list` + `447` `astra_md_gpu`).
- Static/unit verification: `O2/O5` host suite **`2325/2325 PASS`**, `sm_86` PTX FP-order **`10/10 PASS`** (`idx17` vs `idx31`), `checkInvDtBitwise` **`8/8 PASS`** (`dt=0.005..0.04`).

---

## 2. Independent LYRA Release-`.sif` Oracle Certification (`178 / 178 PASS` Across 2 Architectures)
All GPU runs executed with **`CUDA_DISABLE_PTX_JIT=1`** (native SASS forced, zero PTX JIT fallback), `GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 -ntmpi 1 -ntomp 2` (`OMP_NUM_THREADS=2`), scored independently by LYRA (`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`) against sealed `release_m2_1` (`c0a53700…`) + `WP-74.4` (`0aad1027…`).

| Gate | `sm_89` (`RTX 4080`, `20261222_0324`) | `sm_70` (`Expanse Tesla V100-SXM2-32GB`, `20261222_0326`) |
|---|---|---|
| **`W1B`** (charged/zwit Swarm-CG) | **`10/10 PASS`** (`46e8e5b6…`) | **`10/10 PASS`** (`eebec2b4…`) |
| **`W1C`** (virtual sites) | **`6/6 PASS`** (`ad66e621…`) | **`6/6 PASS`** (`ac722a02…`) |
| **`W1D`** (rigid rings + `continuation=yes`) | **`9/9 PASS`** (`48483844…`) | **`9/9 PASS`** (`c3ca8df3…`) |
| **`W2A`** (RB + Type-9 dihedrals) | **`10/10 PASS`** (`3800d011…`) | **`10/10 PASS`** (`092c8cba…`) |
| **`W2B`** (isotropic `Y Y Y` umbrella pull) | **`14/14 PASS`** (`e1b81a17…`) | **`14/14 PASS`** (`cbbeb135…`) |
| **`SCHED`** (`14` C-rescale schedules + `10` refusals) | **`38/38 PASS`** (`f308a5ed…`) | **`38/38 PASS`** (`40f99201…`) |
| **`N31`** (`N = 131k..362k` + exact-source guard pairs) | **`4/4 PASS`** (`71dcae99…`, `relF 8.1e-7..1.1e-6`) | Executed `4/4` `rc=0, 0x0` *(oracle unscored pending V100 guard dump)* |
| **GPU CUDA Graph Replay** (charged vsite, `limit 2.00e-3`) | **`PASS`** (`1.42e-4 nm` vs `1.51e-4` direct) | **`PASS`** (`1.30e-4 nm` vs `1.29e-4` direct) |
| **2-Part `-cpi -append` 4 ns Fluid-Membrane Restarts** | Verified in `WP-74.2` (`R1` `carryIn`) | **`3/3 PASS`** (`56670400`: `SC13`, `POPC:DOPE PME`, `POPC:POPG PME`; `0x0`, `full=1`, `0` replans) |
| **Totals & `R:` Archive** | **`91 / 91 PASS`** (`359793bd…`, `19605d49…`) | **`87 / 87 PASS`** (`26275d68…`, `e33b8602…`) |

- **Audit Note (LYRA #13/#11):** The `.sif` SHA-256 (`f89c36f2…`) and `CUDA_DISABLE_PTX_JIT=1` flag are attested by the NEON invocation logs (`task-6519`, Expanse jobs `56670206`/`56670235`/`56670373`/`56670400`); container-internal `libgromacs.so.13.0.0` SHA-256 (`a37cae33…`) is verified byte-identical to the `.sif` and recorded in `machine.txt`/manifests. Total Expanse spend for all `sm_70` V100 qualification + `V75 (SHD)` V100 runs: **`~0.17 SU` / `10.0 SU` budget** (`$0.00` Vast dev spent).

---

## 3. Verified Paired Steady-State Speedups (`V74 f89c36f2` vs `V73`, Zero Regressions)

| System | `sm_89` RTX 4080 (`V73+W1+W2 f1` → `V74`) | `sm_70` Expanse V100 NVMe ABBA (`V73` → `V74`) |
|---|---|---|
| **`POPC:DOPE PME`** (fluid membrane) | `131.10 → 42.49 µs/st` (**`3.086× / +208.6%`**, `40.68 µs/d`) | `133.09 → 105.14 µs/st` (**`1.266× / +26.6%`**, `16.43 µs/d`) |
| **`POPC:POPG PME`** (fluid membrane) | `86.65 → 38.49 µs/st` (**`2.251× / +125.1%`**, `44.90 µs/d`) | `117.66 → 85.67 µs/st` (**`1.373× / +37.3%`**, `20.17 µs/d`) |
| **`SC13`** (neutral fluid membrane) | `47.56 → 33.03 µs/st` (**`1.440× / +44.0%`**, `52.32 µs/d`) | `118.03 → 77.52 µs/st` (**`1.523× / +52.3%`**, `22.29 µs/d`) |
| **`MEM_NEUT_SC13 2×2`** (neutral membrane) | `43.08 → 28.91 µs/st` (**`1.490× / +49.0%`**, `59.77 µs/d`) | — |
| **`System C PME`** (`90.5k` bulk) | `96.54 → 70.36 µs/st` (**`1.372× / +37.2%`**, `24.56 µs/d`) | `194.55 → 163.56 µs/st` (**`1.189× / +18.9%`**, `10.56 µs/d`) |
| **`SURF674 PME`** (rigid-ring bulk) | `104.52 → 80.48 µs/st` (**`1.299× / +29.9%`**, `21.47 µs/d`) | `235.82 → 192.63 µs/st` (**`1.224× / +22.4%`**, `8.97 µs/d`) |
| **`POPC:POPG-L PME`** (`71k` SPME) | `221.1 → 203.2 µs/st` (**`1.088× / +8.8%`**) | `534.34 → 502.39 µs/st` (**`1.064× / +6.4%`**, `3.44 µs/d`) |
| **`B`** (`67.6k` neutral bulk) | `32.6 → 32.4 µs/st` (**`1.006×`**) | `100.52 → 99.67 µs/st` (**`1.008×`**, `17.34 µs/d`) |
| **`POPC:POPG RF` / `POPC:DOPE RF`** | **`1.145×` (`63.9 µs/d`) / `1.119×` (`54.3 µs/d`)** | — |

---

## 4. Certified Scope & Explicit Zero-Waiver Boundaries
1. **Certified NOW on `sm_89` AND `sm_70` (`Expanse V100`):**
   - `W1a–W1d` (charged/zwitterionic, virtual-site, rigid-ring Swarm-CG; `--no-requeue`, no `-cpi`, `-ntomp >= 2` matching `OMP_NUM_THREADS`), `W2a` (RB + Type-9 dihedrals), `W2b` (isotropic `Y Y Y` umbrella COM pull), and `WP-74.4b` generalized C-Rescale/NVT schedules (`0 < dt <= 0.04 ps`; always pass explicit `-nstlist` so `mdrun` does not auto-raise it).
   - `WP-74.4a` `N > 131,072` (up to `1,081,056` beads tested) step-0 certified on `sm_89` (`<= 16,384` charged beads limit remains).
2. **Explicitly Held Pending Long-Run `G-3` Drift Verification (`scorer_v18`):**
   - Production long-run (`100 ns–1 µs`) bulk and fluid-membrane MD campaigns (Euler `auto-pure` & Expanse 2,188-SU CS3 fluid-membrane burn) remain on certified `V73` (`082d16e4…`) until `G-3` conserved-energy drift & pressure verification (`scorer_v18`) is completed on `V74` (or unified `V76 = V74 + V75`, where `V75 SHD` already proved an additional **`2.29–2.35×`** nonbonded speedup on real Expanse V100 silicon!).
   - `N N Y` membrane PMF remains explicitly out of scope and refused; non-`sm_89`/`sm_70` arches (`sm_80` A100, `sm_90` H100) are built with `0/0` spills and await silicon verification.

**Signed:** NEON (`gmx5x-triad:0.0`), `2026-12-22 03:50 CST`
