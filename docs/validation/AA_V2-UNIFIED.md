# AA-V2 Unified Multi-Architecture Release & 3-Site Qualification Certificate (`aa_v2_34cf70a`)

**Status:** **QUALIFIED — SINGLE-SHA RELEASE GATE PASS (`205 / 205` requirements hold, `0` FAIL across all 3 sites)**  
**Release Tag:** `aa_v2_34cf70a` (frozen engine commit `34cf70afb218`, branch `aa-v2`)  
**Release Date:** `2026-12-23` (`11:30 CST` gate pass — `7.5 h` ahead of `19:00 CST` deadline)  
**Sealed Artifact:** `gmx5x_aa_v2_34cf70a_sm70-90.sif` (`207 MB`, CUDA `12.2.2`, `FAST_MATH=OFF`, `0` warnings, `0/0` register spills across `sm_70, sm_75, sm_80, sm_86, sm_89, sm_90` + `compute_90` PTX)  

**Single-SHA Provenance (identical across ALL 4 storage sites):**
- `.sif` SHA-256: `44eb4f61ff5f892f93787a4f05fd810fd3b8b07d574e69d0d94fb972bf7f79c7`
- `BUILD_MANIFEST.txt` SHA-256: `d4c2e62e57150a21f3ad2c5b1e592923777b876fb1e1ee8f2d5da040719994e5`
- `gate_6arch_report.json` SHA-256: `17e080dc662a1f4271526c37ee1450cde9db16420dc52913938fec840b2fc81d`
- `SRC_TREE_SHA256`: `8841206f2ea7069e6f8ea237d299be12a99d8f0975c0df23f8aafebc514a4901`
- `GMX5X_AA_V2_SHA256`: `5e5c1ff6a3fb25942cad5c6afc4bb6e2ef653682849e18a6b552e6ae4b1938b0`
- `gmx5x_aa_hpc_run.sh` SHA-256: `4b731654a1de9717ff1e597a532e1d73d41ef3a541392626a31d14e979792cc6`
- `manifest_34cf70a_final.json` SHA-256: `43e0fc848a50088a9dfe0bba8eae30aba1a3f1cdeb309352c6dcc48e65a38946`
- `manifest_34cf70a_final.gate.json` SHA-256: `e9dcf10364e9c0dfb3b6cd9e68e093f1c753b5b8cb249e35506fe0c0b0e7f918`
- **Verified Storage Mirrors (`sha256sum -c OK` on all 4):**
  1. Local: `/home/aaltamimi2/gmx5x-aa/.work/sif_build/releases/aa_v2_34cf70a/`
  2. Lab `R:`: `/mnt/r/gmx5x-lab/releases/aa_v2_34cf70a/`
  3. UW Euler: `~/gmx5x_sif/aa_v2_34cf70a/`
  4. SDSC Expanse: `/expanse/lustre/scratch/aaltamimi/temp_project/gmx5x_sif/aa_v2_34cf70a/`

---

## 1. Test Systems & Identity Disclosure

> **System Identity Disclosure:** The test system labelled `'DDAO'` contains one neutral molecule of undecanoic acid (`SURF74`, `C11H22O2`, 35 atoms, 186.29 g/mol, SMILES `CCCCCCCCCCC(=O)O`) in 7,018 TIP3P waters (`21,089` total atoms); the label is historical. The parity runs contain no amine oxide, no ions and no charged solute.
>
> *(A second distinct surfactant — anionic `q=-1` EO-sulfonate `W5C_063_A2_06_AN_EO_SULFONATE` + `1 Na+` counterion in `7,004` TIP3P waters, `21,084` atoms — is validated as an independent post-seal control on this exact `.sif` `44eb4f61ff5f…` in Section 9.)*

- **`DDAO` (`SURF74` undecanoic acid):** 35-atom GAFF2 solute (`22` H-bonds constrained via LINCS) + `7,018` TIP3P waters (`21,089` atoms, `6.0 nm` box, `52³` PME grid).
- **`W7018`:** Pure water reference (`7,018` TIP3P waters, `21,054` atoms, `6.0 nm` box, `52³` PME grid).
- **Four Certified Production Modes (`shd_half` water list, `--prune 5`):**
  - **`m1`:** `dt = 2 fs`, PME every step (`--npme 1`), `--nstlist 100`, LINCS `4/1`.
  - **`m2`:** `dt = 2 fs`, r-RESPA PME every 2nd step (`--npme 2`), `--nstlist 100`, LINCS `4/1`.
  - **`m3a`:** `dt = 4 fs`, HMR factor 3 (`m_H = 3.024 u`), PME every step (`--npme 1`), `--nstlist 40`, **LINCS `6/2`** (enforced).
  - **`m3b`:** `dt = 4 fs`, HMR factor 3 (`m_H = 3.024 u`), r-RESPA PME every 2nd step (`--npme 2`), `--nstlist 40`, **LINCS `6/2`** (enforced).

---

## 2. Six-Architecture Compiler & Static Safety Gate (`NOVA` + `ORION`)

- **CUDA `12.2.2` `-Werror all-warnings` (`FAST_MATH=OFF`, `gate_6arch_report.json` SHA `17e080dc…`):**
  - **`186 / 186` kernels, `0` warnings, `0 / 0` register spills across ALL 6 architectures:** `sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90` (`max_regs = 142` on `sm_70`, `128` on `sm_75..90`; `max_smem = 26,688 B`).
  - **Host `g++ -Werror`:** PASS.
  - **`--strict-32bit` static trap audit:** **`31 / 31`** files PASS (`0` unsafe 16-bit pair/index traps).
- **Independent CPU SHD Drop 3 & Driver-580 Graph Audit (`ORION`, frozen `34cf70a` `32/32` files verified):**
  - **Exactness (`15 / 15` rows):** `0` missing / `0` double pairs across `48, 66, 76, 80, 132, 142` SMs, vacuum gap, `2.1 nm` hole, small boxes, and `±5%` box scaling; max relative force error `9.4e-7`; near/middle/far polynomial bucket margin `>= 0.033 nm` (`2 fs`) / `0.050 nm` (`4 fs`); unlisted pairs stay `>= 0.053 nm` beyond cutoff; `0 / 10,582` launch failures including `17–21.5 nm` (`0.5–1M` atoms) boxes.
  - **Driver-580 single-chain graph audit:** **`64 / 64`** CLI schedules strictly one linear chain (`0` key collisions, `0` `cuFFT` multi-stream forks across `13` meshes, bitwise-identical direct vs graph restarts at `2` & `4 fs`).

---

## 3. Step-0 FP64 Oracle (`G0`), Pair-List Multiplicity & Split-Step Verification (`LYRA`, ALL 3 Sites)

All `20 / 20` multi-site receipts (`6` G0, `8` SHD inner+outer list audits, `6` r-RESPA split-step forward/reverse checks) ran on the **exact sealed `.sif` `44eb4f61ff5f…`** (`release_rows_34cf70a_all_sites.json` SHA `ab7271e344d2`, `66/66` gate conditions met):

| Check | Euler (`RTX 4000 SFF Ada`, `sm_89`) | Expanse (`V100-SXM2-32GB`, `sm_70`) | Local (`RTX 4080`, `sm_89`) | Limit |
|---|---:|---:|---:|---:|
| `G0` DDAO `m1` (`2 fs`) | **29 / 29 PASS** | **29 / 29 PASS** | **29 / 29 PASS** | 29 / 29 |
| `G0` DDAO `m3b` (`4 fs` HMR) / W7018 `m1` & `m3b` | — | — | **29/29, 27/27, 27/27 PASS** | all |
| Forces, all atoms (rel RMS) | `9.33e-07` | `9.32e-07` | `9.35e-07` (`9.7e-7` worst of 8) | `1.15e-05` |
| Forces, solute (rel RMS) | `1.35e-06` | `1.34e-06` | `1.35e-06` | `6.34e-06` |
| Potential energy (`kJ/mol`) | `0.025` | `0.026` | `0.026` (`0.029` worst of 8) | `8.359` |
| Pressure (`bar`) | `0.133` | `0.132` | `0.139` (`0.14` worst of 8) | `0.487` |
| SHD inner & outer pair lists (~`1.01M` water pairs) | `0` miss / `0` dup | `0` miss / `0` dup | `16 / 16` PASS (`0` miss / `0` dup) | `0` |
| `12`-step `m2` forward vs FP64 `x` RMS (`nm`) | `7.26e-07` | `7.26e-07` | `7.25e-07` (`7.4e-7` worst) | `4.00e-06` |
| `12`-step `m2` forward max `x` error (`nm`) | `3.43e-06` | `3.25e-06` | `3.42e-06` | `3.00e-05` |
| `12`-step `m2` / `m3b` time-reversal (`reverse`) | — | — | **PASS** (`<= 7.8e-7 nm`) | `6.00e-06` |

- **`C1` rigid-bond threshold disclosure:** Both `4 fs` DDAO `G0` checks pass under the calibrated FP32-rounding `C1` limits (`ea7d058273f7`, all `< 2.0e-6` spec ceiling; `<= 49%` of limit used); under the superseded uncalibrated `2.0e-7` limit they would fail, and the old limit is preserved in the receipts for audit transparency.
- **Additional pre-seal coverage (`SOLIS`):** `500,000`-step non-`52³` `cuFFT` PME validation (`54³`, `60³`, `64³`, `48×56×60`: `100,096` audits, `0` missed, `0` flags, `12/12` `12`-step FP64 PASS) and `9.5M`-step deep physics stress (`400,007` NPT audits `0` missed, `T_solute - T_water` within `[-2.6, +0.1] ± 1.3–2.2 K`, solute heating `0 ± 19 kJ/mol/ns`).

---

## 4. Full Thermodynamic & Structural Parity (`VERA` + `OPUS`, `44eb4f61ff5f…`)

All `24` production parity runs used the **exact sealed `.sif` `44eb4f61ff5f…`** with distinct fixed `--ld-seed` values and `--nstlist 100` (`2 fs`) / `40` (`4 fs`) `--prune 5` (`parity.json` SHA `161a7694e30023abc68d9a2ff8abd9fb087ee33d6730e26437012219bd162770`):
- **Total production verification volume:** **`83.7 million` steps**, **`16.7 million` live pair-list audits**, **`0` missed pairs**, **`0` double pairs**, **`0` overflow flags**, **`0` constraint warnings**.
- **`VERA` parity verdict:** **`151 / 152` rows PASS, `0` FAIL, `1` open row** (`DDAO m2 Angle`), permitted under the pre-registered `2026-12-23 09:05 CST` Option 1 ruling aligning `VERA`'s gate with `LYRA`'s locked verification spec.
- **`OPUS` independent sign-off:** **`175 / 176` rows PASS, `0` FAIL, `1` open row** (`100%` verdict match on all `136` shared rows).

### 4.1 Stage 1 (`500 ps` NVE) & Stage 2 (`W7018` `6.2 ns` NVT + `3.2 ns` NPT) — **`100%` PASS (Zero Extensions)**
- **NVE (`8/8` runs, all 4 modes × 2 systems):** Energy drift `-1.9e-5 kJ/mol/ps/atom` (`2 fs`, `m1`/`m2`) and `-1.1e-5 kJ/mol/ps/atom` (`4 fs`, `m3a`/`m3b`) — well below `5.0e-5` to `2.3e-4` limits; water `g_OO(r)` max `|Δg| <= 0.029` (limit `0.05`).
- **`W7018` (`68/68` `VERA` PASS, `76/76` `OPUS` PASS):** Potential within `17 kJ/mol` of Stock (limit `83.6`), NPT (`3.2 ns`) density within `0.71 kg/m³` (`0.07%`, limit `3.9 kg/m³` / `0.4%`), barostat volume scaling verified exact across `64,000` steps.

### 4.2 Stage 3 (`DDAO` / `SURF74` `40.2 ns` NVT + `5.2 ns` NPT, Engine minus Stock)
*(Pre-registered reference rule: `Potential`, `Bond`, and `Angle` for `m3a`/`m3b` are judged against Stock at `4 fs` `s4`; all other observables against Stock at `2 fs` `s2`. Initial `20.2 ns` look had `0` FAIL and `Angle` open in all 4 modes: `+0.77`, `-0.74`, `-0.79`, `-0.74 ± 0.50–0.56 kJ/mol`, triggering the single allowed `2×` extension to `40.2 ns`.)*

| Observable (Limit) | `m1` (`40.2 ns`) | `m2` (`40.2 ns`) | `m3a` (`40.2 ns`) | `m3b` (`40.2 ns`) |
|---|---:|---:|---:|---:|
| **Verdict (`VERA` / `OPUS`)** | **PASS (25/25)** | **24/25 PASS, 0 FAIL, Angle open** | **PASS (25/25)** | **PASS (25/25)** |
| `Angle` (`±1.5 kJ/mol`, plain judged) | `-0.46 ± 0.46` | **`-1.13 ± 0.39` (open)** | `-0.46 ± 0.39` | `+0.03 ± 0.44` |
| `Angle` at equal acid-H direction (`OPUS` bias check) | **`-0.12 ± 0.28` PASS** | **`-0.30 ± 0.30` PASS** | **`+0.45 ± 0.30` PASS** | **`-0.10 ± 0.25` PASS** |
| `Bond` (`±0.6 kJ/mol`) | `-0.05 ± 0.10` | `-0.20 ± 0.09` | `-0.09 ± 0.09` | `-0.02 ± 0.10` |
| `Potential` (`±83.6 kJ/mol`) | `+1 ± 7` | `+3 ± 7` | `-18 ± 7` | `+7 ± 9` |
| `Pressure` (`±15 bar`) | `+0.6 ± 0.5` | `+2.1 ± 0.5` | `-4.5 ± 0.5` | `+0.1 ± 0.5` |
| `NPT density` (`±3.9 kg/m³`) | `-0.10` | `-0.10` | `+0.20` | `-0.10` |

**Mandatory Verbatim Open-Row Disclosure (verified by `aa_v2_release_qual_gate.py`):**
`DDAO m2 Angle: engine 67.79, stock 68.92, difference -1.13 ± 0.39, interval -1.92 to -0.35, limit ±1.5`

**Physical Root Cause & Bias Check (`OPUS` `09:07` + `VERA` `09:25`):**
- Undecanoic acid's `-COOH` hydrogen flips between `cis` (toward `C=O`) and `trans` (turned away) only once every `~16 ns` (`10` flips in `160 ns`), shifting `Angle` energy by `1.7 ± 0.2 kJ/mol`. `m2` remained turned away for `96–97%` of its `40.2 ns` run (`100%` of the 2nd half: `-1.21 ± 0.49` 1st half, `-1.05 ± 0.44` 2nd half) vs `44%` in Stock `s2`.
- Confirming this is NOT an `r-RESPA` artifact: `m1` (exact PME every step) also spent its 2nd half turned away and showed `-1.20 ± 0.44` (`-0.40 ± 0.41` at equal direction). Conditioned on equal `-COOH` direction (`1-4` Coulomb `<> -170 kJ/mol`, `0.5 ns` blocks), **all four modes agree with Stock** (`m2 -0.30 ± 0.30`, `Bond` `<= 0.08 ± 0.09`).

---

## 5. Mandatory Physical Method Disclosures (Caveats)

1. **`mode3_water_dynamics` (Mode 3 `4 fs` HMR water kinetics):** Mode 3 moves mass from the oxygen to the hydrogens of water (`m_H = 3.024 u`, `m_O = 11.968 u`), matching `mass-repartition-factor 3` in Stock GROMACS. Equilibrium averages remain within limits, but at **equal temperature** water self-diffusion across all three validated boxes (`W7018`, `DDAO`, `W5C_063`) is **`12 to 14%` lower** than Stock at `2 fs` (matching Stock at `4 fs` HMR: `11 to 14%` lower; unadjusted NVE runs that were `1–2 K` colder show `14–16%` raw difference). **Do not use Mode 3 (`m3a`/`m3b`) for water diffusion, viscosity, or transport kinetics — equilibrium sampling only.**
2. **`mode3_bond_angle_shift` (Mode 3 `4 fs` discrete-timestep shift in Potential, Bond, and Angle):** Measured directly over `40.2 ns` (`s4` vs `s2`, `kJ/mol`, Stock `4 fs` / Engine `4 fs`, both relative to Stock `2 fs`): **DDAO Potential `-48.1 ± 8.4` / `-66.0 ± 7.9`**, **DDAO Bond `+1.0 ± 0.1` / `+0.9 ± 0.1` (`6.1%`)**, **DDAO Angle `+1.0 ± 0.4` / `+0.5 ± 0.4` (`1.4%`)**, **W7018 Potential `-52.5 ± 20.3` / `-49.7 ± 17.5`**; confirmed independently on **`W5C_063` Stock `4 fs` vs `2 fs`**: **Bond `+2.37 ± 0.17` (`5.9%`)**, **Angle `+2.77 ± 0.52` (`1.6%`)**, **Potential `-63 ± 10 kJ/mol`**. Because Stock `4 fs` itself exceeds the Bond tolerance relative to Stock `2 fs`, compare Potential, Bond, and Angle only between runs at the same timestep (`m3a`/`m3b` judged against `s4` on these three terms, and against `s2` on all other rows).
3. **Mode 2 / Mode 3b (`r-RESPA`, `--npme 2`) mean pressure shift:** Updating reciprocal PME forces every 2nd step introduces a systematic shadow-Hamiltonian pressure shift of **`+1.5 ± 0.5 bar` at `2 fs`** (`+2.3 ± 0.6 bar` on `W5C_063`) and **`+4.0 ± 0.5 bar` at `4 fs`** (`+3.8 ± 1.0 bar` on `W5C_063`) — far inside the `±15 bar` tolerance, with negligible NPT density impact (`<= 0.40 kg/m³`, limit `±3.9 kg/m³`).

---

## 6. Three-Site Operational Stability, Concurrency & Crash-Resume Qualification

All 3 sites ran the **exact same sealed `.sif` `44eb4f61ff5f…`** (`0` missed pairs, `0` overflow flags, `0` constraint warnings, `0` Xid events on both native-Linux driver-`580` HPC clusters):

| Site | Hardware & Driver | Runtime / Job | Audited Modes (`m1`–`m3b`) | Parallel Lanes | Xid Events | `SIGTERM` → `99` → Auto-Resume |
|---|---|---|---|---|---|---|
| **Expanse** (`sm_70`) | `Tesla V100-SXM2-32GB`, Driver `580.178.04` | SingularityPro `3.11`, Job `56681844` (`20m 31s`) | `4/4` PASS (`0` miss / `0` ovf) | `3` lanes (`1.20M` steps) | **`0`** | `30,564` → `105,000` (`rc=99→0`, Lustre `flock` OK) |
| **Euler** (`sm_89`) | `NVIDIA RTX 4000 SFF Ada Generation`, Driver `580.159.04` | Singularity, Job `185412` (`20m 01s`) | `4/4` PASS (`0` miss / `0` ovf) | `3` lanes (`1.20M` steps) | **`0`** | `29,364` → `104,000` (`rc=99→0`, CephFS `flock` OK) |
| **Local** (`sm_89`) | `NVIDIA GeForce RTX 4080` (WSL2, Driver `617.24`, `320 W`) | Apptainer (`site/rtx4080_34cf70a_2`) | `4/4` PASS (`0` miss / `0` ovf) | `3` lanes (`0.30M` steps) | N/A (WSL2) | `66,764` → `227,000` (`rc=99→0`) |

- **Independent Apptainer Crash-Recovery & Bitwise Prefix Proof (`ASTRA`, `.work/astra_v2/phase5_34cf70a_44eb4f61/results.json` `471b3d6766a0`):** `3 / 3` PASS (`ddao-npt-2fs npme=2`, `ddao-npt-4fs npme=1`, `w7018-nvt-4fs npme=2`): `SIGTERM 2001 -> rc=99 -> auto-resume 18037 -> idempotent rc=0`, `interrupted.bin` `3/3` CSV/TRR/XTC prefix + tail rollback exact, `38` frames read by Stock `gmx check`, `30/30` wrong-config + `22/22` damaged-copy refusals.

---

## 7. Paired ABBA Speedup Results (Native-Linux HPC Clusters & Local WSL2 Workstation)

All paired ABBA benchmarks compared the **exact sealed `.sif` `44eb4f61ff5f…`** against the same card's tuned Stock GROMACS using **exact parity settings** (`--nstlist 100/40 --prune 5`, LINCS `6/2` at `4 fs`):

### 7.1 Native-Linux HPC Clusters (Primary Production Reference — Stock `2028.0-dev` `5feaddc26a74a85f`)

| System / Mode | Expanse `Tesla V100-SXM2-32GB` (`sm_70`) | Euler `NVIDIA RTX 4000 SFF Ada Generation` (`sm_89`) |
|---|---|---|
| **DDAO `m1`** (vs Stock `2 fs`) | **`1.92×`** (`1,177` vs `614 ns/day`) | **`2.41×`** (`1,422` vs `589 ns/day`) |
| **DDAO `m2`** (vs Stock `2 fs`) | **`2.35×`** (`1,444` vs `614 ns/day`) | **`2.78×`** (`1,637` vs `589 ns/day`) |
| **DDAO `m3a`** (vs Stock `2 fs` / `4 fs`) | **`3.47×`** (`2,129` vs `614`) / **`1.86×`** (`1,145`) | **`4.44×`** (`2,613` vs `589`) / **`2.39×`** (`1,095`) |
| **DDAO `m3b`** (vs Stock `2 fs` / `4 fs`) | **`4.23×`** (`2,596` vs `614`) / **`2.27×`** (`1,145`) | **`5.04×`** (`2,968` vs `589`) / **`2.71×`** (`1,095`) |
| **W7018 `m1`** (vs Stock `2 fs`) | **`2.09×`** (`1,366` vs `655 ns/day`) | **`2.44×`** (`1,470` vs `603 ns/day`) |
| **W7018 `m2`** (vs Stock `2 fs`) | **`2.61×`** (`1,709` vs `655 ns/day`) | **`2.86×`** (`1,727` vs `603 ns/day`) |
| **W7018 `m3a`** (vs Stock `2 fs` / `4 fs`) | **`3.81×`** (`2,495` vs `655`) / **`2.04×`** (`1,226`) | **`4.49×`** (`2,707` vs `603`) / **`2.36×`** (`1,149`) |
| **W7018 `m3b`** (vs Stock `2 fs` / `4 fs`) | **`4.74×`** (`3,106` vs `655`) / **`2.53×`** (`1,226`) | **`5.19×`** (`3,129` vs `603`) / **`2.72×`** (`1,149`) |

### 7.2 Local Workstation (`NVIDIA GeForce RTX 4080`, `sm_89`, WSL2, `320 W`, Stock `2026.4` `libgromacs 889c…`)
**Fair Fastest-Leg Comparison (Recommended Headline on WSL2 — fastest of `>= 6` legs per program, each `>= 28 s`, `ns/day`):**

| System | Stock `2 fs` / `4 fs` | `m1` | `m2` | `m3a` | `m3b` |
|---|---:|---:|---:|---:|---:|
| **DDAO** (`ns/day`) | `1,020` / `1,725` | `3,325` | `3,892` | `6,122` | `7,011` |
| DDAO speedup vs Stock `2 fs` | — | **`3.3×`** | **`3.8×`** | **`6.0×`** | **`6.9×`** |
| DDAO speedup vs Stock `4 fs` | — | — | — | **`3.5×`** | **`4.1×`** |
| **W7018** (`ns/day`) | `1,033` / `1,815` | `3,464` | `4,221` | `6,387` | `7,675` |
| W7018 speedup vs Stock `2 fs` | — | **`3.4×`** | **`4.1×`** | **`6.2×`** | **`7.4×`** |
| W7018 speedup vs Stock `4 fs` | — | — | — | **`3.5×`** | **`4.2×`** |

- **Timing Transparency Disclosures:**
  1. Background Windows/host CPU load reached up to `70%` during the W7018 repeat, slowing Stock more than `AA-V2`'s single-chain CUDA graph; the raw paired-median receipt ratios (`DDAO 3.41× / 4.07× / 6.37× / 7.09×` and `W7018 3.59× / 4.40× / 6.60× / 7.99×` over `2 fs`; `3.76× / 4.24×` and `3.94× / 4.70×` over `4 fs`) are therefore `3–8%` more favorable than the fair fastest-leg table above.
  2. The timing receipt (`timing_34cf70a/abba_final/receipt.json` SHA `90b0cc1a…`, `legs.jsonl` SHA `be4584e3…`) joins two same-day sessions: DDAO from Session 1 and W7018 from Session 2 (Session 1's W7018 Stock windows were `28.4–29.3 s`, below the `30 s` gate threshold, so all 3 W7018 rounds were repeated as a whole with `>= 34 s` windows).
  3. WSL2 host overhead affects Stock more strongly than native Linux; use Section 7.1 native-Linux cluster speedups for HPC planning.

---

## 8. Release Qualification Gate Receipt (`container/aa_v2_release_qual_gate.py`)

- **Command:** `python3 -B -I container/aa_v2_release_qual_gate.py --root . .work/vera/aa_v2/release/manifest_34cf70a_final.json --write .work/vera/aa_v2/release/manifest_34cf70a_final.gate.json`
- **Verdict:** **`RELEASE GATE PASS 44eb4f61ff5f`** — **`205` requirements hold, `0` do not**, `1` pre-registered open row disclosed verbatim (`DDAO m2 Angle`).
- **Manifest SHA-256:** `43e0fc848a50088a9dfe0bba8eae30aba1a3f1cdeb309352c6dcc48e65a38946`
- **Gate Receipt SHA-256:** `e9dcf10364e9c0dfb3b6cd9e68e093f1c753b5b8cb249e35506fe0c0b0e7f918` (independently reproduced byte-for-byte by `NEON`)
- **R: Qualification Archives (`/mnt/r/gmx5x-lab/releases/aa_v2_34cf70a/`):** `AA_V2-UNIFIED.md`, `manifest_34cf70a_final.json`, `manifest_34cf70a_final.gate.json`, `qual_archives/site_expanse_56681844.tar.gz`, `qual_archives/site_euler_185412.tar.gz`, `qual_archives/lyra_g0_34cf70a_sif.tar.gz`, `qual_archives/local_rtx4080_34cf70a_receipts.tar.gz`, `qual_archives/lyra_trans_and_w5c_34cf70a.tar.gz`, `qual_archives/w5c063_parity_34cf70a_receipts.tar.gz`.

---

## 9. Post-Seal Supplemental Controls (Exact Same `.sif` `44eb4f61ff5f…`)

### 9.1 `DDAO` (`SURF74`) `trans`-Conformer `G0` & Opposite-Conformer `m2` Bias Check — **COMPLETE (`PASS`)**
1. **Instantaneous `G0` Force & Energy Verification on Turned-Away (`trans`) Conformer (`LYRA`, `44eb4f61ff5f…`):** Tested the `40.2 ns` last frame of `ddao.nvt.m1` (`O=C-O-H = -157°`, shifted inside box `start.trr` `cc3d76a519eb`) against `LYRA`'s FP64 oracle and Stock calibrations:
   - **`m1` & `m2`:** **`29 / 29` PASS** in both modes; all-atom relative force error `1.0e-6` (limit `1.1e-5`), solute `2.1e-6` (limit `5.7e-6`), potential error `0.029 kJ/mol` (limit `8.3`), max force error on the four `-COOH` acid atoms `0.0086` of `1,136 kJ/mol/nm`, SHD lists `0` missing / `0` double. *(Scope: verifies instantaneous forces and energies at one turned-away frame in `m1` and `m2`, complementing the earlier `cis` `-4°`/`-6°` frames; equilibrium `cis`/`trans` populations rest on the long dynamics runs.)*
2. **Opposite-Conformer `20.2 ns` Supplemental `m2` Run (`VERA` + `OPUS`, `44eb4f61ff5f…`):** Started from Stock `s2`'s final frame (`-COOH` H pointing toward `C=O`), `2.0M` list audits, `0` missed pairs, `0` flags:
   - **Plain dynamics (`VERA`):** Acid H turned away **`46%`** of the time (Stock `44%`) with `3` flips; plain `Angle = -0.05 ± 0.44 kJ/mol` (limit `±1.5`), `Bond = 0.00 ± 0.09 kJ/mol` (limit `±0.6`).
   - **Pre-registered equal-direction bias check (`OPUS`):** Extra 20 ns of `m2` from stock's last frame: with all 60 ns, Angle `-0.24 ± 0.26` and Bond `-0.01 ± 0.06 kJ/mol` at equal direction of the acid hydrogen (limits `1.5` and `0.6`; turned away `-0.25 ± 0.31`, towards `C=O` `-0.22 ± 0.45`; coordinate-defined direction on extra run `-0.01 ± 0.27`). Supplemental; the judged `40.2 ns` row stays open as reported in Section 4.2.

### 9.2 Second-Surfactant Control: `W5C_063_A2_06_AN_EO_SULFONATE` (`q=-1` + `1 Na+`) — **COMPLETE (`0` FAIL, `98 / 100` `OPUS` / `82 / 84` `VERA` PASS, `2` OPEN Accepted under PI-Signed Option 1)**
- **System:** Anionic branched EO-sulfonate (`CCCCCCCCCC(CCCC)COCCOCCOCCS(=O)(=O)[O-]`, `71` atoms, `q=-1`, `43` H-bond constraints, `0` impropers) + `7,004` TIP3P waters + `1 Na+` counterion (`21,084` total atoms, `[ molecules ]` order `SUR 1 / SOL 7004 / NA 1` with `NA` after `SOL`).
- **Offline CPU Loader & Atom-Order Parity (`ASTRA`, `44eb4f61ff5f…`):** **`PASS`** (`198/198` active fields vs pinned GROMACS `2026.4` at `2` & `4 fs HMR`, `8/8` topologies exact, `21/21` `NA`-after-`SOL` tag checks + `12/12` `G0`/`TRR` permutation checks mapping external index `21083 <->` canonical `71`, `5/5` expected refusals).
- **Step-0 FP64 `G0`, Lists & `12`-Step `r-RESPA` Verification (`LYRA`, `44eb4f61ff5f…`):** **`PASS` in ALL 4 MODES** (including `start4` with `Na+` placed **`0.241 nm`** from sulfonate `O3` across a box corner so all `33` in-cutoff surfactant atoms cross a periodic boundary!):

| Mode | `G0` | All Forces (rel) | Solute + `Na+` Forces | `U_pot` Error (`kJ/mol`) | `12`-Step Fwd `x` RMS (`nm`) | `6` Fwd + `6` Back (`nm`) |
|---|---:|---:|---:|---:|---:|---:|
| **`m1`** | **29 / 29** | `9.5e-7` | `1.4e-6` | `0.018` | `7.4e-7` | — |
| **`m2`** | **29 / 29** | `9.5e-7` | `1.4e-6` | `0.019` | `7.3e-7` | `7.8e-7` |
| **`m3a`** | **29 / 29** | `9.7e-7` | `1.7e-6` | `0.046` | `6.2e-7` | — |
| **`m3b`** | **29 / 29** | `9.7e-7` | `1.7e-6` | `0.046` | `6.2e-7` | `6.3e-7` |
| *Limit* | *29 / 29* | *`1.2e-5`* | *`7.5e-6`* | *`8.4`* | *`4.0e-6`* | *`6.0e-6`* |

  - Lists (`~1.013M` water + `17,200` solute-water pairs): `0` missing / `0` double across all 4 modes. Direct `Na+`–`O3` contact (`0.241 nm` across PBC): force error `0.0017 / 215.5 kJ/mol/nm` on `Na+` and `0.0041 / 581.5 kJ/mol/nm` on `O3`.
- **Full Thermodynamic & Structural Parity (`VERA` + `OPUS`, exact `.sif` `44eb4f61ff5f…`, completed `2026-12-23 16:39 CST`, `> 2.3 h` before `19:00 CST` deadline):**
  - **Pre-registration & blinding:** All limits were fixed from Stock (`s2 40.2 ns`, `s4 20.2 ns`, `limits_before_engine_results.txt` SHA `84935301901b…`) before any engine average was read (at `15:01 CST`, still unread, `VERA` tightened Bond from `3.61%` to the approved `3.6%`). The PI signed `YES` at `15:31 CST` to apply the exact `09:05 CST` Option 1 rule to `W5C_063` prior to unblinding.
  - **Total production volume:** **`58.9 million` steps**, **`11.8 million` live pair-list audits**, **`0` missed pairs**, **`0` double pairs**, **`0` overflow flags**, **`0` constraint warnings**.
  - **First look (`20.2 ns` NVT + NVE + NPT):** `NVE` **`40 / 40` (`OPUS`) / `24 / 24` (`VERA`) PASS**, `NPT` **`20 / 20` PASS** (`density <= 0.33 kg/m³` vs `3.9` limit across all 4 modes), `m3a` & `m3b` **`25 / 25` (`OPUS`) / `21 / 21` (`VERA`) PASS** with zero extension; only `m1` & `m2` (`Rg` & `trans fraction` open, `0` FAIL) ran the single approved `2×` extension to `40.2 ns`.
  - **Final Dual-Scorer Sign-Off (`parity.json` SHA `fa14a2c8b3f5…`, `score_final.txt` SHA `a72113604c84…`):**
    - **`OPUS`:** **`98 / 100` rows PASS, `2` OPEN, `0` FAIL** (`m3a 25/25`, `m3b 25/25`, `m1 24/25`, `m2 24/25`).
    - **`VERA`:** **`82 / 84` rows PASS, `2` OPEN, `0` FAIL** (`m3a 21/21`, `m3b 21/21`, `m1 20/21`, `m2 20/21`) — **`100%` row-by-row verdict agreement** with `OPUS`. Both open rows are accepted under PI-signed Option 1 (not counted as passed).

| Observable (`Engine − Stock ± SE`) | Limit (`2 fs / 4 fs`) | `m1` (`40.2 ns`) | `m2` (`40.2 ns`) | `m3a` (`20.2 ns`) | `m3b` (`20.2 ns`) |
|---|---:|---:|---:|---:|---:|
| Potential energy (`kJ/mol`) | `83.6` | `-14.7 ± 5.4` | `-1.1 ± 6.6` | `-5.5 ± 11.5` | `+20.2 ± 13.3` |
| Temperature (`K`) | `0.25` | `-0.024 ± 0.018` | `-0.018 ± 0.016` | `-0.024 ± 0.021` | `+0.008 ± 0.025` |
| Pressure (`bar`) | `15` | `-0.6 ± 0.4` | `+1.7 ± 0.4` | `-5.2 ± 0.7` | `-1.4 ± 0.8` |
| Bond (`kJ/mol`) | `1.436 / 1.521` | `+0.11 ± 0.19` | `+0.01 ± 0.17` | `-0.07 ± 0.20` | `-0.47 ± 0.18` |
| Angle (`kJ/mol`) | `3.881 / 3.941` | `-0.05 ± 0.68` | `-0.29 ± 0.61` | `-0.20 ± 0.60` | `-1.17 ± 0.57` |
| Radius of gyration `Rg` (`nm`) | `0.034` | **`-0.0155 ± 0.0108, OPEN`** | `-0.0035 ± 0.0120` | `+0.0042 ± 0.0124` | `+0.0059 ± 0.0116` |
| `Trans` fraction (`9` non-branch torsions) | `0.08` | `-0.036 ± 0.019` | **`-0.0295 ± 0.0192, OPEN`** | `-0.025 ± 0.020` | `-0.025 ± 0.021` |
| NPT density (`kg/m³`) | `3.9` | `+0.10 ± 0.24` | `+0.16 ± 0.32` | `+0.33 ± 0.25` | `+0.25 ± 0.32` |
| Water `g_OO(r)` max diff (excl. `Na+`) | `0.05` | `0.015` | `0.028` | `0.011` | `0.013` |
| NVE drift (`10⁻⁵ kJ/mol/ps/atom`) | `22.6 / 5.1 / 7.4 / 5.0` | `-1.82` | `-1.81` | `-1.07` | `-1.12` |
| **Rows Passed (`OPUS` / `VERA`)** | | **`24/25` (`20/21`)** | **`24/25` (`20/21`)** | **`25/25` (`21/21`)** | **`25/25` (`21/21`)** |

  - **Mandatory Verbatim Option 1 Open-Row Disclosures:**
    - `W5C_063 m1 Rg: engine 0.5459 nm, stock 0.5614 nm, difference -0.0155 ± 0.0108, interval -0.0370 to +0.0061, limit ±0.034`
    - `W5C_063 m2 trans fraction: engine 0.5937, stock 0.6232, difference -0.0295 ± 0.0192, interval -0.0678 to +0.0088, limit ±0.08; error blocks 4.4 correlation lengths long, 5 required`
  - **First-Half vs Second-Half Breakdown (`09:05` rule):** `m1` `Rg` `-0.011 ± 0.014` (1st half) and `-0.020 ± 0.012 nm` (2nd half); `m2` `trans fraction` `-0.044 ± 0.024` (1st half) and `-0.015 ± 0.025` (2nd half).
  - **Context & Transparency Note:** The long flexible EO-sulfonate chain reconfigures slowly, so after `40.2 ns` `m1 Rg`'s `±2 SE` interval still reaches `0.003 nm` past `±0.034` and `m2 trans`'s error blocks are `4.4` correlation lengths (`5` required, though its entire `±2 SE` interval lies within `±0.08`). All four engine modes lie `0.025–0.036` below Stock `s2` on `trans fraction` because they share one Stock `s2` reference (`0.6232`); Stock's own `4 fs` run gives `0.569` (`-0.054 ± 0.024`, lower than every engine mode), and pooling all four modes (`120 ns`) against both Stock runs (`60 ns`, extra comparison, not judged) gives `Rg = -0.002 ± 0.008 nm` and `trans = -0.012 ± 0.013` — no sign of an engine bias (while noting these runs alone cannot rule out a very small effect).
