# Faster Dynamics `V76.1b` (`v76_1b_f1f3af34`) — Signed Pure Single-SHA Zero-Waiver Production Certificate

- **Release Tag:** `v76_1b_f1f3af34`
- **Qualification Mode:** PI-Signed Option 2 Pure Single-SHA Zero-Waiver 3-Site Certification (`2026-12-23`, zero mixed-SHA carry-over, zero waivers)
- **Automated Gate Verdict:** **`RELEASE_QUAL_GATE_PASS (95 checks passed, 0 failed)`** (`container/release_qual_gate.py`, manifest archived at `/mnt/r/gmx5x-lab/qual_archives/v76_1b_f1f3af34_opt2/v76_1b_final_qual_manifest.json`)
- **Standing Order:** **`V77` STAYS STRICTLY HELD** until separate explicit PI GO.

---

## 1. Cryptographic Provenance (Single Build Verified Across All 3 Sites)

| Artifact | Path | SHA-256 |
|---|---|---|
| **Unified Release Patch (`88` files, `--fuzz=0` on `05a553da8a`)** | `patches/gromacs-05a553da8a-gmx5x-v76_1b.patch` | `f1f3af3432a98cd9c645e9a76b1f696d12767299c9040145728afc9e73811973` |
| **Multi-Arch Singularity/Apptainer `.sif` (`sm_70..sm_90`)** | `/mnt/r/gmx5x-lab/releases/v76_1b_f1f3af34/gmx5x_v76_1b_f1f3af34_sm70-90.sif` | `5feaddc26a74a85f428330a4a2ccb1b016762d3303891b6a518427c4b97b633f` |
| **Euler Copy (SHA-verified)** | `~/gmx5x_sif/v76_1b_f1f3af34/gmx5x_v76_1b_f1f3af34_sm70-90.sif` | `5feaddc26a74a85f428330a4a2ccb1b016762d3303891b6a518427c4b97b633f` |
| **Expanse Copy (SHA-verified)** | `/expanse/lustre/scratch/aaltamimi/temp_project/v76_1b_sm70_qual_20261222/sifs/gmx5x_v76_1b_f1f3af34_sm70-90.sif` | `5feaddc26a74a85f428330a4a2ccb1b016762d3303891b6a518427c4b97b633f` |
| **Container `/opt/gmx5x/v76/bin/gmx`** | Inside `.sif` & Docker `gmx5x-multiarch:v76_1b_f1f3af34` (byte-identical) | `59ffde091ea5b698b671980f256c196506800a6734b71bc14080297e45b8a6cd` |
| **Container `/opt/gmx5x/v76/lib/libgromacs.so.13.0.0`** | Inside `.sif` & Docker `gmx5x-multiarch:v76_1b_f1f3af34` (byte-identical) | `dfcfef2e8c256d94ae8ea16d97b47a37abbe87d2d074ac67700568b0eac8df48` |
| **Colab Portable Tarball** | `/mnt/r/gmx5x-lab/releases/v76_1b_f1f3af34/gmx5x_v76_1b_f1f3af34_colab_portable.tar.zst` | `1f1fc637637dac98b270ee265e50e0237dd7668b806980a4e248de669641c206` |
| **`sm_89` `GMX5X_GUARD_TEST` Bundle** | `/mnt/r/gmx5x-lab/releases/v76_1b_f1f3af34/v76_1b_sm89_guard.tar.zst` | `55e33e9ecbaea2a5b6b9d89434fc2b69b3fa4f9695fa1b7b1d115fbf205cbbaa` |
| **`sm_70` `GMX5X_GUARD_TEST` Bundle** | `/mnt/r/gmx5x-lab/releases/v76_1b_f1f3af34/v76_1b_sm70_guard.tar.zst` | `ef2b8ba95261cbdd7a4427b4a7713c0b34c878125ebcf1f65b0789fe706b979d` |
| **`AUDITOR` Condition `6` Archives (`7/7`, `477 MB`)** | `/mnt/r/gmx5x-lab/qual_archives/v76_1b_f1f3af34_opt2/auditor_check6/` | `p1`, `parity`, `extra_31bit`, `neutral`, `charged`, `fluid_sm89`, `stress_auditor` (`run.tpr`, `state.cpt`, `ener.edr`, `md*.log`) |
| **Machine-Readable Coverage Table (`OPUS`)** | `.work/opus/v76_1b_cert/coverage_f1f3af34.json` | Verified `47/47` match with `AUDITOR` |

**Unified `V76.1b` Feature Stack (100% strict stock forces; SOLIS Step 1 ON, Step 2 kick-cap OFF, strict LINCS `8/2/90`):**
- Full `V76` / `V76.1` base (`SHD` bricks, `DeviceBricks`, Two-Tier Sparse-Ewald `direct` + `3.4 nm` `SPME`, hard cross-binary `SPME` `.cpt` plan-guard, `C-rescale`/`V-rescale` schedules, `N > 131,072` `31`-bit addressing, neutral & charged rigid rings, `check_rings.py` `37/37` PASS)
- `5 fs` support (`40/40` coupling), `CBTDIHS` (`function 11`), `VSITE2`, dihedral straight-angle limiter (`Step 1` only)
- Auto one-chain (`GMX5X_SHD_FORK=0` auto-enabled on `major >= 8 && driver/10 == 1300`, covering Euler driver `580.159.04`)
- **ATLAS Patch `03` (`3b3aa079`):** 64-bit `boxKernel` leaf bounds/span fix (seals silent half-box overflow on boxes with holes)
- **ATLAS Patch `05` (`aa1e7ccc`):** recursive half-tile splitting (`16 -> 8 -> 4 -> 2 -> 1` beads) sealing `SURF1491` `flag 2` (`0x200000`) overflow
- **ATLAS Patch `06` (`fac24a13`):** tighter 2nd-pass tile selection when near tiles `> 400` (`48`-SM Ada headroom)
- **ATLAS Patch `07` (`4cb9966b`):** host-only `GMX5X_SHD_EXTRA_BRICKS=0..3` (default `0`, `0` GPU kernel changes, `sm_89` & `sm_70` PTX byte-identical across all `471` kernels)

---

## 2. Three-Site Single-SHA Verification Summary (`v76_1b_f1f3af34`)

### A. Compiler, Spill & Static Audit (`NOVA`)
- CUDA `12.2.2 -Werror all-warnings`: **`0` warnings** and **`0 / 520` production register spills** across all six architectures (`sm_70`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`).
- `O2/O5`: **`2325/2325` PASS** | `sm_86 PTX FP`: **`10/10` PASS** | `SPME` plan-guard unit suite: **`14/14` PASS** | Host syntax: **`3/3` PASS** | Fresh `05a553da8a --fuzz=0` hygiene: **CLEAN**.

### B. Local RTX 4080 (`sm_89`, `76 SMs`, Driver `617.24`)
- **`LYRA` (`91/91` + Replays + Step-0 + Extra Kit + `180k` `direct` & `SPME`):**
  - `W1` `25/25`, `W2` `24/24`, `SCHED` `38/38`, `N31` `4/4` (fresh `f1f3af34` `sm_89` guard dumps, `43,801,528` pairs, `0` missing, `relF <= 1.51e-6`), continuation starts `PASS`, `69/69` list radii.
  - `5/5` SHD graph-vs-direct replays (`0.87–1.32`, limit `10`), `W1/W2` replay (`0.99`), `6/6` SHD+PME step-0 forces (`<= 1.35e-6`), `6/6` extra kit (`A2`: `5 fs`, dihedral limiter, `CBTDIHS`).
  - `180,476`-bead `SURF1033x2` **`direct` PME:** step-0 **`19/19`** (`relF 1.333e-6`, receipt `9f71d6ee`), 10-step **`44/44`** (pressure within `0.004 bar`, receipt `fd1b7491`).
  - `180,476`-bead `SURF1033x2` **`SPME` (`tier=spme`, `80×80×160` order `6`):** step-0 **`19/19`** (`relF 1.34e-6`, charged `1.75e-6`, recip error `0.007 kJ/mol`, max pressure error `0.004 bar`, receipt `c2433ab5`), 10-step **`44/44`** (rms pos diff `1.2–1.7e-6 nm`, receipt `7f4a831b`).
  - Live `SIGTERM` (`exit 99`) -> wrapper `exit 84` + in-engine missing/tampered `SPME` refusal + auto-resume (`40,000` steps `0x0`): **PASS**.
  - Patch `07` real `mdrun`: `default` `76/76`, `extra=1` `152/76`, `extra=2` `228/76` all `0x0`; `invalid4` refused `rc=1`.
- **`KIRA` Stage 2 (`17/17` runs `0x0`, `0` `grompp` warnings):**
  - Charged pair (`SURF269 + SURF2023`, `5 fs`, `40/40`): step-0 `relF 1.0e-6`, graph-direct `2.7e-4 nm` (limit `3.0e-3`), NVT drift **`+5.0 ± 0.6`** over `4 ns` (limit `15`).
  - Siloxane pair (`20 fs`, `10/5`): step-0 `relF 1.3e-6`, graph-direct `1.7e-4 nm` (limit `2.0e-3`), NVT drift **`+1.6 ± 0.2`** over `10 ns` (limit `15`).
  - `SURF477` box-wrap replay (`20,500–20,600`): **`0` beads `> 1e-3 nm`** vs V74 (`max 7.5e-5 nm`).
- **`OPUS` G-3 (`sm_89`, `30/30` rows PASS across 5 sections, all `0x0`):**
  - `bulk_sm89` (`9/9`, `ef95b34e8477`): `7/7` charged RF/PME/SPME + `2/2` neutral (`B_rf +1.1`, `SURF1149_rf +1.8` at `0.5 bar`).
  - `fluid_membranes_sm_89` (`7/7`, `0fce01f40011`, `42/42` runs, pressure within `0.008 bar`).
  - `p1_sm89` (`8/8`, `39b281962b5d`, `48/48` runs: `SURF1491_20fs +4.9`, max `SURF1472_15fs +8.8`, limit `15`).
  - `parity_sm89` (`5/5`, `65ca381d43ad`, `15/15` runs, locked `RULE.md` `ff2ad82d7974`): `SURF561_15fs 559.8 (<=595)`, `SURF1021_10fs 307.1 (<=340)`, `SURF303_10fs 152.2 (<=173)`, `SURF927_10fs 785.7 (<=838)`, `SURF269_15fs 331.5 (<=356)` — every row `3–6%` below stock.
  - `extra_31bit_sm89` (`1/1`, `547ef7c96629`): `SURF1033x2_10fs` (`180,476` beads PME `direct`) **`-1.5`** (limit `15`).
- **`AUDITOR` Dense Stress Conditions `2 & 3` (`14/14` PASS, `0x0`) & `ATLAS`/`ORION` Patch `05–07` Reviews:**
  - Condition `2`: `SURF1491` `npt_2` & `npt_3` resumed from `state.part1.cpt` to `10 ns` (`375,001` steps each) `@extra=0` -> **`2/2` PASS (`0x0`)**.
  - Condition `3`: `SURF1491` `3×10 ns + 1×100 ns` (`5,000,001` steps) `@extra=1`, `SURF422` `cont + 3×10 ns` `@extra=1`, `SURF1146` `cont + 3×10 ns` `@extra=0` -> **`12/12` PASS (`0x0`)**.
  - `ATLAS` GPU == CPU pair lists with `extra > 0` (`SURF422 @1`, `SURF517 @2` across `48`-SM Ada and `76`-SM 4080, `20/20` bit-identical & exact vs FP64): **PASS**. `ORION` independent reviews of Patches `05`, `06`, `07`: **ALL PASS**.

### C. Expanse `V100` (`sm_70`, `80 SMs`, Jobs `56680139`, `56680140`, `56680428`)
- **`LYRA` (`91/91` + Box-Wrap + `180k` PME):**
  - `W1` `25/25`, `W2` `24/24`, `SCHED` `38/38`, `N31` `4/4` (fresh `f1f3af34` `sm_70` guard dumps, `relF <= 1.52e-6`), `3/3` SHD replay (`0.75–1.00`), `W1/W2` replay (`1.00`), `3/3` SHD+PME step-0 (`<= 1.33e-6`), `6/6` extra kit (`A2`).
  - **Discriminating `80`-SM `V100` box-wrap proof (`SURF477_leaf80_step0.tpr`, `SHD bricks, 80 of 80 SMs`):** **PASS `20/20`** (`relF 1.31e-6`, `0` wrong beads, receipt `234665c4`; `i16` control `20/20` `6.9e-7`; old `7108a3ca` failed `11/20` at `relF 1.73e-2` on this same card).
  - `180,476`-bead `SURF1033x2` `direct` PME: step-0 **`19/19`** (`relF 1.32e-6`, receipt `072efd1d`), 10-step **`44/44`** (receipt `823c10ba`).
- **`OPUS` `fluid_membranes_sm_70` (`7/7` rows, `42/42` runs `0x0`, `1457fb8bf744`):** **PASS**.

### D. Euler `RTX 4000 Ada` (`sm_89`, `48 SMs`, Driver `580.159.04`, Node `euler01`, Job `182704`, Log `d6731111…`)
- **Waves `1–3` (`9/9` multi-lane `A1` small, `SPME` `DOPE71k_pme`, `SHD` `SURF103 rf/pme`, auto `GMX5X_ONE_CHAIN active`):** **`9/9` PASS, `0` crashes, `0` Xid 31** (independently verified by `AUDITOR`: `9/9` pair `<= 0.10 kJ/mol`, `8/8` exact-Ewald `<= 0.04 kJ/mol`).
- **Wave `4` (Live `SIGTERM exit 99 -> SPME auto-resume` via `/opt/gmx5x/bin/gmx5x_hpc_run.sh`):** **`rc=99 meta=YES plan=YES` -> `rc=0 auto_resume=1 flags=0x0 one_chain=2`, `0` Xid 31**.
- **Wave `5` (Negative control — `ORION` `forkjoin 300s x 3 Arm A`, intentionally `fork=1`):**
  > *"Wave 5 is a control, not a test of the engine. The overlapping schedule crashed five times in 2.33 million steps. The engine doesn't use this schedule with driver 580."*
- **Wave `6` (Patch `07` `GMX5X_SHD_EXTRA_BRICKS` on real `48`-SM Ada):** `default` **`96 of 48 SMs`**, `extra=1` **`144 of 48 SMs`**, `extra=2` **`192 of 48 SMs`** all `rc=0, 0x0, 0 Xid 31`; `invalid4` refused `rc=1`.

---

## 3. Feature × Timestep × Electrostatics Coverage Table (`OPUS`)

Isotropic bulk, drift tests on the RTX 4080. A number is the SURF molecule of the test row (`1033` under "PME 10 fs" = `SURF1033_10fs`). Machine-readable JSON: `.work/opus/v76_1b_cert/coverage_f1f3af34.json`.

| Feature | PME 5 fs | PME 10 fs | PME 15 fs | PME 20 fs | neutral 10 fs | neutral 15 fs | neutral 20 fs |
|---|---|---|---|---|---|---|---|
| Bonds, angles, Lennard-Jones | 1021*, 303*, 269* | 1033, 1021, 303, 927, 1033x2, 561*, 1033x2 (mesh)* | 1033, 561, 269, 1027* | 477, 484, 292, 674, 103, 102, 102 (mesh) | 1472 | 1472 | 1491, B, 1149, 1482* |
| Proper dihedrals (function 1) | 1021*, 303*, 269* | 1033, 1021, 303, 927, 1033x2, 561*, 1033x2 (mesh)* | 1033, 561, 269, 1027* | 674 | 1472 | 1472 | - |
| Impropers (function 2) | 269* | by argument | 269 | 477, 484, 292 | 1472 | 1472 | 1482* |
| Dihedrals of function 11 | - | - | - | 477 | - | - | - |
| Closed 3-bead constraint rings | 269* | 1033, 927, 1033x2, 1033x2 (mesh)* | 1033, 269, 1027* | 477, 292, 674, 102, 102 (mesh) | 1472 | 1472 | 1149, 1482* |
| Any other constraint group | 303* | 303 | 1027* | 477, 484 | by argument | - | 1491 |
| `virtual_sitesn` | 269* | by argument | 269 | 292 | 1472 | 1472 | 1482* |
| `virtual_sites2` | - | by argument | - | 484 | - | - | - |
| Extra exclusions | 269* | by argument | 269 | 477, 484, 292 | 1472 | 1472 | 1482* |

- `*` = row of the post-clearance addendum (cell counts only after that addendum row passes).
- `by argument` = no test row; holds only for library rows `172 (SURF1189)`, `340 (SURF1534)`, `743 (SURF283)`, `755 (SURF295)`, `1053 (SURF642)` (also queued in addendum via `SURF1491/SURF292/SURF484 @ 10 fs`).
- `-` = not certified. Neutral molecules with proper dihedrals must not run at `20 fs` (`3` neutral `20 fs` PDIHS mols step down to `15 fs`).
- Membranes (`20 fs`, semi-isotropic pressure, adding `virtual_sites3`): `DOPE_rf`, `DOPE_pme`, `DOPE71k_rf`, `DOPE71k_pme`, `POPG_rf`, `POPG_pme`, `SC13` — **7/7 PASS on BOTH `sm_70` (Expanse V100) and `sm_89` (RTX 4080)**.

### Coupling Intervals

At `5 fs`, temperature and pressure are coupled every `40` steps (`0.2 ps`).

| Time step | Temperature/pressure every | Tested with |
|---|---|---|
| `5 fs` | `40/40` steps (`0.2/0.2 ps`) | PME, `tau_p` 12 ps (KIRA mixed pair + addendum; `tau_p=12` required for `SURF269` at `5 fs`) |
| `10 fs` | `10/10` steps (`0.1/0.1 ps`) | PME, `tau_p` 4 and 12 ps; neutral, `tau_p` 4 ps *(all `auto-pure` 10 fs prod runs use `10/10`)* |
| `10 fs` | `20/25` steps (`0.2/0.25 ps`) | PME, `tau_p` 12 ps *(does not occur in `auto-pure` prod)* |
| `15 fs` | `10/10` steps (`0.15/0.15 ps`) | PME, `tau_p` 4 ps; neutral, `tau_p` 4 ps *(all `auto-pure` 15 fs prod runs use `10/10`)* |
| `20 fs` | `10/5` steps (`0.2/0.1 ps`) | PME, `tau_p` 4 and 12 ps; charged RF, `tau_p` 4 and 12 ps; neutral, `tau_p` 4 and 12 ps |

---

## 4. Exact Scope Sentences, Disclosures & Operational Rules

1. **Charged non-ring bulk (`W5`/`W7`):** *"Charged bulk without constraints and without proper dihedrals, 20 fs, PME, coupled every 10/5 steps (V73 row 2a)."* (`213/215` `W5/W7`; `SURF674_pme` also passes proper dihedrals at `20 fs` PME within the standard `15` limit.)
2. **Proper dihedrals (`parity_sm89`, locked positive-Stock-only `RULE.md`):** *"With proper dihedrals, the energy drift is no higher than in stock GROMACS at the same settings (tested at 10 and 15 fs on SURF561, SURF1021, SURF303, SURF927 and SURF269; applies only where the last stock value is positive)."* **Remark required by `RULE.md` (no effect on verdict):** V76.1b drifts `3–6%` less than stock in all five rows (`> 3 SE` on `SURF561`/`SURF1021`); missing pairs explain only a small part; cause open.
3. **Boxes above `131,072` beads (`31`-bit index path):** *"Above 131,072 beads, PME was validated against FP64 at step 0 and over 10 steps at constant volume (180,476 beads): the direct sum on sm_89 and sm_70, SPME on sm_89."* Drift (`-1.5`, limit `15`) is validated on `sm_89` for `direct` (`SURF1033x2_10fs`, water placed last). `SURF1072` (`direct`, water last) is covered; **`SURF560` and `SURF1073` wait for the `1×` `SURF1033x2_10fs_spme` NPT run** in the post-clearance addendum (`SPME` list rebuilds/barostat/drift at `>131k`).
4. **`SURF269` at `5 fs`:** Covered in mixed boxes (`PME`, proper dihedrals, closed 3-bead constraint rings, `f2` impropers, extra exclusions, `virtual_sitesn`; `5 fs`, `tau_p=12 ps`, `40/40` coupling) with **at most `3.5` `SURF269` per `1,000` beads** (`KIRA` `+5.0 ± 0.6` NVT; NPT drift not scored). Pure `SURF269` at `5 fs` waits for addendum row `SURF269_5fs`.
5. **Siloxane pair (`20 fs`, `10/5`):** NVT drift `+1.6 ± 0.2` over `10 ns`; NPT covered by `100`-step parity runs only (`tau_p=12 ps`).
6. **`GMX5X_SHD_EXTRA_BRICKS=0..3` operational rule:** No G-3 drift row used `extra > 0`; coverage rests on `ATLAS`'s `20/20` GPU == CPU pair-list verification (`SURF422 @1`, `SURF517 @2` on `48` & `76` SMs) and `AUDITOR` Conditions `2 & 3` (`14/14` `0x0`, incl. `100 ns` `SURF1491 @1`). **Launchers using `--cleanenv` MUST forward `GMX5X_SHD_EXTRA_BRICKS` as an integer `0..3` (NEVER an empty string `""`, which stops the run at startup)** and check the brick count on the `GMX5X_NB SHD bricks` line in `prod.log`. Use `AUDITOR`'s `768`-molecule table (`~75%` `=0`, dense boxes `=1`, `SURF517=2`).
7. **Driver `580` / Multi-lane operational rule:** Auto one-chain (`GMX5X_SHD_FORK=0`) activates automatically on `major >= 8 && driver/10 == 1300` (verified on Euler `580.159.04`). Set `GMX5X_SHD_FORK=0` explicitly if multi-lane sharing on other untested native-Linux drivers.
8. **Boxes with large voids / holes:** Never silent (`boxKernel` 64-bit bounds sealed); a box that grows an `~11+ nm` hole stops loudly with a failure flag and should be equilibrated at constant pressure or started with `GMX5X_NB=i16`.
9. **Held until post-clearance addendum PASS:** The `37` addendum molecules (`SURF1482@20fs` class, `5 fs` pure boxes, `SURF561@10fs`, `SURF1027@15fs` class, `SURF560`/`SURF1073` `>131k` `SPME` NPT, and `5` `10 fs` rows pending `SURF1491/292/484 @ 10 fs`), plus `OPUS`'s `9` neutral PDIHS+non-ring molecules (`SURF1505` [in `Ring126`], `2176`, `2182`, `2184`, `2185`, `2191`, `2205`, `2209`, `2212`) if any appear in the `541` until `AUDITOR` confirms.
