# Faster Dynamics `CG-V78` (`v78_rc4_55ac5f27`) — Unified Single-SHA 6-Card Production Qualification Certificate

- **Release Tag:** `v78_rc4_55ac5f27` (`CG-V78` Unified CG — **Plan B Zero-Waiver Single-SHA**)
- **Date:** `2026-12-25` (`00:18 CST`)
- **Automated Gate Status:** **`RELEASE_QUAL_GATE_PASS` (`95 / 95` checks passed, `0` failed)** — verified by `container/release_qual_gate.py` against `results/v78_rc4_55ac5f27/release_qual_gate_manifest.json`
- **Certification Verdict:** **`QUALIFIED FOR PRODUCTION BULK & MEMBRANE WORKLOADS (ALL 6 HARDWARE CARDS / 5 ARCHITECTURES)`** (pending final PI production-cutover signature; tiny `< 8.0 nm` / `< 10.0 nm` cubic boxes require `GMX5X_NB=i16` per Section 6 & 7)
- **Sign-Off Roster:** `NEON` (Overseer & Git Seal), `NOVA` (6-Arch Gate, 4-Site Publish, 6-Card Phase C), `LYRA` (6-Card FP64 Oracle, Checks A–D, `SURF1263` & `row 113`, SIGNED PASS), `OPUS` (`54/54` Single-SHA Drift Gate PASS, `0` remarks), `KIRA` (6-Card `72`-Row GPU-Normalized Roofline Scorecard), `VERA` (End-to-End Swarm-CG Qualification & Small-Box Boundary), `ORION` & `ATLAS` (Host Filling Rule, Brick-Floor Bounds, Charge-Limit Audit), `AUDITOR` (Independent `row 211` `SURF1263` Energy PASS)

---

## 1. Cryptographic Provenance (Single Build Verified `4 / 4` Storage Sites)

Every verification check, 6-card hardware oracle run, 54-row thermodynamic drift row, 72-row paired ABBA benchmark, and Swarm-CG evaluation in this certificate ran against **one single immutable build** (`FAST_MATH=OFF`, CUDA `12.2.2`, `GMX_SIMD=AVX2_256`, GROMACS base commit `05a553da8ab70cec2657bb669adbc3927ba42d64` / `2028.0-dev`):

| Artifact | Size | SHA-256 |
|---|---|---|
| Unified Patch (`patches/gromacs-05a553da8a-gmx5x-v78_rc4_55ac5f27.patch`, `origin/cg-v78-dev fd3e4f5`) | `1,826,828 B` | `55ac5f270aa95caac9129f1f0413342484efe3ab7b4583acad52ec82d3508bee` |
| Multi-Arch `.sif` (`gmx5x_v78_rc4_55ac5f27_sm70-90.sif`, `57×` `sm_70..sm_90` + `compute_90` PTX) | `564,457,472 B` | `59f7d948c943661c16c88e31d5c1342177d39b8baf5f0f48c701988ba14f7dbf` |
| Inside `.sif`: `/opt/gmx5x/v78/bin/gmx` | — | `b3ccf3eb01431d1ed7201d151b6b2311abf2973f403054e1067a9caba522f32a` |
| Inside `.sif`: `/opt/gmx5x/v78/lib/libgromacs.so.13.0.0` | — | `29e97d1e878b7da14e2ee1dcb56543e7c8265bdc85c2c2cb9d47411cb55282f1` |
| `BUILD_MANIFEST.txt` | `630 B` | `198735ea442840ac86bf35b5cdc9399f060562e2616e4e169d0b882ada3c86c6` |
| `gate_6arch_report.json` (`6,008/6,008` kernels, `0` warn, `0` spills) | `3,960 B` | `8cd1d6d73d870f10ff1d5a362bdf7eed5e67681cfbd97d7f10d0045d7482c0bc` |
| Companion `SWARMCG_WRAPPER_SHA256` | — | `3839795d7468380cea61db5e223b723e24a31f3f34b6828f56fe22e1bbb8ede3` |
| `-DGMX5X_GUARD_TEST=ON` Guard Bundle (`sm_89`) | `33,429,016 B` | `48418192ecee33a96031b91a0454540518d3e6b2a5e300a6bc07fa63ef83b0db` |
| `-DGMX5X_GUARD_TEST=ON` Guard Bundle (`sm_70`) | `33,387,771 B` | `ead54d9145945133ba5022015e8d19afcf4e6cd1e5b3e141d5426b4291d5a813` |

**Verified `sha256sum -c OK` across all 4 deployment sites (`NOVA` `c276e0653791`):**
1. Local workstation: `/home/aaltamimi2/gmx5x-lab/.work/sif_build/releases/v78_rc4_55ac5f27/`
2. UW Research Drive (`R:`): `/mnt/r/gmx5x-lab/releases/v78_rc4_55ac5f27/`
3. UW-Madison Euler HPC: `~/gmx5x_sif/v78_rc4_55ac5f27/` (`/srv/home/aaltamimi2/gmx5x_sif/v78_rc4_55ac5f27/`)
4. SDSC Expanse HPC: `/expanse/lustre/scratch/aaltamimi/temp_project/gmx5x_sif/v78_rc4_55ac5f27/`

### What Changed from `V77` (`65c7397eff0e`) to `CG-V78 RC4` (`59f7d948c943`)
- **Unified SHD-brick nonbonded + automatic list-interval & brick-count planner:** Eliminates static per-card extra-brick tables (`cf947378`, `29977acd`) and manual `GMX5X_PRUNE=8` tuning across production workloads; automatically handles dense micelles (host filling rule `91cb21f4cc1e` weights `31/37` + `<= 84%` filling / split-tile cap -> `< 0.001` full lists per `500 ns` across all tested dense surfactant layouts) and dynamically drops brick counts across checkpoints (`152 -> 76` verified in-process).
- **On-GPU periodic SPME mesh renewal (`replan`):** Renews SPME mesh plans on the GPU without host fallbacks (`36/36` verified across all 6 cards).
- **Fused MoleculePass bonded/angle/dihedral/constraint kernels + direct Ewald sum improvements.**
- **Explicitly NOT in `V78`:** `CG-P1`, `CG-P5`, `P9`, and the `P8` kernel were evaluated and left out of `V78`.

---

## 2. Compiler Gate, Register Spills & Independent Readback (`6,008 / 6,008` PASS)

- **6-Arch `0`-Spill Gate (`gate_6arch_report.json`, SHA `8cd1d6d73d87`):** Compiled `astra_md_gpu.cu` (`702` kernels) + `astra_device_list.cu` (`49` kernels) across all `6` production targets (`sm_70, sm_75, sm_80, sm_86, sm_89, sm_90`) plus `2` guard targets (`sm_89, sm_70`) = **`6,008 / 6,008` kernel builds**, **`0` compiler warnings**, **`0 / 0` production spills**, `FAST_MATH=OFF`, `fuzz0_clean=true`, `src_tree_sha256=43366507fc4d`.
- **Independent Patch Readback (`ASTRA`):** Byte-identical `1,826,828 B` (`55ac5f270aa9...`), forward + reverse `-F0`, `98/98` tree match, `10/10` stock restore, `5/5` tamper refusals, `278/278` manifest match.
- **Automated Release Gate (`container/release_qual_gate.py`):** **`RELEASE_QUAL_GATE_PASS (95 checks passed, 0 failed)`** on `results/v78_rc4_55ac5f27/release_qual_gate_manifest.json`.

---

## 3. Six-Card Hardware FP64 Oracle, Checks A–D & Large-Box Verification (`LYRA`, SIGNED PASS)

All **6 real hardware cards** spanning **5 GPU architectures (`sm_70, sm_80, sm_86, sm_89, sm_90`)** passed Checks A–D, GPU mesh renewal (`replan`), `270,264`-bead neutral + `110`-bead chain verification, and live preemption (`99 -> 84 -> 84 -> 0`, `flags 0x0`, `0` ECC, `0` Xid). Receipts: `.work/lyra/v78_oracles/RECEIPTS_V78_RC4.sha256` (`aa8cb18548a3`); bit-exact `R:` archives in `/mnt/r/gmx5x-lab/releases/v78_rc4_55ac5f27/cluster_qual/`.

| Card (Arch, SMs) | Boxes (B–D) | Single Checks vs FP64 | Largest `relF` | Renewal (`replan`) | `270,264`-Bead + `110`-Bead Chains | Check A (`91/91` + `6/6` + `20/20` graph) | Preemption (`99->84->0 0x0`) |
|---|---:|---:|---:|---:|---:|---|---|
| **RTX 4080** (`sm_89`, `76` SMs) | `26 / 26` | `11,334 / 11,334` | `2.48e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |
| **Tesla V100-SXM2-32GB** (`sm_70`, `80` SMs) | `26 / 26` | `11,338 / 11,338` | `2.41e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |
| **RTX A4500** (`sm_86`, `56` SMs) | `25 / 26`\* | `11,333 / 11,334`\* | `2.61e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |
| **RTX 4000 SFF Ada `70W`** (`sm_89`, `48` SMs) | `26 / 26` | `11,270 / 11,270` | `2.52e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |
| **A100-SXM4-40GB** (`sm_80`, `108` SMs) | `26 / 26` | `11,270 / 11,270` | `2.62e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |
| **H100 80GB HBM3 SXM5** (`sm_90`, `132` SMs) | `26 / 26` | `11,270 / 11,270` | `2.45e-06` | `6 / 6` | `508 / 508` | **PASS** | **PASS** |

\* **Disclosure (`RTX A4500` `hole_477`):** Nominal FAIL (`1.18%` left-out coverage at step 46 vs `1%` threshold, identical bits to `RC2`/`RC3`). Independent verification of all `799 / 799` left-out beads (`733 / 733` groups) confirmed every force and every pair exact; ruled **PASS** by NEON `10:01` rule while preserving the nominal FAIL transparently in the record.

### Additional RTX 4080 Deep-Check Proofs (`LYRA` & `AUDITOR`)
- **Guard-build forced stops (`48418192ecee`):** **`3,822 / 3,822` PASS** (including `0x80000` `charge_brick_lists_full` fail-closed at step 46 direct / step 49 graph, `328/328` exact prior to stop, zero corrupted output files).
- **Short list intervals (`9 / 8 / 7` steps):** **`4,714 / 4,714` PASS**.
- **`GMX5X_SHD_EXTRA_BRICKS=1` checkpoint continuation (`SURF422`, `152 -> 228` bricks):** **`301 / 301` PASS**, graph == direct bit-for-bit.
- **In-process checkpoint brick drop (`SURF484`, `152 -> 76` bricks at checkpoint 1):** **`339 / 339` PASS**, fresh processes repeat before and after the change bit-for-bit (`SURF457` stayed at `152` bricks under RC4's `119.0 / 118` leaf rule, so `SURF484` proved the live reduction).
- **Real `SURF1263` (`row 211`, `187,563` neutral beads, `279 × 105`-bead chains, `20 fs`, `AUDITOR` `prod.tpr` `9e88e83ac429`):**
  - `LYRA` (`2026-12-24 21:53 CST`): **`254 / 254` FP64 PASS** (`60` steps with pair search at step 50, `relF <= 1.7e-6`, `flags 0x0`) + `200`-step graph == direct bit-for-bit.
  - `AUDITOR` independent energy check (`2026-12-24 22:00 CST`, `1a0c7e43c57a`): **`PASS`** (`60` steps: `LJ +0.28 kJ/mol`, bonds/angles `<= 0.04`; `200` steps: `LJ +0.04 kJ/mol`, bonds/angles `<= 0.11`; limit `0.5 kJ/mol` on `-4.21M kJ/mol` total LJ).
- **`row 113` (`90,186` beads, `5,700` charges in single aggregate, `AUDITOR` `prod.tpr`):** **`558 / 558` SPME PASS + `558 / 558` `GMX5X_EWALD_TIER=direct` PASS** (`1,116 / 1,116`, `relF <= 1.7e-6`, `flags 0x0`, `200`-step graph == direct bit-for-bit).

### Large Neutral Box Scope Statement (`> 131,072` Beads — Covers `>= 195,339`-Bead Production Boxes)
> **Boxes above `131,072` beads (`LYRA` + `OPUS`):** Forces, energies, and pressure agree with a double-precision reference on all six cards over `60` steps with a new pair search up to **`270,264` beads** (including **`110`-bead chains**, plus **`254 / 254` FP64 + `AUDITOR` energy PASS on the real `187,563`-bead `105`-bead `SURF1263` box**), and over `11` steps up to **`361,932` beads**. Uncharged boxes above `131,072` beads: energy drift tested with **`270,264` beads at `20 fs`** on the RTX 4080 (`SURF1268x4_20fs`, molecules of `11` beads, `+4.3` vs `15` NVT and `+0.6` vs `72.6` NPT — **PASS**). Production boxes up to `270,264` beads (including `row 211` `SURF1263` at `195,339` beads and `row 224` `SURF1278` at `138,333` beads, both neutral `20 fs` `100%` MoleculePass) lie strictly inside tested bounds.

---

## 4. Zero-Waiver Single-SHA Long-Run Thermodynamic & Conserved-Energy Drift (`OPUS`, `54 / 54` PASS)

Every single row ran against **unchanged `.sif` `59f7d948c943`** with **`0` stops, `flags 0x0`, `0` fallbacks, `0` waivers, and `0` remarks** (`results/v78_rc4_55ac5f27/opus_drift_*`, all `10` raw archives verified on `R:/releases/v78_rc4_55ac5f27/opus_drift_sm89/` & `opus_drift_sm70/`). Values in `kJ/mol/ns` per `1,000` beads:

| Suite & Card | Rows | Measured Drift | Pre-Registered Limit | Verdict | Gate JSON SHA-256 |
|---|---:|---|---|---|---|
| RTX 4080 (`sm_89`): `33` standard NVT rows | `33 / 33` | `-1.3` to `+11.5` (`SURF1472_15fs`) | `<= 15.0` | **PASS** | `b460a9b513ec` |
| RTX 4080 (`sm_89`): same `33` rows, added NPT | `33 / 33` | `+0.2` to `+28.2` (`SC13`) | `<= 72.6` | **PASS** | `b460a9b513ec` |
| RTX 4080 (`sm_89`): `11` charged proper-dihedral NPT parity rows | `11 / 11` | tightest: `SURF1027_15fs` (`85.7` / `101.9`) | `Stock + 15.0` (pos-Stock only) | **PASS** | `b460a9b513ec` |
| RTX 4080 (`sm_89`): `2` single-run `mesh15` rows | `2 / 2` | `+0.8`, `+5.5` | `<= 15.0` | **PASS** | `b460a9b513ec` |
| **Expanse `V100` (`sm_70`): `fluid_membranes_sm_70` (`42/42` runs)** | **`7 / 7`** | NVT `+4.45` to `+7.42`; added NPT `<= +26.60` | `<= 15.0` / `<= 72.6` | **PASS** | `5832f7529165` |
| **RTX 4080 (`sm_89`): `270,264`-bead neutral `SURF1268x4_20fs` (`20 fs`)** | **`1 / 1`** | NVT **`+4.3`**, added NPT **`+0.6`** | `<= 15.0` / `<= 72.6` | **PASS** | `23f35d0c3386` |
| **Total Certified `CG-V78 RC4` Drift Gate** | **`54 / 54`** | **`0` stops, `0x0`, `0` fallbacks, `0` remarks** | **Zero waivers** | **100% PASS** | — |

---

## 5. Six-Card `72`-Row GPU-Normalized Roofline Performance (`KIRA` & `NOVA`, `576 / 576` Runs OK)

Full scorecard & methodology: `docs/validation/GPU_NORMALIZED_EFFICIENCY_V78.md` (`a68c3d3bd24a`, virtual-site bead counts aligned) and `results/v78_rc4_55ac5f27/scorecard_v78.json` (`9c88cc69f225`). All `72 / 72` system-card ABBA rows (`12` systems × `6` cards) finished `OK (4/4 0x0)`, `0` ECC, `0` Xid; **`69 / 72` pairs are faster than `V77`** (the `3` slower pairs are within `3%` / up to `1.2%` on clean medians except `SURF1033x2` `0.97×`). Stock reference is GROMACS `2028.0-dev` (no Stock ratio claimed for RTX 4080 because local host is WSL2).

| Card (Arch) | `12`-Box Geomean `V78 RC4 / V77` | `V78 RC4 / V77` Range (Clean) | `V78 RC4 / Stock 2028.0-dev` | Notes / `†` Single-Round Disclosures |
|---|---:|---|---|---|
| **H100 80GB HBM3** (`sm_90`) | **`1.242×`** | `1.03× – 1.74×` (`12/12 > 1×`) | Native Linux (`4.4× – 34×` across 5 cards) | `1980.0 MHz`, `0` ECC, `0` spreads `> 5%` (`W1_B` `80.7k ns/d`) |
| **Tesla V100-SXM2-32GB** (`sm_70`) | **`1.217×`** | `0.99× – 1.99×` | Native Linux | `1530.0 MHz`, `0` ECC, `0` spreads `> 5%` (`POPG 10k` `1.99×`) |
| **RTX 4080** (`sm_89`, WSL2) | **`1.185×`** | `0.97×† – 1.62×` | *(WSL2 — no Stock ratio claimed)* | `2805.0 MHz`; `†` `SURF1033x2` clean **`0.97×`** (`78.2 us`, raw rounds `65.9` & `78.2`; do NOT quote `1.05×`) |
| **A100-SXM4-40GB** (`sm_80`) | **`1.171×`** | `1.00× – 1.62×` (`12/12 >= 1×`) | Native Linux | `1410.0 MHz`, `0` ECC, `0` spreads `> 5%` |
| **RTX A4500** (`sm_86`) | **`1.146×`** | `1.01× – 1.69×` (`12/12 > 1×`) | Native Linux | `0` spreads `> 5%` |
| **RTX 4000 SFF Ada `70W`** (`sm_89`) | **`1.065×`** | `1.00× – 1.27×†` | Native Linux | `†` `POPG 10k` clean **`1.27×`** (`V77` clean `41.7 us` from RC3, raw rounds `65.7` & `75.2`; do NOT quote `2.15×`) |

---

## 6. Small-Box SHD Floor & Swarm-CG Scope (`VERA` + `ATLAS`)

Tested end-to-end on RTX 4080 (`59f7d948c943`, companion kit `ec72987e63ee`, `386 million` engine steps; mean box lengths agree with `V77` within `0.003%`, `T = 300.03–300.04 K`):

| Molecule (Charge, Box) | Evaluations | Brick Stops | `Rg` Ratio (`Ref`) | `SASA` (`Ref`) | Fit Outcome |
|---|---:|---:|---|---|---|
| **`SURF1375` (`0`, `5.8 nm`)** | `264` | `0` (`530/530` runs, `0` LINCS) | `1.042` (`V77 1.037`) | `-0.8%` (`-1.3%`) | Final model `AUDIT_PASS` *(box `< 8.0 nm` floor)* |
| **`SURF457` (`+1`, `5.9 nm`)** | `228` | `0` (`0` LINCS) | `0.934` (`V77 0.952`) | `-5.0%` (`-4.3%`) | Final model `AUDIT_PASS` *(box `< 8.0 nm` floor; no brick speedup claimed)* |
| **`SURF1123` (`+2`, `5.5 nm`, `1,532` beads)** | `256` | `5` fit / `3/24` trial-90 (`0x400000`) | `1.065` (`V73 1.069`) | `-2.2%` (`-2.2%`) | **`NO PASS` on auto bricks** *(final model `AUDIT_PASS`; `V78 i16` & `V77` pass pre-stop state `1,000` steps `0x0`)* |

- **Exact Root Cause & Safe Box Floor (`VERA` `0010`/`0023` + `ATLAS` `0015`/`0022`):** In a tiny `5.5 nm` cubic box (`1,532` beads), a pure-solvent SHD brick can stretch to `3.14 nm` against the `2.95 nm` `frameRoomOf` limit (~`3` times in `~220,000` sorts / `216 ns`), triggering a **clean fail-closed `0x400000` stop** before writing any wrong forces. Replaying the exact pre-stop state for `1,000` steps on `V78` with `GMX5X_NB=i16` and on `V77` passed with `0x0` and `0` LINCS warnings.
- **Quantitative Small-Box Floor (`ATLAS` counted on `871` `SURF1123` frames, inner radius `1.29 nm`, worst solute weight; larger inner radii add `+2.7 nm` box per `+1 nm` radius):** Worst-case `0x400000` probability per list build on RTX 4080 (`76` SMs): `1e-3` at `6.0 nm`, `2e-5` at `6.5 nm`, `3e-7` at `7.0 nm`, `4e-9` at `7.5 nm`, **`5e-11` at `8.0 nm`** (`<= 4e-9` across all 6 cards at the floors below). Therefore:
  - **`76–132`-SM cards (`RTX 4080`, `V100`, `A100`, `H100`):** Every box with shortest height **`< 8.0 nm`** requires **`GMX5X_NB=i16`**.
  - **`48–56`-SM cards (`RTX 4000 SFF Ada`, `RTX A4500`):** Every box with shortest height **`< 10.0 nm`** requires **`GMX5X_NB=i16`**.
  - **Swarm-CG Policy:** All three Swarm-CG boxes (`5.5, 5.8, 5.9 nm`) lie below the `8.0 nm` SHD-brick floor, and `RC4` with `GMX5X_NB=i16` has no full fit behind it yet. Therefore **Swarm-CG fits stay on sealed `V77` (`kit_v3`) / sealed `V73` production until `CG-V79`**, and **no Swarm-CG speedup is claimed for `V78`**.
  - All production bulk and membrane boxes (`>= 10–29 nm`) sit at or above this floor and run SHD bricks natively.

---

## 7. Certified Production Runtime Rules, Known Limits & Disclosures

### Certified `CG-V78 RC4` Runtime Invocation
```bash
# Single-SHA container (verified 4/4 sites):
#   gmx5x_v78_rc4_55ac5f27_sm70-90.sif  SHA-256 = 59f7d948c943661c16c88e31d5c1342177d39b8baf5f0f48c701988ba14f7dbf
# Always run with CUDA_DISABLE_PTX_JIT=1.
# Leave GMX5X_SHD_EXTRA_BRICKS unset on every card (V77 brick tables cf947378 / 29977acd do NOT apply).
#   If a run ever stops with list flag 0x1 or 0x2, continue from the last checkpoint with:
#     --env GMX5X_SHD_EXTRA_BRICKS=1   (apptainer --cleanenv silently drops exported vars!)
#   and verify the log line "GMX5X_NB SHD bricks" ends with "GMX5X_SHD_EXTRA_BRICKS=1".
# Leave GMX5X_PRUNE unset (V78 selects list intervals automatically; manual GMX5X_PRUNE on dense boxes is NOT certified).
# Leave GMX5X_EWALD_TIER unset for normal runs (auto direct/SPME).
# Tiny cubic boxes: pass --env GMX5X_NB=i16 for shortest box height < 8.0 nm (76-132 SMs) or < 10.0 nm (48-56 SMs) at inner radius 1.29 nm (+2.7 nm per +1 nm larger inner radius). Swarm-CG fits stay on V77 (kit_v3) until CG-V79.
```

### Mandatory Known Limits & Non-Covered Disclosures
1. **High-Charge Single-Aggregate Limit (`0x80000`, shared with `V77`):** Charged boxes with PME: if about `4,000` or more charges gather in one aggregate, a list of the charge kernel can fill up (`4,095` entries, periodic images count too, or per-charge partner room `k.room = 2,880` at `5,700` charges). The run then stops fail-closed with exit code `83` and flag `0x80000` (`charge_brick_lists_full`) before writing wrong numbers, and can continue from its last checkpoint (which re-plans on the current frame). `GMX5X_SHD_EXTRA_BRICKS` does not change these lists. `V77` has the exact same limit. **Not covered:** more than about `4,000` charges gathered in one aggregate (`GMX5X_EWALD_TIER=direct` passes `558/558` forces on RTX 4080 at `5,700` charges; RTX 4080 drift row running separately, other five cards not tested above `2,312` charges).
2. **Tiny Cubic Boxes & Swarm-CG (`0x400000`):** Shortest box height `< 8.0 nm` (`76–132` SMs) or `< 10.0 nm` (`48–56` SMs) at inner radius `1.29 nm` (`+2.7 nm` per `+1 nm` larger inner radius) requires `GMX5X_NB=i16`. Swarm-CG fits (`5.5–5.9 nm`) stay on sealed `V77` (`kit_v3`) until `CG-V79`; no Swarm-CG speedup is claimed for `V78` (see Section 6).
3. **Repeatability Exception (`mem139_chol`):** Membranes with cholesterol are not bit-for-bit repeatable across runs (same as `V76.1b` and `V77`, due to thread-order velocity summation at output steps; forces are exact and all checks pass).
4. **Additional Transparent Disclosures:**
   - `RTX A4500` `hole_477` nominal `1.18%` left-out coverage (`799/799` exact via `leftout.py`, PASS by `10:01` rule, FAIL retained in record).
   - Check A Swarm-CG runs (`31`/card) execute `V74` kernels; two `W1` runs emit the known non-fatal warning `0x40000`.
   - `110`-bead planted-error self-test: `7/8` rejected; `0.02 kJ/mol/nm` on one bead at last step lies below the FP32 allowance (`min 0.037`, `median 0.16`).
   - `GMX5X_PRUNE` on dense boxes is not certified for `V78`.
   - Rare stops in multi-hundred-nanosecond production runs are bounded by host modeling (`< 0.001` full lists per `500 ns` across tested dense layouts) rather than exhaustively simulated across every topology.
   - `6` qualified cards span `5` CUDA architectures (`sm_70, sm_80, sm_86, sm_89, sm_90`); Stock reference is `2028.0-dev` (not `2026.4`).
