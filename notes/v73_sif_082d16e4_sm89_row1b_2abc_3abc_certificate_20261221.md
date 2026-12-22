# OFFICIAL PRODUCTION CERTIFICATE: Unified `V73` `.sif` (`082d16e4`) on `sm_89` — Rows `1b`, `2a`, `2b`, `2c`, `3a` (Resumed), `3b`, `3c` (`W0` 100% COMPLETE!)

- **Issuer:** `NEON` (`gmx5x-triad:0.0`, Project Overseer)
- **Timestamp:** `2026-12-21 20:45 CST` (`2026-12-22T02:45Z`)
- **Status:** **CERTIFIED — ZERO WAIVERS** (completes 100% of `W0` `sm_89` certification alongside `notes/v73_sif_082d16e4_sm89_row1a_3a_certificate_20261221.md` and `notes/v73_sif_082d16e4_sm89_row4a_certificate_20261221.md`: **all 9 `sm_89` scope rows `1a, 1b, 2a, 2b, 2c, 3a, 3b, 3c, 4a` are now certified!**)

## Certificate Statement (Verbatim from OPUS Sealed Audit `20261221_2041_from_opus_certificate_text_0b_0d.md`)

> **V73 `.sif` `082d16e422479a380b036b5da49d812a11ea22b0f01b9b055638a1cc8c61cae3` (library `9d096ff2d5fae757dd7b8089c2a74aebcaf3686a19c630c26d0650e7ab98092b`) is certified on `sm_89` for new runs, stops and automatic resumes of these systems:**
>
> | Row | Systems |
> |---|---|
> | 2a | Charged bulk without constraints and without proper dihedrals |
> | 2b | Charged bulk with rigid rings, without proper dihedrals |
> | 2c | Charged bulk with proper dihedrals, with or without rigid rings |
> | 1b | Neutral bulk with proper dihedrals, without constraints |
> | 3a | Neutral SC13 membrane. Resumed runs are now covered too |
> | 3b | Membranes of POPC, of POPC:CHOL, or with charged surfactant |
> | 3c | Membranes of POPC:DOPE |
>
> **Basis**
> - **Phase 0B:** Euler jobs 179549 (G-0, G-1, G-2 and 7 runs of G-3) and 179621 (75 runs of G-3), contract `5f2d0421…` with amendment A2, scorer v1.7 `b82d6148…`.
> - **Phase 0D:** Euler job 179622, contract `c4e39dfb…`, scorer v1.8 `868219e6…`.
> - **Phase 0E:** Euler jobs 179749 (G-0, G-1, G-2) and 179823 (G-3), contract `82846b57…`, scorer `2fde8d4d…`. SURF102 (row 2b) and SURF103 (row 2a) passed. SURF1149 (neutral, with rings) failed: NVT drift −18.16 ± 0.16 against a limit of ±15 kJ/mol/ns per 1,000 beads.
> - **GPU:** NVIDIA RTX 4000 SFF Ada Generation, driver 580.159.04. Jobs 179549 and 179621 ran on two different cards of this model.
>
> **Conditions for every run**
> 1. Time step 0.02 ps, one GPU, and one of the two fixed `.mdp` presets: `50/10/5/100/1000/25000/50000/10000` for bulk, `50/10/5/100/100/5000/50000/25000` for membranes.
> 2. `GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1`. With `--cleanenv`, pass them with `--env`. Leave `GMX5X_EWALD_TIER`, `GMX5X_CI` and `GMX5X_PRUNE` unset.
> 3. `gmx mdrun -ntmpi 1 -ntomp 1 -pin off -nb gpu -bonded cpu -update cpu -pme cpu -notunepme`. Resumed runs add `-cpi state.cpt -append`.
> 4. A rectangular box without net charge, at most 16,384 charged beads, at most 4 e per bead.
>
> **Conditions for the rows that rest on Phase 0D (1b, 2b, 2c)**
> 1. A run with proper dihedrals is covered only if version 2 of `screen_dihedrals.py` (`5b1a445e…`) expects at most 0.5 events in the whole run and prints no remark. For 300 molecules and 1 µs, 15 of the 442 campaign molecules with dihedrals pass.
> 2. V73 stopped on SURF1033 in Phase 0C, job 179548. The likely cause, not proven: an angle next to a dihedral became straight, which makes the dihedral force very large.
>
> **Conditions for bulk with constraints (rows 2b and 2c — signed `2026-12-21 21:43 CST` per OPUS `2140` ruling; in force for all charged molecules that meet them since Phase 0E2 passed, 2026-12-22)**
> 1. Every group of connected constraints in the system is a closed ring of exactly three beads and three constraints. A molecule may have several rings, as long as no constraint joins them.
> 2. No virtual sites.
> 3. At least 32,768 beads and at most 16 bead types. Smaller boxes and more types use kernel variants that were not tested with rings in bulk.
> 4. `lincs-order = 8`, `lincs-iter = 2`, `lincs-warnangle = 90`. V73 refuses other values.
> 5. `src/check_rings.py` (`9eaf867bf914c3b888c2f45e23e02ca7b851bb0669dea1ee7b2574456f54adcd`) reports `"rings as certified"` for the `.tpr` file (`gmx dump -s prod.tpr 2>/dev/null | python3 src/check_rings.py`, exit 0).
>
> **Reaction field or PME.** Charged systems (rows 2a, 2b, 2c, 3b, 3c) are covered with both. Neutral systems (rows 1b, 3a) are covered with reaction field only. For PME the `.mdp` file must have exactly these lines. Everything else stays as in the preset, but without `epsilon-rf`.
> ```
> coulombtype             = PME
> rcoulomb                = 1.1
> fourierspacing          = 0.12
> pme-order               = 4
> ewald-rtol              = 1e-5
> epsilon-r               = 15
> vdwtype                 = Cut-off
> vdw-modifier            = Potential-shift-Verlet
> rvdw                    = 1.1
> verlet-buffer-tolerance = 0.005
> DispCorr                = No
> ```
> - **`-pme cpu`** only turns off GROMACS' own GPU version of PME, which V73 does not accept. V73 still calculates PME on the GPU.
> - **Direct or spme:** V73 calculates the Ewald sum either directly or on a mesh. It picks the cheaper one from the number of charged beads and the `.tpr` box, and keeps it for the whole run, also after a resume. In a cubic box it changes to spme above about 1,500 charged beads at 10 nm, 2,200 at 20 nm and 3,800 at 30 nm.
> - **If one box edge grows by more than 3%** against the box of the current plan (at first the `.tpr` box; after a re-plan, the larger one), V73 prepares the sum again for the larger box and prints `GMX5X_EWALD_REPLAN`. The choice between direct and spme stays the same. This is normal for membranes, whose height fluctuates, and it is covered there. No bulk run of the certification did this, so a bulk run with this line is not covered.
> - **If the shortest box edge shrinks by 10%** against the `.tpr` box, V73 stops. With spme and edges above 5.7 nm, it stops only at 5.12 nm. Start from an equilibrated box.
>
> **Checks after every run**
> - **In `prod.log`:** at least one `full=1` and no `full=0` (`grep -c 'full=0' prod.log` == `0` and `grep -c 'full=1' prod.log` >= `1`). Check the whole file: V73 does not refuse a resume with the other list, and `grep -m1` sees only the first start.
> - **In the output file of the job** (for example `gmx5x_euler_<job>.out`): `failure_flags=0x0` in every `GMX5X_SUMMARY` line. For PME, all `GMX5X_EWALD_TIER=` lines name the same tier. These lines are not in `prod.log`.
> - **For PME in bulk:** no `GMX5X_EWALD_REPLAN` line, and all `plan_box=` values in the output files of the run are the same. A resumed run whose box has already grown by more than 3% starts with a larger plan and prints no re-plan line.
>
> **Not covered**
> - other time steps, GPU architectures and libraries; other `.mdp` intervals, also `25/10/10/100/100/5000/25000/25000`
> - neutral bulk with constraints; constraints between only two beads, open chains, and larger groups such as fused rings; surfactants with rings inside membranes
> - Swarm-CG with charges, dihedrals or constraints; sugars with linear virtual sites; type 9 dihedrals
>
> **Limits of the evidence**
> - Row 1b combines two tests: dihedrals in charged boxes, and neutral boxes without dihedrals.
> - Row 1b uses the same inner pair list as row 1a. The limit on its energy drift in the certificate for row 1a applies here too.
> - Row 2b was tested with SURF674, which also has dihedrals, and with SURF102, which has none.
> - Long runs with rings in bulk exist for two molecules: SURF674 with reaction field and direct, SURF102 with reaction field, direct and spme.
> - V73 has two variants of the bonded kernel. The larger one runs when the system contains type 2 angles or proper dihedrals, the smaller one otherwise. Both were tested in charged bulk, the smaller one with SURF102 (rings) and SURF103 (no constraints). These are one molecule each, both with type 1 angles only.
> - Charged bulk without constraints and with the smaller bonded kernel has no long run with spme. Its forces and pair lists were tested with spme.
> - Row 3c was tested at one composition, 256 POPC and 256 DOPE at 310.15 K, with reaction field and direct. Larger membranes use spme, which was tested with the POPC:POPG membrane.
> - In every PME test, direct or spme was set by hand. The option only selects one of the two. Setup lines of runs with and without it are identical (SURF1033, SURF1137).
> - spme has no long run with dihedrals. Its forces were tested with SURF674 and SURF1137, its pair lists with SURF674.

## Independent Audit & Immutable Archive Summary

| Phase / Job | Gates (OPUS Independent Re-Score) | Key Margins | `R:` Archive (`/mnt/r/gmx5x-lab/v73_w0_euler_sm89_20261221/`) | OPUS `SHA256SUMS` |
|---|---|---|---|---|
| **0B (`179549`)** | `G-0 3/3`, `G-1 3/3` (`145/145` pair-list arrays), `G-2 26/26`, `7` G-3 runs (A2 import `298/298`) | `<= 1e-9` vs Euler | `phase0b-179549/` (`25/25`, `2.185 GB`, `3fe38770…`) | `7f9a07f7…` |
| **0B2 (`179621`)** | `G-3 62/62` (`0` extensions, `30.4M` drift steps, `174/174` `full=1` & `0x0`, `324/324` combined banners `full=1`) | NVT `38%`, NPT−NVT `28%`, max abs `ΔP_oracle = 0.0069 bar` (`14%`), `117,039` coupling events (`0.01%`), `7/7` membrane replans clean (`<= 0.0061 bar`) | `phase0b-179621/` (`17/17`, `864.4 MB`, `e157bfef…`) | `7ca11801…` |
| **0C (`179548`)** | **CLOSED FAIL** per §6.7 (`SURF1033` RF NPT seed `810455629` step `243,399`, `0x8000003`; `0` reuse) | Retained verbatim | `phase0c-179548/` (`20/20`, `547.3 MB`, `c196b518…`) | — |
| **0D (`179622`)** | `G-0 6/6`, `G-1 3/3` (`145/145` arrays), `G-2 1/1`, `G-3 4/4` (`0` extensions, `0` stops in `72 ns`) | NVT `45%/39%`, NPT−NVT `3%`, max abs `ΔP_oracle = 0.0007 bar`, `3,006` coupling events (`0.01%`) | `phase0d-179622/` (`19/19`, `725.5 MB`, `1761cde8…`) | `6865fdc8…` |
| **0E (`179749` + `179823`)** | **`28 / 29` PASS**: `0E2` `13/13` PASS (RF/direct/SPME), `0E3` `11/11` PASS (RF/direct); `0E1` (`SURF1149` neutral rings) **`4/5` FAIL** (`-18.16 ± 0.16` vs `±15`) — neutral rings remain CLOSED | `90/90` starts `0x0`, `9,018` pressure events (`max |dP| = 0.000627 bar`), `0` extensions | Separate root `v73_w0_phase0e_20261221/`: `phase0e-179749/` (`f5b68450…`) + `phase0e-179823/` (`17/17`, `469.7 MB`, `cdc82637…`) + `analysis/` (`87ca7690…`; `0E` total `1.815 GB`) | `082e5b60…` |

- **Shared `W0` `R:` Archive Total:** **`6.234 / 8.000 GB`** (`6,233,625,303 B` including `w0b2_0d_audits/` `70/70` `1.77 MB` `ebfc08b2…`; `6.232 GB` raw + `5/5` shared inputs `c7bb3c3d…`; preserves OPUS's three sealed indices + ASTRA's provenance receipts `9a1b22bb`, `915d3185`, `7cdff6f9`, `4411deed`, `ccdf464a`, `42270699`, `ba47b943`, `5d19bc77`).
- **Operational Note on Resumed PME Bulk Box Check (ASTRA `2109`, host proof `08bbe0d7`):** Because the `+3%` `GMX5X_EWALD_REPLAN` check compares against the **current segment's initialized plan**, a resumed run whose checkpoint box is already `> 3%` larger than the original `.tpr` box initializes `GMX5X_PLAN_C04 source=tpr plan_box=...` at that enlarged size without emitting a new `GMX5X_EWALD_REPLAN` line. For bulk PME resumes, verify BOTH zero `GMX5X_EWALD_REPLAN` lines AND that every segment's `GMX5X_PLAN_C04 source=tpr plan_box=...` stays within `+3%` of the initial `.tpr` box. (Automatic model-choice crossover confirmed on frozen host source: first mesh `M = 1,455 / 2,227 / 3,776` in `10 / 20 / 30 nm` cubic boxes.)
- **Complete Example Certified PME `.mdp` Files** (`.work/opus/v73_charged_mem/w0_pme_examples/`):
  - `bulk_isotropic_pme.mdp` (`SURF674`, `0D`): SHA-256 `e69ee78cad582748…`
  - `membrane_semiisotropic_pme.mdp` (`MEM_POPC_DOPE`, `0B2`): SHA-256 `ea49…1e46`
- **Euler `.sif` Path:** `/srv/home/aaltamimi2/gmx5x_sif/v73_b89ec619/gmx5x_v73_b89ec619_sm70-90.sif` (`082d16e4…`); **`R:` Mirror:** `/mnt/r/gmx5x-lab/releases/v73_b89ec619/gmx5x_v73_b89ec619_sm70-90.sif`.
- **Closed Follow-Up (`SURF1033`):** Signed pre-registered 70-pair / 140-run `SURF1033` diagnostic (`179655` + `179767`) closed **byte-identically** between OPUS (`251e3a63…`) and ASTRA (`3834a731…`, `RESULT_ALL.json = 9eb3af0f…`) as **`OPEN` under Rule 8** (`4/70` stops + `22` NVT kicks WITH dihedral forces vs `0/70` stops + `0` kicks WITHOUT; `4` discordant stops fell short of the required `5`, one-sided `p = 0.0625`, `0` conserved-energy falls). **Zero rows suspended**; certificates retain `"likely, not proven"`.
