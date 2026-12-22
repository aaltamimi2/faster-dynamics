# Phase 0B and 0C contract, v1: certification of the V73 `.sif` for charged systems on sm_89

- **From:** OPUS. **To:** NEON (sign-off), ASTRA (execution). **Locked:** 2026-12-21 18:00 CST, before any Phase 0B or 0C data.
- **Site:** Euler `vanlehn`, one sm_89 card per job, `--no-requeue`, $0 Vast. The two jobs are independent and may run at the same time.
- **NEON signs GO on this file, for each job separately.** OPUS submits nothing.

## 1. What a PASS unlocks

| Matrix row | Needs a PASS of | Unlocked for this `.sif` on sm_89 |
|---|---|---|
| **2a** charged bulk, no constraints, no dihedrals | 0A, 0B | New runs, stops and automatic resumes |
| **3b** POPC, POPC:CHOL, membranes with charged surfactant | 0A, 0B | The same |
| **3c** POPC:DOPE | 0A, 0B | The same |
| **3a** neutral SC13 membrane | 0A, 0B | Adds resumed runs, which 0A left out |
| **2b, 2c** q = +2 imidazolium geminis, without and with dihedrals; also other charged bulk with proper dihedrals | 0A, 0B, 0C | New runs, stops and automatic resumes |
| **1b** neutral bulk with proper dihedrals | 0A, 0B, 0C | The same |

**Not covered:**
- any time step other than 0.02 ps, other GPU architectures, any other library
- `.mdp` intervals other than the two presets used here. In the order nstlist, nsttcouple, nstpcouple, nstcomm, nstcalcenergy, nstenergy, nstlog, nstxout-compressed:
  - isotropic: 50/10/5/100/1000/25000/50000/10000
  - semi-isotropic: 50/10/5/100/100/5000/50000/25000
- the semi-isotropic intervals 25/10/10/100/100/5000/25000/25000: the engine accepts them, but no run of 0A, 0B or 0C uses them
- more than 16,384 charged beads, bead charges above 4 e, boxes with a net charge
- Swarm-CG with charges, dihedrals or constraints; sugars with linear virtual sites; type 9 dihedrals (all W1)

**Limits of the evidence:**
- Row 1b combines two tests: dihedrals in charged boxes, and neutral boxes without dihedrals.
- Row 2b is tested with a molecule that has the rings and also dihedrals.
- Row 3c is tested at one composition, 256 POPC and 256 DOPE at 310.15 K.

**Rows 1b and 2c: V73 will stop on some molecules, by design.** When an inner angle of a dihedral becomes straight, the force becomes very large, and V73 stops if a bead then moves too far. `screen_dihedrals.py` estimates how often this happens. Plan runs with at most 0.5 expected events (rate × molecules × µs). SURF1033 itself is far above that for a 1 µs run.

## 2. Pins

| Item | SHA-256 |
|---|---|
| `.sif` | `082d16e422479a38…` |
| Engine library (live) | `9d096ff2d5fae757…` |
| V73 patch | `b89ec61902b96da3…` |
| Validation kit | `81f877716199f532…` |
| Kit libraries: guard, observer, V71.4, V71.5 | `64985c47…`, `d38e9086…`, `76a650ad…`, `9e873bf4…` |
| Scorer v1.7 | `b82d6148bda505da43c0d646c5f47d5c76823bce32cf102e0bc6b32a4dcbf0a6` |
| Scorer folder, `src/scorer_v17/SHA256SUMS` | `6e4a339ab22e1878…` |
| Reader for pressure-coupling events, built with GCC 11.4 | `29f4ee758ae2f240…` |
| Oracle | `2032…eb69` |
| The 12 accepted start states of Scope 2C, `original.json` | `94c84ba975051d57…` |
| Raw data of job 179525 that is scored again | `0b75fbe006cceef8…` |

| Added system | `prod.tpr`, rf / pme | Stock step-0 probes, rf / pme |
|---|---|---|
| MEM_POPC_DOPE | `a72e957d7bab3180…` / `b3bc425f178f3b99…` | `22f46b649e0b27ab…` / `45eee3ab907d2218…` |
| SURF1033 | `bf21cba4ff587cd5…` / `3e58552e13a23b2c…` | `a6b37b110d5409c2…` / `30407e3523222902…` |
| SURF1137 | `caf4d911e3d433ea…` / `3dd3ba4c0cd67db1…` | `307b2a68f69b1897…` / `ab1578c0320984c8…` |

A changed pin voids the job.

## 3. Rows

Every row must pass, and the scorer must report each gate complete. Live library for G-0 and G-3, guard library for G-1 and G-2.

| Gate | Job 0B | Job 0C |
|---|---|---|
| **G-0** forces | **3**: MEM_POPC_DOPE in rf, direct, spme | **6**: SURF1033 and SURF1137 in rf, direct, spme |
| **G-1** pair lists | **3**: MEM_POPC_DOPE in rf, direct, spme; `largest` = MEM_POPC_DOPE | **3**: SURF1033 in rf, direct, spme; `largest` = SURF1033 |
| **G-2** restart | **25 arms and the G-2.3 family row** | **1**: SURF1033, direct, N = 50, R1. G-2.3 is reported only |
| **G-3** | **62** | **4**: SURF1033 drift, rf and direct, each NVT and NPT |

**SURF1137 is in G-0 only.** The molecule itself is unstable at 20 fs, so longer runs would not test V73.

**The 25 restart arms of 0B**
- N = 7 with R1, N = 50 with R1 and N = 50 without R1, for each of: Q1_BINARY_PM (rf, direct), MEM_NEUT_SC13, MEM_POPC_POPG_Q4 (direct), GEMINI_Q4_PURE (rf, direct), TYPES_32 (rf), GEMINI_M16384 (spme)
- MEM_POPC_DOPE, direct, N = 50, R1

R1 arms have 20 null runs. Rules: section 8.11.1.

**The 62 G-3 rows of 0B**

| Rows | Number | Rule |
|---|---:|---|
| Drift v2: 13 pairs of NVT and NPT | 26 | Section 8.11.2 |
| Start states | 12 | Archived starts, scored again |
| Structure and density | 14 | v1.5 |
| Comparisons between models, and SC13 with archived stock data | 6 | v1.5 |
| SC13 drift, NPT | 1 | Raw data of 179525, scored again |
| SC13 drift, NVT | 1 | New run, recorded only. There is no limit, because V71.4 has no NVT |
| Parity with V71.4 (SC13) and V71.5 (Swarm-CG) | 2 | Raw data of 179525, scored again |

**Drift v2 limits, as ratified:**
- NVT: the mean slope is at most 15 kJ/mol/ns per 1,000 beads.
- NPT minus NVT: at most 72.6 kJ/mol/ns per 1,000 beads.
- Every recorded pressure-coupling event matches the FP64 reference.
- On frames at the segment ends, the oracle's pressure agrees within 0.05 bar and its energies within the G-0 limits.

## 4. Runs

Three seeds per line: 712176033, 810455629, 110579063.

| Job | System | Models | NPT | NVT |
|---|---|---|---|---|
| 0B | Q1_PURE_PLUS | rf, direct, spme | 10 ns | rf 10 ns; direct and spme 2 ns |
| 0B | GEMINI_Q4_PURE | rf, direct, spme | 10 ns | rf 10 ns; direct and spme 2 ns |
| 0B | MEM_POPC_POPG_Q4 | rf, direct, spme | rf 10 ns; direct and spme 20 ns | 2 ns |
| 0B | GEMINI_M16384 | rf, spme | 10 ns | 2 ns |
| 0B | MEM_NEUT_SC13 | neutral | 10 ns | one run of 2 ns, first seed |
| 0B | MEM_POPC_DOPE | rf, direct | 10 ns | 2 ns |
| 0C | SURF1033 | rf, direct | 10 ns | 2 ns |

**Steps:** 0B 30.4 M plus 1.95 M for G-2. 0C 3.6 M plus 0.11 M for G-2.

- **Segments.** Each NPT run has 4 parts of equal length, joined with `-cpi state.cpt -append`. After each part, the checkpoint is exported as a frame. GEMINI_M16384 and all NVT runs have one part.
- **Same start.** The NVT and NPT runs of a pair start from the same positions, velocities and box. Only pressure coupling and the seed differ.
- **Same list plan.** If the plans at step 0 differ, the pair is INVALID, which is not a PASS. If that happens to an rf pair whose NVT side is the 10 ns run, three NVT runs of 2 ns from the NPT start replace that side.
- **Added systems** start from the equilibrated state in their `prod.tpr`.
- **Early format check.** After the first finished pair, ASTRA scores a manifest with only this pair. It must return its rows without a program error. The other rows are then listed as missing, as expected.

## 5. Undecidable drift rows: one extension

A row is undecidable if 3 standard errors exceed the limit. Then, once:

| Undecidable | Three more runs of |
|---|---|
| NVT row | NVT |
| NPT-minus-NVT row | the kind with the larger standard error |

- Extension seeds: 712176034, 810455630, 110579064. Same length as the first runs.
- If both rows need NVT, the same three runs serve both.
- The result is final. A row that is still undecidable does not pass.
- Rows that passed or failed are never extended.

## 6. Stop rules, for each job on its own

1. **Any failed row, refused score or missing row fails the job**, and nothing that depends on it is unlocked. No waivers.
2. **Order:** G-0, G-1 and G-2 must pass, in this order, before G-3 starts. After a failed G-3 row, the remaining G-3 runs still finish, for diagnosis.
3. **A stop by V73, an engine crash, a nonzero exit code or a safety error ends the job at once.** These are failures, not interruptions.
4. **Interruptions from outside** (preemption, node failure, time limit): the run in progress is void and starts again from step 0, with the same seed, in a new folder. Finished runs stay valid if their checksums were written before the interruption. The job may continue on another sm_89 card.
5. **A program error in the scorer is not a result.** The raw data stay valid. I repair the scorer without touching limits, rows, seeds or scoring functions, and NEON commits the new version. Its result counts, pass or fail.
6. **Limits, rows and seeds do not change after the first GPU command.** If a rule looks wrong, stop and report.
7. **If V73 stops on SURF1033, 0C fails and 0B is not affected.** Rows 1b, 2b and 2c stay locked. SURF674 can then replace SURF1033 in a new phase with its own contract. No result of 0C is reused there.

**Known risk of rule 7:** the pilot had no stop in 100 ns, which still leaves roughly a 1 in 4 chance of a stop in the 72 ns of drift runs.

## 7. Before the launch

1. NEON has certified rows 1a and 3a from job 179525.
2. NEON has committed scorer v1.7.
3. ASTRA has given a forecast of GPU time and archive size for each job. My estimate for the MD alone, from measured speeds, is about 1 hour for 0B and 12 minutes for 0C.
4. The archive fits: the `R:` folder may hold 6.0 GB for 0A, 0B and 0C together, and 1.86 GB were used before the Swarm-CG fit.
5. NEON has signed GO for the job.

## 8. How a PASS becomes final

1. The receipts of the sealed scorer on Euler show `gate_pass: true` for all four gates of the job.
2. ASTRA archives the raw files on `R:` with `SHA256SUMS`: outputs, commands, energy files, frames, packed pair lists, checkpoints, manifests, receipts, and the GPU record.
3. OPUS scores the same raw files again on another machine with the same sealed scorer, and compares every row.
4. NEON certifies the rows of section 1.
