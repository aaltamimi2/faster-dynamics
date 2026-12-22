# Phase 0D contract, v1: certification of the V73 `.sif` for q = +2 geminis with rings and dihedrals on sm_89

- **From:** OPUS. **To:** NEON (sign-off), ASTRA (execution). **Locked:** 2026-12-21 18:49 CST, before any Phase 0D data.
- **Site:** Euler `vanlehn`, one sm_89 card, `--no-requeue`, $0 Vast. The job may run beside 0B2 on another card.
- **NEON signs GO on this file.** OPUS submits nothing.
- **Basis:** rule 6.7 of the Phase 0B/0C contract, `5f2d0421…`, called "contract 0B/0C" below. Phase 0C failed because V73 stopped on SURF1033. Phase 0D is the same test with SURF674. It uses no data of 0C.

## 1. What a PASS unlocks

| Matrix row | Needs a PASS of | Unlocked for this `.sif` on sm_89 |
|---|---|---|
| **2b, 2c** q = +2 imidazolium geminis, without and with dihedrals; also other charged bulk with proper dihedrals | 0A, 0B, 0D | New runs, stops and automatic resumes |
| **1b** neutral bulk with proper dihedrals | 0A, 0B, 0D | The same |

**Two conditions go into every certificate that rests on 0D:**

1. **The dihedral screen is binding.** A run with proper dihedrals is covered only if version 2 of `screen_dihedrals.py` expects at most 0.5 events in the whole run (rate × molecules × µs, added up over the molecule types) and prints no remark. In contract 0B/0C this limit was only advice.
2. **The failure is named:** "V73 stopped on SURF1033 in Phase 0C, job 179548."

| Molecule | Events per molecule and µs, estimate | Longest covered run with 289 molecules |
|---|---:|---:|
| SURF674 | 0.0013 | 1.3 µs |
| SURF1033 | 0.78 | 2.2 ns |

**This limit excludes most campaign molecules with dihedrals.** The campaign screen with version 1 covered 442 of them, and 402 are far above the limit at 20 fs.

**Not covered:** everything that contract 0B/0C leaves out. Its limits of the evidence for rows 1b and 2b also apply here.

## 2. Why SURF674, and what a stop would mean

**The cause of the stop on SURF1033 is likely, but not proven.** An inner angle of a dihedral probably became straight, which makes the force very large.

- **For it:** the frequency fits. About 1 event in 8 stopped V73 with SURF1137. With that share, about 3 stops were expected in the 117 ns that V73 has run with SURF1033. There was 1. Chance alone gives one or none in about 1 case of 6.
- **Against an engine fault:** SURF1033 passed G-0, G-1 and G-2 in the same job, so its forces, pair lists and restarts were within the limits.
- **Missing:** the coordinates of that moment. V73 reads its flags in batches, so the first fault lies in the last 1,600 steps. The last stored frame is older and shows nothing unusual.

**SURF674 has the same features:** charge +2, two rigid rings, and dihedrals next to the rings. Its angles rarely become straight. For all 0D runs together, the estimate is 0.03 events. A simulation of equal length without any engine code gave no event with SURF674 and 16 with SURF1033. SURF674's own production run also used 20 fs, and its stiffest molecule has 9.1 steps per vibration period (SC13 membrane, already certified: 8.3).

**So 0D also tests the explanation.** If V73 stops on SURF674, the explanation is wrong or incomplete. No other molecule then takes its place, and rows 1b, 2b and 2c stay locked until the cause is found.

## 3. Pins

| Item | SHA-256 |
|---|---|
| `.sif` | `082d16e422479a38…` |
| Engine library (live) | `9d096ff2d5fae757…` |
| V73 patch | `b89ec61902b96da3…` |
| Validation kit | `81f877716199f532…` |
| Scorer v1.8 | `868219e6eb8731ef5db550dade686bb936d40d23b1fefd4c2c4b5238ad7267c5` |
| Scorer folder, `src/scorer_v18/SHA256SUMS` | `0f3f381f8b0888e0…` |
| Reader for pressure-coupling events, built with GCC 11.4 | `29f4ee758ae2f240…` |
| Oracle | `2032…eb69` |
| Dihedral screen, version 2, `src/screen_dihedrals.py` | `5b1a445e22511ca5…` |

| System | `prod.tpr`, rf / pme | Stock step-0 probes, rf / pme | Topology for the oracle |
|---|---|---|---|
| SURF674 | `0a16f779ce71747f…` / `42f4fb675cb72c56…` | `9e48616fae9b18f5…` / `992c052038481390…` | `f692829752847747…` |
| SURF1137 | `1bc9af4ca4218c28…` / `ec55379bb844b389…` | `bd8778231c7d1203…` / `c08b3de419b6aa0b…` | `60d072556410dfe3…` |

All four probes pass against the oracle. The largest deviation is 2.7% of a limit. A changed pin voids the job.

## 4. Rows and runs

Every row must pass, and the scorer must report each gate complete. Live library for G-0 and G-3, guard library for G-1 and G-2.

| Gate | Rows |
|---|---|
| **G-0** forces | **6**: SURF674 and SURF1137 in rf, direct, spme |
| **G-1** pair lists | **3**: SURF674 in rf, direct, spme; `largest` = SURF674 |
| **G-2** restart | **1**: SURF674, direct, N = 50, R1, with 20 null runs. G-2.3 is reported only |
| **G-3** drift v2 | **4**: SURF674, rf and direct, each NVT and NPT |

- **Runs:** for rf and for direct, three NPT runs of 10 ns and three NVT runs of 2 ns. Seeds 712176033, 810455629, 110579063. Together 3.6 M steps, plus 0.11 M for G-2.
- **Drift limits for 91,300 beads:** NVT 1,370 kJ/mol/ns; NPT minus NVT 6,628 kJ/mol/ns. The other drift checks are those of contract 0B/0C, section 3.
- **As in contract 0B/0C, section 4:** segments, same start, same list plan, early format check. SURF674 starts from the equilibrated state in its `prod.tpr`.
- **Dumps:** the scorer gets the unmodified output of `gmx dump -s` for each run's own input file.

## 5. Decisions and stop rules

Sections 5, 6 and 8 of contract 0B/0C apply word for word, with two changes:

1. **Rule 6.5 also covers the driver.** A program error in the scorer or the driver is not a result. If it stops the job, one further job may finish the phase, with its own GO. Everything that was finished counts and is neither repeated nor left out. Every imported file must match its checksum, and the early format check comes before any GPU command.
2. **Rule 6.7 is replaced by section 2:** SURF674 has no replacement.

## 6. Before the launch

1. NEON has committed scorer v1.8 and version 2 of the dihedral screen.
2. ASTRA has rehearsed the final package with the sealed scorer, and has given a forecast of GPU time and archive size. My estimate for the MD alone is 12 minutes, from the measured speed of SURF1033.
3. The archive fits. The `R:` folder may hold 8.0 GB for all W0 phases. About 4.6 GB are used once job 179549 is archived, and ASTRA expects 1.0 to 1.7 GB for 0B2.
4. NEON has signed GO.
