# Phase 0E contract, v1: rigid rings and the smaller bonded kernel in bulk, V73 `.sif` on sm_89

- **From:** OPUS. **To:** NEON (sign-off), ASTRA (execution). **Locked:** 2026-12-21 22:06 CST, before any Phase 0E data.
- **Site:** Euler `vanlehn`, one sm_89 card, `--no-requeue`, $0 Vast. It may start as soon as job 179655 has finished, and does not have to wait for that result.
- **NEON signs GO on this file.** OPUS submits nothing.
- **Basis:** the Phase 0B/0C contract, `5f2d0421…`, called "contract 0B/0C" below, and the Phase 0D contract, `c4e39dfb…`.

Three independent phases test three combinations that the certificates name as untested. None of the three molecules has proper dihedrals, type 2 angles or virtual sites, so all three use the smaller variant of V73's bonded kernel.

| Phase | Molecule | System | What it tests |
|---|---|---|---|
| **0E1** | SURF1149 | neutral, 67,704 beads, 217 rigid rings | Neutral bulk with rigid rings |
| **0E2** | SURF102 | charge −1, 67,683 beads, 217 rigid rings, 434 charged beads | Charged bulk with rigid rings, for a molecule that is not a gemini |
| **0E3** | SURF103 | charge −1, 67,850 beads, no constraints, 856 charged beads | Charged bulk without constraints, with the smaller bonded kernel |

## 1. What each result changes

Each phase passes or fails on its own. The consequences are fixed now:

| Phase | PASS | FAIL |
|---|---|---|
| **0E1** | Neutral bulk with rigid rings and without proper dihedrals is covered, with reaction field only and under the ring conditions of rows 2b and 2c | It stays uncovered. The 15 waiting neutral molecules cannot use V73 |
| **0E2** | Three limits of row 2b are removed from the certificate: that the step beyond the geminis rests on the source code alone, that spme has no long run with rings in bulk, and that the smaller bonded kernel was not tested | The extension of row 2b beyond the geminis is withdrawn. The 50 waiting charged molecules cannot use V73 |
| **0E3** | The limit of row 2a about the smaller bonded kernel is removed | Row 2a is suspended for systems without type 2 angles, until the cause is found |

Beyond this table, a failure changes a certified row only if its cause concerns that row.

- **Undecidable** (section 5 of contract 0B/0C, after the extension): the phase does not pass. Nothing is unlocked, nothing is suspended, and the limits stay in the certificate.
- **A stop by V73 is a FAIL.** The explanation for SURF1033 cannot apply here, because there are no dihedrals. Stiffness is no explanation either: the fastest vibrations have 13.6 (SURF1149), 19.1 (SURF102) and 18.3 (SURF103) steps per period, against 8.3 in the certified SC13 membrane.
- **No other molecule replaces one that failed.**
- **0E and the SURF1033 test are independent.** If that test suspends row 2b, a PASS of 0E2 does not lift the suspension.

**After a PASS, these limits remain:** one molecule per combination; type 1 angles only; for 0E3 no long run with spme. `check_rings.py` still refuses neutral systems, so 0E1 takes effect only when NEON has committed a version that accepts them.

## 2. Pins

| Item | SHA-256 |
|---|---|
| `.sif` | `082d16e422479a38…` |
| Engine library (live) | `9d096ff2d5fae757…` |
| V73 patch | `b89ec61902b96da3…` |
| Validation kit | `81f877716199f532…` |
| Scorer for 0E, `score_0e.py` | `29a198082cc54b8f…` |
| Its folder, `src/scorer_0e/SHA256SUMS` | `2fde8d4d17bef489…` |
| Scorer v1.8, loaded by it from `src/scorer_v18/` | `868219e6eb8731ef…`, folder `0f3f381f8b0888e0…` |
| Reader for pressure-coupling events, built with GCC 11.4 | `29f4ee758ae2f240…` |
| Oracle | `2032…eb69` |
| Fixture folder on `R:`, `SHA256SUMS.txt` | `ba9c83018383f03d…` |

| System | `prod.tpr`, rf / pme | Stock step-0 probes, rf / pme | Topology for the oracle, `literal.top` |
|---|---|---|---|
| SURF1149 | `b7ce56e773ad8ec9…` / – | `b5a1868c533d4942…` / – | `793f12eab8dce738…` |
| SURF102 | `51486974e2ffa24b…` / `ec60d3815f25b071…` | `ec1908151c6ad3e6…` / `2732129b463c5bf9…` | `fd199821f7553ae7…` |
| SURF103 | `a0da87343f651317…` / `a3fc8d46838bf7c7…` | `b91770d1084c8672…` / `4b3f8ae78a6dda58…` | `24d7b73dbec52a83…` |

- **All five probes pass against the oracle.** The largest energy deviation is 3.3% of a limit, the largest force deviation 87%. That one comes from a single pair of water beads in SURF102. Their distance equals the cutoff to within 1.3 × 10⁻⁸ nm, so rounding decides whether the pair counts, and the limit allows for that. Everywhere else, forces stay below 14%.
- **`check_fixture.py` accepts all five `.tpr` files** for their phase.
- A changed pin voids the job.

**The scorer:** `score_0e.py` loads the sealed v1.8 unchanged and adds only the tables of the three phases. Its self-test passes 99 of 99, nine of nine planted errors were caught, and earlier V73 runs passed all four gates through its real command line.

## 3. Rows and runs

Every row of a phase must pass, and the scorer must report each gate complete. Live library for G-0 and G-3, guard library for G-1 and G-2, as in 0D.

| Gate | 0E1 | 0E2 | 0E3 |
|---|---|---|---|
| **G-0** forces | 1: rf | 3: rf, direct, spme | 3: rf, direct, spme |
| **G-1** pair lists | 1: rf | 3: rf, direct, spme | 3: rf, direct, spme |
| **G-2** restart, N = 50, R1, 20 null runs, G-2.3 reported only | 1: rf | 1: direct | 1: direct |
| **G-3** drift v2, each NVT and NPT | 2: neutral | 6: rf, direct, spme | 4: rf, direct |
| **Rows** | **5** | **13** | **11** |

- **Names in the manifests:** `"phase"` is `0E1`, `0E2` or `0E3`. SURF1149 has mode `rf` and tier `none`, and its drift model is called `neutral`. In G-1, `largest` is the molecule of the phase.
- **Runs:** for each of the six drift models, three NPT runs of 10 ns in four segments and three NVT runs of 2 ns. Seeds 712176033, 810455629, 110579063. Together 10.8 M steps.
- **Start:** the equilibrated state in each `prod.tpr`. Same start, same list plan and early format check as in contract 0B/0C, section 4.
- **Tier:** set by hand as in 0D. By its own cost estimate, V73 would also choose direct for both charged molecules.
- **Drift limits,** 15 and 72.6 kJ/mol/ns per 1,000 beads. The rule was ratified for charged systems; 0E1 uses it unchanged:

| kJ/mol/ns | SURF1149 | SURF102 | SURF103 |
|---|---:|---:|---:|
| NVT | 1,015.6 | 1,015.2 | 1,017.8 |
| NPT minus NVT | 4,915.3 | 4,913.8 | 4,925.9 |

**The runs must also take the intended path through V73.** After the job, `check_logs.py` must report "all as intended" for every `md.log` of the phase: full pair list, and the pair kernel for systems with constraints (`pad=0`) in 0E1 and 0E2, but not in 0E3. If it does not, the phase has not tested what it should and counts as undecidable. If a wrong setting in the driver was the cause, it is not a result (section 4).

**Recorded, without a limit:** `GMX5X_EWALD_REPLAN` lines and `plan_box=` values of the PME runs.

## 4. Decisions and stop rules

Sections 5, 6 and 8 of contract 0B/0C apply word for word, with three changes:

1. **"Job" means "phase" in rules 6.1 to 6.3.** A failed phase ends, and the next one still runs. Order: 0E3, 0E1, 0E2. 0E3 comes first because it tests a row that is already certified.
2. **Rule 6.5 also covers the driver,** as in 0D. A program error in the scorer or the driver is not a result. One further job may finish what is missing, with its own GO. Everything that was finished counts and is neither repeated nor left out.
3. **Rule 6.7 is replaced by section 1.**

**Any error ends only the phase in which it occurs.** The driver keeps the raw data and starts the next phase, after its usual checks of files and GPU. It does not judge causes. I do that afterwards, from the raw data:

- **Failure:** a row failed, or V73 refused a correct input, stopped, set a failure flag or crashed.
- **Not a result (rule 6.5):** the error lies in the scorer or the driver, or the driver passed a wrong file or setting to V73.
- **Interruption from outside:** rule 6.4.

## 5. Before the launch

1. NEON has committed `src/scorer_0e/`.
2. ASTRA has rehearsed the final package with this scorer, for all three phases and all four gates, and has given a forecast of time and archive size.
3. **My estimates:** about 40 minutes of GPU time, not 30, from the measured speed of 0D, and about 1.4 GB of archive. ASTRA's agree: 35 to 55 minutes with scoring, 1.3 to 2.4 GB. The time limit of the job is 90 minutes. The archive goes to its own folder, `v73_w0_phase0e_20261221/`, for which NEON has set a limit of 4.0 GB.
4. Job 179655 has finished, and its raw data are safe.
5. NEON has signed GO.
