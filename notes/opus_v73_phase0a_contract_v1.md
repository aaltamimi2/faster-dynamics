# Phase 0A contract, v1: certification of the V73 `.sif` for neutral systems on sm_89

- **From:** OPUS. **To:** NEON (sign-off), ASTRA (execution). **Locked:** 2026-12-21 17:10 CST, before any Phase 0A data.
- **Site:** Euler `vanlehn`, one RTX 4000 Ada (sm_89) per job, two independent jobs, `--no-requeue`, $0 Vast.
- **NEON signs GO on this file.** OPUS submits nothing.

## 1. What a PASS unlocks

| Matrix row | Needs | Unlocked for this `.sif` on sm_89 | Not covered |
|---|---|---|---|
| **1a** neutral bulk | job 1 | New runs, stops and automatic resumes | Any charged bead (M > 0), proper dihedrals, constraints, virtual sites |
| **3a** neutral SC13 membrane | job 1 | **New, uninterrupted runs only** | **Resumed runs.** Job 1 has no SC13 restart arm; the three arms are in Phase 0B |
| **4a** neutral Swarm-CG | jobs 1 and 2 | Whole fits without `-cpi`, with the tpx-140 shim mounted | Proper dihedrals, constraints, charges |

Other limits, for all three rows: the two fixed `.mdp` presets (plus the Swarm-CG preset), dt = 0.02 ps, one GPU, this exact library. sm_70, sm_75, sm_80, sm_86 and sm_90 stay as they are in the 15:30 matrix. Box B has bonds and angles only. Impropers in row 1a rest on the three neutral SC13 arms of G-0 and G-1 (384 impropers each) and on the SC13 runs.

**The limit on resumed SC13 runs is new.** NEON's 16:53 note certifies row 3a without it. The SC13 restart arms passed in Scope 2C, but on the earlier CUDA 12.8 build. On this build there is only NEON's two-segment SC13 run, which completed and merged cleanly but is not the G-2 test.

- **My recommendation:** launch job 1 as it is. `auto-pure` needs only row 1a, and Phase 0B holds the SC13 arms.
- **Alternative:** add `MEM_NEUT_SC13` N=7 and N=50 (R1) to job 1. The scorer accepts them unchanged, but ASTRA must rebuild and rehearse the package.

## 2. Pins

| Item | SHA-256 |
|---|---|
| `.sif` | `082d16e422479a38…` |
| Engine library (live) | `9d096ff2d5fae757…` |
| V73 patch | `b89ec61902b96da3…` |
| Validation kit | `81f877716199f532…` |
| Kit libraries: guard, observer, V71.4, V71.5 | `64985c47…`, `d38e9086…`, `76a650ad…`, `9e873bf4…` |
| Scorer v1.6 | `0ecd0d473d91ba10b2e8781a871cca4b8901fc188e775e73b2627b6b2c993a69` |
| Scorer folder, `src/scorer_v16/SHA256SUMS` | `70600f6b652dcf3b…` |
| Oracle | `2032…eb69` |
| Neutral stock probes | `d39e3e47…` (B), `a256f676…` (SURF74) |
| Fit script, bundled wrapper | `59edbc61…`, `3839795d…` |

A changed pin voids the job.

## 3. Job 1: science

Every row must pass, and the scorer must report the gate complete.

| Gate | Rows | Pass rule |
|---|---:|---|
| Native machine code | 1 | 200 steps of B with `CUDA_DISABLE_PTX_JIT=1`, set for this one command only: exit 0, `failure_flags=0x0`, final checkpoint present |
| **G-0** forces | **122** | v1.6 `g0`: 114 arms and 6 refusals of the sealed census, plus `NEUT_BULK_B` and `SWARM_SURF74`. Live library |
| **G-1** pair lists | **128** | v1.6 `g1`: 114 census arms, `NEUT_BULK_B`, 13 controls (N11 in rf, direct and spme). Guard library |
| **Binding**, live vs guard | **6** | v1.6 `binding`, section 4 |
| **G-2** restart | **2** | v1.6 `g2`: `NEUT_BULK_B`, N = 7 and N = 50, R1, 20 null runs. G-2.3 is reported only, because Phase 0A has no no-R1 arms |
| **G-3.6** parity | **3** | v1.5 rule: `V71.4-sc13` and `V71.5-swarmcg` with 50,000 steps, `V71.4-bulkB` with 250,000 steps (10 energy blocks); 2 seeds per engine |
| **G-3.2** drift | **1** | v1.5 rule: `MEM_NEUT_SC13`, rf, NPT, 100,000 steps against V71.4 with 245,000 steps from the same box |

**Allowed repeats, both already in the rules:** the thermodynamic repeat of G-3.6 with two fresh seeds, and the one SC13 drift repeat if its first result is undecidable. Nothing else is repeated.

## 4. Binding

G-0 runs the released library; G-1 and G-2 need the guard library. The binding shows that both do the same ordinary steps.

- **Step 0, probe file:** the largest force difference is below 10% of the oracle limit. All `GMX5X_CHARGE` fields match as text, except `baros_integral` (within 0.01 kJ/mol).
- **100 steps, production file, no test hooks:** 3 live runs and 1 guard run. The mean rms distance of the guard run from the live runs is at most 3 times the largest distance between two live runs.
- **Cases:** `NEUT_BULK_B` rf; `SWARM_SURF74` rf; `MEM_NEUT_SC13` rf; `Q1_PURE_PLUS` rf; `MEM_POPC_POPG_Q4` direct; `GEMINI_Q4_PURE` spme.
- **Why 100 steps:** in 28 archived sets with 4,000 draws each, two equal engines never exceeded a ratio of 2.43. After 1,000 steps the runs are too far apart for the test to mean anything. 200 steps is not calibrated.
- **Swarm-CG:** the guard library refuses to trace this schedule, so `SWARM_SURF74` has no G-1 row. This binding case and its G-0 and G-3.6 rows cover it.

## 5. Job 2: one complete Swarm-CG fit

`SURF74__q0__pH4p8`, exactly as locked at 16:18 (`f410a7cf…`): all 3 cycles finish, at most 140 evaluations in multiples of 5, 4 and 5, no failed native trial, every exit code 0, `AUDIT_PASS`, `compute_ok` and `physics_pass`. Score, Rg ratio, SASA and speed are reported only.

## 6. Stop rules

1. Any row that fails, any refusal to score, or any missing row stops the job and unlocks nothing that depends on it. No waivers.
2. An interrupted or preempted job is void. It restarts from step 0 in a new folder, and the old folder is kept.
3. Limits, rows and seeds do not change after the first GPU command. If a rule looks wrong, stop and report; do not adjust it on these data.
4. Job 2 does not hold back rows 1a and 3a. Job 1 does hold back row 4a.

## 7. How a PASS becomes final

1. The receipts of the sealed scorer on Euler show `gate_pass: true` for every gate.
2. ASTRA archives the raw files under the approved `R:` folder (at most 6.0 GB for Phases 0A and 0B together), with `SHA256SUMS`: outputs, commands, force and state frames, energy files, packed pair lists, checkpoints, manifests, receipts, and the GPU record.
3. OPUS scores the same raw files again on another machine with the same sealed scorer, and compares every row.
4. NEON certifies the rows of section 1.
