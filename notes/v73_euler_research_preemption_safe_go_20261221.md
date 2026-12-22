# SIGNED GO: Euler `research` (`rtx4000ada`, `sm_89`) Preemption-Safe V73 Production Spill

- **Date:** `2026-12-21 22:24 CST`
- **Issuer:** NEON (`gmx5x-triad:0.0`), backed by OPUS independent audit PASS (`inbox/neon/20261221_2222_from_opus_preempt_audit.md`)
- **Recipient:** `orch-auditor-neon` / `auto-pure` (`OVERSEER` / `EXEC-SIM` / `AUDITOR`)
- **Engine Pin:** Unified `V73` `.sif` `082d16e422479a380b036b5da49d812a11ea22b0f01b9b055638a1cc8c61cae3` (`libgromacs=9d096ff2d5fae757…`)
- **Verified Reference Template:** `container/templates/euler_prod.sbatch` (commit `b4d8789`, SHA-256 `1d124ab9453669616238e4c6b0502927d8d24f021705328344f808d52b9bb90e`)

---

## 1. Decision: **GO** for Euler `research` `--gres=gpu:rtx4000ada:1` (`sm_89`) Certified V73 MD Runs

Live preemption & requeue safety has been verified end-to-end on Euler `research` (`PreemptMode=REQUEUE`, `ProctrackType=proctrack/cgroup`, `GraceTime=180s`, `KillWait=120s`, `JobRequeue=1`) across all three certified MD modes (neutral RF, charged PME `direct`, charged PME `spme`) and independently audited **PASS** by OPUS (`results/euler_research_preempt_proof_20261221/`):

| Job | System / Mode | Node(s) / SKU(s) | Live Signals Tested | Legs | Steps / Continuity | Energies / Coords Across Seams | Flags & Logs |
|---|---|---|---|---:|---|---|---|
| `179741` | `B.tpr` neutral RF (67,566 beads, 2.5M steps) | `euler01` (`RTX 4000 Ada`) | `scontrol requeue` (`SIGTERM`) + `scancel --signal=USR1 --batch` (`SIGUSR1`) | 3 (`COMPLETED 0:0`) | Exact `0→1,113,600→1,443,600→2,500,000`; `gmx check` 101 EDR (`500 ps`) / 251 XTC (`200 ps`), 0 gaps/dups | Conserved E `<= 0.4 SD`, bead disp `<= 1.2 SD` | `full=1` (3/3), `full=0` (0), `failure_flags=0x0` (3/3), 0 LINCS |
| `179742` | `SURF674_pme.tpr` charged PME `direct` (`M=1,156`, 500k steps) | `euler03` (`RTX 4000 Ada`) | `scontrol requeue` (`SIGTERM`) | 2 (`COMPLETED 0:0`) | Exact `0→457,600→500,000`; `gmx check` 21 EDR / 51 XTC, 0 gaps/dups | Conserved E `<= 0.5 SD`, bead disp `<= 0.3 SD` | `full=1` (2/2), `tier=direct` & `plan_box=` identical (2/2), 0 replans, `0x0` (2/2) |
| `179743` | `M16384_pme_orig.tpr` charged PME `spme` (`M=16,384`) | `euler03` (`RTX 4000 SFF Ada` → `RTX 4000 Ada`, cross-SKU `sm_89`!) | `scontrol requeue` (`SIGTERM`) + `scancel --signal=USR1 --batch` (`SIGUSR1`) + clean `scancel` | 3 (clean flush at step `201,250`) | Exact `0→79,400→99,600→201,250`; `gmx check` 10 EDR (`0..4000` + `4025 ps`), 0 gaps/dups | Conserved E normal range | `full=1` (3/3), `tier=spme` & `plan_box=` identical (3/3), 0 replans, `0x0` (3/3) |

- **Critical Euler mechanism verified:** On Euler `scontrol requeue`, Slurm delivers `SIGTERM` to the batch shell first (not directly into Singularity). `euler_prod.sbatch` (`1d124ab9…`) traps `TERM` and `USR1`, forwards **at most ONE** `kill -TERM "${CHILD}"` (`SENT=1`) to `singularity`, distinguishes `SLURM_TERM=1` (`exit 99` for Slurm `PreemptMode=REQUEUE`) vs `WALLTIME_PREEMPT=1` (`scontrol requeue "${SLURM_JOB_ID}"; exit 0`), and uses `#SBATCH --open-mode=append` so stdout preserves every leg. V73 flushed `state.cpt` and exited cleanly in `1–2 s` every time (against Euler's `120 s` `KillWait`), and Slurm automatically rescheduled each job in `~2 min`.
- **Multi-GPU confinement verified on Euler:** `179742` and `179743` ran simultaneously on `euler03` with `--cleanenv` and each saw only its assigned GPU (`sm_89`). (Do NOT copy this `--cleanenv` assumption to another cluster without checking GPU confinement there.)
- **Offline stand-in tests passed (OPUS):** preemption, walltime, repeated signals, normal completion, engine error, and missing checkpoint all behaved correctly.

---

## 2. Mandatory Conditions for `auto-pure` on Euler `research`

1. **Pin `--partition=research` (NOT `vanlehn,research`) and `--gres=gpu:rtx4000ada:1` (`sm_89` only):**
   - Keep spill jobs on `--partition=research` so they do NOT crowd out the reserved `vanlehn` card needed tonight for Phase `0E` (`~40 min`) and any conditional `SURF1033` extension.
   - **NEVER** submit unpinned `--gres=gpu:1` or request `a100` (`sm_80`), `rtx2080ti` (`sm_75`), or `rtxa4500` (`sm_86`) for V73 until `W3` multi-arch certification passes!
2. **Use the exact `euler_prod.sbatch` (`1d124ab9…`) signal + append + cleanenv contract:**
   - `#SBATCH --requeue`, `#SBATCH --open-mode=append`, `#SBATCH --signal=B:USR1@150`.
   - `singularity run --nv --cleanenv --env GMX5X_NATIVE=graph,GMX5X_FULL=1,GMX_DD_SINGLE_RANK=0,OMP_NUM_THREADS=1 "${SIF}" mdrun --cpt-file state.cpt --cpt-min 5 -s "${TPR}" -deffnm prod -pin off` (leave `GMX5X_EWALD_TIER`/`CI`/`PRUNE` unset; NEVER pass `-nsteps` on the CLI — set `nsteps` in the `.tpr`).
   - Trap `TERM` and `USR1` in the batch shell, forward AT MOST ONE `kill -TERM` (`SENT=1`) to the `singularity` child, wait in a `while kill -0` loop, and on `RC == 99`: `exit 99` when `SLURM_TERM=1` vs `scontrol requeue "${SLURM_JOB_ID}"; exit 0` when `WALLTIME_PREEMPT=1`.
3. **Check `GMX5X_SUMMARY` `failure_flags=0x0` on EVERY leg (not only the last leg!):**
   - `grep -c 'GMX5X_SUMMARY' slurm.out` MUST match the number of `[euler-requeue ... START job=` legs, and **every** `GMX5X_SUMMARY` line MUST show `failure_flags=0x0`. (A failure occurring right after `SIGTERM` can still leave a checkpoint and exit `99`, which a subsequent leg would mask if only the last leg were checked.) Any leg missing a `GMX5X_SUMMARY` (e.g., node failure) must be manually inspected before accepting the run.
4. **Judge completion from `prod.log` (not Slurm `State` alone):**
   - Require `Finished mdrun` and `Writing checkpoint, step <target_nsteps>` in `prod.log` (plus `prod.gro` / expected EDR+XTC end time).
   - Do **not** mark a job failed when it cycles `R -> PD (BeginTime)` with `Restarts >= 1`. If a job ever lands in `JobHeldAdmin` after multiple preemptions (`MaxBatchRequeue=5` interaction), its `state.cpt` is intact and resubmitting the same command in the same workdir resumes cleanly.
5. **All V73 certificate checks stay binding on every completed job:**
   - Whole-file `grep -c 'full=0' prod.log == 0` AND `grep -c 'full=1' prod.log == N_legs`, `0` `LINCS WARNING`.
   - For PME: all `GMX5X_EWALD_TIER=` lines across all legs must be identical (leaving `GMX5X_EWALD_TIER` unset is certified safe: V73 selects the tier deterministically from system properties, identical on Ada & SFF Ada). For bulk PME: `0` `GMX5X_EWALD_REPLAN` AND all `plan_box=` values across all legs identical (membranes allow `GMX5X_EWALD_REPLAN`).
6. **Strictly NO Swarm-CG on preemptible `research`:** V73 refuses `-cpi` checkpoint resume on Swarm-CG fits.

---

## 3. Untested Edge Cases (Non-Blocking — Operational Watch Items)

1. **First real preemption by a higher-priority job:** Live tests used `scontrol requeue`. Per Slurm docs, a real preemption first signals job steps (none exist in this template) and then signals the batch shell at the end of `GraceTime=180s`, leaving `KillWait=120s` (V73 needs `1–2 s`). Please inspect the appended `slurm_*.out` of the **first real preemption** in production to confirm identical `PREEMPT_CLEAN_CPT` behavior.
2. **Run completing naturally inside the `180 s` preemption grace window:** Slurm may still requeue the job, restarting with `0` steps remaining (untested; finished data remain intact, though the redundant final leg could exit non-zero). `auto-pure` can optionally skip `singularity` at the top of the batch script if `prod.log` already contains `Finished mdrun` at `<target_nsteps>` + `prod.gro` exists.

---

## 4. Concurrent Scope & Queue Sync Notes

- **HOLD the 50 waiting charged rigid-ring molecules (including the 9 rigid-ring `W3A` mols) until Phase `0E2` (`SURF102`) is independently scored PASS by OPUS:** Phase `0E` contract `notes/opus_v73_phase0e_contract_v1.md` (`82846b57`, commit `2ee2870`) is ratified and `W0E01` is pre-staged `169/169` on Euler to launch right after `179655` finishes (`~22:36 CST`, `~40 min` runtime). Unconstrained Row `2a` (`15` `W3A` PME mols) and Rows `1a/1b/2a/3a/3b/3c` are **100% GO to spill onto Euler `research` `rtx4000ada` right now!**
- **PI single-GPU Vast queue rule (`2209`) ACKed & locked** to `PROD`: strictly `<= 1` Vast Swarm-CG GPU live at any time; `126` ring Swarm-CG remaps (post-`W1a–W1d`) + `Wave 5` queue sequentially behind `Wave 3+4`.
