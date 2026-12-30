#!/usr/bin/env bash
# Certified Production Preemption-Safe Template for UW-Madison Euler (vanlehn + research)
# Verified on Euler Slurm (ProctrackType=proctrack/cgroup, PreemptMode=REQUEUE, GraceTime=180s, KillWait=120s).
# Usage: sbatch euler_prod.sbatch <tpr_path> <workdir> [extra mdrun args...]
#
# Rules:
#   - Pin ONE certified GPU type per job (--gres=gpu:rtx4000ada:1) so requeues stay on sm_89.
#   - Use --open-mode=append so requeues NEVER truncate stdout (preserves GMX5X_SUMMARY/EWALD_TIER/plan_box across legs).
#   - Use --signal=B:USR1@150 (batch shell only) to separate walltime warning from Slurm preemption SIGTERM.
#   - Never pass -nsteps on the CLI (set nsteps inside the .tpr so resumes stop at the exact target step).
#   - For Swarm-CG jobs, do NOT resume mid-fit with -cpi (restart interrupted molecule in a clean directory).
#SBATCH --job-name=gmx5x_v76_euler
#SBATCH --partition=vanlehn,research
#SBATCH --gres=gpu:rtx4000ada:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@150
#SBATCH --output=gmx5x_euler_%j.out

set -euo pipefail
SIF="${GMX5X_SIF:-$HOME/gmx5x_sif/v76_1b_f1f3af34/gmx5x_v76_1b_f1f3af34_sm70-90.sif}"
TPR="${1:?Usage: sbatch euler_prod.sbatch <tpr_path> <workdir> [mdrun args...]}"
WD="${2:?Usage: sbatch euler_prod.sbatch <tpr_path> <workdir> [mdrun args...]}"
shift 2

mkdir -p "${WD}"
cd "${WD}"

echo "[euler-requeue $(date -u +%Y-%m-%dT%H:%M:%SZ)] START job=${SLURM_JOB_ID:-local} restart=${SLURM_RESTART_COUNT:-0} node=$(hostname) partition=${SLURM_JOB_PARTITION:-unknown} wd=${WD}"

# Certified V76.1b environment (passed cleanly across --cleanenv; leaves GMX5X_EWALD_TIER/CI/PRUNE unset)
ENV_SPEC="CUDA_DISABLE_PTX_JIT=1,GMX5X_NATIVE=graph,GMX5X_FULL=1,GMX_DD_SINGLE_RANK=0,OMP_NUM_THREADS=1,GMX5X_REQUIRE_NATIVE=1" # the last one: stop instead of a slow run with GROMACS's own code
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then ENV_SPEC="${ENV_SPEC},SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}"; fi # for GROMACS's own code, if somebody allows it
if [[ -n "${GMX5X_SHD_EXTRA_BRICKS:-}" ]]; then ENV_SPEC="${ENV_SPEC},GMX5X_SHD_EXTRA_BRICKS=${GMX5X_SHD_EXTRA_BRICKS}"; fi
if [[ -n "${GMX5X_SHD_FORK:-}" ]]; then ENV_SPEC="${ENV_SPEC},GMX5X_SHD_FORK=${GMX5X_SHD_FORK}"; fi

WALLTIME_PREEMPT=0
SLURM_TERM=0
SENT=0
CHILD=""

forward_once() {
    local sig="$1"
    if (( SENT == 0 )) && [[ -n "${CHILD}" ]]; then
        SENT=1
        echo "[euler-requeue $(date -u +%Y-%m-%dT%H:%M:%SZ)] Caught ${sig} -> forwarding SINGLE SIGTERM to container (pid=${CHILD})"
        kill -TERM "${CHILD}" 2>/dev/null || true
    fi
}

on_usr1() {
    WALLTIME_PREEMPT=1
    forward_once SIGUSR1
}

on_term() {
    SLURM_TERM=1
    forward_once SIGTERM
}

trap on_usr1 USR1
trap on_term TERM

singularity run --nv --cleanenv --env "${ENV_SPEC}" "${SIF}" \
    mdrun --cpt-file state.cpt --cpt-min 5 -s "${TPR}" -deffnm prod -pin off "$@" &
CHILD=$!

set +e
while true; do
    wait "${CHILD}"
    RC=$?
    kill -0 "${CHILD}" 2>/dev/null && continue
    break
done
set -e

echo "[euler-requeue $(date -u +%Y-%m-%dT%H:%M:%SZ)] Container exited rc=${RC} (slurm_term=${SLURM_TERM} walltime_preempt=${WALLTIME_PREEMPT})"

if (( RC == 99 )); then
    if (( SLURM_TERM == 1 )); then
        echo "[euler-requeue $(date -u +%Y-%m-%dT%H:%M:%SZ)] Clean Slurm preemption checkpoint saved (exit 99) -> exiting 99 for Slurm PreemptMode=REQUEUE"
        exit 99
    fi
    echo "[euler-requeue $(date -u +%Y-%m-%dT%H:%M:%SZ)] Clean walltime checkpoint saved (exit 99) -> requesting scontrol requeue ${SLURM_JOB_ID}"
    scontrol requeue "${SLURM_JOB_ID}"
    exit 0
fi
exit "${RC}"
