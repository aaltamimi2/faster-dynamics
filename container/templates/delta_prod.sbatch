#!/usr/bin/env bash
# Production template for NCSA Delta (Slurm + Apptainer + 48h non-preemptible walltime guard)
# Usage: sbatch delta_prod.sbatch <tpr_path> <workdir> [extra mdrun args...]
# Note: Choose ONE partition per job (gpuA40x4 for sm_86 OR gpuA100x4 for sm_80) to keep resumes same-SM.
#SBATCH --job-name=gmx5x_v76_delta
#SBATCH --account=bkld-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=48:00:00
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
#SBATCH --output=gmx5x_delta_%j.out

set -euo pipefail
SIF="${GMX5X_SIF:-/work/nvme/bkld/$USER/gmx5x_sif/v76_1b_f1f3af34/gmx5x_v76_1b_f1f3af34_sm70-90.sif}"
TPR="${1:?Usage: sbatch delta_prod.sbatch <tpr_path> <workdir> [mdrun args...]}"
WD="${2:?Usage: sbatch delta_prod.sbatch <tpr_path> <workdir> [mdrun args...]}"
shift 2

mkdir -p "${WD}"
cd "${WD}"

# Certified V76.1b full-list mode (passed cleanly across --cleanenv; leaves GMX5X_EWALD_TIER/CI/PRUNE unset)
ENV_SPEC="CUDA_DISABLE_PTX_JIT=1,GMX5X_NATIVE=graph,GMX5X_FULL=1,GMX_DD_SINGLE_RANK=0,OMP_NUM_THREADS=1,GMX5X_REQUIRE_NATIVE=1" # the last one: stop instead of a slow run with GROMACS's own code
if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then ENV_SPEC="${ENV_SPEC},SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}"; fi # for GROMACS's own code, if somebody allows it
if [[ -n "${GMX5X_SHD_EXTRA_BRICKS:-}" ]]; then ENV_SPEC="${ENV_SPEC},GMX5X_SHD_EXTRA_BRICKS=${GMX5X_SHD_EXTRA_BRICKS}"; fi
if [[ -n "${GMX5X_SHD_FORK:-}" ]]; then ENV_SPEC="${ENV_SPEC},GMX5X_SHD_FORK=${GMX5X_SHD_FORK}"; fi

CHILD=""
SENT=0
on_sig() {
    if (( SENT == 0 )) && [[ -n "${CHILD}" ]]; then
        SENT=1
        kill -TERM "${CHILD}" 2>/dev/null || true
    fi
}
trap on_sig TERM USR1

# Guard walltime at 47.5h (-maxh 47.5) + SIGUSR1 5 min before Slurm kill (translated to single SIGTERM for container)
apptainer run --nv --cleanenv --env "${ENV_SPEC}" "${SIF}" mdrun --cpt-file state.cpt --cpt-min 10 --maxh 47.5 -s "${TPR}" -deffnm prod -pin off "$@" &
CHILD=$!
set +e
while true; do
    wait "${CHILD}"
    RC=$?
    kill -0 "${CHILD}" 2>/dev/null && continue
    break
done
set -e
[[ "${RC}" -eq 99 ]] && exit 0
exit "${RC}"
