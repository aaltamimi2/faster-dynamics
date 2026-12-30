#!/usr/bin/env bash
# Google Colab rootless / no-Singularity portable runner for Faster Dynamics V76
# Supports EITHER:
#   (a) Extracting directly from the exact same .sif via unsquashfs (zero duplicate builds)
#   (b) Extracting the companion gmx5x_v76_1b_f1f3af34_colab_portable.tar.zst tarball
# Includes periodic mirror of the checkpoint AND output files to Google Drive (/content/drive/MyDrive/...)
# so disconnects recover cleanly while still enforcing same-SM resume safety (exit 81 on GPU switch).
set -euo pipefail

DEST="${GMX5X_COLAB_DIR:-/content/gmx5x_runtime}"
ARTIFACT="${1:?Usage: colab_portable_run.sh <path_to.sif_or_tar.zst> <prod.tpr> <workdir> [drive_ckpt_dir]}"
TPR="${2:?}"
WD="${3:?}"
DRIVE_SYNC="${4:-}"

if [[ ! -x "${DEST}/gmx5x/bin/gmx5x_hpc_run.sh" ]]; then
    mkdir -p "${DEST}"
    if [[ "${ARTIFACT}" == *.sif ]]; then
        command -v unsquashfs >/dev/null || { apt-get -qq update && apt-get -qq install -y squashfs-tools; }
        # Skip SIF header to SquashFS magic offset and extract /opt/gmx5x cleanly
        OFFSET=$(python3 -c "
b=open('${ARTIFACT}','rb').read(65536)
i=b.find(b'hsqs')
assert i>=0, 'SquashFS magic not found in .sif'
print(i)
")
        unsquashfs -o "${OFFSET}" -d "${DEST}/extract" "${ARTIFACT}" opt/gmx5x
        mv "${DEST}/extract/opt/gmx5x" "${DEST}/gmx5x"
        rm -rf "${DEST}/extract"
    else
        tar --zstd -xf "${ARTIFACT}" -C "${DEST}"
    fi
fi

export GMX5X_ROOT="${DEST}/gmx5x"
# Certified V76 full-list mode
export CUDA_DISABLE_PTX_JIT=1 GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1 GMX5X_REQUIRE_NATIVE=1
mkdir -p "${WD}"
cd "${WD}"

SYNC_SEC="${GMX5X_SYNC_SEC:-300}"
OUTPUTS=(prod.log prod.edr prod.xtc prod.gro)
SYNC_PID=""

# Save a consistent set to Drive. The checkpoint is copied first and published last, so the saved
# output files are never older than the saved checkpoint.
sync_out() {
    [[ -n "${DRIVE_SYNC}" && -s state.cpt ]] || return 0
    local f tag="tmp.${BASHPID}"
    cp state.cpt "${DRIVE_SYNC}/state.cpt.${tag}" || return 0
    for f in "${OUTPUTS[@]}" state.cpt.meta state.cpt.gmx5x_plan; do
        [[ -s "${f}" ]] || continue
        cp "${f}" "${DRIVE_SYNC}/${f}.${tag}" && mv -f "${DRIVE_SYNC}/${f}.${tag}" "${DRIVE_SYNC}/${f}" || return 0
    done
    mv -f "${DRIVE_SYNC}/state.cpt.${tag}" "${DRIVE_SYNC}/state.cpt"
}

# Restore the whole set: on a resume GROMACS stops if any output file named in the checkpoint is missing.
if [[ -n "${DRIVE_SYNC}" && ! -s state.cpt && -s "${DRIVE_SYNC}/state.cpt" ]]; then
    for f in state.cpt state.cpt.meta state.cpt.gmx5x_plan "${OUTPUTS[@]}"; do
        if [[ -s "${DRIVE_SYNC}/${f}" ]]; then cp "${DRIVE_SYNC}/${f}" "${f}"; fi
    done
fi

if [[ -n "${DRIVE_SYNC}" ]]; then
    mkdir -p "${DRIVE_SYNC}"
    (while sleep "${SYNC_SEC}"; do sync_out; done) &
    SYNC_PID=$!
fi
# Save once more on every exit, including a clean preemption (exit 99).
trap 'if [[ -n "${SYNC_PID}" ]]; then kill "${SYNC_PID}" 2>/dev/null || true; fi; sync_out' EXIT

"${GMX5X_ROOT}/bin/gmx5x_hpc_run.sh" mdrun --cpt-file state.cpt --cpt-min 5 -s "${TPR}" -deffnm prod -pin off
