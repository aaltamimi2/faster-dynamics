#!/usr/bin/env bash
# Unified site-aware launcher for Faster Dynamics patched GROMACS (V79 multi-arch .sif / portable).
#
# Built-in site exceptions:
#   - Fail-closed GPU & SM capability probe (refuses CPU-only slots [exit 78] and < sm_70 GPUs [exit 79])
#   - Single-SIGTERM safety: forwards AT MOST ONE SIGTERM to mdrun on SIGUSR1/SIGTERM
#   - Enforces positive -cpt (never -cpt -1) and default -confout so automatic final checkpointing works
#   - Verifies non-empty state.cpt on preemption (even when mdrun returns rc=1 after SIGTERM with no final GRO)
#   - Auto-resumes standard MD from existing state.cpt (-cpi); refuses raw -cpo (use --cpt-file)
#   - Passes GMX5X_LOOP (auto/classic/universal) and -plumed FILE straight through; sets PLUMED_KERNEL & plumed PATH
#   - Portable mode: runs identically via container or tarball unpack with GMX5X_ROOT

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GMX5X_ROOT="${GMX5X_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
if [[ -x "${GMX5X_ROOT}/v79/bin/gmx" ]]; then
    GMX5X_INSTALL="${GMX5X_ROOT}/v79"
    DEFAULT_SERIES="v79"
elif [[ -x "${GMX5X_ROOT}/v78/bin/gmx" ]]; then
    GMX5X_INSTALL="${GMX5X_ROOT}/v78"
    DEFAULT_SERIES="v78"
elif [[ -x "${GMX5X_ROOT}/v77/bin/gmx" ]]; then
    GMX5X_INSTALL="${GMX5X_ROOT}/v77"
    DEFAULT_SERIES="v77"
elif [[ -x "${GMX5X_ROOT}/v76/bin/gmx" ]]; then
    GMX5X_INSTALL="${GMX5X_ROOT}/v76"
    DEFAULT_SERIES="v76"
else
    GMX5X_FOUND="$(ls -1 "${GMX5X_ROOT}"/*/bin/gmx 2>/dev/null | sed -n '1p' || true)"
    GMX5X_INSTALL="${GMX5X_FOUND:+$(dirname "$(dirname "${GMX5X_FOUND}")")}"
    GMX5X_INSTALL="${GMX5X_INSTALL:-${GMX5X_ROOT}/v79}"
    DEFAULT_SERIES="v79"
fi
export GMX5X_BIN="${GMX5X_INSTALL}/bin/gmx"
export GMXDATA="${GMX5X_INSTALL}/share/gromacs"

# Locate bundled PLUMED 2.9.0 + CPU libtorch (container /opt/{plumed,libtorch} or portable ${GMX5X_ROOT}/{plumed,libtorch})
PLUMED_PREFIX=""
if [[ -d "${GMX5X_ROOT}/plumed" ]]; then
    PLUMED_PREFIX="${GMX5X_ROOT}/plumed"
elif [[ -d "/opt/plumed" ]]; then
    PLUMED_PREFIX="/opt/plumed"
fi
LIBTORCH_LIB=""
if [[ -d "${GMX5X_ROOT}/libtorch/lib" ]]; then
    LIBTORCH_LIB="${GMX5X_ROOT}/libtorch/lib"
elif [[ -d "/opt/libtorch/lib" ]]; then
    LIBTORCH_LIB="/opt/libtorch/lib"
fi

EXTRA_LD="${GMX5X_INSTALL}/lib:${GMX5X_INSTALL}/lib64:${GMX5X_ROOT}/cuda_libs"
EXTRA_PATH="${GMX5X_INSTALL}/bin:${GMX5X_ROOT}/bin"
if [[ -n "${PLUMED_PREFIX}" ]]; then
    EXTRA_LD="${EXTRA_LD}:${PLUMED_PREFIX}/lib"
    EXTRA_PATH="${EXTRA_PATH}:${PLUMED_PREFIX}/bin"
    if [[ -z "${PLUMED_KERNEL:-}" && -f "${PLUMED_PREFIX}/lib/libplumedKernel.so" ]]; then
        export PLUMED_KERNEL="${PLUMED_PREFIX}/lib/libplumedKernel.so"
    fi
fi
if [[ -n "${LIBTORCH_LIB}" ]]; then
    EXTRA_LD="${EXTRA_LD}:${LIBTORCH_LIB}"
fi

export LD_LIBRARY_PATH="${EXTRA_LD}:${LD_LIBRARY_PATH:-}"
export PATH="${EXTRA_PATH}:${PATH}"

MIN_SM=70
GMX5X_ENGINE_SERIES="${GMX5X_ENGINE_SERIES:-${DEFAULT_SERIES}}"
GMX5X_SPME_MAX_RADIUS="${GMX5X_SPME_MAX_RADIUS:-${GMX5X_ENGINE_SERIES}_auto}"

log() {
    printf '[gmx5x-hpc %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2
}

probe_gpu() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        log "FAIL-CLOSED (exit 78): nvidia-smi not found — CPU-only node is NOT a patched-CUDA target."
        return 78
    fi
    local gpu_line
    if ! gpu_line="$(nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader 2>/dev/null | sed -n '1p')"; then
        log "FAIL-CLOSED (exit 78): nvidia-smi reported no accessible GPU (check --nv / GPU allocation)."
        return 78
    fi
    if [[ -z "${gpu_line}" ]]; then
        log "FAIL-CLOSED (exit 78): empty GPU query — CPU-only slot refused."
        return 78
    fi
    local name drv cap mem
    IFS=',' read -r name drv cap mem <<< "${gpu_line}"
    name="$(echo "${name}" | xargs)"
    drv="$(echo "${drv}" | xargs)"
    cap="$(echo "${cap}" | xargs)"
    mem="$(echo "${mem}" | xargs)"
    local sm_num="${cap//./}"
    CUR_SM="sm_${sm_num}"
    CUR_GPU_NAME="${name}"
    CUR_DRIVER="${drv}"
    log "GPU detected: name='${name}' driver='${drv}' compute_cap='${cap}' (${CUR_SM}) mem='${mem}'"
    if ! [[ "${sm_num}" =~ ^[0-9]+$ ]] || (( sm_num < MIN_SM )); then
        log "FAIL-CLOSED (exit 79): compute capability ${CUR_SM} < minimum supported sm_${MIN_SM} (Volta)."
        return 79
    fi
    local gmx_sha lib_path lib_sha
    gmx_sha="$(sha256sum "${GMX5X_BIN}" 2>/dev/null | awk '{print substr($1,1,12)}' || echo unknown)"
    lib_path="$(ls -1 "${GMX5X_INSTALL}"/lib*/libgromacs.so.*.*.* 2>/dev/null | sed -n '1p' || true)"
    lib_sha="$( [[ -n "${lib_path}" ]] && sha256sum "${lib_path}" 2>/dev/null | awk '{print substr($1,1,12)}' || echo unknown )"
    CUR_LIB_SHA="${lib_sha}"
    log "Engine binary: ${GMX5X_BIN} (series=${GMX5X_ENGINE_SERIES}, gmx=${gmx_sha}, libgromacs=${lib_sha}, GMX5X_NATIVE=${GMX5X_NATIVE:-graph}, GMX5X_LOOP=${GMX5X_LOOP:-auto}, PLUMED_KERNEL=${PLUMED_KERNEL:-unset}, min_sm=sm_${MIN_SM})"
    return 0
}

cmd="${1:-help}"
shift || true

case "${cmd}" in
    probe)
        probe_gpu
        "${GMX5X_BIN}" --version | sed -n '1,20p'
        if command -v plumed >/dev/null 2>&1; then
            plumed --no-mpi info --version 2>/dev/null || plumed --version 2>/dev/null || true
        fi
        ;;

    gmx)
        exec "${GMX5X_BIN}" "$@"
        ;;

    plumed)
        exec plumed "$@"
        ;;

    swarmcg)
        probe_gpu
        export PATH="${GMX5X_ROOT}/py39/bin:${PATH}"
        export PYTHONNOUSERSITE=1
        export GMX5X_NATIVE="${GMX5X_NATIVE:-graph}"
        if [[ $# -eq 0 ]]; then
            exec python3 -c "import sys, numpy, scipy, MDAnalysis; print('SWARMCG_ENV_OK', sys.version.split()[0], numpy.__version__, scipy.__version__, MDAnalysis.__version__)"
        fi
        exec "$@"
        ;;

    mdrun)
        probe_gpu
        export GMX5X_NATIVE="${GMX5X_NATIVE:-graph}"
        export GMX5X_FULL="${GMX5X_FULL:-1}"
        export GMX_DD_SINGLE_RANK="${GMX_DD_SINGLE_RANK:-0}"
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

        CPT_FILE="state.cpt"
        CPT_MIN="${GMX5X_CPT_MIN:-5}"
        AUTO_RESUME=1
        ALLOW_ARCH_MISMATCH=0
        APPEND_FLAG="-append"
        MAXH_ARG=""
        MDRUN_ARGS=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --cpt-file)            CPT_FILE="$2"; shift 2 ;;
                --cpt-min)             CPT_MIN="$2"; shift 2 ;;
                --no-resume)           AUTO_RESUME=0; shift ;;
                --allow-arch-mismatch) ALLOW_ARCH_MISMATCH=1; shift ;;
                --noappend)            APPEND_FLAG="-noappend"; shift ;;
                --maxh)                MAXH_ARG="$2"; shift 2 ;;
                *)                     MDRUN_ARGS+=("$1"); shift ;;
            esac
        done

        # Enforce positive -cpt (never -cpt -1, which disables final preemption checkpointing)
        if ! [[ "${CPT_MIN}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${CPT_MIN}" == "0" ]]; then
            log "FAIL-CLOSED (exit 80): --cpt-min must be strictly positive (got '${CPT_MIN}')."
            exit 80
        fi

        has_cpi=0; cpi_target=""; has_cpt=0; has_ntmpi=0; has_ntomp=0; ntomp_val=""; has_maxh=0; has_cpo=0
        has_nb=0; has_bonded=0; has_update=0; has_pme=0; has_tunepme=0
        prev=""
        for a in "${MDRUN_ARGS[@]}"; do
            if [[ "$prev" == "-cpi" ]]; then
                cpi_target="$a"
            elif [[ "$prev" == "-ntomp" ]]; then
                ntomp_val="$a"
            fi
            [[ "$a" == "-cpi" ]] && has_cpi=1
            [[ "$a" == "-cpt" ]] && has_cpt=1
            [[ "$a" == "-ntmpi" ]] && has_ntmpi=1
            [[ "$a" == "-ntomp" ]] && has_ntomp=1
            [[ "$a" == "-maxh" ]] && has_maxh=1
            [[ "$a" == "-cpo" ]] && has_cpo=1
            [[ "$a" == "-nb" ]] && has_nb=1
            [[ "$a" == "-bonded" ]] && has_bonded=1
            [[ "$a" == "-update" ]] && has_update=1
            [[ "$a" == "-pme" ]] && has_pme=1
            [[ "$a" == "-tunepme" || "$a" == "-notunepme" ]] && has_tunepme=1
            if [[ "$prev" == "-cpt" && "$a" == -* ]]; then
                log "FAIL-CLOSED (exit 80): negative -cpt '${a}' disables final checkpointing on preemption."
                exit 80
            fi
            prev="$a"
        done

        # Fail closed on raw -cpo so checkpoint path, .meta sidecar, auto-resume -cpi, and preemption guard never diverge
        if (( has_cpo == 1 )); then
            log "FAIL-CLOSED (exit 80): raw -cpo is not allowed through gmx5x_hpc_run.sh mdrun (it would desync .meta/auto-resume). Pass --cpt-file <file.cpt> instead."
            exit 80
        fi

        # Guard --no-resume against silently relabeling an existing checkpoint's .meta sidecar
        if (( AUTO_RESUME == 0 && has_cpi == 0 )) && [[ -e "${CPT_FILE}" ]]; then
            log "FAIL-CLOSED (exit 82): --no-resume requested but '${CPT_FILE}' already exists. Run in a clean directory or remove stale checkpoint explicitly."
            exit 82
        fi

        verify_cpt_meta() {
            local target="$1"
            local meta="${target}.meta"
            local i
            for ((i = 0; i < ${#MDRUN_ARGS[@]} - 1; i++)); do
                if [[ "${MDRUN_ARGS[i]}" == "-nsteps" && "${MDRUN_ARGS[i+1]}" -ge 0 ]]; then
                    log "FAIL-CLOSED (exit 83): on a resumed run GROMACS counts -nsteps from the checkpoint, so every resume would lengthen the run. Set the steps in the TPR instead (gmx convert-tpr -nsteps N) and drop -nsteps."
                    exit 83
                fi
            done
            local prev_sm prev_lib prev_spme
            prev_sm="$(awk -F= '$1=="sm"{print $2}' "${meta}" 2>/dev/null || true)"
            prev_lib="$(awk -F= '$1=="libgromacs"{print $2}' "${meta}" 2>/dev/null || true)"
            prev_spme="$(awk -F= '$1=="spme_max_radius"{print $2}' "${meta}" 2>/dev/null || true)"
            # Hard cross-binary SPME cutoff / series guard (never bypassed by --allow-arch-mismatch)
            if [[ -z "${prev_spme}" || "${prev_spme}" != "${GMX5X_SPME_MAX_RADIUS}" ]]; then
                log "FAIL-CLOSED (exit 84): checkpoint '${target}' engine/SPME series mismatch (prev spme_max_radius=${prev_spme:-missing/legacy} vs cur=${GMX5X_SPME_MAX_RADIUS}). Cross-binary resume is refused."
                exit 84
            fi
            if (( ALLOW_ARCH_MISMATCH == 1 )); then
                return 0
            fi
            if [[ -z "${prev_sm}" || "${prev_sm}" != "${CUR_SM}" || -z "${prev_lib}" || "${prev_lib}" != "${CUR_LIB_SHA}" ]]; then
                log "FAIL-CLOSED (exit 81): checkpoint '${target}' metadata mismatch (prev sm=${prev_sm:-missing} lib=${prev_lib:-missing} vs cur sm=${CUR_SM} lib=${CUR_LIB_SHA}). Pass --allow-arch-mismatch only if explicitly authorized."
                exit 81
            fi
        }

        # V79.1 UX fix: auto-sync OMP_NUM_THREADS to user-supplied -ntomp N so '-ntomp 4' alone avoids GROMACS fatal mismatch
        if (( has_ntomp == 1 )) && [[ "${ntomp_val}" =~ ^[1-9][0-9]*$ ]]; then
            export OMP_NUM_THREADS="${ntomp_val}"
        fi

        EXTRA=()
        (( has_ntmpi == 0 ))   && EXTRA+=(-ntmpi 1)
        (( has_ntomp == 0 ))   && EXTRA+=(-ntomp "${OMP_NUM_THREADS}")
        (( has_nb == 0 ))      && EXTRA+=(-nb gpu)
        (( has_bonded == 0 ))  && EXTRA+=(-bonded cpu)
        (( has_update == 0 ))  && EXTRA+=(-update cpu)
        (( has_pme == 0 ))     && EXTRA+=(-pme cpu)
        (( has_tunepme == 0 )) && EXTRA+=(-notunepme)
        (( has_cpt == 0 ))     && EXTRA+=(-cpt "${CPT_MIN}")
        (( has_cpo == 0 ))     && EXTRA+=(-cpo "${CPT_FILE}")
        if [[ -n "${MAXH_ARG}" && "${has_maxh}" -eq 0 ]]; then
            EXTRA+=(-maxh "${MAXH_ARG}")
        fi
        CPT_META="${CPT_FILE}.meta"
        if (( has_cpi == 1 )); then
            local_cpi="${cpi_target:-${CPT_FILE}}"
            [[ -s "${local_cpi}" ]] && verify_cpt_meta "${local_cpi}"
        elif (( AUTO_RESUME == 1 )) && [[ -s "${CPT_FILE}" ]]; then
            verify_cpt_meta "${CPT_FILE}"
            log "AUTO-RESUME: found existing checkpoint '${CPT_FILE}' ($(stat -c%s "${CPT_FILE}") B, sm=${CUR_SM}, lib=${CUR_LIB_SHA}) -> passing -cpi ${CPT_FILE} ${APPEND_FLAG}"
            EXTRA+=(-cpi "${CPT_FILE}" "${APPEND_FLAG}")
            # With -deffnm NAME alone GROMACS doesn't look for NAME_pullx.xvg and NAME_pullf.xvg and refuses to append (handlerestart.cpp says so): name them
            if [[ "${APPEND_FLAG}" == "-append" && " ${MDRUN_ARGS[*]} " != *" -px "* && " ${MDRUN_ARGS[*]} " != *" -pf "* ]]; then
                for ((i = 0; i < ${#MDRUN_ARGS[@]} - 1; i++)); do
                    if [[ "${MDRUN_ARGS[i]}" == "-deffnm" ]]; then
                        for k in x f; do
                            if [[ -e "${MDRUN_ARGS[i+1]}_pull${k}.xvg" ]]; then EXTRA+=("-p${k}" "${MDRUN_ARGS[i+1]}_pull${k}.xvg"); fi
                        done
                    fi
                done
            fi
        fi

        # Record active SM architecture, libgromacs hash, and engine series stamp beside checkpoint
        printf 'sm=%s\nlibgromacs=%s\nengine=%s\nspme_max_radius=%s\ngpu=%s\ndriver=%s\nts=%s\n' \
            "${CUR_SM}" "${CUR_LIB_SHA}" "${GMX5X_ENGINE_SERIES}" "${GMX5X_SPME_MAX_RADIUS}" "${CUR_GPU_NAME}" "${CUR_DRIVER}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "${CPT_META}.tmp" \
            && mv -f "${CPT_META}.tmp" "${CPT_META}"

        PREEMPTED=0
        TERM_SENT=0
        CHILD_PID=""

        handle_preempt() {
            local sig="$1"
            PREEMPTED=1
            if (( TERM_SENT == 1 )); then
                log "SIGNAL ${sig} received again — ignoring to prevent double-SIGTERM escalation in mdrun (pid=${CHILD_PID})."
                return 0
            fi
            TERM_SENT=1
            log "SIGNAL ${sig} received — forwarding SINGLE SIGTERM to mdrun (pid=${CHILD_PID}) for clean next-NS checkpoint flush..."
            if [[ -n "${CHILD_PID}" ]] && kill -0 "${CHILD_PID}" 2>/dev/null; then
                kill -TERM "${CHILD_PID}" 2>/dev/null || true
            fi
        }
        trap 'handle_preempt SIGTERM' TERM
        trap 'handle_preempt SIGUSR1' USR1
        trap 'handle_preempt SIGINT'  INT

        log "Launching: ${GMX5X_BIN} mdrun ${EXTRA[*]} ${MDRUN_ARGS[*]}"
        "${GMX5X_BIN}" mdrun "${EXTRA[@]}" "${MDRUN_ARGS[@]}" &
        CHILD_PID=$!

        set +e
        while true; do
            wait "${CHILD_PID}"
            RC=$?
            if kill -0 "${CHILD_PID}" 2>/dev/null; then
                continue
            fi
            break
        done
        set -e

        if (( PREEMPTED == 1 )); then
            sync 2>/dev/null || true
            if [[ -s "${CPT_FILE}" ]]; then
                cpt_sz="$(stat -c%s "${CPT_FILE}")"
                log "PREEMPT_CLEAN_CPT: checkpoint '${CPT_FILE}' verified (${cpt_sz} B, mdrun_rc=${RC}). Exiting 99 for clean requeue/resume."
                exit 99
            else
                log "PREEMPT_FAIL: signal caught but '${CPT_FILE}' missing or empty (mdrun_rc=${RC}). Do NOT restart silently from t=0."
                exit 98
            fi
        fi

        log "mdrun exited cleanly with rc=${RC}"
        exit "${RC}"
        ;;

    *)
        cat <<'EOF'
gmx5x_hpc_run.sh — Unified Faster Dynamics V79 HPC Container Entrypoint
  probe                 Verify GPU/SM >= sm_70 (refuses CPU-only slots) and print build + PLUMED info
  mdrun [opts] -- ...   Run GPU-resident V79 mdrun (-plumed & GMX5X_LOOP supported) with SIGTERM flush & auto -cpi resume
  gmx [args...]         Run any GROMACS tool (grompp, energy, dump, etc.)
  plumed [args...]      Run bundled PLUMED 2.9.0 CLI (driver, sum_hills, config, etc.)
  swarmcg [cmd...]      Run inside the bundled py39 + V79 Swarm-CG environment (no mid-fit -cpi)
EOF
        exit 0
        ;;
esac
