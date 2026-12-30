#!/usr/bin/env bash
# Unified 10-25 ns Free-HPC smoke & verified SIGTERM preemption-resume harness.
# Zero host-python dependency (pure bash/awk); works identically on Euler (Singularity),
# Delta (Apptainer), CHTC/OSPool (HTCondor container), Local Docker, and Colab (portable unpack).
#
# Usage:
#   run_site_smokes.sh <site_tag> <runtime_cmd> <sif_or_dir> <smoke_dir> <out_dir>
# Example:
#   run_site_smokes.sh delta_a40_sm86 "apptainer run --nv" /path/to/gmx5x.sif /path/to/smokes /path/to/out

set -euo pipefail

SITE_TAG="$1"
RUNTIME_CMD="$2"
CONTAINER="$3"
SMOKE_DIR="$4"
OUT_DIR="$5"

# The certified mode. Without it, neutral systems run on the half pair list.
export GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1
export SINGULARITYENV_GMX5X_FULL=1 APPTAINERENV_GMX5X_FULL=1
# A smoke run that GROMACS's own code does says nothing about the engine: stop instead (V79.2)
export GMX5X_REQUIRE_NATIVE=1 SINGULARITYENV_GMX5X_REQUIRE_NATIVE=1 APPTAINERENV_GMX5X_REQUIRE_NATIVE=1

mkdir -p "${OUT_DIR}"
REPORT="${OUT_DIR}/smoke_summary_${SITE_TAG}.tsv"
printf "site\tworkload\tsteps\tsim_ns\trc\twall_s\tns_per_day\tnative_ok\tlincs_warn\tnan_flag\tpreempt_resume\n" > "${REPORT}"
ANY_FAIL=0

run_cmd() {
    if [[ "${RUNTIME_CMD}" == "portable" ]]; then
        "${CONTAINER}/bin/gmx5x_hpc_run.sh" "$@"
    else
        # shellcheck disable=SC2086
        ${RUNTIME_CMD} "${CONTAINER}" "$@"
    fi
}

exec_cmd() {
    if [[ "${RUNTIME_CMD}" == "portable" ]]; then
        exec "${CONTAINER}/bin/gmx5x_hpc_run.sh" "$@"
    else
        # shellcheck disable=SC2086
        exec ${RUNTIME_CMD} "${CONTAINER}" "$@"
    fi
}

flt_diff() {
    awk -v a="$1" -v b="$2" 'BEGIN { printf "%.2f", (a - b) }'
}

# Prints 1 only if the ENGINE reports the native path active, complete and free of failure flags.
# (A loose "GMX5X|native" match is always true: the launcher banner contains GMX5X_NATIVE.)
native_check() {
    if grep -Eq '^GMX5X_NATIVE active mode=.* full=1 ' "$1" 2>/dev/null \
        && grep -q '^GMX5X_NATIVE complete steps=' "$1" 2>/dev/null \
        && grep -Eq 'GMX5X_SUMMARY steps=[0-9]+ failure_flags=0x0$' "$2" 2>/dev/null; then
        echo 1
    else
        echo 0
    fi
}

# Number of lines matching a pattern over several files (0 if none or missing).
count_lines() {
    local pat="$1"; shift
    { cat "$@" 2>/dev/null || true; } | { grep -ciE "${pat}" || true; }
}

# Step number in the last "Step  Time" row of an md log.
last_step() {
    { awk '/^[[:space:]]+Step[[:space:]]+Time[[:space:]]*$/ {getline; s=$1} END {print s+0}' "$1" 2>/dev/null || true; } | tail -n 1
}

echo "=== [${SITE_TAG}] PROBE ==="
run_cmd probe 2>&1 | tee "${OUT_DIR}/probe_${SITE_TAG}.log"
echo "=== [${SITE_TAG}] SWARMCG ENV ==="
run_cmd swarmcg 2>&1 | tee "${OUT_DIR}/swarmcg_env_${SITE_TAG}.log"

run_one_clean() {
    local name="$1"
    local tpr="$2"
    local nsteps="$3"
    local sim_ns="$4"
    local wd="${OUT_DIR}/${name}"
    rm -rf "${wd}" && mkdir -p "${wd}"
    local t0 t1 wall rc nsday native_ok lincs nan_f
    t0=$(date +%s.%N)
    set +e
    (cd "${wd}" && exec_cmd mdrun --no-resume -s "${tpr}" -nsteps "${nsteps}" -deffnm prod > mdrun_stdout.log 2>&1)
    rc=$?
    set -e
    t1=$(date +%s.%N)
    wall=$(flt_diff "${t1}" "${t0}")
    nsday=$({ grep -E "Performance:" "${wd}/prod.log" 2>/dev/null || true; } | awk '{print $2}' | tail -n 1)
    [[ -z "${nsday}" ]] && nsday="NA"
    native_ok=$(native_check "${wd}/prod.log" "${wd}/mdrun_stdout.log")
    lincs=$({ grep -ciE "LINCS WARNING|relative constraint deviation" "${wd}/prod.log" "${wd}/mdrun_stdout.log" 2>/dev/null || true; } | awk -F: '{s+=$2} END{print s+0}')
    nan_f=$({ grep -ciE "nonfinite|unsafe epoch|segmentation fault|fatal error" "${wd}/prod.log" "${wd}/mdrun_stdout.log" 2>/dev/null || true; } | awk -F: '{s+=$2} END{print s+0}')
    printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
        "${SITE_TAG}" "${name}" "${nsteps}" "${sim_ns}" "${rc}" "${wall}" "${nsday}" "${native_ok}" "${lincs}" "${nan_f}" "N/A" | tee -a "${REPORT}"
    if [[ "${rc}" -ne 0 || "${native_ok}" -ne 1 || "${lincs}" -ne 0 || "${nan_f}" -ne 0 ]]; then
        ANY_FAIL=1
    fi
}

# 1. Neutral Bulk (B: SURF1268 67.6k RF, 20 fs): 25 ns (1,250,000 steps)
run_one_clean "neutral_bulk_B_25ns" "${SMOKE_DIR}/B.tpr" 1250000 25

# 2. Charged Bulk PME (SystemC: SURF762 90.5k M=1156, 20 fs): 10 ns (500,000 steps)
run_one_clean "charged_bulk_SystemC_10ns" "${SMOKE_DIR}/SystemC.tpr" 500000 10

# 3. Charged Gemini Bulk PME (GEMINI_Q2_BINARY, 20 fs): 10 ns (500,000 steps)
run_one_clean "charged_gemini_Q2_10ns" "${SMOKE_DIR}/GEMINI_Q2_pme.tpr" 500000 10

# 4. SC13 Membrane (23.2k RF + CHOL LINCS + VSITE3OUT, 20 fs): 10 ns (500,000 steps)
run_one_clean "membrane_SC13_10ns" "${SMOKE_DIR}/SC13.tpr" 500000 10

# 5. Charged Fluid Membrane (MEM_POPC_POPG_Q4 PME, 20 fs): 10 ns (500,000 steps)
run_one_clean "membrane_POPC_POPG_Q4_10ns" "${SMOKE_DIR}/MEM_POPC_POPG_Q4_pme.tpr" 500000 10

# 5b. Same membrane through the SPME mesh, so that cuFFT is tested on every GPU type.
#     With this few charges the engine's automatic choice is the direct sum, so rows 2, 3 and 5 never use cuFFT.
GMX5X_EWALD_TIER=spme SINGULARITYENV_GMX5X_EWALD_TIER=spme APPTAINERENV_GMX5X_EWALD_TIER=spme run_one_clean "membrane_POPC_POPG_Q4_spme_10ns" "${SMOKE_DIR}/MEM_POPC_POPG_Q4_pme.tpr" 500000 10
if ! grep -q "tier=spme" "${OUT_DIR}/membrane_POPC_POPG_Q4_spme_10ns/mdrun_stdout.log" 2>/dev/null; then
    echo "FAIL: membrane_POPC_POPG_Q4_spme_10ns did not run on the SPME mesh"
    ANY_FAIL=1
fi

# 6. Swarm-CG (neutral Berendsen generalized, 20 fs): 10 ns (500,000 steps)
run_one_clean "swarmcg_neutral_10ns" "${SMOKE_DIR}/SwarmCG.tpr" 500000 10

# 7. Simulated Preemption (SIGTERM once MD is running) + Auto-Resume (-cpi state.cpt) on B (10 ns = 500,000 steps)
# Uses exec inside subshell so PID1 IS the container/launcher process directly (OPUS verification fix!).
WD_P="${OUT_DIR}/preempt_resume_B_10ns"
rm -rf "${WD_P}" && mkdir -p "${WD_P}"
t0=$(date +%s.%N)
set +e
# On a resumed run GROMACS counts -nsteps from the checkpoint, so the 500,000 steps must be in the TPR itself.
(cd "${WD_P}" && run_cmd gmx convert-tpr -s "${SMOKE_DIR}/B.tpr" -nsteps 500000 -o B_10ns.tpr > convert_tpr.log 2>&1)
(cd "${WD_P}" && exec_cmd mdrun --cpt-file state.cpt -s B_10ns.tpr -deffnm prod > leg1_stdout.log 2>&1) &
PID1=$!
# During start-up the launcher has no trap yet and TERM only kills it, so wait until the engine is running.
for _ in $(seq 1 360); do
    grep -q "starting mdrun" "${WD_P}/leg1_stdout.log" 2>/dev/null && break
    kill -0 "${PID1}" 2>/dev/null || break
    sleep 0.5
done
sleep 3
t_sig=$(date +%s.%N)
kill -TERM "${PID1}" 2>/dev/null || true
wait "${PID1}"
RC1=$?
t_flush=$(date +%s.%N)
CPT_BYTES=$(stat -c%s "${WD_P}/state.cpt" 2>/dev/null || echo 0)
# Auto-resume in exact same directory (no manual -cpi needed: wrapper verifies state.cpt + .meta and resumes!)
(cd "${WD_P}" && exec_cmd mdrun --cpt-file state.cpt -s B_10ns.tpr -deffnm prod > leg2_stdout.log 2>&1)
RC2=$?
set -e
t1=$(date +%s.%N)
wall=$(flt_diff "${t1}" "${t0}")
flush_s=$(flt_diff "${t_flush}" "${t_sig}")
nsday=$({ grep -E "Performance:" "${WD_P}/prod.log" 2>/dev/null || true; } | awk '{print $2}' | tail -n 1)
[[ -z "${nsday}" ]] && nsday="NA"
resumed=$(grep -c "AUTO-RESUME" "${WD_P}/leg2_stdout.log" 2>/dev/null || true)
[[ -z "${resumed}" ]] && resumed=0
final_step=$(last_step "${WD_P}/prod.log")
native_p=$(native_check "${WD_P}/prod.log" "${WD_P}/leg2_stdout.log")
lincs_p=$(count_lines "LINCS WARNING" "${WD_P}/prod.log" "${WD_P}/leg1_stdout.log" "${WD_P}/leg2_stdout.log")
nan_p=$(count_lines "nonfinite|unsafe epoch|segmentation fault|fatal error" "${WD_P}/prod.log" "${WD_P}/leg1_stdout.log" "${WD_P}/leg2_stdout.log")
verdict="FAIL"
if [[ "${RC1}" -eq 99 && "${CPT_BYTES}" -gt 0 && "${resumed}" -ge 1 && "${RC2}" -eq 0 && "${final_step}" -eq 500000 && "${native_p}" -eq 1 && "${lincs_p}" -eq 0 && "${nan_p}" -eq 0 ]]; then
    verdict="PASS"
else
    ANY_FAIL=1
fi
status_pr="${verdict}:rc1=${RC1},cpt=${CPT_BYTES}B,flush=${flush_s}s,auto=${resumed},rc2=${RC2},last_step=${final_step}"
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${SITE_TAG}" "preempt_resume_B_10ns" 500000 10 "${RC2}" "${wall}" "${nsday}" "${native_p}" "${lincs_p}" "${nan_p}" "${status_pr}" | tee -a "${REPORT}"

echo "=== [${SITE_TAG}] COMPLETE (ANY_FAIL=${ANY_FAIL}) ==="
cat "${REPORT}"
exit "${ANY_FAIL}"
