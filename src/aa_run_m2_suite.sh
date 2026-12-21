#!/usr/bin/env bash
# End-to-end AA-M2 (Full AA DDAO: SURF74__q0__pH4p8, 21,089 atoms = 35 solute + 7,018 TIP3P waters)
# GPU verification + G0/G1/G2 + interleaved paired throughput suite for gmx5x_aa_g2 (sm_89).
#
# Implements LYRA's 0406 P1 pre-registration & spec §5-§8:
#   - Device unit tests: aa_lincs_device_test + aa_pcouple_device_test on real GPU
#   - Full DDAO micro-profile (K1, K2_WW, K2_SW_and_SS, K4_bonded_14, K3_PME + K3a/b/c, K5_K6)
#   - G0 + G0-L + G0-U on DDAO (real GPU audit, exact step0_constr_rmsd, g0_step01.trr, g0_forces.f64)
#   - G1-NVE (50k = 100 ps, 100-step CSV, 500-step TRR -> precision-1000 XTC, spots 99,124,250)
#   - G1-NVT (260k = 520 ps, exact ddao/nvt.tpr ld-seed=-103688710, 100-step CSV, 50k TRR, 1k solute TRR)
#   - G1-NPT + G2 (1,010,000 steps = 2.02 ns per LYRA 0406 pre-reg!, exact ddao/npt.tpr ld-seed=-74518546,
#                  nstpcouple=100, 100-step CSV with P+V+Density+Bond/Angle/Dih, 1k solute TRR, spots 99,124,250)
#   - 3-repeat AB-interleaved production-cadence bench (DDAO NVT + DDAO NPT, >=30 s wall/leg)
#
# Usage (identical contract to aa_run_m1_suite.sh / aa_run_v2_probe.sh):
#   bash src/aa_run_m2_suite.sh <ddao_input_dir> <gunzipped_ddao_start.trr> <out_dir> [gro_file]
# Env knobs (AA_* only):
#   AA_NVCC_ARCH=sm_89           (default sm_89)
#   AA_WIN_WATER=full            (default full; override after m1b winner)
#   AA_WIN_PME=fft52             (default fft52)
#   AA_WIN_OVERLAP=0             (default 0)
#   AA_EWALD_LUT=1               (default 1)
#   AA_NPT_NSTEPS=1010000        (default 1010000 = 2.02 ns per LYRA 0406 pre-reg)
#   AA_BENCH_NSTEPS=500000       (default 500000 -> >=30s/leg even at 2500 ns/day)
#   AA_BENCH_REPS=3              (default 3 interleaved NVT/NPT repeats)
#   AA_LD_SEED_NVT=-103688710    (exact M0 ddao/nvt.tpr fb9db153 ld-seed)
#   AA_LD_SEED_NPT=-74518546     (exact M0 ddao/npt.tpr c6520c80 ld-seed)
#   AA_PRUNE=10                  (default 10)
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/ddao}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m2_ddao}"
GRO="${4:-pre_em.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
WIN_WATER="${AA_WIN_WATER:-full}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-1}"
EWALD_MODE="${AA_EWALD_MODE:-poly13}"
NPT_NSTEPS="${AA_NPT_NSTEPS:-1010000}"
BENCH_NSTEPS="${AA_BENCH_NSTEPS:-750000}"
BENCH_REPS="${AA_BENCH_REPS:-3}"
SEED_NVT="${AA_LD_SEED_NVT:--103688710}"
SEED_NPT="${AA_LD_SEED_NPT:--74518546}"
NSTLIST="${AA_NSTLIST:-25}"
PRUNE_STRIDE="${AA_PRUNE:-5}"
GMX_BIN="${GMX_BIN:-}"

mkdir -p "$OUTDIR/bin" "$OUTDIR/logs"
STEPS_TSV="$OUTDIR/logs/steps.tsv"
: > "$STEPS_TSV"
SUITE_T0="$(date +%s.%N)"

STATE_ARGS=()
if [[ -n "$STATE_IN" ]]; then
    if [[ "$STATE_IN" == *.trr ]]; then
        STATE_ARGS=(--trr "$STATE_IN")
    else
        STATE_ARGS=(--frame-prefix "$STATE_IN")
    fi
fi

write_summary_json() {
    python3 - "$STEPS_TSV" "$OUTDIR/suite_summary.json" "$SUITE_T0" \
        "$INDIR" "$GRO" "$STATE_IN" "$ARCH" "$BENCH_NSTEPS" "$NPT_NSTEPS" "$EWALD_MODE" "$SEED_NVT" "$SEED_NPT" <<'PY'
import json, os, sys, time
(tsv_path, out_json, t0_s, indir, gro, state_in, arch,
 bench_nsteps, npt_nsteps, ewald_mode, seed_nvt, seed_npt) = sys.argv[1:13]
steps = []
with open(tsv_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
        name, rc_s, wall_s, step_dir, log_path = line.split("\t")
        rec = {
            "step": name,
            "rc": int(rc_s),
            "wall_s": round(float(wall_s), 3),
            "out_dir": step_dir,
            "log": log_path,
        }
        rs = os.path.join(step_dir, "run_summary.json") if step_dir else ""
        if rs and os.path.isfile(rs):
            try:
                with open(rs, "r", encoding="utf-8") as rf:
                    rec["run_summary"] = json.load(rf)
            except Exception as exc:
                rec["run_summary_error"] = str(exc)
        steps.append(rec)
summary = {
    "GMX5X_AA_TRACK": "A",
    "suite": "aa_m2_ddao",
    "input_dir": indir,
    "gro": gro,
    "state_in": state_in,
    "arch": arch,
    "ewald_mode": ewald_mode,
    "npt_nsteps": int(npt_nsteps),
    "bench_nsteps": int(bench_nsteps),
    "ld_seed_nvt": int(seed_nvt),
    "ld_seed_npt": int(seed_npt),
    "total_wall_s": round(time.time() - float(t0_s), 3),
    "n_steps": len(steps),
    "n_failed": sum(1 for s in steps if s["rc"] != 0),
    "steps": steps,
}
part = out_json + ".part"
with open(part, "w", encoding="utf-8") as wf:
    json.dump(summary, wf, indent=2)
    wf.write("\n")
os.replace(part, out_json)
PY
}

run_step() {
    local name="$1"
    local tlim="$2"
    local step_dir="$3"
    shift 3
    local log_path="$OUTDIR/logs/${name}.log"
    [[ -n "$step_dir" ]] && mkdir -p "$step_dir"
    local t0 t1 wall rc
    t0="$(date +%s.%N)"
    timeout --kill-after=15s "${tlim}s" "$@" > "$log_path" 2>&1
    rc=$?
    t1="$(date +%s.%N)"
    wall="$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")"
    printf '%s\t%d\t%s\t%s\t%s\n' "$name" "$rc" "$wall" "$step_dir" "$log_path" >> "$STEPS_TSV"
    local extra=""
    if [[ -n "$step_dir" && -f "$step_dir/run_summary.json" ]]; then
        extra="$(python3 -c "import json; d=json.load(open('$step_dir/run_summary.json')); print(f\" meas_wall={d.get('wall_s',0):.2f}s ns/day={d.get('ns_per_day',0):.2f} us/step={d.get('us_per_step',0):.2f} missed={d.get('missed_pairs','na')} cwarn={d.get('constraint_warnings',-1)} ovf={d.get('overflow_flags',-1)}\")" 2>/dev/null || true)"
    fi
    printf '[AA-M2] %-28s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

SB="$OUTDIR/bin/aa_standalone_bench"
MD="$OUTDIR/bin/aa_md_cli"
LINCS_T="$OUTDIR/bin/aa_lincs_device_test"
PCOUP_T="$OUTDIR/bin/aa_pcouple_device_test"

# ------------------------------------------------------------------------------
# 0. Build binaries + M2 device tests (ZERO -use_fast_math)
# ------------------------------------------------------------------------------
run_step "build_standalone_bench" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_standalone_bench.cu -o "$SB" -lcufft
rc_sb=$?

run_step "build_md_cli" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_md_cli.cu -o "$MD" -lcufft
rc_md=$?

run_step "build_lincs_device_test" 300 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/tests/aa_lincs_device_test.cu -o "$LINCS_T"
if [[ $? -eq 0 && -x "$LINCS_T" ]]; then
    run_step "run_lincs_device_test" 60 "$OUTDIR/unit_tests" "$LINCS_T"
fi

run_step "build_pcouple_device_test" 300 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/tests/aa_pcouple_device_test.cu -o "$PCOUP_T"
if [[ $? -eq 0 && -x "$PCOUP_T" ]]; then
    run_step "run_pcouple_device_test" 60 "$OUTDIR/unit_tests" "$PCOUP_T"
fi

# ------------------------------------------------------------------------------
# 1. Full DDAO Micro-Profile Matrix (21,089 atoms, 4000 steps each)
# ------------------------------------------------------------------------------
if [[ "$rc_sb" -eq 0 && -x "$SB" ]]; then
    for cfg in \
        "prof_ddao_full_fft52_ov0:--fft52 --no-overlap" \
        "prof_ddao_full_fft52_ov1:--fft52" \
        "prof_ddao_full_cufft_ov0:--no-overlap" \
        "prof_ddao_c4x8_fft52_ov0:--cluster4x8 --fft52 --no-overlap"; do
        tag="${cfg%%:*}"
        flags="${cfg#*:}"
        # shellcheck disable=SC2086
        run_step "$tag" 120 "$OUTDIR/$tag" \
            "$SB" --mode profile --dir "$INDIR" --gro "$GRO" $flags --steps 4000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE"
    done
fi

if [[ "$rc_md" -ne 0 || ! -x "$MD" ]]; then
    printf '[AA-M2] ABORT: build_md_cli failed (rc=%d); see %s/suite_summary.json\n' "$rc_md" "$OUTDIR"
    exit 1
fi

# ------------------------------------------------------------------------------
# 2. G0 + G0-L + G0-U Step-0/Step-1 Parity on Full DDAO (incl. solute LINCS!)
# ------------------------------------------------------------------------------
run_step "g0_ddao_full_fft52" 120 "$OUTDIR/g0_ddao_full_fft52" \
    env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_ddao_full_fft52"

run_step "g0_ddao_c4x8_fft52" 120 "$OUTDIR/g0_ddao_c4x8_fft52" \
    env GMX5X_AA_WATER_MODE=cluster4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_ddao_c4x8_fft52"

# ------------------------------------------------------------------------------
# 3. G1-NVE (50,000 steps = 100 ps, 100-step CSV, 500-step TRR -> XTC, spots)
# ------------------------------------------------------------------------------
run_step "g1_nve" 300 "$OUTDIR/g1_nve" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps 50000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
    --trr-every 500 --spot-steps 99,124,249 --out-dir "$OUTDIR/g1_nve"

if [[ -n "$GMX_BIN" ]] && command -v "$GMX_BIN" >/dev/null 2>&1 && [[ -f "$OUTDIR/g1_nve/traj.trr" ]]; then
    if run_step "g1_nve_trjconv_xtc" 120 "$OUTDIR/g1_nve" \
        bash -c 'printf "0\n" | "$1" trjconv -f "$2" -s "$3" -o "$4" -quiet' _ \
        "$GMX_BIN" "$OUTDIR/g1_nve/traj.trr" "$INDIR/$GRO" "$OUTDIR/g1_nve/traj.xtc"; then
        [[ -s "$OUTDIR/g1_nve/traj.xtc" ]] && rm -f "$OUTDIR/g1_nve/traj.trr"
    fi
fi

# ------------------------------------------------------------------------------
# 4. G1-NVT (260,000 steps = 520 ps, exact nvt.tpr ld-seed, 100-step CSV, 1k solute XTC)
# ------------------------------------------------------------------------------
run_step "g1_nvt" 600 "$OUTDIR/g1_nvt" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g1-nvt --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps 260000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
    --nsttcouple 100 --nstcomm 100 --ld-seed "$SEED_NVT" \
    --trr-every 50000 --solute-xtc-every 1000 --spot-steps 99,124,249 \
    --out-dir "$OUTDIR/g1_nvt"

# ------------------------------------------------------------------------------
# 5. G1-NPT + G2 (1,010,000 steps = 2.02 ns per LYRA 0406 P1 pre-registration!)
#    Exact npt.tpr ld-seed=-74518546, nstpcouple=100, 100-step P+V+Density+Bond CSV, 1k solute XTC
# ------------------------------------------------------------------------------
run_step "g1_npt" 1200 "$OUTDIR/g1_npt" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g1-npt --full-ddao --npt --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps "$NPT_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
    --nsttcouple 100 --nstpcouple 100 --nstcomm 100 --ld-seed "$SEED_NPT" \
    --trr-every 200000 --solute-xtc-every 1000 --spot-steps 99,124,249 \
    --out-dir "$OUTDIR/g1_npt"

# ------------------------------------------------------------------------------
# 6. Interleaved Production-Cadence Bench (DDAO NVT & NPT, AB AB AB, >=30 s/leg)
# ------------------------------------------------------------------------------
for rep in $(seq 1 "$BENCH_REPS"); do
    run_step "bench_nvt_r${rep}" 300 "$OUTDIR/bench_nvt_r${rep}" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
        "$MD" --mode bench --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps "$BENCH_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
        --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
        --nsttcouple 100 --nstcomm 100 --ld-seed "$SEED_NVT" --solute-xtc-every 1000 --warmup-epochs 40 \
        --out-dir "$OUTDIR/bench_nvt_r${rep}"

    run_step "bench_npt_r${rep}" 300 "$OUTDIR/bench_npt_r${rep}" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
        "$MD" --mode bench --full-ddao --npt --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps "$BENCH_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
        --nstcalcenergy 5000 --nstenergy 5000 --nstlog 50000 \
        --nsttcouple 100 --nstpcouple 100 --nstcomm 100 --ld-seed "$SEED_NPT" --solute-xtc-every 5000 --warmup-epochs 40 \
        --out-dir "$OUTDIR/bench_npt_r${rep}"
done

write_summary_json
printf '[AA-M2] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
