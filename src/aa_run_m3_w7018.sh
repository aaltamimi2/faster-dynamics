#!/usr/bin/env bash
# AA-M3 (W7018) 2.0x+ Push + Hard-Zero Missed-Pairs Verification & Paired Interleaved Bench Suite.
# Upgrades over m1c (all gates PASS):
#   1. Parity-Balanced 8-Lane Half-List K2_WW_half (64 regs, 0 B spills, 2x fewer pairs, 2x faster prune, half FP32 power!)
#   2. Zero-Stack (STACK:0) Combined O+H1+H2 PME Spread (864 B smem, 0 B spills) + V2 PFA-52
#   3. VERA's M3 enqueueStepPlain + plainMask graph-keyed epochs (2 kernels instead of 6-9 on 98% of steps!)
#   4. Strict Track-A expf (<= 2 ULP), ewald_mode/water_mode JSON receipts, & real GPU device tests (aa_ewald + aa_plain_step)
#
# Usage:
#   bash src/aa_run_m3_w7018.sh <input_dir> <gunzipped_w7018_start.trr> <out_dir> [gro_file]
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/w7018}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m3_w7018}"
GRO="${4:-w7018.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
BENCH_NSTEPS="${AA_BENCH_NSTEPS:-750000}"
BENCH_REPS="${AA_BENCH_REPS:-3}"
RUN_G1="${AA_RUN_G1:-1}"
NSTLIST="${AA_NSTLIST:-25}"
PRUNE_STRIDE="${AA_PRUNE:-5}"
NSTTCOUPLE="${AA_NSTTCOUPLE:-100}"
WIN_WATER="${AA_WIN_WATER:-half}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-1}"
EWALD_MODE="${AA_EWALD_MODE:-lut1536}"
PLAIN_STEP="${AA_PLAIN_STEP:-1}"
GMX_BIN="${GMX_BIN:-}"

mkdir -p "$OUTDIR/bin" "$OUTDIR/logs" "$OUTDIR/unit_tests"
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

log_gpu_state() {
    local label="$1"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=timestamp,name,power.limit,power.default_limit,power.draw,clocks.gr,clocks.max.gr,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader \
            | sed "s/^/[$label] /" >> "$OUTDIR/logs/gpu_telemetry.log"
    fi
}

write_summary_json() {
    python3 - "$STEPS_TSV" "$OUTDIR/suite_summary.json" "$SUITE_T0" \
        "$INDIR" "$GRO" "$STATE_IN" "$ARCH" "$BENCH_NSTEPS" "$NSTLIST" "$PRUNE_STRIDE" "$WIN_WATER" "$EWALD_MODE" "$PLAIN_STEP" <<'PY'
import json, os, sys, time
(tsv_path, out_json, t0_s, indir, gro, state_in, arch,
 bench_nsteps, nstlist, prune, win_water, emode, plain_step) = sys.argv[1:14]
steps = []
with open(tsv_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line: continue
        name, rc_s, wall_s, step_dir, log_path = line.split("\t")
        rec = {"step": name, "rc": int(rc_s), "wall_s": round(float(wall_s), 3), "out_dir": step_dir, "log": log_path}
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
    "suite": "aa_m3_w7018",
    "input_dir": indir, "gro": gro, "state_in": state_in, "arch": arch,
    "water_mode": win_water, "ewald_mode": emode, "plain_step": int(plain_step),
    "nstlist": int(nstlist), "prune_stride": int(prune), "bench_nsteps": int(bench_nsteps),
    "total_wall_s": round(time.time() - float(t0_s), 3),
    "n_steps": len(steps),
    "n_failed": sum(1 for s in steps if s["rc"] != 0),
    "steps": steps,
}
part = out_json + ".part"
with open(part, "w", encoding="utf-8") as wf:
    json.dump(summary, wf, indent=2); wf.write("\n")
os.replace(part, out_json)
PY
}

run_step() {
    local name="$1"; local tlim="$2"; local step_dir="$3"; shift 3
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
        extra="$(python3 -c "import json; d=json.load(open('$step_dir/run_summary.json')); print(f\" meas_wall={d.get('wall_s',0):.2f}s ns/day={d.get('ns_per_day',0):.2f} us/step={d.get('us_per_step',0):.2f} missed={d.get('missed_pairs','na')} cwarn={d.get('constraint_warnings',-1)} ovf={d.get('overflow_flags',-1)} dOut={d.get('d_max_outer_nm',0):.4f} dIn={d.get('d_max_inner_nm',0):.4f}\")" 2>/dev/null || true)"
    fi
    printf '[AA-M3W] %-30s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

log_gpu_state "start"

SB="$OUTDIR/bin/aa_standalone_bench"
MD="$OUTDIR/bin/aa_md_cli"
EWALD_T="$OUTDIR/bin/aa_ewald_device_test"
PLAIN_T="$OUTDIR/bin/aa_plain_step_device_test"

# 0. Build M3 binaries & GPU device tests (ZERO -use_fast_math)
run_step "build_standalone_bench" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_standalone_bench.cu -o "$SB" -lcufft
rc_sb=$?

run_step "build_md_cli" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_md_cli.cu -o "$MD" -lcufft
rc_md=$?

run_step "build_ewald_device_test" 300 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/tests/aa_ewald_device_test.cu -o "$EWALD_T"
if [[ $? -eq 0 && -x "$EWALD_T" ]]; then
    run_step "run_ewald_device_test" 60 "$OUTDIR/unit_tests" "$EWALD_T"
fi

run_step "build_plain_step_device_test" 300 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/tests/aa_plain_step_device_test.cu -o "$PLAIN_T"
if [[ $? -eq 0 && -x "$PLAIN_T" ]]; then
    run_step "run_plain_step_device_test" 60 "$OUTDIR/unit_tests" "$PLAIN_T"
fi

# 1. M3 Micro-Profile Matrix (Parity Half-List vs Full-List, LUT1536 vs Poly13, Zero-Stack Combined PME Spread)
if [[ "$rc_sb" -eq 0 && -x "$SB" ]]; then
    for cfg in \
        "prof_half_fft52_lut1536_ov1:--water-only --half-list --fft52 --lut" \
        "prof_half_fft52_poly13_ov1:--water-only --half-list --fft52 --poly13" \
        "prof_full_fft52_lut1536_ov1:--water-only --fft52 --lut" \
        "prof_half_fft52_lut1536_ov0:--water-only --half-list --fft52 --lut --no-overlap"; do
        tag="${cfg%%:*}"
        flags="${cfg#*:}"
        # shellcheck disable=SC2086
        run_step "$tag" 120 "$OUTDIR/$tag" \
            "$SB" --mode profile --dir "$INDIR" --gro "$GRO" $flags --steps 4000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE"
    done
fi

if [[ "$rc_md" -ne 0 || ! -x "$MD" ]]; then
    printf '[AA-M3W] ABORT: build_md_cli failed (rc=%d)\n' "$rc_md"
    exit 1
fi

# 2. G0 + G0-L + G0-U Step-0/Step-1 Parity (Parity Half-List + LUT1536 & Poly13)
run_step "g0_half_fft52_lut1536" 120 "$OUTDIR/g0_half_fft52_lut1536" \
    env GMX5X_AA_WATER_MODE=half GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_half_fft52_lut1536"

run_step "g0_half_fft52_poly13" 120 "$OUTDIR/g0_half_fft52_poly13" \
    env GMX5X_AA_WATER_MODE=half GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_EWALD_MODE=poly13 GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_half_fft52_poly13"

# 3. G1-NVE (50k) + G1-NVT (260k) on Winning M3 Config with Full Hard-Zero GPU Audit
if [[ "$RUN_G1" != "0" ]]; then
    run_step "g1_nve" 300 "$OUTDIR/g1_nve" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
        "$MD" --mode g1-nve --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps 50000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 500 --spot-steps 99,124,249 --out-dir "$OUTDIR/g1_nve"

    if [[ -n "$GMX_BIN" ]] && command -v "$GMX_BIN" >/dev/null 2>&1 && [[ -f "$OUTDIR/g1_nve/traj.trr" ]]; then
        if run_step "g1_nve_trjconv_xtc" 120 "$OUTDIR/g1_nve" \
            bash -c 'printf "0\n" | "$1" trjconv -f "$2" -s "$3" -o "$4" -quiet' _ \
            "$GMX_BIN" "$OUTDIR/g1_nve/traj.trr" "$INDIR/$GRO" "$OUTDIR/g1_nve/traj.xtc"; then
            [[ -s "$OUTDIR/g1_nve/traj.xtc" ]] && rm -f "$OUTDIR/g1_nve/traj.trr"
        fi
    fi

    run_step "g1_nvt" 600 "$OUTDIR/g1_nvt" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
        "$MD" --mode g1-nvt --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps 260000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
        --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --trr-every 50000 --spot-steps 99,124,249 \
        --out-dir "$OUTDIR/g1_nvt"
fi

# 4. Interleaved 3-Repeat Production-Cadence Bench (Half+LUT1536 vs Half+Poly13 vs Full+LUT1536, >=30 s wall/leg!)
log_gpu_state "pre_bench"
for rep in $(seq 1 "$BENCH_REPS"); do
    for mode_spec in "half:fft52:1:lut1536:1" "half:fft52:1:poly13:1" "full:fft52:1:lut1536:1"; do
        IFS=: read -r wm pm ov em ps <<< "$mode_spec"
        tag="bench_r${rep}_${wm}_${pm}_${em}_p${ps}"
        run_step "$tag" 300 "$OUTDIR/$tag" \
            env GMX5X_AA_WATER_MODE="$wm" GMX5X_AA_PME_MODE="$pm" GMX5X_AA_OVERLAP="$ov" GMX5X_AA_EWALD_MODE="$em" GMX5X_AA_PLAIN_STEP="$ps" \
            "$MD" --mode bench --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
            --nsteps "$BENCH_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
            --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
            --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --warmup-epochs 40 \
            --out-dir "$OUTDIR/$tag"
    done
done
# 1 ablation leg (plain=0) to measure exact enqueueStepPlain gain
run_step "bench_ablate_half_lut1536_p0" 300 "$OUTDIR/bench_ablate_half_lut1536_p0" \
    env GMX5X_AA_WATER_MODE=half GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_PLAIN_STEP=0 \
    "$MD" --mode bench --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps "$BENCH_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
    --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
    --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --warmup-epochs 40 \
    --out-dir "$OUTDIR/bench_ablate_half_lut1536_p0"

log_gpu_state "end"
write_summary_json
printf '[AA-M3W] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
