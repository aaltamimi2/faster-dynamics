#!/usr/bin/env bash
# AA-M1b (V2) W7018 Breakthrough Probe + Formal G0/G1 + Interleaved Bench Suite.
# Tests V2 optimizations on Track A (exact stock 2026.4 Hamiltonian, ZERO -use_fast_math):
#   1. Track-A Minimax N=1536 shared-memory g(r^2) LUT (288 SASS insns, 1 MUFU.RSQ/pair, max |df|*r^3=8.72e-7 <= 1e-6)
#   2. V2 Zero-Smem Register Warp-Shuffle Good-Thomas PFA-52 (169-176 blocks across all SMs, 0 barriers)
#   3. 8-lane warp-parallel K1_list_prune (coalesced uint16_t loads + warp-ballot compaction)
#   4. Deadlock-free Full-list zero-atomic NB + serial (overlap=0) vs concurrent (overlap=1) A/B
#   5. Real GPU warp-bitset exact O(N^2) pair-list audit + sticky constraint_warnings (closes LYRA H2/H4!)
#
# Usage (identical contract to aa_run_m1_suite.sh):
#   bash src/aa_run_v2_probe.sh <input_dir> <gunzipped_w7018_s0.trr_or_frame_prefix> <out_dir> [gro_file]
# Env knobs (AA_* only, safe for plan-suite --env):
#   AA_NVCC_ARCH=sm_89          (default sm_89)
#   AA_BENCH_NSTEPS=500000      (default 500000 -> >=30s/leg even at 2500 ns/day)
#   AA_BENCH_REPS=3             (default 3 interleaved repeats)
#   AA_RUN_G1=1                 (default 1: run G1-NVE 50k + G1-NVT 260k with real GPU audit; 0=probe-only)
#   AA_WIN_WATER=full           (default full)
#   AA_WIN_PME=fft52            (default fft52)
#   AA_WIN_OVERLAP=0            (default 0)
#   AA_EWALD_LUT=1              (default 1)
#   AA_NSTTCOUPLE=100           (default 100)
#   AA_PRUNE=10                 (default 10)
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/w7018}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m1b_w7018}"
GRO="${4:-w7018.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
BENCH_NSTEPS="${AA_BENCH_NSTEPS:-500000}"
BENCH_REPS="${AA_BENCH_REPS:-3}"
RUN_G1="${AA_RUN_G1:-1}"
NSTTCOUPLE="${AA_NSTTCOUPLE:-100}"
PRUNE_STRIDE="${AA_PRUNE:-10}"
WIN_WATER="${AA_WIN_WATER:-full}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-0}"
EWALD_LUT="${AA_EWALD_LUT:-1}"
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
        "$INDIR" "$GRO" "$STATE_IN" "$ARCH" "$BENCH_NSTEPS" "$NSTTCOUPLE" "$EWALD_LUT" <<'PY'
import json, os, sys, time
tsv_path, out_json, t0_s, indir, gro, state_in, arch, bench_nsteps, nsttcouple, ewald_lut = sys.argv[1:11]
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
    "suite": "aa_m1b_v2_w7018",
    "input_dir": indir,
    "gro": gro,
    "state_in": state_in,
    "arch": arch,
    "ewald_lut": int(ewald_lut),
    "bench_nsteps": int(bench_nsteps),
    "nsttcouple": int(nsttcouple),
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
    printf '[AA-M1b] %-28s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

SB="$OUTDIR/bin/aa_standalone_bench"
MD="$OUTDIR/bin/aa_md_cli"

# ------------------------------------------------------------------------------
# 0. Build V2 binaries (ZERO -use_fast_math)
# ------------------------------------------------------------------------------
run_step "build_standalone_bench" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_standalone_bench.cu -o "$SB" -lcufft
rc_sb=$?

run_step "build_md_cli" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_md_cli.cu -o "$MD" -lcufft
rc_md=$?

# ------------------------------------------------------------------------------
# 1. V2 Kernel & PME Sub-Profile Matrix (W7018, 4000 steps each, ~5s total)
# ------------------------------------------------------------------------------
if [[ "$rc_sb" -eq 0 && -x "$SB" ]]; then
    for cfg in \
        "prof_full_fft52_ov0:--water-only --fft52 --no-overlap" \
        "prof_full_fft52_ov1:--water-only --fft52" \
        "prof_full_fft52_nolut_ov0:--water-only --fft52 --no-overlap --no-lut" \
        "prof_full_cufft_ov0:--water-only --no-overlap" \
        "prof_c4x8_fft52_ov0:--water-only --cluster4x8 --fft52 --no-overlap" \
        "prof_c4x8_cufft_ov0:--water-only --cluster4x8 --no-overlap"; do
        tag="${cfg%%:*}"
        flags="${cfg#*:}"
        # shellcheck disable=SC2086
        run_step "$tag" 120 "$OUTDIR/$tag" \
            "$SB" --mode profile --dir "$INDIR" --gro "$GRO" $flags --steps 4000 --nstlist 100 --prune "$PRUNE_STRIDE"
    done
fi

if [[ "$rc_md" -ne 0 || ! -x "$MD" ]]; then
    printf '[AA-M1b] ABORT: build_md_cli failed (rc=%d); see %s/suite_summary.json\n' "$rc_md" "$OUTDIR"
    exit 1
fi

# ------------------------------------------------------------------------------
# 2. G0 + G0-L + G0-U Step-0/Step-1 Parity (real GPU audit, LUT1536 + V2 PFA-52)
# ------------------------------------------------------------------------------
run_step "g0_full_fft52" 120 "$OUTDIR/g0_full_fft52" \
    env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=0 GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
    "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_full_fft52"

run_step "g0_c4x8_fft52" 120 "$OUTDIR/g0_c4x8_fft52" \
    env GMX5X_AA_WATER_MODE=cluster4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=0 GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
    "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_c4x8_fft52"

# ------------------------------------------------------------------------------
# 3. G1-NVE (50k) + G1-NVT (260k) with REAL GPU AUDIT (closes H2/H4 on V2 binary!)
# ------------------------------------------------------------------------------
if [[ "$RUN_G1" != "0" ]]; then
    run_step "g1_nve" 300 "$OUTDIR/g1_nve" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
        "$MD" --mode g1-nve --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps 50000 --nstlist 100 --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 500 --spot-steps 99,124,250 --out-dir "$OUTDIR/g1_nve"

    if [[ -n "$GMX_BIN" ]] && command -v "$GMX_BIN" >/dev/null 2>&1 && [[ -f "$OUTDIR/g1_nve/traj.trr" ]]; then
        run_step "g1_nve_trjconv_xtc" 120 "$OUTDIR/g1_nve" \
            bash -c 'printf "0\n" | "$1" trjconv -f "$2" -s "$3" -o "$4" -quiet' _ \
            "$GMX_BIN" "$OUTDIR/g1_nve/traj.trr" "$INDIR/$GRO" "$OUTDIR/g1_nve/traj.xtc"
    fi

    run_step "g1_nvt" 900 "$OUTDIR/g1_nvt" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
        "$MD" --mode g1-nvt --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps 260000 --nstlist 100 --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
        --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --trr-every 50000 --spot-steps 99,124,250 \
        --out-dir "$OUTDIR/g1_nvt"
fi

# ------------------------------------------------------------------------------
# 4. Interleaved Production-Cadence Bench (exact w7018/md.mdp cadence, >=30s/leg)
# ------------------------------------------------------------------------------
for rep in $(seq 1 "$BENCH_REPS"); do
    for mode_spec in "full:fft52:0" "full:fft52:1" "full:cufft:0"; do
        IFS=: read -r wm pm ov <<< "$mode_spec"
        tag="bench_r${rep}_${wm}_${pm}_ov${ov}"
        run_step "$tag" 300 "$OUTDIR/$tag" \
            env GMX5X_AA_WATER_MODE="$wm" GMX5X_AA_PME_MODE="$pm" GMX5X_AA_OVERLAP="$ov" GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
            "$MD" --mode bench --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
            --nsteps "$BENCH_NSTEPS" --nstlist 100 --prune "$PRUNE_STRIDE" \
            --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
            --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --warmup-epochs 20 \
            --out-dir "$OUTDIR/$tag"
    done
done

# Single diagnostic bench leg for cluster4x8+fft52+ov0 with LUT1536 + V2 PFA-52
run_step "bench_r1_cluster4x8_fft52_ov0" 300 "$OUTDIR/bench_r1_cluster4x8_fft52_ov0" \
    env GMX5X_AA_WATER_MODE=cluster4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=0 GMX5X_AA_EWALD_LUT="$EWALD_LUT" \
    "$MD" --mode bench --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps "$BENCH_NSTEPS" --nstlist 100 --prune "$PRUNE_STRIDE" \
    --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
    --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --warmup-epochs 20 \
    --out-dir "$OUTDIR/bench_r1_cluster4x8_fft52_ov0"

write_summary_json
printf '[AA-M1b] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
