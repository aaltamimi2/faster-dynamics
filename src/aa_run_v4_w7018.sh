#!/usr/bin/env bash
# AA-M3 (W7018) Full-Mode V6 Gate Suite (tag m3f; additive script; ZERO C++/CUDA edits).
# Enforces all 7 conditions of LYRA 20261220_0726 (NEON-approved Option ii):
#   1. Single aa_md_cli build (kept as bin/aa_md_cli.gz) runs every step -> 1 exact W7018-gated ELF for M4 V6.
#   2. Same exact-float32 W7018 --gro and --trr start inputs as m3w.
#   3. G0 in timed mode (full + fft52 + overlap=1 + lut1536 + plain_step=1), incl. step-1 TRR (G0-U) & list dumps (G0-L).
#   4. G0-T --spot-steps 99,124,249 in both g1_nve and g1_nvt.
#   5. G1-NVE (50,000 steps, 10,001 audits) + G1-NVT (260,000 steps, 52,001 audits, --trr-every 50000 -> 5 T5 frames).
#   6. Line-buffered logs/g1_nve.log & logs/g1_nvt.log (stdbuf -oL), bin/aa_md_cli, G0 dir, and all spot files kept.
#   7. Same nstlist=25, prune=5, and M3 buffers (rlist_outer=1.46, rlist_inner=1.255) as M4 timed legs.
# Skips device tests, prof, bench, and NVE trr->xtc (~80 s total on RTX 4070 Ti SUPER).
#
# Usage:
#   bash src/aa_run_v4_w7018.sh <input_dir> <gunzipped_w7018_start.trr> <out_dir> [gro_file]
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/w7018}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m3f_w7018_full}"
GRO="${4:-w7018.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
NSTLIST="${AA_NSTLIST:-25}"
PRUNE_STRIDE="${AA_PRUNE:-5}"
NSTTCOUPLE="${AA_NSTTCOUPLE:-100}"
WIN_WATER="${AA_WIN_WATER:-full}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-1}"
EWALD_MODE="${AA_EWALD_MODE:-lut1536}"
PLAIN_STEP="${AA_PLAIN_STEP:-1}"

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

STDBUF_CMD=()
if command -v stdbuf >/dev/null 2>&1; then
    STDBUF_CMD=(stdbuf -oL)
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
        "$INDIR" "$GRO" "$STATE_IN" "$ARCH" "$NSTLIST" "$PRUNE_STRIDE" "$WIN_WATER" "$WIN_PME" "$EWALD_MODE" "$PLAIN_STEP" <<'PY'
import json, os, sys, time
(tsv_path, out_json, t0_s, indir, gro, state_in, arch,
 nstlist, prune, win_water, win_pme, emode, plain_step) = sys.argv[1:14]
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
    "suite": "aa_v4_w7018_full_gate",
    "input_dir": indir, "gro": gro, "state_in": state_in, "arch": arch,
    "water_mode": win_water, "pme_mode": win_pme, "ewald_mode": emode, "plain_step": int(plain_step),
    "nstlist": int(nstlist), "prune_stride": int(prune),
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
    printf '[AA-M3F] %-28s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

log_gpu_state "start"

MD="$OUTDIR/bin/aa_md_cli"

# 1. Single aa_md_cli build (exact compile flags as m3w & m3d; ZERO -use_fast_math)
run_step "build_md_cli" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_md_cli.cu -o "$MD" -lcufft
rc_md=$?

if [[ "$rc_md" -ne 0 || ! -x "$MD" ]]; then
    printf '[AA-M3F] ABORT: build_md_cli failed (rc=%d)\n' "$rc_md"
    exit 1
fi

# 2. G0 + G0-L + G0-U Step-0/Step-1 Parity in Winning Full Mode (full + fft52 + overlap=1 + lut1536 + plain_step=1)
run_step "g0_full_fft52_lut1536" 120 "$OUTDIR/g0_full_fft52_lut1536" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
        GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "${STDBUF_CMD[@]}" "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_full_fft52_lut1536"

# 3. G1-NVE (50,000 steps, 10,001 GPU audits + G0-T spots 99/124/249; NVE trr->xtc skipped per LYRA 0726)
run_step "g1_nve" 300 "$OUTDIR/g1_nve" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
        GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps 50000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
    --trr-every 0 --spot-steps 99,124,249 --out-dir "$OUTDIR/g1_nve"

# 4. G1-NVT (260,000 steps, 52,001 GPU audits + G0-T spots 99/124/249 + 5 TRR frames with step>0 for T5 A3.1d)
run_step "g1_nvt" 600 "$OUTDIR/g1_nvt" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
        GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "${STDBUF_CMD[@]}" "$MD" --mode g1-nvt --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps 260000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
    --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --trr-every 50000 --spot-steps 99,124,249 \
    --out-dir "$OUTDIR/g1_nvt"

log_gpu_state "end"
write_summary_json
printf '[AA-M3F] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
