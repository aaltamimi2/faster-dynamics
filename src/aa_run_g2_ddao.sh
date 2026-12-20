#!/usr/bin/env bash
# AA-G2 (DDAO) Production Parity Suite (tag g2d; shipped ELF 95fce69e via AA_MD_BIN, NEVER builds!).
# Runs the two remaining DDAO G2 legs on the exact gated m3d full-mode ELF & physics configuration:
#   1. g2_npt (>=1,150,000 steps = 2.30 ns -> 2.10 ns production after 200 ps discard; M0 equil cpt start)
#   2. g2_nvt (>=5,100,000 steps = 10.20 ns -> 10.00 ns production after 200 ps discard; CHTC box AA_G2_START_TRR,
#              --solute-xtc-every 1000, --spot-steps 0 --trr-every 0 for step-0 x/v/f/box start-link verification)
# Optional step 0 (AA_G2_RUN_G0_LINK=1): 1-second --mode g0 on AA_G2_START_TRR for bitwise pre-wrap x0 TRR frame 0.
#
# Usage:
#   AA_MD_BIN=/path/to/aa_md_cli AA_G2_START_TRR=/path/to/ddao_chtc.trr \
#     bash src/aa_run_g2_ddao.sh <input_dir> <m0_ddao_start.trr> <out_dir> [gro_file]
set -u

INDIR="${1:-in/ddao}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/g2_ddao}"
GRO="${4:-pre_em.gro}"

MD="${AA_MD_BIN:-}"
G2_START_TRR="${AA_G2_START_TRR:-}"

WIN_WATER="${AA_WIN_WATER:-full}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-1}"
EWALD_MODE="${AA_EWALD_MODE:-lut1536}"
PLAIN_STEP="${AA_PLAIN_STEP:-1}"
NSTLIST="${AA_NSTLIST:-25}"
PRUNE_STRIDE="${AA_PRUNE:-5}"
NSTTCOUPLE="${AA_NSTTCOUPLE:-100}"
NSTPCOUPLE="${AA_NSTPCOUPLE:-100}"
NSTCALC="${AA_NSTCALCENERGY:-100}"
NSTENERGY="${AA_NSTENERGY:-100}"
NSTLOG="${AA_NSTLOG:-100}"
NPT_NSTEPS="${AA_G2_NPT_NSTEPS:-1150000}"
NVT_NSTEPS="${AA_G2_NVT_NSTEPS:-5100000}"
SEED_NPT="${AA_LD_SEED_NPT:--74518546}"
SEED_NVT="${AA_LD_SEED_NVT:--103688710}"
NPT_TRR_EVERY="${AA_G2_NPT_TRR_EVERY:-0}"
RUN_G0_LINK="${AA_G2_RUN_G0_LINK:-0}"

mkdir -p "$OUTDIR/logs"
STEPS_TSV="$OUTDIR/logs/steps.tsv"
: > "$STEPS_TSV"
SUITE_T0="$(date +%s.%N)"

if [[ -z "$MD" || ! -x "$MD" ]]; then
    printf '[AA-G2D] ABORT: AA_MD_BIN missing or not executable (%s)\n' "$MD" >&2
    exit 1
fi
if [[ -z "$G2_START_TRR" || ! -f "$G2_START_TRR" ]]; then
    printf '[AA-G2D] ABORT: AA_G2_START_TRR missing (%s)\n' "$G2_START_TRR" >&2
    exit 1
fi

MD_SHA="$(sha256sum "$MD" | awk '{print $1}')"
G2_TRR_SHA="$(sha256sum "$G2_START_TRR" | awk '{print $1}')"
printf 'md_bin=%s\nmd_elf_sha256=%s\ng2_start_trr=%s\ng2_start_trr_sha256=%s\n' \
    "$MD" "$MD_SHA" "$G2_START_TRR" "$G2_TRR_SHA" > "$OUTDIR/logs/inputs_sha256.txt"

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
        "$INDIR" "$GRO" "$STATE_IN" "$G2_START_TRR" "$G2_TRR_SHA" "$MD" "$MD_SHA" \
        "$WIN_WATER" "$WIN_PME" "$EWALD_MODE" "$PLAIN_STEP" "$NSTLIST" "$PRUNE_STRIDE" \
        "$NPT_NSTEPS" "$NVT_NSTEPS" "$SEED_NPT" "$SEED_NVT" <<'PY'
import json, os, sys, time
(tsv_path, out_json, t0_s, indir, gro, state_in, g2_trr, g2_trr_sha, md_bin, md_sha,
 win_water, win_pme, emode, plain_step, nstlist, prune,
 npt_nsteps, nvt_nsteps, seed_npt, seed_nvt) = sys.argv[1:21]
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
    "suite": "aa_g2_ddao",
    "input_dir": indir, "gro": gro, "state_in": state_in,
    "g2_start_trr": g2_trr, "g2_start_trr_sha256": g2_trr_sha,
    "md_bin": md_bin, "md_elf_sha256": md_sha,
    "water_mode": win_water, "pme_mode": win_pme, "ewald_mode": emode, "plain_step": int(plain_step),
    "nstlist": int(nstlist), "prune_stride": int(prune),
    "npt_nsteps": int(npt_nsteps), "nvt_nsteps": int(nvt_nsteps),
    "ld_seed_npt": int(seed_npt), "ld_seed_nvt": int(seed_nvt),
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
    printf '[AA-G2D] %-24s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

log_gpu_state "start"
printf '[AA-G2D] Shipped ELF: %s (sha256=%s)\n' "$MD" "$MD_SHA"
printf '[AA-G2D] G2-NVT TRR : %s (sha256=%s)\n' "$G2_START_TRR" "$G2_TRR_SHA"

# 0. Optional bitwise pre-wrap step-0 TRR link check on AA_G2_START_TRR (enable via AA_G2_RUN_G0_LINK=1)
if [[ "$RUN_G0_LINK" != "0" ]]; then
    run_step "g0_chtc_link" 120 "$OUTDIR/g0_chtc_link" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
            GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" --trr "$G2_START_TRR" \
        --out-dir "$OUTDIR/g0_chtc_link"
fi

# 1. G2-NPT (>= 1,150,000 steps = 2.30 ns -> 2.10 ns production after 200 ps discard; ~3.2 min)
run_step "g2_npt" 900 "$OUTDIR/g2_npt" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
        GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "${STDBUF_CMD[@]}" "$MD" --mode g2-npt --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --nsteps "$NPT_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
    --nstcalcenergy "$NSTCALC" --nstenergy "$NSTENERGY" --nstlog "$NSTLOG" \
    --nsttcouple "$NSTTCOUPLE" --nstpcouple "$NSTPCOUPLE" --nstcomm 100 \
    --ld-seed "$SEED_NPT" --trr-every "$NPT_TRR_EVERY" --solute-xtc-every 1000 \
    --out-dir "$OUTDIR/g2_npt"

# 2. G2-NVT (>= 5,100,000 steps = 10.20 ns -> 10.00 ns production on CHTC box; --spot-steps 0 for x/v/f/box link; ~14.2 min)
run_step "g2_nvt" 2400 "$OUTDIR/g2_nvt" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" \
        GMX5X_AA_EWALD_MODE="$EWALD_MODE" GMX5X_AA_PLAIN_STEP="$PLAIN_STEP" \
    "${STDBUF_CMD[@]}" "$MD" --mode g2-nvt --full-ddao --dir "$INDIR" --gro "$GRO" --trr "$G2_START_TRR" \
    --nsteps "$NVT_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
    --nstcalcenergy "$NSTCALC" --nstenergy "$NSTENERGY" --nstlog "$NSTLOG" \
    --nsttcouple "$NSTTCOUPLE" --nstcomm 100 \
    --ld-seed "$SEED_NVT" --trr-every 0 --solute-xtc-every 1000 --spot-steps 0 \
    --out-dir "$OUTDIR/g2_nvt"

log_gpu_state "end"
write_summary_json
printf '[AA-G2D] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
