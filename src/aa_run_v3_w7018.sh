#!/usr/bin/env bash
# AA-M1c (V3) W7018 2x+ Speedup + Hard-Zero Missed-Pairs (G0/G0-T/G1 + Interleaved Bench) Suite.
# Upgrades over m1b (1,539.4 ns/day = 1.422x stock):
#   1. Track-A Zero-Smem/Zero-LDS Poly13 Chebyshev Ewald force (63 regs, 0 B smem, 0 LDS, 784 SASS, max|df|*r^3=6.93e-7<=1e-6)
#   2. Combined O+H1+H2 1-warp/water PME charge spread (1.93x fewer atomics, 40 regs, 960 B smem -> cuts K3a 31us -> ~14us!)
#   3. 8-lane warp-parallel K1_list_rebuild (451us -> ~80us) + Hard-Zero buffers (bufOuter=0.26, bufInner=0.070, nstlist=25, prune=5)
#   4. Proven m1b winner defaults: water=full, pme=fft52, overlap=1 (+26 us/step concurrent K2||K3 overlap!)
#
# Usage:
#   bash src/aa_run_v3_w7018.sh <input_dir> <gunzipped_w7018_start.trr> <out_dir> [gro_file]
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/w7018}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m1c_w7018}"
GRO="${4:-w7018.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
BENCH_NSTEPS="${AA_BENCH_NSTEPS:-750000}"
BENCH_REPS="${AA_BENCH_REPS:-3}"
RUN_G1="${AA_RUN_G1:-1}"
NSTLIST="${AA_NSTLIST:-25}"
PRUNE_STRIDE="${AA_PRUNE:-5}"
NSTTCOUPLE="${AA_NSTTCOUPLE:-100}"
WIN_WATER="${AA_WIN_WATER:-full}"
WIN_PME="${AA_WIN_PME:-fft52}"
WIN_OVL="${AA_WIN_OVERLAP:-1}"
EWALD_MODE="${AA_EWALD_MODE:-poly13}"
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
        "$INDIR" "$GRO" "$STATE_IN" "$ARCH" "$BENCH_NSTEPS" "$NSTLIST" "$PRUNE_STRIDE" "$EWALD_MODE" <<'PY'
import json, os, sys, time
tsv_path, out_json, t0_s, indir, gro, state_in, arch, bench_nsteps, nstlist, prune, emode = sys.argv[1:12]
steps = []
with open(tsv_path, "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if not line:
            continue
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
    "suite": "aa_m1c_v3_w7018",
    "input_dir": indir,
    "gro": gro,
    "state_in": state_in,
    "arch": arch,
    "ewald_mode": emode,
    "nstlist": int(nstlist),
    "prune_stride": int(prune),
    "bench_nsteps": int(bench_nsteps),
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
        extra="$(python3 -c "import json; d=json.load(open('$step_dir/run_summary.json')); print(f\" meas_wall={d.get('wall_s',0):.2f}s ns/day={d.get('ns_per_day',0):.2f} us/step={d.get('us_per_step',0):.2f} missed={d.get('missed_pairs','na')} cwarn={d.get('constraint_warnings',-1)} ovf={d.get('overflow_flags',-1)} dOut={d.get('d_max_outer_nm',0):.4f} dIn={d.get('d_max_inner_nm',0):.4f}\")" 2>/dev/null || true)"
    fi
    printf '[AA-M1c] %-28s rc=%-3d wall=%7ss%s\n' "$name" "$rc" "$wall" "$extra"
    write_summary_json
    return "$rc"
}

SB="$OUTDIR/bin/aa_standalone_bench"
MD="$OUTDIR/bin/aa_md_cli"

# 0. Build V3 binaries (ZERO -use_fast_math)
run_step "build_standalone_bench" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_standalone_bench.cu -o "$SB" -lcufft
rc_sb=$?

run_step "build_md_cli" 600 "$OUTDIR/bin" \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_md_cli.cu -o "$MD" -lcufft
rc_md=$?

# 1. V3 Micro-Profile Matrix (Poly13 vs LUT1536, Combined PME spread, 8-lane K1 rebuild/prune)
if [[ "$rc_sb" -eq 0 && -x "$SB" ]]; then
    for cfg in \
        "prof_full_fft52_poly13_ov1:--water-only --fft52 --poly13" \
        "prof_full_fft52_poly13_ov0:--water-only --fft52 --poly13 --no-overlap" \
        "prof_full_fft52_lut1536_ov1:--water-only --fft52 --lut" \
        "prof_full_cufft_poly13_ov1:--water-only --poly13"; do
        tag="${cfg%%:*}"
        flags="${cfg#*:}"
        # shellcheck disable=SC2086
        run_step "$tag" 120 "$OUTDIR/$tag" \
            "$SB" --mode profile --dir "$INDIR" --gro "$GRO" $flags --steps 4000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE"
    done
fi

if [[ "$rc_md" -ne 0 || ! -x "$MD" ]]; then
    printf '[AA-M1c] ABORT: build_md_cli failed (rc=%d)\n' "$rc_md"
    exit 1
fi

# 2. G0 + G0-L + G0-U Step-0/Step-1 Parity (Poly13 + Combined PME Spread + V2 PFA-52)
run_step "g0_full_fft52" 120 "$OUTDIR/g0_full_fft52" \
    env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
    "$MD" --mode g0 --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
    --out-dir "$OUTDIR/g0_full_fft52"

# 3. G1-NVE (50k) + G1-NVT (260k) with HARD-ZERO missed_pairs audit (nstlist=25, prune=5, spots 99,124,249!)
if [[ "$RUN_G1" != "0" ]]; then
    run_step "g1_nve" 300 "$OUTDIR/g1_nve" \
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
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
        env GMX5X_AA_WATER_MODE="$WIN_WATER" GMX5X_AA_PME_MODE="$WIN_PME" GMX5X_AA_OVERLAP="$WIN_OVL" GMX5X_AA_EWALD_MODE="$EWALD_MODE" \
        "$MD" --mode g1-nvt --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
        --nsteps 260000 --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 \
        --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --trr-every 50000 --spot-steps 99,124,249 \
        --out-dir "$OUTDIR/g1_nvt"
fi

# 4. Interleaved 3-Repeat Production-Cadence Bench (Poly13 vs LUT1536, >=30 s wall/leg even at 3000 ns/day!)
for rep in $(seq 1 "$BENCH_REPS"); do
    for mode_spec in "full:fft52:1:poly13" "full:fft52:1:lut1536"; do
        IFS=: read -r wm pm ov em <<< "$mode_spec"
        tag="bench_r${rep}_${wm}_${pm}_${em}_ov${ov}"
        run_step "$tag" 300 "$OUTDIR/$tag" \
            env GMX5X_AA_WATER_MODE="$wm" GMX5X_AA_PME_MODE="$pm" GMX5X_AA_OVERLAP="$ov" GMX5X_AA_EWALD_MODE="$em" \
            "$MD" --mode bench --water-only --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" \
            --nsteps "$BENCH_NSTEPS" --nstlist "$NSTLIST" --prune "$PRUNE_STRIDE" \
            --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 \
            --nsttcouple "$NSTTCOUPLE" --nstcomm 100 --warmup-epochs 40 \
            --out-dir "$OUTDIR/$tag"
    done
done

write_summary_json
printf '[AA-M1c] SUITE DONE -> %s/suite_summary.json\n' "$OUTDIR"
