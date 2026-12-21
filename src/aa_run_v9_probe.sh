#!/usr/bin/env bash
# ZeroAtomic-Turbo (m5t) Head-to-Head Probe: Tier 1 (Zero-Atomic Brick PME + Fused 2D-XY FFT52 + Fast SW/SS+K4)
# AND Tier 2 (3x3x3 CellSlot-PairHalf, water_mode="cellslot", 0 global atomics, 0 ATOMS, 100% bitwise!) vs m4ref!
# ZERO stock runs, ZERO -use_fast_math, --full-ddao on EVERY DDAO aa_md_cli call, ~3.3 min (~$0.015 on g4 285 W).
# Usage (VERA 4-arg worker contract): bash src/aa_run_v9_probe.sh <input_dir> <ddao_start.trr> <out_dir> [gro_file]
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/ddao}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m5t}"
GRO="${4:-pre_em.gro}"
ARCH="${AA_NVCC_ARCH:-sm_89}"

W7_DIR="${AA_W7018_DIR:-$INDIR}"
W7_GRO="${AA_W7018_GRO:-$GRO}"
W7_START="${AA_W7018_START:-}"

BENCH_NSTEPS="${AA_BENCH_NSTEPS:-120000}"
SMOKE_NSTEPS="${AA_SMOKE_NSTEPS:-50000}"

mkdir -p "$OUTDIR/bin" "$OUTDIR/logs" "$OUTDIR/g0" "$OUTDIR/smoke"
STEPS_TSV="$OUTDIR/suite_summary.tsv"
printf 'step\trc\twall_s\tnotes\n' > "$STEPS_TSV"

STATE_ARGS=()
if [[ -n "$STATE_IN" ]]; then
    if [[ "$STATE_IN" == *.trr ]]; then STATE_ARGS=(--trr "$STATE_IN"); else STATE_ARGS=(--frame-prefix "$STATE_IN"); fi
fi
W7_STATE_ARGS=()
if [[ -n "$W7_START" ]]; then
    if [[ "$W7_START" == *.trr ]]; then W7_STATE_ARGS=(--trr "$W7_START"); else W7_STATE_ARGS=(--frame-prefix "$W7_START"); fi
fi
STDBUF_CMD=()
if command -v stdbuf >/dev/null 2>&1; then STDBUF_CMD=(stdbuf -oL); fi

run_step() {
    local name="$1"; local tlim="$2"; shift 2
    local log="$OUTDIR/logs/${name}.log"
    local t0 t1 rc wall note
    t0="$(date +%s)"
    timeout --kill-after=15s "${tlim}s" "$@" > "$log" 2>&1
    rc=$?
    t1="$(date +%s)"
    wall=$((t1 - t0))
    note="$(grep -E 'RUN COMPLETE|Throughput|pass.*true|pass.*false|mismatch' "$log" | tail -n 1 | tr '\t' ' ' | cut -c1-160)"
    printf '%s\t%d\t%d\t%s\n' "$name" "$rc" "$wall" "$note" >> "$STEPS_TSV"
    printf '[M5T] %-32s rc=%-3d wall=%3ds | %s\n' "$name" "$rc" "$wall" "$note"
    return "$rc"
}

MD="$OUTDIR/bin/aa_md_cli"
SB="$OUTDIR/bin/aa_standalone_bench"
ET="$OUTDIR/bin/aa_ewald_device_test"
PT="$OUTDIR/bin/aa_plain_step_device_test"

# 1. Build all 4 CUDA targets (ZERO -use_fast_math, -Xptxas -v)
run_step "build_md_cli" 600 \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc -Xptxas -v src/aa_md_cli.cu -o "$MD" -lcufft
run_step "build_standalone_bench" 600 \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc -Xptxas -v src/aa_standalone_bench.cu -o "$SB" -lcufft
run_step "build_ewald_device_test" 300 \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc -Xptxas -v src/tests/aa_ewald_device_test.cu -o "$ET" -lcufft
run_step "build_plain_step_device_test" 300 \
    nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc -Xptxas -v src/tests/aa_plain_step_device_test.cu -o "$PT"

# 2. Run BOTH device tests (ALL 4 pillars: Brick PME, 2D-XY FFT52, K2_SW LUT+SS/K4, CellSlot FP64 + 0-bit repeat + N1-N4!)
[[ -x "$ET" ]] && run_step "run_ewald_device_test" 120 "$ET"
[[ -x "$PT" ]] && run_step "run_plain_step_device_test" 120 "$PT"

# 3. Equilibrated-TRR per-kernel micro-profiles (m4ref vs Tier 1 vs Tier 2 CellSlot LUT/Poly13)
if [[ -x "$SB" ]]; then
    PROF_TRR=()
    [[ -n "$STATE_IN" && "$STATE_IN" == *.trr ]] && PROF_TRR=(--trr "$STATE_IN")
    run_step "prof_ddao_m4ref_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_t1_full_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --pme-fast --solute-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_t2_cs_lut_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --cellslot --lut --pme-fast --solute-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_t2_cs_poly_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --cellslot --poly13 --pme-fast --solute-fast --nstlist 25 --prune 5 --steps 2000
    W7_PROF_TRR=()
    [[ -n "$W7_START" && "$W7_START" == *.trr ]] && W7_PROF_TRR=(--trr "$W7_START")
    run_step "prof_w7018_t2_cs_lut_25_5" 120 \
        "$SB" --mode profile --water-only --dir "$W7_DIR" --gro "$W7_GRO" "${W7_PROF_TRR[@]}" --fft52 --cellslot --lut --pme-fast --nstlist 25 --prune 5 --steps 2000
fi

# 4. Head-to-Head Production Benches (aa_md_cli --mode bench; EVERY DDAO line includes --full-ddao!)
if [[ -x "$MD" ]]; then
    B25=(--nstlist 25 --prune 5 --buf-outer 0.29 --buf-inner 0.055 --buf-sw 0.39)
    B35=(--nstlist 35 --prune 7 --buf-outer 0.41 --buf-inner 0.078 --buf-sw 0.54)
    DDAO_BASE=(--mode bench --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" --nsteps "$BENCH_NSTEPS" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --solute-xtc-every 1000 --warmup-epochs 200)
    W7_BASE=(--mode bench --water-only --dir "$W7_DIR" --gro "$W7_GRO" "${W7_STATE_ARGS[@]}" --nsteps "$BENCH_NSTEPS" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --warmup-epochs 200)

    # DDAO benches (8 arms: same-boot m4ref @ 25/5 & 35/7 + Tier 1 ablation + Tier 2 CellSlot LUT/Poly @ 25/5 & 35/7)
    run_step "bench_ddao_m4ref" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" --nstlist 25 --prune 5 --out-dir "$OUTDIR/bench_ddao_m4ref"

    run_step "bench_ddao_m4ref_35_7" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_ddao_m4ref_35_7"

    run_step "bench_ddao_t1_pme_only_25_5" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_t1_pme_only_25_5"

    run_step "bench_ddao_t1_full_25_5" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_t1_full_25_5"

    run_step "bench_ddao_t1_full_35_7" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_ddao_t1_full_35_7"

    run_step "bench_ddao_t2_cs_lut_25_5" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_t2_cs_lut_25_5"

    run_step "bench_ddao_t2_cs_poly_25_5" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=poly13 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_t2_cs_poly_25_5"

    run_step "bench_ddao_t2_cs_lut_35_7" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_ddao_t2_cs_lut_35_7"

    # W7018 benches (5 arms: same-boot m4ref @ 25/5 & 35/7 + Tier 1 35/7 + Tier 2 CellSlot 25/5 & 35/7)
    run_step "bench_w7018_m4ref" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" --nstlist 25 --prune 5 --out-dir "$OUTDIR/bench_w7018_m4ref"

    run_step "bench_w7018_m4ref_35_7" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_w7018_m4ref_35_7"

    run_step "bench_w7018_t1_full_35_7" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_w7018_t1_full_35_7"

    run_step "bench_w7018_t2_cs_lut_25_5" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_w7018_t2_cs_lut_25_5"

    run_step "bench_w7018_t2_cs_lut_35_7" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_w7018_t2_cs_lut_35_7"

    # 5. G0 + G0-L list dumps on BOTH Tier 1 (full) AND Tier 2 (cellslot) + L5-11 dense-audited DDAO 50k smokes!
    run_step "g0_ddao_t1_full_25_5" 120 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --out-dir "$OUTDIR/g0/ddao_t1_full_25_5"

    run_step "g0_ddao_t2_cs_lut_25_5" 120 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --out-dir "$OUTDIR/g0/ddao_t2_cs_lut_25_5"

    run_step "smoke_ddao_t1_full_35_7" 180 \
        env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B35[@]}" \
        --nsteps "$SMOKE_NSTEPS" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 0 --spot-steps 104,111,115 --out-dir "$OUTDIR/smoke/ddao_t1_full_35_7"

    run_step "smoke_ddao_t2_cs_lut_25_5" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --nsteps "$SMOKE_NSTEPS" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 0 --spot-steps 99,104,112 --out-dir "$OUTDIR/smoke/ddao_t2_cs_lut_25_5"

    run_step "smoke_ddao_t2_cs_lut_35_7" 180 \
        env GMX5X_AA_WATER_MODE=cellslot GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 GMX5X_AA_PLAIN_STEP=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B35[@]}" \
        --nsteps "$SMOKE_NSTEPS" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 0 --spot-steps 104,111,115 --out-dir "$OUTDIR/smoke/ddao_t2_cs_lut_35_7"
fi

rm -f "$MD" "$SB" "$ET" "$PT" 2>/dev/null || true
printf '[M5T] DONE -> %s\n' "$STEPS_TSV"
