#!/usr/bin/env bash
# Lean AA-M5s Probe: Zero-Atomic FullTurbo v2 (Two-Zone [Core|Shell] Full + Tile-K1 + Pillar 1) vs m4ref ($0 stock, ~3 min on g3 285 W!).
# Owned by NOVA (0.5). Zero -use_fast_math. Equilibrated TRR + explicit --full-ddao on EVERY DDAO aa_md_cli line!
# Usage (VERA suite-worker contract):
#   bash src/aa_run_v8_probe.sh <ddao_input_dir> <ddao_start.trr> <out_dir> [gro_file]
set -uo pipefail
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

IN_DDAO="${1:-${AA_INPUT_DIR:-.work/aa_inputs/ddao}}"
TRR_DDAO="${2:-${AA_START_TRR:-}}"
OUT="${3:-${AA_OUT_DIR:-.work/aa_m5s}}"
GRO_DDAO="${4:-${AA_GRO_FILE:-pre_em.gro}}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
STEP_TIMEOUT="${AA_STEP_TIMEOUT:-180}"

mkdir -p "$OUT/bin" "$OUT/logs" "$OUT/g0" "$OUT/smoke"
SUMMARY="$OUT/suite_summary.tsv"
printf "step\trc\twall_s\tnotes\n" > "$SUMMARY"
N_FAILED=0

run_step() {
    local name="$1"; shift
    local log="$OUT/logs/${name}.log"
    local t0 t1 rc note
    t0=$(date +%s)
    echo "[$(date -u +%H:%M:%SZ)] === STEP $name (timeout=${STEP_TIMEOUT}s) ==="
    if command -v stdbuf >/dev/null 2>&1; then
        timeout --signal=TERM --kill-after=15 "$STEP_TIMEOUT" stdbuf -oL -eL "$@" >"$log" 2>&1
    else
        timeout --signal=TERM --kill-after=15 "$STEP_TIMEOUT" "$@" >"$log" 2>&1
    fi
    rc=$?
    t1=$(date +%s)
    note=""
    if [ "$rc" -eq 0 ]; then
        note=$(grep -E "RUN COMPLETE|Throughput|\"pass\"|first_mismatch" "$log" | tail -n 1 | tr '\t\r\n' '   ' | cut -c1-140)
    elif [ "$rc" -eq 124 ]; then
        note="TIMEOUT(${STEP_TIMEOUT}s)"
        N_FAILED=$((N_FAILED + 1))
    else
        note="FAIL(rc=$rc)"
        N_FAILED=$((N_FAILED + 1))
    fi
    printf "%s\t%d\t%d\t%s\n" "$name" "$rc" "$((t1 - t0))" "$note" >> "$SUMMARY"
    echo "[$(date -u +%H:%M:%SZ)] --- DONE $name rc=$rc ($((t1 - t0))s) $note"
    return 0
}

# 1. Build all 4 CUDA targets (ZERO -use_fast_math!)
run_step build_md_cli nvcc -std=c++17 -O3 -arch="$ARCH" -Xptxas -v -Isrc src/aa_md_cli.cu -lcufft -o "$OUT/bin/aa_md_cli"
run_step build_standalone_bench nvcc -std=c++17 -O3 -arch="$ARCH" -Xptxas -v -Isrc src/aa_standalone_bench.cu -lcufft -o "$OUT/bin/aa_standalone_bench"
run_step build_ewald_device_test nvcc -std=c++17 -O3 -arch="$ARCH" -Xptxas -v -Isrc src/tests/aa_ewald_device_test.cu -o "$OUT/bin/aa_ewald_device_test"
run_step build_plain_step_device_test nvcc -std=c++17 -O3 -arch="$ARCH" -Xptxas -v -Isrc src/tests/aa_plain_step_device_test.cu -o "$OUT/bin/aa_plain_step_device_test"

# 2. Device tests (FP64 ref + FullTurbo v2 Two-Zone + Shell-Fallback proof + 10-variant plain-step!)
run_step run_ewald_device_test "$OUT/bin/aa_ewald_device_test"
run_step run_plain_step_device_test "$OUT/bin/aa_plain_step_device_test"

# Equilibrated M0 DDAO start TRR
TRR_ARGS=()
if [ -n "$TRR_DDAO" ] && [ -f "$TRR_DDAO" ]; then
    TRR_ARGS=(--trr "$TRR_DDAO")
fi

# L5-11 10.15M-step g2e-safe buffer presets (>=15% projected margin on all 3 bounds!):
#   25/5 B25: outer 0.29 (17.9%), inner 0.055 (18.2%), sw 0.39 (15.1%)
#   35/7 B35: outer 0.39 (15.6%), inner 0.078 (15.4%), sw 0.52 (15.6%)
B25=(--buf-outer 0.29 --buf-inner 0.055 --buf-sw 0.39)
B35=(--buf-outer 0.39 --buf-inner 0.078 --buf-sw 0.52)

# 3. Equilibrated-TRR per-kernel micro-profiles (ablation: m4ref vs two_zone vs tile_k1 vs fullturbo_v2!)
run_step prof_ddao_m4ref_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --fft52 --lut --nstlist 25 --prune 5 --steps 2000 --overlap-solute 1
run_step prof_ddao_twozone_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --fft52 --lut --two-zone --nstlist 25 --prune 5 "${B25[@]}" --steps 2000 --overlap-solute 1
run_step prof_ddao_tilek1_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --fft52 --lut --tile-k1 --nstlist 25 --prune 5 "${B25[@]}" --steps 2000 --overlap-solute 1
run_step prof_ddao_ft2_lut1536_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --fft52 --lut --tile-k1 --two-zone --nstlist 25 --prune 5 "${B25[@]}" --steps 2000 --overlap-solute 1
run_step prof_ddao_ft2_lutf2_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --fft52 --lut1536f2 --tile-k1 --two-zone --nstlist 25 --prune 5 "${B25[@]}" --steps 2000 --overlap-solute 1
run_step prof_w7018_ft2_lut1536_25_5 "$OUT/bin/aa_standalone_bench" --mode profile --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --water-only --fft52 --lut --tile-k1 --two-zone --nstlist 25 --prune 5 "${B25[@]}" --steps 2000

# 4. Head-to-head real MD benches (120k steps, stock cadence, explicit --full-ddao on EVERY DDAO line!)
DDAO_BASE=(--full-ddao --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}")
COMMON_DDAO=("${DDAO_BASE[@]}" --nsteps 120000 --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --solute-xtc-every 1000 --warmup-epochs 200)
COMMON_W7018=(--dir "$IN_DDAO" --gro "$GRO_DDAO" --water-only --nsteps 120000 --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --warmup-epochs 200)

run_step bench_ddao_m4ref env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=0 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 --out-dir "$OUT/bench_ddao_m4ref"

run_step bench_ddao_p1_only_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 --out-dir "$OUT/bench_ddao_p1_only_25_5"

run_step bench_ddao_tilek1_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/bench_ddao_tilek1_25_5"

run_step bench_ddao_twozone_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/bench_ddao_twozone_25_5"

run_step bench_ddao_ft2_lut1536_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/bench_ddao_ft2_lut1536_25_5"

run_step bench_ddao_ft2_lutf2_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536f2 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/bench_ddao_ft2_lutf2_25_5"

run_step bench_ddao_ft2_lut1536_35_7 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_DDAO[@]}" --nstlist 35 --prune 7 "${B35[@]}" --out-dir "$OUT/bench_ddao_ft2_lut1536_35_7"

# Descriptive water-only benches (no cavity W7018 smokes!)
run_step bench_w7018_m4ref env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_W7018[@]}" --nstlist 25 --prune 5 --out-dir "$OUT/bench_w7018_m4ref"

run_step bench_w7018_ft2_lut1536_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_W7018[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/bench_w7018_ft2_lut1536_25_5"

run_step bench_w7018_ft2_lut1536_35_7 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode bench "${COMMON_W7018[@]}" --nstlist 35 --prune 7 "${B35[@]}" --out-dir "$OUT/bench_w7018_ft2_lut1536_35_7"

# 5. FullTurbo v2 G0 + --dump-list (Tile-K1 outer + Two-Zone inner) + equilibrated DDAO 50k dense-audited smokes!
run_step g0_ddao_ft2_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode g0 --full-ddao --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --nstlist 25 --prune 5 "${B25[@]}" --out-dir "$OUT/g0/ddao_ft2_25_5"

run_step smoke_ddao_ft2_25_5 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode g1-nve --full-ddao --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --nsteps 50000 --nstlist 25 --prune 5 "${B25[@]}" --nstcalcenergy 100 --nstenergy 100 --trr-every 0 --spot-steps 99,104,112 --out-dir "$OUT/smoke/ddao_ft2_25_5"

run_step smoke_ddao_ft2_35_7 env GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=1 GMX5X_AA_TWO_ZONE=1 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=128 GMX5X_AA_PLAIN_CONC=1 \
    "$OUT/bin/aa_md_cli" --mode g1-nve --full-ddao --dir "$IN_DDAO" --gro "$GRO_DDAO" "${TRR_ARGS[@]}" --nsteps 50000 --nstlist 35 --prune 7 "${B35[@]}" --nstcalcenergy 100 --nstenergy 100 --trr-every 0 --spot-steps 104,111,115 --out-dir "$OUT/smoke/ddao_ft2_35_7"

rm -f "$OUT/bin/"* "$OUT"/bench_*/solute.xtc "$OUT"/smoke/*/energies.csv 2>/dev/null || true

echo "=== AA-M5S (FullTurbo v2) PROBE SUMMARY (n_failed=$N_FAILED) ==="
cat "$SUMMARY"
exit $((N_FAILED > 0 ? 1 : 0))
