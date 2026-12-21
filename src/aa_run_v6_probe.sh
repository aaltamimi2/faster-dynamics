#!/usr/bin/env bash
# AA-M5-1b Probe (m5q, $0 stock, ~4-5 min): Verifies branchless FSEL fix + Single-Pass 16-lane Prune +
# Ultra-Compact Cubic-64 (1 KB smem, 1 LDS.128 + 3 FMAs) + BlockSize=64 Single-Wave + Universal solOnPme +
# LYRA L5-1..L5-10 live-array negative controls (N1-N4) & 0942 fixes!
# Usage (VERA suite-worker contract):
#   bash src/aa_run_v6_probe.sh <ddao_input_dir> <ddao_start.trr> <out_dir> [gro_file]
set -uo pipefail
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

IN_DDAO="${1:-${AA_INPUT_DIR:-.work/aa_inputs/ddao}}"
TRR_DDAO="${2:-${AA_START_TRR:-}}"
OUT="${3:-${AA_OUT_DIR:-.work/aa_m5q}}"
GRO_DDAO="${4:-${AA_GRO_FILE:-pre_em.gro}}"
ARCH="${AA_NVCC_ARCH:-sm_89}"
IN_W7018="${AA_W7018_INPUT_DIR:-$IN_DDAO}"
GRO_W7018="${AA_W7018_GRO_FILE:-$GRO_DDAO}"
TRR_W7018="${AA_W7018_START_TRR:-}"
BENCH_STEPS="${AA_BENCH_STEPS:-120000}"
BENCH_WARMUP="${AA_BENCH_WARMUP:-200}"

mkdir -p "$OUT/bin" "$OUT/logs" "$OUT/smoke"
STEPS_TSV="$OUT/logs/steps.tsv"
echo -e "step\trc\twall_s\tnotes" > "$STEPS_TSV"
N_FAILED=0

run_step() {
    local name="$1"; shift
    local to_s="$1"; shift
    local logf="$OUT/logs/${name}.log"
    local t0 t1 rc
    t0=$(date +%s)
    echo "[$(date -u +%H:%M:%SZ)] === STEP $name (timeout=${to_s}s) ==="
    timeout --kill-after=15 "$to_s" "$@" > "$logf" 2>&1
    rc=$?
    t1=$(date +%s)
    local dt=$((t1 - t0))
    local note=""
    if [ $rc -ne 0 ]; then
        N_FAILED=$((N_FAILED + 1))
        note="FAIL(rc=$rc)"
    else
        note=$(grep -E "RUN COMPLETE|Throughput|\"pass\"" "$logf" | tail -n 1 | tr '\t\n' '  ' | cut -c1-140 || true)
    fi
    echo -e "${name}\t${rc}\t${dt}\t${note}" >> "$STEPS_TSV"
    echo "[$(date -u +%H:%M:%SZ)] --- DONE $name rc=$rc (${dt}s) $note"
    return $rc
}

# 1. Build all M5-1b binaries (ZERO -use_fast_math!)
NVCC_FLAGS=(-std=c++17 -O3 "-arch=${ARCH}" -Isrc)
run_step build_md_cli 180 nvcc "${NVCC_FLAGS[@]}" -Xptxas -v src/aa_md_cli.cu -lcufft -o "$OUT/bin/aa_md_cli"
run_step build_standalone_bench 180 nvcc "${NVCC_FLAGS[@]}" src/aa_standalone_bench.cu -lcufft -o "$OUT/bin/aa_standalone_bench"
run_step build_ewald_device_test 180 nvcc "${NVCC_FLAGS[@]}" src/tests/aa_ewald_device_test.cu -lcufft -o "$OUT/bin/aa_ewald_device_test"
run_step build_plain_step_device_test 180 nvcc "${NVCC_FLAGS[@]}" src/tests/aa_plain_step_device_test.cu -o "$OUT/bin/aa_plain_step_device_test"

# 2. Device unit tests (Ewald + Cubic64 + L5-5 Ownership + L5-10 Live Controls N1-N4 + Pillar 1 Plain-Step!)
if [ -x "$OUT/bin/aa_ewald_device_test" ]; then
    run_step run_ewald_device_test 120 "$OUT/bin/aa_ewald_device_test"
fi
if [ -x "$OUT/bin/aa_plain_step_device_test" ]; then
    run_step run_plain_step_device_test 120 "$OUT/bin/aa_plain_step_device_test"
fi

# 3. Isolated per-kernel micro-profiles (40/8 safe buffers)
BENCH_BIN="$OUT/bin/aa_standalone_bench"
if [ -x "$BENCH_BIN" ]; then
    P40=(--mode profile --steps 4000 --nstlist 40 --prune 8 --buf-outer 0.38 --buf-inner 0.080 --buf-sw 0.52 --fft52)
    run_step prof_ddao_full_lut1536  120 "$BENCH_BIN" "${P40[@]}" --dir "$IN_DDAO" --gro "$GRO_DDAO" --lut
    run_step prof_ddao_full_cubic64  120 "$BENCH_BIN" "${P40[@]}" --dir "$IN_DDAO" --gro "$GRO_DDAO" --cubic64
    run_step prof_ddao_quad_cubic64  120 "$BENCH_BIN" "${P40[@]}" --dir "$IN_DDAO" --gro "$GRO_DDAO" --quad4x8 --cubic64
    run_step prof_ddao_quad_poly13   120 "$BENCH_BIN" "${P40[@]}" --dir "$IN_DDAO" --gro "$GRO_DDAO" --quad4x8 --poly13
    run_step prof_w7018_full_cubic64 120 "$BENCH_BIN" "${P40[@]}" --water-only --dir "$IN_W7018" --gro "$GRO_W7018" --cubic64
    run_step prof_w7018_quad_cubic64 120 "$BENCH_BIN" "${P40[@]}" --water-only --dir "$IN_W7018" --gro "$GRO_W7018" --quad4x8 --cubic64
fi

# 4. Real aa_md_cli --mode bench head-to-head matrix (stock cadence + DDAO solute-xtc-every 1000!)
CLI="$OUT/bin/aa_md_cli"
DDAO_START=(--full-ddao --dir "$IN_DDAO" --gro "$GRO_DDAO")
[ -n "$TRR_DDAO" ] && DDAO_START+=(--trr "$TRR_DDAO")
W7018_START=(--water-only --dir "$IN_W7018" --gro "$GRO_W7018")
[ -n "$TRR_W7018" ] && W7018_START+=(--trr "$TRR_W7018")

CAD_DDAO=(--mode bench --nsteps "$BENCH_STEPS" --warmup-epochs "$BENCH_WARMUP" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --solute-xtc-every 1000)
CAD_W7018=(--mode bench --nsteps "$BENCH_STEPS" --warmup-epochs "$BENCH_WARMUP" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100)

# Safe LYRA-checked L5-11 Verlet buffers: 40/8 (OO 0.38, in 0.080, SW 0.52) and 50/10 (OO 0.44, in 0.100, SW 0.60)
B40=(--nstlist 40 --prune 8  --buf-outer 0.38 --buf-inner 0.080 --buf-sw 0.52 --plain-block 128 --plain-conc 1 --overlap-solute 1)
B50=(--nstlist 50 --prune 10 --buf-outer 0.44 --buf-inner 0.100 --buf-sw 0.60 --plain-block 128 --plain-conc 1 --overlap-solute 1)

if [ -x "$CLI" ]; then
    # 4a. DDAO exact M4 reference + Full vs Quad4x8 x {Lut1536, Cubic64, Poly13} x {40/8, 50/10}
    run_step bench_ddao_m4ref             180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" --nstlist 25 --prune 5 --plain-block 0 --plain-conc 0 --overlap-solute 0 --out-dir "$OUT/bench_ddao_m4ref"
    run_step bench_ddao_full_lut1536_40_8 180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B40[@]}" --out-dir "$OUT/bench_ddao_full_lut1536_40_8"
    run_step bench_ddao_full_cubic64_40_8 180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B40[@]}" --out-dir "$OUT/bench_ddao_full_cubic64_40_8"
    run_step bench_ddao_full_cubic64_50_10 180 env GMX5X_AA_WATER_MODE=full   GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B50[@]}" --out-dir "$OUT/bench_ddao_full_cubic64_50_10"

    run_step bench_ddao_quad_lut1536_40_8 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B40[@]}" --out-dir "$OUT/bench_ddao_quad_lut1536_40_8"
    run_step bench_ddao_quad_cubic64_40_8 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B40[@]}" --out-dir "$OUT/bench_ddao_quad_cubic64_40_8"
    run_step bench_ddao_quad_cubic64_50_10 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B50[@]}" --out-dir "$OUT/bench_ddao_quad_cubic64_50_10"
    run_step bench_ddao_quad_poly13_40_8  180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=poly13  GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B40[@]}" --out-dir "$OUT/bench_ddao_quad_poly13_40_8"
    run_step bench_ddao_quad_poly13_50_10 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=poly13  GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}" "${CAD_DDAO[@]}" "${B50[@]}" --out-dir "$OUT/bench_ddao_quad_poly13_50_10"

    # 4b. W7018 in-probe ratio head-to-head
    run_step bench_w7018_m4ref             180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" "${CAD_W7018[@]}" --nstlist 25 --prune 5 --plain-block 0 --plain-conc 0 --out-dir "$OUT/bench_w7018_m4ref"
    run_step bench_w7018_full_cubic64_40_8 180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" "${CAD_W7018[@]}" "${B40[@]}" --out-dir "$OUT/bench_w7018_full_cubic64_40_8"
    run_step bench_w7018_quad_cubic64_40_8 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" "${CAD_W7018[@]}" "${B40[@]}" --out-dir "$OUT/bench_w7018_quad_cubic64_40_8"
    run_step bench_w7018_quad_cubic64_50_10 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" "${CAD_W7018[@]}" "${B50[@]}" --out-dir "$OUT/bench_w7018_quad_cubic64_50_10"

    # 5. Dense-audited 50k NVE safety smokes (DDAO + W7018 at 40/8 & 50/10: certifies L5-11 split d_max_outer + missed/dup/ovf=0!)
    run_step smoke_ddao_full_c64_40_8   180 env GMX5X_AA_WATER_MODE=full    GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}"  --mode g1-nve --nsteps 50000 --nstcalcenergy 100 --nstenergy 100 --nstlog 5000 --nstcomm 100 "${B40[@]}" --out-dir "$OUT/smoke/ddao_full_c64_40_8"
    run_step smoke_ddao_quad_c64_40_8   180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}"  --mode g1-nve --nsteps 50000 --nstcalcenergy 100 --nstenergy 100 --nstlog 5000 --nstcomm 100 "${B40[@]}" --out-dir "$OUT/smoke/ddao_quad_c64_40_8"
    run_step smoke_ddao_quad_c64_50_10  180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${DDAO_START[@]}"  --mode g1-nve --nsteps 50000 --nstcalcenergy 100 --nstenergy 100 --nstlog 5000 --nstcomm 100 "${B50[@]}" --out-dir "$OUT/smoke/ddao_quad_c64_50_10"
    run_step smoke_w7018_quad_c64_40_8  180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" --mode g1-nvt --nsteps 50000 --nstcalcenergy 100 --nstenergy 100 --nstlog 5000 --nsttcouple 100 --nstcomm 100 "${B40[@]}" --out-dir "$OUT/smoke/w7018_quad_c64_40_8"
    run_step smoke_w7018_quad_c64_50_10 180 env GMX5X_AA_WATER_MODE=quad4x8 GMX5X_AA_PME_MODE=fft52 GMX5X_AA_EWALD_MODE=cubic64 GMX5X_AA_OVERLAP=1 "$CLI" "${W7018_START[@]}" --mode g1-nvt --nsteps 50000 --nstcalcenergy 100 --nstenergy 100 --nstlog 5000 --nsttcouple 100 --nstcomm 100 "${B50[@]}" --out-dir "$OUT/smoke/w7018_quad_c64_50_10"
fi

rm -f "$OUT/bin/"* "$OUT"/bench_*/solute.xtc "$OUT"/smoke/*/energies.csv 2>/dev/null || true

echo "=== AA-M5Q (M5-1b) PROBE SUMMARY (n_failed=$N_FAILED) ==="
cat "$STEPS_TSV"
[ "$N_FAILED" -eq 0 ]
