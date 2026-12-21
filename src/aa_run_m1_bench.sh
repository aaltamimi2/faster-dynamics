#!/usr/bin/env bash
# Fast 2.5s-compile GPU matrix runner for AA-M1/M2/M3 standalone parity (G0) + kernel/graph profiling.
# Runs on gmx5x_aa_g1 (sm_89) against staged inputs (.work/aa_inputs/ddao + optional M0 npt.gro).
set -euo pipefail

ARCH="${AA_NVCC_ARCH:-sm_89}"
INDIR="${1:-.work/aa_inputs/ddao}"
GRO="${2:-pre_em.gro}"
OUTDIR="${3:-.work/m1_standalone}"
mkdir -p "$OUTDIR"

echo "[AA-M1] Compiling src/aa_standalone_bench.cu (-arch=$ARCH, ZERO -use_fast_math)..."
nvcc -std=c++17 -O3 -arch="$ARCH" -Isrc src/aa_standalone_bench.cu -o "$OUTDIR/aa_standalone_bench" -lcufft
BIN="$OUTDIR/aa_standalone_bench"

run_cfg() {
    local tag="$1"
    shift
    echo "================================================================"
    echo "[CFG $tag] flags: $*"
    "$BIN" --mode step0 --dir "$INDIR" --gro "$GRO" "$@" \
        --dump-json "$OUTDIR/step0_${tag}.json" \
        --dump-forces "$OUTDIR/step0_${tag}.f64" \
        --dump-list "$OUTDIR/step0_${tag}_list"
    "$BIN" --mode profile --dir "$INDIR" --gro "$GRO" "$@" \
        --steps 4000 --nstlist 100 --prune 25
}

# 1. W7018 (M1 water-only)
run_cfg w7018_full_cufft     --water-only
run_cfg w7018_full_fft52     --water-only --fft52
run_cfg w7018_half_cufft     --water-only --half-list
run_cfg w7018_half_fft52     --water-only --half-list --fft52
run_cfg w7018_c4x8_cufft     --water-only --cluster4x8
run_cfg w7018_c4x8_fft52     --water-only --cluster4x8 --fft52
run_cfg w7018_c4x8_fft52_no  --water-only --cluster4x8 --fft52 --no-overlap

# 2. Full AA DDAO (21,089 atoms)
run_cfg ddao_full_cufft
run_cfg ddao_full_fft52      --fft52
run_cfg ddao_c4x8_cufft      --cluster4x8
run_cfg ddao_c4x8_fft52      --cluster4x8 --fft52
run_cfg ddao_c4x8_fft52_no   --cluster4x8 --fft52 --no-overlap

echo "[AA-M1] Standalone matrix complete! Outputs in $OUTDIR/"
