#!/usr/bin/env bash
# AA-m5v Final Bounded water_mode="full" Probe (4 Silicon-Counted Pillars, Individual Ablations vs Same-Boot m4ref):
#   P1: Lean 6-thr/water Fused K3a PME Spread (64-way bijective stride, split-water heal, 0 shuffles)
#       + 2-thr/water Fused K3c Gather (1.97x fewer grid loads, split-water heal)
#   P2: Lean Single-Kernel Branchless 3-Zone Full K2_WW ([Core | Mid | Far], 8 lanes/water, ATOM*=0, RED*=0)
#   P3: FastK1 v2 (BuildInner=false drops unused d_tFullInner; 256-thr 8-tile rebuild + 32-lane prune)
#   P4: Multi-block L1 LUT1536 K2_SW (140 blk, 0 d_swFix) + 1-block fused K2_SS+K4
# Pre-registered Hard Stop-Rule (NEON 1959): keep ONLY pillars strictly beating same-boot m4ref;
# advance to M5-2/M5-3 ONLY if best valid arm hits >= 1,620 ns/day DDAO (>= 1.54x stock @ 285W).
# ZERO stock runs, ZERO -use_fast_math, --full-ddao on EVERY DDAO aa_md_cli call, --water-only on W7018.
# Usage (VERA 4-arg worker contract): bash src/aa_run_v11_probe.sh <input_dir> <ddao_start.trr> <out_dir> [gro_file]
set -u
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda/bin/nvcc ]]; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

INDIR="${1:-in/ddao}"
STATE_IN="${2:-}"
OUTDIR="${3:-out/m5v}"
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
    note="$(grep -E 'RUN COMPLETE|RUN FAILED|Throughput|pass.*true|pass.*false|mismatch|VOID' "$log" | tail -n 1 | tr '\t' ' ' | cut -c1-160)"
    printf '%s\t%d\t%d\t%s\n' "$name" "$rc" "$wall" "$note" >> "$STEPS_TSV"
    printf '[M5V] %-32s rc=%-3d wall=%3ds | %s\n' "$name" "$rc" "$wall" "$note"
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

# 2. Run BOTH device tests (ALL 7 LYRA 1754 §7 + VERA 1737 §2 checks baked in!)
[[ -x "$ET" ]] && run_step "run_ewald_device_test" 120 "$ET"
[[ -x "$PT" ]] && run_step "run_plain_step_device_test" 120 "$PT"

# 3. Equilibrated-TRR per-kernel micro-profiles (m4ref vs each pillar isolated vs full m5v)
if [[ -x "$SB" ]]; then
    PROF_TRR=()
    [[ -n "$STATE_IN" && "$STATE_IN" == *.trr ]] && PROF_TRR=(--trr "$STATE_IN")
    W7_PROF_TRR=()
    [[ -n "$W7_START" && "$W7_START" == *.trr ]] && W7_PROF_TRR=(--trr "$W7_START")

    run_step "prof_ddao_m4ref_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_p1_pme_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --pme-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_p2_3zone_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --3zone --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_p3_fastk1_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --fast-k1 --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_p4_sol_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --solute-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_m5v_lut_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --lut --3zone --fast-k1 --pme-fast --solute-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_ddao_m5v_poly_25_5" 120 \
        "$SB" --mode profile --dir "$INDIR" --gro "$GRO" "${PROF_TRR[@]}" --fft52 --poly13 --3zone --fast-k1 --pme-fast --solute-fast --nstlist 25 --prune 5 --steps 2000
    run_step "prof_w7018_m5v_lut_25_5" 120 \
        "$SB" --mode profile --water-only --dir "$W7_DIR" --gro "$W7_GRO" "${W7_PROF_TRR[@]}" --fft52 --lut --3zone --fast-k1 --pme-fast --nstlist 25 --prune 5 --steps 2000
fi

# 4. Head-to-Head Production Benches (aa_md_cli --mode bench; EVERY DDAO line has --full-ddao, EVERY W7018 line has --water-only!)
if [[ -x "$MD" ]]; then
    B25=(--nstlist 25 --prune 5 --buf-outer 0.29 --buf-inner 0.055 --buf-sw 0.39)
    B35=(--nstlist 35 --prune 7 --buf-outer 0.41 --buf-inner 0.078 --buf-sw 0.54)
    DDAO_BASE=(--mode bench --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" --nsteps "$BENCH_NSTEPS" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --solute-xtc-every 1000 --warmup-epochs 200)
    W7_BASE=(--mode bench --water-only --dir "$W7_DIR" --gro "$W7_GRO" "${W7_STATE_ARGS[@]}" --nsteps "$BENCH_NSTEPS" --nstcalcenergy 1000 --nstenergy 5000 --nstlog 50000 --nsttcouple 100 --nstcomm 100 --warmup-epochs 200)
    COMMON_ENV=(GMX5X_AA_WATER_MODE=full GMX5X_AA_PME_MODE=fft52 GMX5X_AA_OVERLAP=1 GMX5X_AA_OVERLAP_SOLUTE=1 GMX5X_AA_TILE_K1=0 GMX5X_AA_TWO_ZONE=0 GMX5X_AA_CORE_SHELL=0 GMX5X_AA_PLAIN_STEP=1 GMX5X_AA_PLAIN_BLOCK=0 GMX5X_AA_PLAIN_CONC=0)

    # DDAO benches: same-boot m4ref @ 25/5 & 35/7 + 4 isolated pillars + P2+P3 + full m5v LUT/Poly @ 25/5 & 35/7
    run_step "bench_ddao_m4ref" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" --nstlist 25 --prune 5 --out-dir "$OUTDIR/bench_ddao_m4ref"

    run_step "bench_ddao_p1_pme_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_p1_pme_25_5"

    run_step "bench_ddao_p2_3zone_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_p2_3zone_25_5"

    run_step "bench_ddao_p3_fastk1_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_p3_fastk1_25_5"

    run_step "bench_ddao_p4_sol_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_p4_sol_25_5"

    run_step "bench_ddao_p23_3z_fk1_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_p23_3z_fk1_25_5"

    run_step "bench_ddao_m5v_lut_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_m5v_lut_25_5"

    run_step "bench_ddao_m5v_poly_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=poly13 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_ddao_m5v_poly_25_5"

    run_step "bench_ddao_m4ref_35_7" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_ddao_m4ref_35_7"

    run_step "bench_ddao_m5v_lut_35_7" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" "${DDAO_BASE[@]}" "${B35[@]}" --out-dir "$OUTDIR/bench_ddao_m5v_lut_35_7"

    # W7018 benches: same-boot m4ref + 3 isolated water pillars + combined m5v LUT @ 25/5
    run_step "bench_w7018_m4ref" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" --nstlist 25 --prune 5 --out-dir "$OUTDIR/bench_w7018_m4ref"

    run_step "bench_w7018_p1_pme_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_w7018_p1_pme_25_5"

    run_step "bench_w7018_p2_3zone_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_w7018_p2_3zone_25_5"

    run_step "bench_w7018_p3_fastk1_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_w7018_p3_fastk1_25_5"

    run_step "bench_w7018_m5v_lut_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" "${W7_BASE[@]}" "${B25[@]}" --out-dir "$OUTDIR/bench_w7018_m5v_lut_25_5"

    # 5. Cross-mode G0 + G0-L list dumps on real start.trr (281 split waters, VERA 1737 §2.3!) + 2 L5-11 dense-audited DDAO 50k smokes
    run_step "g0_ddao_m4ref_25_5" 120 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=0 GMX5X_AA_FAST_K1=0 GMX5X_AA_PME_FAST=0 GMX5X_AA_SOLUTE_FAST=0 \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --out-dir "$OUTDIR/g0/ddao_m4ref_25_5"

    run_step "g0_ddao_m5v_lut_25_5" 120 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --out-dir "$OUTDIR/g0/ddao_m5v_lut_25_5"

    run_step "g0_ddao_m5v_poly_25_5" 120 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=poly13 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g0 --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --out-dir "$OUTDIR/g0/ddao_m5v_poly_25_5"

    run_step "smoke_ddao_m5v_lut_25_5" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B25[@]}" \
        --nsteps "$SMOKE_NSTEPS" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 0 --spot-steps 99,104,112 --out-dir "$OUTDIR/smoke/ddao_m5v_lut_25_5"

    run_step "smoke_ddao_m5v_lut_35_7" 180 \
        env "${COMMON_ENV[@]}" GMX5X_AA_EWALD_MODE=lut1536 GMX5X_AA_3ZONE=1 GMX5X_AA_FAST_K1=1 GMX5X_AA_PME_FAST=1 GMX5X_AA_SOLUTE_FAST=1 \
        "${STDBUF_CMD[@]}" "$MD" --mode g1-nve --full-ddao --dir "$INDIR" --gro "$GRO" "${STATE_ARGS[@]}" "${B35[@]}" \
        --nsteps "$SMOKE_NSTEPS" --nstcalcenergy 100 --nstenergy 100 --nstlog 100 --nstcomm 100 \
        --trr-every 0 --spot-steps 104,111,115 --out-dir "$OUTDIR/smoke/ddao_m5v_lut_35_7"
fi

rm -f "$MD" "$SB" "$ET" "$PT" 2>/dev/null || true
printf '[M5V] DONE -> %s\n' "$STEPS_TSV"
