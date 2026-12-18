#!/usr/bin/env bash
# [OPUS] L1 Gate-1 + Gate-2b inputs, system A only, via ASTRA's harness (no custom mdrun args/env).
#   opus-stock    : stock main  (build/main/bin/gmx),        -update cpu  (reference)
#   opus-stock-r2 : same, twin envelope repeat
#   opus-l1       : main + L1   (opus_build/main-l1),        -update gpu --main-vsites
#                   (GMX_GPU_VSITES=1 GMX_GPU_TRIANGLE_CONSTRAINTS=1 set by the harness)
#   opus-l1-r2    : same, GPU-update self-envelope
# Run ONLY inside a GPU slot granted by ASTRA, from /workspace/gmx5x-lab, after src/opus_l1_build.sh.
# Phases: gpu (runs; needs the slot) | verify (CPU only) | time (optional single timing; needs the slot)
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "Run on the approved remote host" >&2; exit 1; }
cd "$root"
phase=${1:?usage: $0 gpu|verify|time}
suite=results/astra_gpu/main
stock=build/main/bin/gmx
l1=opus_build/main-l1/build/bin/gmx
common=(--suite "$suite" --system A --device gpu --bonded gpu --pin on --ntomp 8)
log="results/opus_l1_gate1_A_${phase}.log"
# Astra's harness via a one-line fork: main logs "Updating coordinates and applying constraints on the GPU."
run() { LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B src/opus_bench_l1.py run "$@" 2>&1 | tee -a "$log"; }
case "$phase" in
gpu)
    [[ -x "$l1" ]] || { echo "build first: src/opus_l1_build.sh" >&2; exit 2; }
    for m in step0 step1 step5 step10 short outputs twin; do
        run --gmx "$stock" --label opus-stock --mode "$m" --update cpu "${common[@]}"
        run --gmx "$l1" --label opus-l1 --mode "$m" --update gpu --main-vsites "${common[@]}"
    done
    run --gmx "$stock" --label opus-stock-r2 --mode twin --update cpu "${common[@]}"
    run --gmx "$l1" --label opus-l1-r2 --mode twin --update gpu --main-vsites "${common[@]}"
    ;;
verify)
    for m in step0 step1 step5 step10 short outputs; do
        echo "== verify $m" | tee -a "$log"
        src/bench_harness.sh verify "$m" "$suite/A/opus-stock" "$suite/A/opus-l1" \
            --json "results/opus_l1_verify_${m}_A.json" 2>&1 | tee -a "$log" || true
    done
    nice -n 10 python3 -B src/opus_divergence.py analyze \
        --ref opus-stock="$suite/A/opus-stock" --env opus-stock-r2="$suite/A/opus-stock-r2" \
        --cand opus-l1="$suite/A/opus-l1" --cand opus-l1-r2="$suite/A/opus-l1-r2" \
        --gmx "$stock" --json results/opus_divergence_main_l1_A.json 2>&1 | tee -a "$log"
    ;;
time)
    run --gmx "$l1" --label opus-l1 --mode time --repeat 1 --update gpu --main-vsites "${common[@]}"
    ;;
*) echo "usage: $0 gpu|verify|time" >&2; exit 2 ;;
esac
