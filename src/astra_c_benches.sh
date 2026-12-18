#!/usr/bin/env bash
# System C GPU component parity. Compile concurrently, then run sequentially.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab && $# == 1 && $1 =~ ^c[0-9][a-zA-Z0-9_-]*$ ]] || exit 2
cd "$root";export PATH=/usr/local/cuda/bin:$PATH
out="results/astra_sysC/bench/$1";bld="build/c-bench/$1"
mkdir -p results/astra_sysC/bench build/c-bench
mkdir "$out" "$bld"
src=src/opus_ewald_recip_bench.cu
ions=results/astra_sysC/reference/charges.tsv
oracle=results/opus_sysC/coul_forces_exact.f64
gro=benchmarks/sp2_surf762_pme/prod.gro
date -u +"%FT%TZ" |tee "$out/start"
sha256sum src/{opus_ewald_recip*,neon_ewald_plan*,neon_sparse_ewald.cuh,astra_ewald.cuh,astra_step.cuh,astra_pairlist.cuh} "$ions" "$oracle" "$gro" >"$out/input.sha256"
flags=(-O3 -std=c++17 -arch=sm_89 -Xcompiler -Wall,-Wextra,-Werror)
nvcc "${flags[@]}" "$src" -o "$bld/opus_recip_bench" >"$out/opus-build.log" 2>&1 & opid=$!
nvcc "${flags[@]}" -DGMX5X_EWALD -DGMX5X_LIST_V70 -Isrc src/neon_ewald_plan_test.cu -o "$bld/neon_ewald_plan_test" >"$out/neon-build.log" 2>&1 & npid=$!
status=0
if wait "$opid"; then
   "$bld/opus_recip_bench" "$ions" --gro "$gro" --epsfac 9.2623634338378906 --iters 20000 --splits 1,2,4,8 --dump "$out/opus_recip_gpu_F.f64" 2>&1 |tee "$out/opus_recip_bench_sm89.txt" || status=1
else
   head -30 "$out/opus-build.log"|cut -c1-210
   status=2
fi
if wait "$npid"; then
   "$bld/neon_ewald_plan_test" "$ions" "$oracle" 500 2>&1 |tee "$out/neon_ewald_plan_test_sm89.txt" || status=3
else
   head -30 "$out/neon-build.log"|cut -c1-210
   status=4
fi
sha256sum --check "$out/input.sha256" >"$out/input.readback"
date -u +"%FT%TZ" |tee "$out/end"
exit "$status"
