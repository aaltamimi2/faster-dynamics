#!/usr/bin/env bash
# Independent reciprocal sum. Keep the CUDA profile separate from graph timing.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab && $# == 2 && $1 =~ ^v[2-9][0-9]*$ ]] || exit 2
cd "$root"
export PATH=/usr/local/cuda/bin:$PATH
v=$1
p="results/astra_sysC/bench/recip-$v"
b="build/c-bench/recip-$v"
src=src/opus_ewald_recip_bench_$v.cu
inputs=( "$src" "src/opus_ewald_recip_$v.cuh" src/neon_sparse_ewald.cuh results/astra_sysC/reference/charges.tsv benchmarks/sp2_surf762_pme/prod.gro )
case "$2" in
    build)
        mkdir "$p" "$b"
        sha256sum "${inputs[@]}" >"$p/input.sha256"
        nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -Wall,-Wextra,-Werror "$src" -o "$b/bench" 2>&1 |tee "$p/build.log"
        sha256sum "$b/bench" >>"$p/input.sha256"
        ;;
    run)
        set -C
        sha256sum -c "$p/input.sha256" >"$p/readback"
        cmd=( "$b/bench" "${inputs[3]}" --gro "${inputs[4]}" --epsfac 9.2623634338378906 )
        "${cmd[@]}" --iters 20000 --splits 1,2,4,8 --dump "$p/opus_recip_gpu_F_$v.f64" \
            >"$p/opus_recip_bench_${v}_sm89.txt" 2>&1 || { tail -8 "$p/opus_recip_bench_${v}_sm89.txt"; exit 3; }
        tail -5 "$p/opus_recip_bench_${v}_sm89.txt"
        nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node \
            -o "$b/recip" "${cmd[@]}" --iters 1000 --splits 4 >"$p/nsys.log" 2>&1
        nsys stats --report cuda_gpu_kern_sum --format csv "$b/recip.nsys-rep" >"$p/kernels.csv" 2>"$p/stats.log"
        grep -i 'recip.*Kernel' "$p/kernels.csv" |cut -c1-153
        ;;
    *) exit 2 ;;
esac
