#!/usr/bin/env bash
# Correctness runs may share a host with a compile. Use bench only on a quiet VM.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "GPU tests are remote-only" >&2; exit 1; }
cd "$root"
export PATH=/usr/local/cuda/bin:$PATH
action=$1
shift
[[ "$action" =~ ^(build|verify|bench|test)$ ]] && (( $# > 0 )) || exit 2
for v in "$@"; do
    [[ "$v" =~ ^[1-9][0-9]?$ ]] && (( v >= 2 && v <= 70 )) || exit 2
    bin="build/list/test$v"
    obj="build/list/list$v.o"
    if [[ "$action" == build || "$action" == test ]]; then
        flags=(-arch=sm_89 -std=c++17 -DGMX5X_LIST_V"$v" -O3 -lineinfo -Xcompiler=-Wall,-Wextra,-Werror)
        nvcc "${flags[@]}" --ptxas-options=-v -c src/astra_device_list.cu -o "$obj" >"provenance/list/v$v.log" 2>&1 ||
            { head -35 "provenance/list/v$v.log"; exit 3; }
        nvcc "${flags[@]}" src/astra_test_list.cu "$obj" -o "$bin"
        sha256sum "$bin" "$obj" src/astra_{device_list.cu,device_list.cuh,pairlist.cuh,test_list.cu} >"provenance/list/v$v.sha256"
    fi
    if [[ "$action" == verify || "$action" == test ]]; then
        "$bin" |tee "results/astra_list/verify_v${v}_synthetic.txt"
        for key in A B;do
            for full in 0 1;do
                "$bin" verify "build/list/$key.cgl" 1 "$full" |tee "results/astra_list/verify_v${v}_${key}_$full.txt" |tail -1
            done
        done
    fi
    if [[ "$action" == bench ]]; then
        for key in A B;do
            "$bin" bench "build/list/$key.cgl" 75 1 |tee "results/astra_list/v${v}_full_$key.tsv"
        done
    fi
done
