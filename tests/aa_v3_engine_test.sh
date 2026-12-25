#!/usr/bin/env bash
# The step loop with the kernels of all lanes on the CPU, against double precision GROMACS. Two processes at a time.
#   aa_v3_engine_test.sh [DATA [OUT]]   DATA: reference data (tests/aa_v3_fp64_oracle.py export); OUT: program and logs, used again by the next run
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); data=${1:-$here/../.work/aa_v3/shared/reference}; out=${2:-${TMPDIR:-/tmp}/aa_v3_engine_test}
mkdir -p "$out"; out=$(cd "$out" && pwd)
"$here/cuda_on_cpu/build.sh" "$here/aa_v3_engine_test.cu" "$out/engine_test"
cd "$data"
tests=("c27 one" "a99 one" "opl one" "c27k one" "c27 npt iso" "a99 npt semi" "c27 graphs 40" "a99 graphs 40" "c27/one.tpr inside" "a99/one.tpr inside" "c27/one.tpr lists 12")
printf '%s\n' "${tests[@]}" |
    OMP_NUM_THREADS=1 xargs -P 2 -I{} sh -c 'set -- $2; n=$(echo "$*" | tr "/ " "__"); "$0/engine_test" "$@" > "$0/$n.log" 2>&1; echo "$(tail -n 1 "$0/$n.log")  $*"' "$out" x {} | tee "$out/all"
[ "$(grep -c '^PASS' "$out/all")" = "${#tests[@]}" ]
