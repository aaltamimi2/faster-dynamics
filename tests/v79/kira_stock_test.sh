#!/usr/bin/env bash
# kira_stock_test.sh PROGRAM.cpp OUT [ARGS]: builds a test against the functions of stock's own library (CPU, mixed precision, commit 05a553da8a) and runs it. No MD.
# V140: build folder with build/lib/libgromacs.so.13 and stock/. Compiles by the rules of ../cuda_on_cpu/compile.sh.
here=$(cd "$(dirname "$0")" && pwd); prog=$(realpath "$1"); out=$2; shift 2
V140=${V140:-/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140}; flags=$V140/build/src/gromacs/CMakeFiles/libgromacs.dir/flags.make
inc=$(sed -n 's/^CXX_INCLUDES = //p' "$flags"); def=$(sed -n 's/^CXX_DEFINES = //p' "$flags" | sed 's/-Dlibgromacs_EXPORTS//')
rm -f "$out"
bash "$here/../cuda_on_cpu/compile.sh" g++-11 -std=c++17 -O1 -g0 -mavx2 -mfma -ffp-contract=off -fopenmp -Wall -Wextra -Wno-unused-parameter $def $inc -I"$here/../../src/v79" "$prog" -o "$out" -L"$V140/build/lib" -lgromacs -Wl,-rpath,"$V140/build/lib" -Wl,--allow-shlib-undefined 9>&- || exit 1
[ -x "$out" ] && OMP_NUM_THREADS=1 nice -n 10 "$out" "$@"
