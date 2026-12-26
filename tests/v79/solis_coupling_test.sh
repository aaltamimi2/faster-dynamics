#!/usr/bin/env bash
# CPU test of solis_v79_coupling.cuh against the compiled code of stock GROMACS.
# usage: solis_coupling_test.sh STOCK_BUILD [runs] [steps]       STOCK_BUILD: build folder of the base commit with lib/libgromacs.so, single precision
set -euo pipefail
build=$(realpath "$1"); cd "$(dirname "${BASH_SOURCE[0]}")"; W=${KEEP:-$(mktemp -d)}; mkdir -p "$W"; [ -n "${KEEP:-}" ] || trap 'rm -rf "$W"' EXIT
emu=${EMULATOR:-../cuda_on_cpu}; export V79_SRC=${V79_SRC:-$(realpath ../../src/v79)}
flags=$build/src/gromacs/CMakeFiles/libgromacs.dir/flags.make
includes=$(sed -n 's/^CXX_INCLUDES = //p' "$flags"); defines=$(sed -n 's/^CXX_DEFINES = //p' "$flags")
[ "$W/stock.o" -nt solis_stock_coupling.cpp ] || "$emu/compile.sh" g++-11 -std=c++17 -O2 -w -mavx2 -mfma -fopenmp $defines $includes -c solis_stock_coupling.cpp -o "$W/stock.o"
"$emu/build.sh" solis_coupling_test.cu "$W/test" "$W/stock.o" -Wl,--no-as-needed -L"$build/lib" -lgromacs -Wl,-rpath,"$build/lib" -fopenmp
export OMP_NUM_THREADS=1
[ "${2:-400}" = 0 ] && exit
"$W/test" "${2:-400}" "${3:-120}" 2> "$W/stock_warnings"
for w in 1 2 3 4 5 6 7 8 9 10 11 12; do
  if WRONG=$w "$W/test" 160 60 > "$W/wrong" 2>&1; then echo "FAIL planted mistake $w was not seen"; exit 1; fi
  echo "ok   planted mistake $w is seen by $(grep -c '^FAIL' "$W/wrong") checks"
done
