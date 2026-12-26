#!/usr/bin/env bash
# PLUMED's side of the variables on the card, without a card, a few seconds on one processor. After "make install", while PREFIX/include still exists:
#   bash run.sh PREFIX                                    exit 0: the patch is in the library and works
#   bash run.sh PLUMED_SOURCE/src KERNEL.so               the same for a library that isn't installed
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); where=$(realpath "${1:?PREFIX}")
if [ $# -gt 1 ]; then headers=$where; kernel=$(realpath "$2"); else headers=$where/include/plumed; kernel=$where/lib/libplumedKernel.so; fi
work=$(mktemp -d "${TMPDIR:-/tmp}/cardtest_XXXXXX"); cd "$work"; echo "work folder: $work"
grep -q gmx5x_plumed_card "$headers/core/CardVariables.h" 2>/dev/null || { echo "FAILED: no core/CardVariables.h in $headers, this PLUMED doesn't have the patch"; exit 1; }
g++ -O2 -std=c++14 -w -I "$headers/wrapper" -I "$headers" "$here/test_card.cpp" -o test_card -ldl
export PLUMED_KERNEL=$kernel PLUMED_NUM_THREADS=1 LD_LIBRARY_PATH="$(dirname "$kernel"):/opt/libtorch/lib:${LD_LIBRARY_PATH:-}"
./test_card
g++ -O1 -std=c++14 -w -fno-access-control -I "$headers" "$here/test_table.cpp" -o test_table "$kernel" -Wl,--unresolved-symbols=ignore-in-shared-libs
./test_table
