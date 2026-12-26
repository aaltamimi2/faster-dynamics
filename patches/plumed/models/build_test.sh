#!/usr/bin/env bash
# build_test.sh LIBTORCH PLUMED_SOURCE OUT: compiles test_plain (needs 1.4 GB of memory, half a minute). Then: python3 make_models.py FOLDER; OUT 400 FOLDER/*.ptc
L=${1:?LibTorch}; here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
g++ -std=c++14 -O2 -Wall -Wextra -Wno-unused-parameter -isystem "$L/include/torch/csrc/api/include" -isystem "$L/include" -isystem "$L/include/torch" -I"${2:?PLUMED source}/src/pytorch" "$here/test_plain.cpp" -o "${3:?program}" -L"$L/lib" -Wl,-rpath,"$L/lib" -ltorch_cpu -lc10 -ltorch
