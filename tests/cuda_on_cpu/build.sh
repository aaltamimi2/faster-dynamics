#!/usr/bin/env bash
# Builds a CUDA test program for the CPU: every GPU thread becomes a fiber, so the real kernels run without a GPU.
# usage: build.sh PROGRAM.cu OUT [g++ flags]      sources: the folder of PROGRAM, then the folders in V79_SRC (default: ../../src of this script and
# RC4_SRC). Needs g++ 11 or later. Dynamic shared arrays need a definition in the program, #ifdef CUDA_ON_CPU.
# Environment of the finished program: CUDA_ON_CPU_SCATTER=SEED random order of blocks and threads | EMU_SHARED=BYTES shared memory per block
#   CUDA_ON_CPU_ORDER=latest: launches and copies run as late as the waits of the program allow, so a missing wait gives other numbers. As always, they run at once
#     Every stream counts as non-blocking there, like the loop's. So a test has to make its stream with cudaStreamNonBlocking and wait for its own copies on the default stream
#   The card: EMU_ARCH=70 EMU_SM=80 a V100 | EMU_MEMORY=MB free memory, what doesn't fit is refused
#   Planted mistakes for tests: EMU_FORGET=events or default, these waits do nothing | EMU_ERRORS=twice, somebody has forgotten to read an error
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); prog=$(realpath "$1"); out=$(realpath -m "$2"); shift 2
path=${V79_SRC:-$here/../../src:${RC4_SRC:-$here/../../rc4/src/gromacs/gmx5x}}
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; mkdir "$tmp/raw" "$tmp/cpu"; rm -f "$out"
python3 -B -I - "$(dirname "$prog"):$path" "$(basename "$prog")" "$tmp/raw" <<'PY'
import pathlib, re, shutil, sys
folders, first, out = [pathlib.Path(p) for p in sys.argv[1].split(":")], sys.argv[2], pathlib.Path(sys.argv[3])
todo, seen = [first], set()
while todo:
    name = todo.pop(); found = [f / name for f in folders if (f / name).exists()]
    if name in seen or not found: continue
    seen.add(name); (out / name).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(found[0], out / name)
    todo += re.findall(r'^\s*#\s*include\s+"([^"]+)"', found[0].read_text(), re.M)
PY
python3 -B -I "$here/cuda_to_cpu.py" "$tmp/raw" "$tmp/cpu" > /dev/null
{ for h in algorithm array cmath complex cstdint cstdio cstdlib cstring fstream functional iostream iterator map memory numeric random sstream stdexcept string thread type_traits vector; do echo "#include <$h>"; done
  printf '#define __CUDACC__ 1\n#define __CUDA_ARCH__ 890\n#define CUDA_ON_CPU 1\n#include "cuda_runtime.h"\n#include "emu_more.h"\n#include "%s"\n' "$(basename "$prog")"; } > "$tmp/cpu/main_emu.cpp"
# the two --param: the compiler tidies up its memory earlier
"$here/compile.sh" ${CXX:-g++-11} -std=c++17 -O2 -g0 -w -fno-strict-aliasing -ffp-contract=off --param ggc-min-expand=20 --param ggc-min-heapsize=32768 -I"$here/include" -I"$tmp/cpu" -I"$(dirname "$prog")" "$@" -o "$out" "$tmp/cpu/main_emu.cpp" -l:libfftw3.so.3 -pthread
