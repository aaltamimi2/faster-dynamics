#!/usr/bin/env bash
# Builds a CUDA test program for the CPU: every GPU thread becomes a fiber, so the real kernels run without a GPU.
# usage: build.sh PROGRAM.cu OUT [g++ flags]      sources: the folder of PROGRAM and src/. Needs g++ 11 or later and libfftw3.so.3 for cuFFT.
# Dynamic shared arrays need a definition here. Those of the PME and of the pair forces are below; a program with
# others defines them itself, #ifdef CUDA_ON_CPU.
# Environment of the finished program: CUDA_ON_CPU_SCATTER=SEED random order of blocks and threads | EMU_SHARED=BYTES shared memory per block
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); src=$(cd "$here/../../src" && pwd); prog=$(realpath "$1"); out=$(realpath -m "$2"); shift 2
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; mkdir "$tmp/raw" "$tmp/cpu"; rm -f "$out"
python3 -B -I - "$src" "$(dirname "$prog")" "$(basename "$prog")" "$tmp/raw" <<'PY'
import pathlib, re, shutil, sys
src, own, first, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4])
todo, seen = [first], set()
while todo:
    name = todo.pop(); path = own / name if (own / name).exists() else src / name
    if name in seen or not path.exists(): continue
    seen.add(name); (out / name).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, out / name)
    todo += re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.M)
PY
python3 -B -I "$here/cuda_to_cpu.py" "$tmp/raw" "$tmp/cpu" > /dev/null
{ for h in algorithm array cmath complex cstdint cstdio cstdlib cstring fstream functional iostream iterator map memory numeric random sstream stdexcept string thread type_traits vector; do echo "#include <$h>"; done
  printf '#define __CUDACC__ 1\n#define __CUDA_ARCH__ 890\n#define CUDA_ON_CPU 1\n#include "cuda_runtime.h"\n#include "emu_more.h"\n#include "%s"\n' "$(basename "$prog")"
  [ ! -f "$tmp/raw/aa_v3_pme_scalable.cuh" ] || echo 'namespace gmx5x { namespace aa { namespace v3 { alignas(256) float2 s_mesh[1 << 16], s_line[1 << 16]; } } }'
  [ ! -f "$tmp/raw/aa_v2_shd_list.cuh" ] || echo 'namespace gmx5x { namespace aa { alignas(256) float4 aaShdMem[1 << 14]; } }'; } > "$tmp/cpu/main_emu.cpp"
# g++ takes about 1.1 GB for a minute: one compiler at a time on this computer, g++ or nvcc (NEON, 2026-12-24), with low priority, and only with BUILD_FREE_MB
# (default 5200: 4.0 GiB have to stay) of free memory.
# A caller that holds the lock already has passed its open file on to this process.
lock=/tmp/gmx5x_v75_nvcc.lock; mine=0; [[ $(ls -l /proc/$$/fd) == *"$lock"* ]] || { mine=1; exec 9>> "$lock"; }
enough() { [ "$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)" -ge "${BUILD_FREE_MB:-5200}" ]; }
while :; do # first the queue, then the memory; after two minutes without enough of it others may try
  [ $mine = 0 ] || flock 9
  enough || echo "build.sh waits for memory" >&2
  for ((i = 0; i < 60 || mine == 0; i++)); do ! enough || break 2; sleep 2; done
  flock -u 9; sleep 5
done
nice -n 10 ${CXX:-g++-11} -std=c++17 -O2 -g0 -w -fno-strict-aliasing -ffp-contract=off -I"$here/include" -I"$tmp/cpu" -I"$(dirname "$prog")" "$@" -o "$out" "$tmp/cpu/main_emu.cpp" -l:libfftw3.so.3 -pthread
