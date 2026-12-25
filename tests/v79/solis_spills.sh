#!/usr/bin/env bash
# Registers, spills and compiler messages of the kernels in one file, for each GPU generation. Exit code 1 if anything spills or the compiler says anything.
# usage: solis_spills.sh FILE.cu [ARCH...]      default: 70 75 80 86 89 90. Compiles with nvcc 12.2 in its container, one at a time, see ../cuda_on_cpu/compile.sh
# Environment: LOGS=FOLDER for ptxas' output (default: the folder of the scratch drive) | NVCC_FLAGS | SASS=1 keeps the machine code | MEMORY_MB limit of the compiler (default 1536)
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); repo=$(cd "$here/../.." && pwd); file=$(realpath "$1"); shift; [ $# -gt 0 ] || set -- 70 75 80 86 89 90
logs=${LOGS:-/mnt/r/gmx5x-lab/cg_v79_scratch/solis/spills}; mkdir -p "$logs"; name=$(basename "$file" .cu); bad=0
for a in "$@"; do
  log=$logs/${name}_$a.log
  "$repo/tests/cuda_on_cpu/compile.sh" docker run --rm --init --name solis_v79_$$_$a --runtime runc --pull never --network none --cpus 1 --memory ${MEMORY_MB:-1536}m --memory-swap ${MEMORY_MB:-1536}m \
    -u "$(id -u):$(id -g)" -v "$repo:/w:ro" -v "$logs:/r" --entrypoint bash nvidia/cuda:12.2.2-devel-ubuntu22.04 -c "nice -n 10 nvcc -std=c++17 -O3 -arch=sm_$a ${NVCC_FLAGS:-} -I/w/src/v79 -I/w/tests/v79 \
      -Xptxas -v -c -o /tmp/p.o /w/$(realpath --relative-to="$repo" "$file") > /tmp/l 2>&1; x=\$?; echo compiler memory \$((\$(cat /sys/fs/cgroup/memory.peak) >> 20)) MiB >> /tmp/l
      cp /tmp/l /r/$(basename "$log"); [ -z '${SASS:-}' ] || cuobjdump -sass /tmp/p.o | gzip -c > /r/$(basename "$log" .log).sass.gz; exit \$x"
  x=$?
  echo "exit code $x" >> "$log"; python3 -B -I "$here/solis_spill_table.py" "$log" sm_$a || bad=1
done
[ $bad = 0 ] && echo "clean on: $*" || echo "NOT CLEAN"
exit $bad
