#!/usr/bin/env bash
# Build a CPU fixture exporter from the exact GROMACS main build flags, then
# run the device-only correctness and throughput tests on the assigned GPU.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "GPU tests are remote-only" >&2; exit 1; }
cd "$root"
export PATH=/usr/local/cuda/bin:$PATH
mkdir -p build/list provenance/list results/astra_list
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root"
if [[ "${1:-}" == build || "$#" == 0 ]]; then
    python3 -B - <<'PY'
import json, shlex, subprocess
from pathlib import Path
root=Path.cwd()
b=root/"build/main"
db=json.loads((b/"compile_commands.json").read_text())
entry=next(e for e in db if e["file"].endswith("/mdlib/calc_verletbuf.cpp"))
flags=shlex.split(entry["command"])
flags=flags[:flags.index("-o")]
subprocess.run([*flags, "-O2", root/"src/astra_export_system.cpp", "-o", root/"build/list/export",
                f"-L{b}/lib", f"-Wl,-rpath,{b}/lib", "-lgromacs"], cwd=entry["directory"], check=True)
PY
    for key in A B; do
        build/list/export "results/astra_gpu/main/$key/input/prod.tpr" "build/list/$key.cgl"
    done
    flags=(-arch=sm_89 -std=c++17 -O3 -lineinfo -Xcompiler=-Wall,-Wextra,-Werror)
    if [[ ! -f build/list/list.o || src/astra_device_list.cu -nt build/list/list.o ||
          src/astra_pairlist.cuh -nt build/list/list.o || src/astra_device_list.cuh -nt build/list/list.o ]]; then
        nvcc "${flags[@]}" --ptxas-options=-v -c src/astra_device_list.cu -o build/list/list.o >provenance/list/compile.log 2>&1 || { head -40 provenance/list/compile.log; exit 2; }
    fi
    nvcc "${flags[@]}" src/astra_test_list.cu build/list/list.o -o build/list/test_list
fi
if [[ "${1:-}" == verify || "$#" == 0 ]]; then
    build/list/test_list
    for key in A B; do
        build/list/test_list verify "build/list/$key.cgl" |tee "results/astra_list/verify_$key.txt"
    done
fi
if [[ "${1:-}" == bench || "$#" == 0 ]]; then
    tag=${2:-v1}
    [[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
    for key in A B;do
        build/list/test_list bench "build/list/$key.cgl" "${3:-50}" "${4:-0}" |tee "results/astra_list/${tag}_$key.tsv"
    done
fi
