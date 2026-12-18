#!/usr/bin/env bash
# One-time dependency setup inside the named gmx5x Vast CUDA development container.
set -euo pipefail
test "$(id -u)" = 0 && test -x /usr/local/cuda/bin/nvcc && test -e /.dockerenv || exit 1
root=/workspace/gmx5x-lab
mkdir -p "$root"/{src,notes,results,build,upstream,provenance} /workspace/archive_smoke
cd "$root"
export DEBIAN_FRONTEND=noninteractive
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=uuid,name,driver_version,pci.bus_id,memory.total --format=csv | tee provenance/gpu.csv
test "$(wc -l < provenance/gpu.csv)" = 2
nvidia-smi -q -d CLOCK >provenance/clocks.txt
nvcc --version >provenance/nvcc.txt
lscpu >provenance/lscpu.txt
df -h /workspace
cat /sys/fs/cgroup/{memory.max,cpu.max} 2>/dev/null || true
apt-get -qq update >provenance/apt.log 2>&1 || { tail -25 provenance/apt.log; exit 1; }
apt-get -yq --no-install-recommends install build-essential git ca-certificates ninja-build cmake ccache \
  python3 python3-numpy python3-scipy zstd rsync pkg-config libfftw3-dev binutils curl \
  >>provenance/apt.log 2>&1 || { tail -25 provenance/apt.log; exit 1; }
git --version
cmake --version
which nsys && nsys --version || true
which ncu && ncu --version || true
python3 -B -c 'import scipy, numpy; print(scipy.__version__, numpy.__version__)'
df -h /workspace
