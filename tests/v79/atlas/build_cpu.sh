#!/usr/bin/env bash
# build_cpu.sh PROGRAM.cu OUT [g++ flags]: a test program of this folder for the CPU, one fiber per GPU thread
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); root=$(cd "$here/../../.." && pwd); prog=$here/$1; out=$2; shift 2
V79_SRC=$root/src/v79 exec "$root/tests/cuda_on_cpu/build.sh" "$prog" "$out" "$@"
