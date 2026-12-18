#!/usr/bin/env bash
# A separate fork and immutable, named iterations for sparse electrostatics.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab && $# -ge 1 && $# -le 2 && $1 =~ ^c[0-9][a-zA-Z0-9_-]*$ ]] || exit 2
export ASTRA_RECIPROCAL="${2:-v1}"
[[ "$ASTRA_RECIPROCAL" == v1 || "$ASTRA_RECIPROCAL" == v2 ]] || exit 2
cd "$root"
report=provenance/native-c
archive=results/astra_sysC/builds/$1
mkdir -p results/astra_sysC/builds
mkdir "$archive"
export PATH=/usr/local/cuda/bin:$PATH
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root" CCACHE_MAXSIZE=4G CCACHE_COMPRESS=true
date -u +"%FT%TZ" | tee "$archive/start"
printf '%q ' "$0" "$1" "$ASTRA_RECIPROCAL" >"$archive/rebuild.sh"
printf '\n' >>"$archive/rebuild.sh"
if [[ ! -e build/native-c/build.ninja || ! -e "$report"/sha256 ]]; then
    if [[ ! -d "$CCACHE_DIR" && -d restoreC/cuda/build/cache ]]; then
        cp -a restoreC/cuda/build/cache "$CCACHE_DIR"
    fi
    src/astra_build.sh native-c 16 >"$archive/build.log" 2>&1 || {
        tail -25 "$archive/build.log" |cut -c1-230
        exit 6
    }
else
    python3 -B src/astra_apply_native.py native-c --reciprocal "$ASTRA_RECIPROCAL"
    ninja -C build/native-c -j16 gmx >"$archive/build.log" 2>&1 || {
        grep -E 'FAILED:|rror:|error #|fatal' "$archive/build.log"|cut -c1-230|head -24 || true
        tail -6 "$archive/build.log" |cut -c1-240
        exit 6
    }
fi
cp "$report"/{applied.patch,commit,native-inputs.json,configure.sh} "$archive/"
build/native-c/bin/gmx --version >"$archive/version" 2>&1
grep -q '^GPU support:.*CUDA' "$archive/version"
grep -q '05a553d' "$archive/version"
readelf -rW build/native-c/lib/libgromacs.so |grep 'JUMP_SLOT.*mdoutf_write_to_trajectory_files' >"$archive/callback"
ninja -C build/native-c -t commands gmx |grep 'nvcc .*gmx5x/astra_.*cu ' >"$archive/cuda-commands.txt"
test "$(grep -c -- '-DGMX5X_EWALD' "$archive/cuda-commands.txt")" -eq 2
! grep -q -- '-use_fast_math' "$archive/cuda-commands.txt" || exit 7
sha256sum build/native-c/{bin/gmx,lib/libgromacs.so} |tee "$archive/sha256"
sha256sum "$archive/applied.patch" |tee "$archive/patch.sha256"
cp "$archive"/{version,callback,sha256} "$report/"
date -u +"%FT%TZ" |tee "$archive/end"
