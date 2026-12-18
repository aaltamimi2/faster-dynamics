#!/usr/bin/env bash
# Incremental native development builds on the leased host. Keep the patch,
# recipes and hashes for each binary so old measurements remain auditable.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "Heavy builds are remote-only" >&2; exit 1; }
cd "$root"
name="${1:?need new build label}"
shift
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
report=provenance/native
archive="provenance/iterations/$name"
mkdir -p provenance/iterations
mkdir "$archive"
export PATH=/usr/local/cuda/bin:$PATH
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root" CCACHE_MAXSIZE=4G CCACHE_COMPRESS=true
printf '%q ' "$0" "$name" "$@" >"$archive/rebuild.sh"
printf '\n' >>"$archive/rebuild.sh"
date -u +"%FT%TZ" |tee "$archive/start"
python3 -B src/astra_apply_native.py native "$@"
cp "$report"/{applied.patch,commit,native-inputs.json,configure.sh} "$archive/"
ninja -C build/native -j16 gmx >"$archive/build.log" 2>&1 || {
    grep -E 'FAILED:|rror:|error #|fatal' "$archive/build.log"|cut -c1-230|head -30 || true
    tail -6 "$archive/build.log" |cut -c1-240
    exit 6
}
grep -Ei 'warning:|warning #' "$archive/build.log" |cut -c1-220|head -12 || true
build/native/bin/gmx --version >"$archive/version" 2>&1
grep -q '^GPU support:.*CUDA' "$archive/version"
grep -q '05a553d' "$archive/version"
readelf -rW build/native/lib/libgromacs.so |grep 'JUMP_SLOT.*mdoutf_write_to_trajectory_files' >"$archive/callback"
sha256sum build/native/{bin/gmx,lib/libgromacs.so} |tee "$archive/sha256"
sha256sum "$archive/applied.patch" >"$archive/patch.sha256"
cp "$archive"/{version,callback,sha256} "$report/"
date -u +"%FT%TZ" |tee "$archive/end"
