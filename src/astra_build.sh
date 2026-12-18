#!/usr/bin/env bash
# Pinned stock, native CUDA and early neutral-force control builds.
# Run inside the approved CUDA development instance, from /workspace/gmx5x-lab.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "Heavy builds belong on the approved remote host" >&2; exit 1; }
cd "$root"
usage() { echo "usage: $0 {v2026.4|v2025.6|main|neutral-rf|neutral-main|native|native-ref|native-a|native-c} [parallelism]" >&2; exit 2; }
name=${1:-}; jobs=${2:-12}
[[ "$jobs" =~ ^[1-9][0-9]?$ ]] || usage
case "$name" in
    v2026.4|neutral-rf) version=v2026.4; pin=6c69f720aa7378fddfee67f99d51aff21ccfb0a2;;
    v2025.6) version=v2025.6; pin=d8cca27fcb47c0932bcada3e3df9a25fda22654d;;
    main|neutral-main|native|native-ref|native-a|native-c) version=main; pin=05a553da8ab70cec2657bb669adbc3927ba42d64;;
    *) usage;;
esac
export PATH=/usr/local/cuda/bin:$PATH
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root" CCACHE_MAXSIZE=4G
export CCACHE_COMPRESS=true
mkdir -p upstream build provenance
source_dir="$root/upstream/$name"
build_dir="$root/build/$name"
report="$root/provenance/$name"
mkdir -p "$report"
if [[ ! -d "$source_dir" ]]; then
    if [[ "$name" != "$version" ]]; then
        base="$root/upstream/$version"
        if [[ "$name" == native-c && ! -d "$base/.git" ]]; then
            base="$root/restoreC/cuda/upstream/main"
            [[ -d "$base/.git" && "$(git -C "$base" rev-parse HEAD)" == "$pin" ]] || exit 3
        fi
        git clone --no-hardlinks --no-checkout "$base" "$source_dir"
    else
        git init -q "$source_dir"
        git -C "$source_dir" remote add origin https://github.com/gromacs/gromacs.git
    fi
fi
if ! git -C "$source_dir" cat-file -e "$pin^{commit}" 2>/dev/null; then
    git -C "$source_dir" fetch --depth 1 --no-tags origin "$pin"
fi
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1 || [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
    git -C "$source_dir" checkout --detach "$pin"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$pin" ]] || exit 3
if [[ "$name" == native ]]; then
    python3 -B "$root/src/astra_apply_native.py" "$name" --list-version 70
elif [[ "$name" == native-c ]]; then
    python3 -B "$root/src/astra_apply_native.py" "$name" --reciprocal "${ASTRA_RECIPROCAL:-v1}"
elif [[ "$name" == native* ]]; then
    python3 -B "$root/src/astra_apply_native.py" "$name"
elif [[ "$name" == neutral-* ]]; then
    patch="$root/src/astra_${name//-/_}.patch"
    if git -C "$source_dir" apply --check "$patch" 2>/dev/null; then
        git -C "$source_dir" apply "$patch"
    fi
    git -C "$source_dir" apply --reverse --check "$patch"
    git -C "$source_dir" diff --binary "$pin" >"$report/applied.patch"
    cmp "$report/applied.patch" "$patch"
elif [[ -n "$(git -C "$source_dir" status --porcelain)" ]]; then
    echo "Unexpected stock source changes" >&2; exit 4
fi
git -C "$source_dir" rev-parse HEAD >"$report/commit"
git -C "$source_dir" status --porcelain >"$report/modified"
cuda=(-DCMAKE_CUDA_ARCHITECTURES=89-real)
if [[ "$version" == v2025.6 ]]; then cuda=(-DGMX_CUDA_TARGET_SM=89); fi
config=(cmake -S "$source_dir" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
    -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    -DBUILD_SHARED_LIBS=ON -DGMX_FFT_LIBRARY=fftw3 -DGMX_GPU=CUDA "${cuda[@]}"
    -DGMX_MPI=OFF -DGMX_THREAD_MPI=ON -DGMX_SIMD=AVX2_256 -DGMX_USE_TNG=OFF
    -DGMX_HWLOC=OFF -DGMXAPI=OFF -DBUILD_TESTING=OFF -DGMX_BUILD_UNITTESTS=OFF
    -DGMX_INSTALL_NBLIB_API=OFF -DGMX_USE_PLUMED=OFF -DGMX_USE_COLVARS=NONE
    -DGMX_USE_RDTSCP=ON -DCMAKE_INSTALL_PREFIX="$build_dir/install")
printf '%q ' "${config[@]}" >"$report/configure.sh"
printf '\n' >>"$report/configure.sh"
date -u +"%FT%TZ" | tee "$report/start"
"${config[@]}" >"$report/configure.log" 2>&1 || { tail -n 50 "$report/configure.log"; exit 5; }
echo "Building $name with $jobs jobs"
if [[ "$name" == native* ]]; then
    ninja -C "$build_dir" -t targets all >"$report/ninja-targets.txt"
    mapfile -t early < <(awk -F: '$1 ~ /(mdrun\/md.cpp.o|mdlib\/sim_util.cpp.o|mdlib\/energyoutput.cpp.o|astra_(device_list|md_gpu).o)$/ {print $1}' "$report/ninja-targets.txt")
    if (( ${#early[@]} < 5 )); then echo "Missing native targets" >&2; exit 6; fi
    ninja -C "$build_dir" -j "$jobs" "${early[@]}" >"$report/early.log" 2>&1 || {
        grep -E 'FAILED:|[Ee]rror:|error #|fatal' "$report/early.log" |head -40 |cut -c1-230 || true
        exit 6
    }
fi
cmake --build "$build_dir" --target gmx --parallel "$jobs" >"$report/build.log" 2>&1 || {
    grep -A8 -m2 '^FAILED:' "$report/build.log" |cut -c1-260 || true
    tail -n 10 "$report/build.log" |cut -c1-260
    exit 6
}
"$build_dir/bin/gmx" --version 2>&1 |tee "$report/version"
grep -q '^GPU support:.*CUDA' "$report/version"
readelf -rW "$build_dir/lib/libgromacs.so" |grep 'JUMP_SLOT.*mdoutf_write_to_trajectory_files' >"$report/callback"
sha256sum "$build_dir"/{bin/gmx,lib/libgromacs.so} |tee "$report/sha256"
date -u +"%FT%TZ" | tee "$report/end"
ccache -s
df -h "$root"
