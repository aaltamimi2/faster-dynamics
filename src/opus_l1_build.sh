#!/usr/bin/env bash
# [OPUS] L1 build: pinned main 05a553da8a + src/opus_l1_vs3out_gpu.patch (VS3OUT vsites on the GPU,
# rebuilt after C-rescale scaling; host x copy whenever vsite forces are spread on the host).
# Mirrors src/astra_build.sh (identical cmake flags, ccache, provenance checks) in a separate clone
# under opus_build/main-l1, so upstream/ stays clean. Run on the approved CUDA instance, from
# /workspace/gmx5x-lab, ONLY inside a compile slot granted by ASTRA (no builds during timing).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
[[ "$root" == /workspace/gmx5x-lab ]] || { echo "Heavy builds belong on the approved remote host" >&2; exit 1; }
cd "$root"
jobs=${1:-18}
[[ "$jobs" =~ ^[1-9][0-9]?$ ]] || { echo "usage: $0 [parallelism]" >&2; exit 2; }
pin=05a553da8ab70cec2657bb669adbc3927ba42d64
patch="$root/src/opus_l1_vs3out_gpu.patch"
base="$root/opus_build/main-l1"
source_dir="$base/src" build_dir="$base/build" report="$base/provenance"
export PATH=/usr/local/cuda/bin:$PATH
export CCACHE_DIR="$root/build/cache" CCACHE_BASEDIR="$root" CCACHE_MAXSIZE=4G
export CCACHE_COMPRESS=true
mkdir -p "$report"
[[ -f "$patch" ]] || { echo "missing $patch" >&2; exit 3; }
if [[ ! -d "$source_dir" ]]; then
    git clone -q --no-hardlinks --no-checkout "$root/upstream/main" "$source_dir"
fi
git -C "$source_dir" cat-file -e "$pin^{commit}"
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1 || [[ ! -f "$source_dir/CMakeLists.txt" ]]; then
    git -C "$source_dir" checkout -q --detach "$pin"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == "$pin" ]] || exit 3
# Apply exactly once; afterwards the patch must reverse-apply and touch exactly its own files.
if git -C "$source_dir" apply --check -p1 "$patch" 2>/dev/null; then
    git -C "$source_dir" apply -p1 "$patch"
fi
git -C "$source_dir" apply --reverse --check -p1 "$patch"
diff <(git -C "$source_dir" diff --name-only "$pin" | sort) \
     <(grep '^+++ b/' "$patch" | sed 's|^+++ b/||' | sort) || { echo "Unexpected source changes" >&2; exit 4; }
[[ -z "$(git -C "$source_dir" status --porcelain --untracked-files=normal | grep -v '^ M ')" ]] \
    || { echo "Untracked or staged source changes" >&2; exit 4; }
git -C "$source_dir" rev-parse HEAD >"$report/commit"
git -C "$source_dir" diff --binary "$pin" >"$report/applied.patch"
sha256sum "$patch" "$report/applied.patch" | tee "$report/patch.sha256"
cuda=(-DCMAKE_CUDA_ARCHITECTURES=89-real)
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
# Fail fast: compile the patched translation units first (stubs are not part of CUDA builds).
mapfile -t objs < <(ninja -C "$build_dir" -t targets all 2>/dev/null | cut -d: -f1 \
    | grep -E '/(mdlib/(sim_util|update_constrain_gpu_impl|vsite_gpu|vsite_gpu_internal)\.(cpp|cu)|mdrun/md\.cpp|taskassignment/decidegpuusage\.cpp)\.o$' | sort -u)
echo "Patched objects first (${#objs[@]}): ${objs[*]##*/}"
if ((${#objs[@]})); then
    ninja -C "$build_dir" -j "$jobs" "${objs[@]}" >"$report/build_patched_objs.log" 2>&1 || {
        grep -A12 -m3 '^FAILED:' "$report/build_patched_objs.log" | cut -c1-300 || true
        grep -m10 -E 'error' "$report/build_patched_objs.log" | cut -c1-300 || true
        exit 6
    }
fi
echo "Building main-l1 with $jobs jobs"
cmake --build "$build_dir" --target gmx --parallel "$jobs" >"$report/build.log" 2>&1 || {
    grep -A12 -m3 '^FAILED:' "$report/build.log" | cut -c1-300 || true
    grep -m10 -E 'error|Error' "$report/build.log" | cut -c1-300 || true
    tail -n 10 "$report/build.log" | cut -c1-260
    exit 6
}
"$build_dir/bin/gmx" --version 2>&1 | tee "$report/version"
grep -q '^GPU support:.*CUDA' "$report/version"
grep -q '05a553d' "$report/version"
readelf -rW "$build_dir/lib/libgromacs.so" | grep 'JUMP_SLOT.*mdoutf_write_to_trajectory_files' >"$report/callback"
sha256sum "$build_dir"/{bin/gmx,lib/libgromacs.so} | tee "$report/sha256"
date -u +"%FT%TZ" | tee "$report/end"
ccache -s | head -8
df -h "$root" | tail -1
