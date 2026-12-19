#!/bin/sh
# [OPUS] S3-3-OPUS-01: offline check of src/opus_bonded_v72d_slim.cuh (CUDA 11.4+). No GPU execution: the test binary
# runs with --host-only, which makes no CUDA API call, and with CUDA_VISIBLE_DEVICES="" on top.
# usage (from the repo root): sh src/tests/opus_v72d_slim_check.sh OUTDIR     (OUTDIR must not exist)
#   OPUS_SLIM_ARCH=89 (CUDA 12.x) repeats the register and SASS checks for sm_89; default 86.
#   OPUS_SLIM_KEEP=1 keeps the nvcc intermediates and the full SASS dump (~90 MB); by default ~6 MB remain.
set -eu
if [ $# -ne 1 ]; then
    echo "usage: sh src/tests/opus_v72d_slim_check.sh OUTDIR" >&2
    exit 2
fi
out=$1
if [ -e "$out" ]; then
    echo "$out exists; give a new directory" >&2
    exit 2
fi
arch=${OPUS_SLIM_ARCH:-86}
case "$arch" in
86 | 89) ;;
*)
    echo "OPUS_SLIM_ARCH must be 86 or 89" >&2
    exit 2
    ;;
esac
mkdir -p "$out/keep"

echo "== 1. frozen headers (must be unchanged) and the files under test"
sha256sum -c - <<'EOF'
9e7319696aa7c6d1512cc7576a902ddcc23650746a37eefc37eb4e519dc9ec2e  src/opus_bonded_v72.cuh
70813224249bcc5100916717b2c4a411c4faa243b8994edf7bb13c991e5c7fed  src/neon_bonded_v72d.cuh
a9ffd728497f42e1a69cbb9cd4277918185b44c534cc4b1885c9469799779b5e  src/neon_coupling_kernels.cuh
4e5d0eec7ddf2b3ee36d4fa518023cd03964e57c468510aa1ae7db2a74272d22  src/neon_coupling_kernels_v72b.cuh
7f872102b2578ac294703947393df98d979deb6ae5d82d2fac3f363956e5d093  src/neon_coupling_kernels_v72b2.cuh
782919f4e65913231d996d5953a76ec572785f8348ab83731c6de5f2717866fc  src/neon_coupling_kernels_v72d.cuh
EOF
sha256sum src/opus_bonded_v72d_slim.cuh src/tests/test_opus_v72d_slim.cu src/tests/opus_v72d_slim_sass.py \
    src/tests/opus_v72d_slim_check.sh

echo "== 2. nvcc -std=c++17 -O3 -arch=sm_$arch -Xcompiler -Wall,-Wextra,-Werror -Xptxas=-v (no fast math)"
nvcc --version | tail -n 2
if ! nvcc -std=c++17 -O3 -arch=sm_"$arch" -Xcompiler -Wall,-Wextra,-Werror -Xptxas=-v -Isrc --keep --keep-dir "$out/keep" \
    src/tests/test_opus_v72d_slim.cu -o "$out/test_opus_v72d_slim" >"$out/nvcc.log" 2>&1; then
    sed -n '1,40p' "$out/nvcc.log"
    exit 1
fi
echo "RC=0, lines with 'warning': $(grep -c -i 'warning' "$out/nvcc.log" || true)"

echo "== 3. ptxas registers/spills and SASS load placement"
cuobjdump --dump-sass "$out/test_opus_v72d_slim" >"$out/test.sass"
if ! python3 -I src/tests/opus_v72d_slim_sass.py "$out/test.sass" "$out/nvcc.log" >"$out/sass_check.txt"; then
    cat "$out/sass_check.txt"
    exit 1
fi
grep -v "PASS  key" "$out/sass_check.txt"
echo "per-key SASS checks passed: $(grep -c 'PASS  key' "$out/sass_check.txt")"

echo "== 4. host-only unit test (no CUDA API call, no GPU visible)"
CUDA_VISIBLE_DEVICES="" "$out/test_opus_v72d_slim" --host-only

echo "== 5. host TU under g++-11 (nvcc 11.4 rejects gcc 11 as host compiler; compile the kept cudafe1.cpp instead)"
if command -v g++-11 >/dev/null 2>&1; then
    inc=$(dirname "$(command -v nvcc)")/../include
    (cd "$out/keep" && g++-11 -std=c++17 -O3 -Wall -Wextra -Werror -I"$inc" -c test_opus_v72d_slim.cudafe1.cpp \
        -o host_gxx11.o) >"$out/gxx11.log" 2>&1 && echo "g++-11 host TU: RC=0, $(wc -l <"$out/gxx11.log") diagnostic lines" \
        || { sed -n '1,30p' "$out/gxx11.log"; exit 1; }
else
    echo "g++-11 not found: skipped"
fi
if [ "${OPUS_SLIM_KEEP:-0}" != 1 ]; then
    rm -rf "$out/keep" "$out/test.sass"
fi
echo "== ALL CHECKS PASSED (sm_$arch)"
