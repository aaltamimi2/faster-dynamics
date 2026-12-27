#!/usr/bin/env bash
# The mesh test on the CPU emulator, two processes at a time, about a minute.   usage: solis_mesh_test.sh OUT_FOLDER      RUN_ONLY=1: without a build
set -uo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); out=${1:?folder}; mkdir -p "$out"
export V79_SRC=${V79_SRC:-$(realpath "$here/../../src/v79")} HASH=1
[ -n "${RUN_ONLY:-}" ] || "$here/../cuda_on_cpu/build.sh" "$here/solis_mesh_test.cu" "$out/mesh_test" || exit 2
bad=0; rm -f "$out"/part_*
for i in -1 $(seq 0 19); do echo "a $i 0 101376"; echo "b $i 7 101376"; echo "c $i 0 65536"; done | # as it is; blocks and threads in random order; 64 KB per block as on a T4
  xargs -P 2 -L 1 bash -c 'n=$(printf %02d $(($1 + 1))); [ $2 = 0 ] || export CUDA_ON_CPU_SCATTER=$2; EMU_SHARED=$3 "'"$out"'/mesh_test" $1 > "'"$out"'/part_$0_$n.txt" 2>&1; echo "exit $?" >> "'"$out"'/part_$0_$n.txt"'
for k in a b c; do cat "$out"/part_${k}_* > "$out/$k.txt"; [ "$(grep -c '^exit 0' "$out/$k.txt")" = 21 ] || bad=1; done
grep -vE '^(CPU|all good|exit 0)' "$out/a.txt"; grep -hE '^FAIL|^exit [1-9]' "$out/b.txt" "$out/c.txt"
if [ "$(grep -o 'hash .*' "$out/a.txt")" = "$(grep -o 'hash .*' "$out/b.txt")" ]; then echo "ok   the same bits with blocks and threads in random order"; else echo "FAIL other bits with blocks and threads in random order"; bad=1; fi
grep -q '^FAIL' "$out/c.txt" || echo "ok   with 64 KB of shared memory per block"
for w in "1 1" "2 3" "3 2" "4 6" "5 3" "2 5" "1 14" "2 16" "3 15" "4 14" "5 16" "2 18" "6 -1"; do set -- $w # mistake, case
  if WRONG=$1 "$out/mesh_test" "$2" > "$out/w.txt"; then echo "FAIL planted mistake $1 isn't seen in case $2"; bad=1; else echo "ok   planted mistake $1 is seen in case $2"; fi
done
[ $bad = 0 ] && echo "ALL GOOD" || echo "PROBLEMS"; exit $bad
