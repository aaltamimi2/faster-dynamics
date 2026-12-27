#!/usr/bin/env bash
# All CPU tests of the PME kernels, one process at a time (1 minute). usage: aa_v3_pme_test.sh [REFERENCE_FOLDER] ; environment:
# PARTS="stop ways tilted sizes reference" some of them | ALL=1 all stock mesh sizes (2 minutes) | MILLION=1 also 1,000,000 atoms
# BUILD=FOLDER keeps the programs there and builds only what is missing (default: a temporary folder)
set -uo pipefail
ref=${1:+$(realpath "$1")}
if [ -n "${BUILD:-}" ]; then W=$(realpath -m "$BUILD"); mkdir -p "$W"; else W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; fi
cd "$(dirname "${BASH_SOURCE[0]}")"
T=$W/pme_test; R=$W/pme_ref; O=$(mktemp -d "$W/run.XXXX"); bad=0; parts=" ${PARTS:-stop ways tilted sizes reference} "; part() { [[ $parts == *" $1 "* ]]; }
[ -x "$T" ] || cuda_on_cpu/build.sh aa_v3_pme_test.cu "$T" || exit 1
[ -x "$R" ] || ${CXX:-g++-11} -O2 -std=c++17 aa_v3_pme_ref.cpp -o "$R" -l:libfftw3.so.3 || exit 1
run() { local o=$O/$1.bin; shift; "$T" "$o" "$@" > "$O/log" 2>&1 || { bad=1; echo "FAIL $* : $(cat "$O/log")"; }; }

if part stop; then echo "== what must stop a run"
for way in 0 1; do OVERFLOW=1 "$T" /dev/null 3 1500 300 6.1 6.15 6.2 52 56 60 $way 1 || bad=1; done; fi
if part ways; then echo "== 3 and 4 sites, box with three different edges, every way; another box before; random order of blocks and threads"
for s in 3 4; do for way in 0 1 2; do
  A="$s 1500 300 6.1 7.4 5.2 54 64 48 $way 5"; run a $A; OTHER_BOX=1 run b $A; CUDA_ON_CPU_SCATTER=1 run c $A; CUDA_ON_CPU_SCATTER=2 run d $A
  cmp "$O/a.bin" "$O/b.bin" || bad=1
  # the result behind the energies: positions and forces
  [ $way = 2 ] || { cmp -i 112 "$O/a.bin" "$O/c.bin" && cmp -i 112 "$O/a.bin" "$O/d.bin" && echo "ok   $s sites, way $way: bitwise the same forces in every order"; } || bad=1
  "$R" "$O/a.bin" "$O/c.bin" || bad=1
  [ $way != 0 ] || { JOINT=1 CUDA_ON_CPU_SCATTER=3 run e $A; grep -q "in one launch" "$O/log" && ! grep -q FAIL "$O/log" && echo "ok   $s sites: the same bits from one launch"; } || bad=1
done; done; fi
if part tilted; then echo "== dodecahedron, octahedron, hexagonal prism, a box without any symmetry: every way, another box before, random order"
while read -r name bx by bz xy xz yz nx ny nz; do export TILT="$xy $xz $yz"
for s in 3 4; do for way in 0 1 2; do
  A="$s 1500 300 $bx $by $bz $nx $ny $nz $way 5"; run a $A; OTHER_BOX=1 run b $A; CUDA_ON_CPU_SCATTER=1 run c $A
  cmp "$O/a.bin" "$O/b.bin" || bad=1
  [ $way = 2 ] || { cmp -i 112 "$O/a.bin" "$O/c.bin" && echo "ok   $name, $s sites, way $way: bitwise the same forces in every order"; } || bad=1
  "$R" "$O/a.bin" "$O/c.bin" || bad=1
  [ $way != 0 ] || { JOINT=1 CUDA_ON_CPU_SCATTER=3 run e $A; grep -q "in one launch" "$O/log" && ! grep -q FAIL "$O/log" && echo "ok   $name, $s sites: the same bits from one launch"; } || bad=1
done; done; done <<'BOXES'
dodecahedron 6.4 6.4 4.5254834 0 0.5 0.5 56 56 56
octahedron 6.4 6.0339779 5.2255779 0.33333334 -0.33333334 0.5 56 60 54
hexagonal 6.4 5.5425626 6.1 0.5 0 0 56 56 52
skewed 5.9 6.6 5.4 0.3125 -0.375 0.25 52 60 60
BOXES
unset TILT; fi
if part sizes; then echo "== mesh sizes"
sizes="48 60 64 84 104 128 180 216"; [ -z "${ALL:-}" ] || sizes="48 52 56 60 64 72 80 84 90 96 100 104 108 112 120 128 144 160 168 180 192 200 208 216 224 240 256"
for n in $sizes; do for way in 0 1; do
  [ $way = 0 ] && [ $n -gt 144 ] && continue
  run "mesh${n}_way$way" $((3 + n / 4 % 2)) 700 250 $(awk "BEGIN{print $n * 0.1187, $n * 0.1171, $n * 0.1159}") $n $n $n $way $n; "$R" "$O/mesh${n}_way$way.bin" || bad=1; rm -f "$O/mesh${n}_way$way.bin"
done; done; fi
if [ -n "${MILLION:-}" ]; then echo "== 1,000,000 atoms"; run million 3 320000 40000 21.55 21.6 21.65 180 180 180 3 3; cat "$O/log"; "$R" "$O/million.bin" || bad=1; rm -f "$O/million.bin"; fi
if [ -n "$ref" ] && part reference; then
  echo "== reference systems checked against double precision GROMACS"
  ls "$ref"/*/terms.json > /dev/null || bad=1
  for s in "$ref"/*/terms.json; do s=${s%/terms.json}; for way in 1 2; do
    A=$(python3 -B -I aa_v3_pme_system.py write "$s" "$O/system") || { bad=1; continue; }
    SYSTEM=$O/system run r $A $way 1; python3 -B -I aa_v3_pme_system.py cmp "$s" "$O/r.bin" || bad=1
  done; done
fi
rm -rf "$O"
[ $bad = 0 ] && echo "PME: all good" || echo "PME: FAILED"; exit $bad
