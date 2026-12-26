#!/usr/bin/env bash
# orion_v79_numbers.sh PROGRAM OUT FILE.tpr...   random numbers of the coupling from the table (SOLIS) against GMX5X_NUMBERS=now, where every coupling launch makes its own: the same .trr and .edr, also when
# the run starts again in the middle. PROGRAM: orion_v79_md.cu (ORION)
program=$(realpath "$1") out=$2; shift 2; files=(); for f in "$@"; do files+=("$(realpath "$f")"); done; mkdir -p "$out"; cd "$out" || exit 1; bad=0
for tpr in "${files[@]}"; do
  n=$(basename "$tpr" .tpr)
  for way in ahead now; do GMX5X_NUMBERS=$way GMX5X_SEARCH=10 timeout 900 "$program" -s "$tpr" -deffnm "${n}_$way" -nsteps "${STEPS:-60}" -restart 30 > "${n}_$way.txt" 2>&1 || { echo "FAIL $n $way: $(tail -1 "${n}_$way.txt" | cut -c1-200)"; bad=1; }; done
  same=yes; for e in trr edr; do cmp -s "${n}_ahead.$e" "${n}_now.$e" || same=no; done; kinds=$(grep -c 'same bits' "${n}_ahead.txt")
  if [ $same = yes ] && [ "$kinds" = 1 ]; then echo "ok   $n: same .trr and .edr both ways, same bits after a restart"; else echo "FAIL $n: files the same: $same, restart: $(grep restart "${n}_ahead.txt")"; bad=1; fi
done; exit $bad
