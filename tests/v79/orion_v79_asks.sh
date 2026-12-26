#!/usr/bin/env bash
# orion_v79_asks.sh PROGRAM OUT FILE.tpr...   is the number asks= in the line GMX5X_NEW_PLAN right? (ORION)
#
# PROGRAM  tests/v79/orion_v79_md.cu with all real parts. For each run input it makes a plan with lists for beads and charges and asks what these lists need:
#          at the positions that the plan was made for that may not be more than the plan has, and with everything squeezed closer together some of it has to be more.
# Three times: as the planner decides, with lists wherever they are possible, and with lists for the charges and a mesh.
set -uo pipefail
[ $# -ge 3 ] || { sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 2; }
program=$(realpath "$1") out=$2; shift 2; mkdir -p "$out"; bad=0
for f in "$@"; do for way in plain lists mesh; do
  more=(); case $way in lists) more=(GMX5X_PAIRS=bricks GMX5X_CHARGES=bricks) ;; mesh) more=(GMX5X_PAIRS=bricks GMX5X_CHARGES=bricks GMX5X_EWALD=mesh) ;; esac
  n=$(basename "$f" .tpr)_$way; timeout "${LIMIT:-600}" env "${more[@]}" "$program" -s "$f" -asks > "$out/$n.txt" 2>&1; x=$?
  lists=$(grep -c '^ok' "$out/$n.txt")
  case $x in
    0) echo "ok   $n: $(grep -hE '^ok +rows' "$out/$n.txt" | sed 's/^ok *//; s/  */ /g' | tr '\n' ';') $lists limits" ;;
    3) echo "--   $n: refused: $(tail -n 1 "$out/$n.txt" | cut -c1-140)" ;;
    *) if grep -q 'no number of bricks has room\|too narrow\|narrower than\|too small for cutoff' "$out/$n.txt"; then echo "--   $n: $(tail -n 1 "$out/$n.txt" | cut -c1-140)"; else bad=$((bad + 1)); echo "FAIL $n: exit $x: $(grep -h '^BAD' "$out/$n.txt" | head -2 | tr '\n' ';') $(tail -n 1 "$out/$n.txt" | cut -c1-140)"; fi ;;
  esac
done; done
echo "$bad failed"; [ $bad = 0 ]
