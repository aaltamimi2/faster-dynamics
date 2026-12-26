#!/usr/bin/env bash
# orion_v79_refused_memory.sh PROGRAM OUT FILE.tpr MB...   new plans on a card with only so many MB free. PROGRAM: orion_v79_md.cu for the CPU, with an emulator that keeps errors as CUDA does (ORION)
#   a full list   new plans at step 20. The old lists make room for the planner, so a run that fits onto the card at its start gets to its end
#   old plans     new plans at the checkpoint in front of step 20, because of their age. The lists in use stay on the card, so an array can be refused: then the run goes on, with a smaller plan or with the plans that it
#                 has, and a run from its checkpoint has the same bits. One size that shows it is enough, ALL=1 tries every one
# Does it find mistakes? A program from before 2026-12-25 18:20 fails it (170 MB, salts.tpr): its old lists stay on the card while the planner looks for new ones. PLANTED=1 makes another mistake: an error of the card is
# read once too few (EMU_ERRORS=twice), and a run whose card refuses an array has to end there.
program=$(realpath "$1") tpr=$(realpath "$3"); mkdir -p "$2"; cd "$2" || exit 1; shift 3; bad=0 seen=0 full=0
run() { # NAME MB OPTIONS...: x is the exit code, refused the number of arrays that didn't fit, why the last message
  local n=$1 mb=$2; shift 2
  EMU_MEMORY=$mb GMX5X_SEARCH=10 timeout 900 "$program" -s "$tpr" -deffnm "$n" -nsteps 40 "$@" > "$n.txt" 2>&1; x=$?
  refused=$(grep -c "doesn't fit" "$n.txt"); why=$(grep -E 'stopped|refused:|error:|OTHER BITS' "$n.txt" | tail -1 | cut -c1-170)
}
for mb in "$@"; do
  run full_$mb $mb -fail 20 8
  if [ $x = 3 ]; then echo "     $mb MB: too little for this box, refused at the start: $why"; continue; fi
  if [ $x = 0 ]; then echo "ok   $mb MB, a full list: the run gets to its end, $refused arrays refused"; full=$((full + 1)); else echo "FAIL $mb MB, a full list: exit $x, $why"; bad=1; fi
  [ $seen = 0 ] || [ -n "${ALL:-}" ] || continue
  GMX5X_PLAN_LIFE=0 run age_$mb $mb -restart 20
  if [ $x != 0 ]; then echo "FAIL $mb MB, old plans: exit $x, $refused arrays refused, $why"; bad=1; continue; fi
  [ $refused != 0 ] || { echo "     $mb MB, old plans: nothing refused, the run gets to its end"; continue; }
  echo "ok   $mb MB, old plans: $refused arrays refused, the run goes on ($(grep -qE 'plans of step [0-9]+ stay' "age_$mb.txt" && echo 'the old plans stay' || echo 'a smaller plan')), and one from its checkpoint has the same bits"; seen=$((seen + 1))
  [ -n "${PLANTED:-}" ] || continue
  EMU_ERRORS=twice GMX5X_PLAN_LIFE=0 run planted_$mb $mb -restart 20
  if [ $x != 0 ] && [ $refused != 0 ]; then echo "ok   $mb MB, an error read once too few: the run ends ($why)"; else echo "FAIL $mb MB, an error read once too few: exit $x, $refused arrays refused, and nobody notices"; bad=1; fi
done
[ $seen -gt 0 ] || { echo "FAIL no size at which an array is refused and the run goes on"; bad=1; }
[ $full -gt 0 ] || { echo "FAIL no size at which the run can start"; bad=1; }
exit $bad
