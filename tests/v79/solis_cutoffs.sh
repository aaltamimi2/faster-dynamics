#!/usr/bin/env bash
# Is the planner's choice for the Ewald sum the fastest one? Times whole steps on a card, with the planner's cutoff and way and with others (SOLIS).
#   solis_cutoffs.sh OUT "PROGRAM" FILE.tpr...     PROGRAM takes -s FILE -deffnm NAME -nsteps N: "gmx mdrun -nb gpu" and so on, or tests/v79/orion_v79_md.cu
# Time per step: the difference between a run of STEPS (default 24000) and one of a sixth of that, so the start doesn't count. About a minute per file.
# FACTORS: other cutoffs, as parts of the planner's (default "0.75 0.87 1.15 1.3"). OUT/table.txt: one line per way.
set -uo pipefail
out=$(realpath -m "${1:?folder}"); program=${2:?program}; shift 2; mkdir -p "$out"; steps=${STEPS:-24000}; short=$((steps / 6)); unset GMX5X_EWALD GMX5X_EWALD_RC
now() { date +%s%N; }
one() { # NAME FILE: two runs under the environment of the moment. Prints: us per step, way, cutoff, mesh; or why there is no such plan
  local n=$out/$1 a b c; rm -f "$n".* "$n"_out.txt
  a=$(now); $program -s "$2" -deffnm "$n" -nsteps $short > "${n}_out.txt" 2>&1 || { echo "- $(grep -hiE 'refused|stopped|room|error' "${n}_out.txt" "$n.log" 2> /dev/null | head -1 | cut -c1-110)"; return 1; }
  b=$(now); rm -f "$n".*; $program -s "$2" -deffnm "$n" -nsteps $steps > "${n}_out.txt" 2>&1 || { echo "- the long run failed"; return 1; }
  c=$(now); local path; path=$(cat "${n}_out.txt" "$n.log" 2> /dev/null | grep -m1 -o 'ewald=.*')
  echo "$(awk -v t=$((c - b - (b - a))) -v n=$((steps - short)) 'BEGIN {printf "%.2f", t / n / 1000}') $(sed -E 's/ewald=([a-z]*)\(([^ ]*)\).* rcoulomb=([0-9.]*).*/\1 \3 \2/' <<< "$path")"
  rm -f "$n".trr "$n".edr "$n".xtc "$n".gro "$n".cpt
}
row() { printf '%-14s %-8s %6s nm  %-34s %9s us  %s\n' "$@" | tee -a "$out/table.txt"; }
for f in "$@"; do
  name=$(basename "$f" .tpr); read -r t0 way rc mesh <<< "$(one "${name}_plan" "$f")"
  [ "$t0" != - ] || { row "$name" plan - - - "$way $rc $mesh"; continue; }
  row "$name" "$way" "$rc" "$mesh" "$t0" "the planner's choice"
  for method in mesh direct; do for x in 1 ${FACTORS:-0.75 0.87 1.15 1.3}; do
    [ "$method $x" != "$way 1" ] || continue
    want=$(awk -v r="$rc" -v x="$x" 'BEGIN {printf "%.2f", r * x}')
    read -r t w r m <<< "$(GMX5X_EWALD=$method GMX5X_EWALD_RC=$want one "${name}_${method}_$want" "$f")"
    if [ "$t" = - ]; then row "$name" "$method" "$want" - - "not possible: $w $r $m"; else row "$name" "$w" "$r" "$m" "$t" "$(awk -v a="$t" -v b="$t0" 'BEGIN {printf "%+.1f %%", 100 * (a / b - 1)}')"; fi
  done; done
  t1=$(one "${name}_again" "$f"); row "$name" "$way" "$rc" "$mesh" "${t1%% *}" "the planner's choice, repeated"
done
