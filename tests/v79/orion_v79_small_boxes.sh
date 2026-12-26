#!/usr/bin/env bash
# orion_v79_small_boxes.sh KIT BOXES [OUT]: which loop is the fastest in small boxes, as in a Swarm-CG fit or a small membrane? (ORION)
#
# KIT   folder of the kit on the pod (obj/bin/gmx and suite/TINY_2.tpr)
# BOXES made-up boxes, NAME/{eq.tpr,prod.mdp,start.top,...}, and run inputs NAME.tpr that are ready to use
# OUT   new folder, default compare_small_out; results_small.txt in it is all I need back
# Ways: V78's loop with GMX5X_NB=i16 (what Swarm-CG uses today), V78's loop with bricks (may stop with 0x400000 in such boxes: expected, not a failure), V79's loop. Order i16 bricks V79 V79 bricks i16;
# the second half of a run counts. Boxes with a mesh (NAME ends in PME or pme): V79's loop with the direct sum, too, once with SOLIS's own cutoff and twice over all pairs with a cutoff of
# 0.41 and 0.44 of the shortest edge, at most 3.4 and 3.6 nm. Three boxes also with GMX5X_NUMBERS=now, to see what SOLIS's table of random numbers saves. Nothing else may use the card. About 10 minutes.
set -uo pipefail
[ $# -ge 2 ] || { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2; }
boxes=$(realpath "$2") kit=$(realpath "$1") out=${3:-compare_small_out}; mkdir -p "$out"; out=$(realpath "$out"); gmx=$kit/obj/bin/gmx; cd "$out" || exit 1
say() { echo "$*" | tee -a results_small.txt; }
[ -x "$gmx" ] || { say "FAIL: no $gmx"; exit 1; }
export CUDA_DISABLE_PTX_JIT=1 GMX_DD_SINGLE_RANK=0 GMX_MAXBACKUP=-1 GMX5X_NATIVE=graph GMX5X_FULL=1; unset OMP_NUM_THREADS # mdrun refuses -ntomp next to another number there
common=(-ntmpi 1 -ntomp ${THREADS:-4} -pin on -nb gpu -pme cpu -bonded cpu -update cpu -notunepme)
say "=== $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=name,driver_version,enforced.power.limit --format=csv,noheader | head -1), others on the card: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
run() { # NAME TPR WAY NUMBER -> speed or the reason why there is none
  local d=$out/$1 loop=classic nb=auto x more=(); mkdir -p "$d"
  case $3 in
    i16) nb=i16 ;; v79) loop=universal ;; auto) loop=auto ;;
    direct) loop=universal more=(GMX5X_EWALD=direct) ;;
    now) loop=universal more=(GMX5X_NUMBERS=now) ;;
    all[ab]) loop=universal more=(GMX5X_EWALD=direct GMX5X_CHARGES=all GMX5X_EWALD_RC="$(cutoff "$d" "${3#all}")") ;;
  esac
  (cd "$d" && env GMX5X_LOOP=$loop GMX5X_NB=$nb "${more[@]}" timeout 300 "$gmx" -quiet mdrun -s "$2" -deffnm "$3$4" -nsteps "${5:-${STEPS:-200000}}" -resethway "${common[@]}" > "$3$4.txt" 2>&1); x=$?
  if [ $x = 0 ]; then awk '/^Performance:/ {p = $2} END {printf "%.0f", p}' "$d/$3$4.log"
  else echo "exit$x:$(grep -ohE 'failure_flags=0x[0-9a-f]+|REFUSED[^.]{0,60}|Fatal' "$d/$3$4.txt" "$d/$3$4.log" 2> /dev/null | head -1 | tr ' ' '_')"; fi
}
cutoff() { # FOLDER a|b: 0.41 of the shortest edge and at most 3.4 nm, or 0.44 and 3.6 nm. From the last frame of a run before; the boxes are rectangular
  tail -n 1 "$1/v791.gro" 2> /dev/null | awk -v w="$2" '{ m = $1; if ($2 < m) m = $2; if ($3 < m) m = $3; r = (w == "a" ? 0.41 : 0.44) * m; k = w == "a" ? 3.4 : 3.6; printf "%.3f", r < k ? r : k }'
}
[ ! -e "$kit/suite/TINY_2.tpr" ] || { mkdir -p TINY_2; cp "$kit/suite/TINY_2.tpr" TINY_2/prod.tpr; }
for t in "$boxes"/*.tpr; do [ ! -e "$t" ] || { n=$(basename "$t" .tpr); mkdir -p "$n"; cp "$t" "$n/prod.tpr"; }; done
for name in TINY_2 ONE_58_RF ONE_58_PME ONE_75_RF ONE_75_PME ONE_90_RF ONE_90_PME $(cd "$boxes" && ls *.tpr 2> /dev/null | sed 's/\.tpr$//'); do
  mkdir -p "$name"; tpr=$out/$name/prod.tpr
  if [ ! -e "$tpr" ] && [ -e "$boxes/$name/eq.tpr" ]; then # 0.25 ns at 5 fs, then the run input
    (cd "$name" && GMX5X_LOOP=universal "$gmx" -quiet mdrun -s "$boxes/$name/eq.tpr" -deffnm eq -nsteps "${EQ_STEPS:-50000}" "${common[@]}" > eq.txt 2>&1 &&
      "$gmx" -quiet grompp -f "$boxes/$name/prod.mdp" -c eq.gro -t eq.cpt -p "$boxes/$name/start.top" -o prod.tpr -maxwarn 1 > grompp.txt 2>&1) || { say "$name: FAIL: $(cat "$name"/{eq,grompp}.txt 2> /dev/null | tail -c 300 | tr '\n' ' ')"; continue; }
  fi
  [ -e "$tpr" ] || { say "$name: no input"; continue; }
  a=$(run $name "$tpr" i16 1) b=$(run $name "$tpr" bricks 1) c=$(run $name "$tpr" v79 1) d=$(run $name "$tpr" v79 2) e=$(run $name "$tpr" bricks 2) f=$(run $name "$tpr" i16 2)
  run $name "$tpr" auto 1 0 > /dev/null
  say "$(printf '%-11s %5s beads: V78 i16 %7s %7s | V78 bricks %7s %7s | V79 %7s %7s ns/day' "$name" "$(sed -n 2p "$name/v791.gro" 2> /dev/null | tr -d ' ')" "$a" "$f" "$b" "$e" "$c" "$d")" \
      "| auto: $(grep -ohE 'GMX5X_ROUTE .*' "$name/auto1.log" "$name/auto1.txt" 2> /dev/null | head -1 | cut -c1-120)"
  case $name in TINY_2 | ONE_58_RF | W3_POPG_pme) a=$(run $name "$tpr" now 1) b=$(run $name "$tpr" v79 3) c=$(run $name "$tpr" v79 4) d=$(run $name "$tpr" now 2)
    say "$(printf '%-11s V79 with random numbers from the table %7s %7s | made in every coupling launch %7s %7s ns/day' "$name" "$b" "$c" "$a" "$d")" ;; esac
  case $name in *PME | *pme) ;; *) continue ;; esac
  a=$(run $name "$tpr" direct 1) b=$(run $name "$tpr" alla 1) c=$(run $name "$tpr" allb 1) d=$(run $name "$tpr" allb 2) e=$(run $name "$tpr" alla 2) f=$(run $name "$tpr" direct 2)
  say "$(printf '%-11s V79 with the direct sum: own cutoff %7s %7s | all pairs, %s nm %7s %7s | all pairs, %s nm %7s %7s ns/day' "$name" "$a" "$f" "$(cutoff "$name" a)" "$b" "$e" "$(cutoff "$name" b)" "$c" "$d")"
done
say "=== finished $(date -u +%FT%TZ)"
