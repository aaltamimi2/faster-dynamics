#!/usr/bin/env bash
# Long runs of the made-up boxes of orion_v79_held.py on a card: does a loop ever stop, or repeat steps? (ORION)
#
#   orion_v79_held.sh GMX BOXES OUT RUN...       RUN = BOX:LOOP:SEED, for example HELD_15:universal:1 HELD_15:universal:2 PLAIN_15:classic:1
#
# GMX     a gmx with both loops, also for the equilibration (0.5 ns at 5 fs) and grompp
# BOXES   the folder with BOX.tpr, BOX.top and BOX.mdp
# OUT     one folder per run; summary.txt gets one line per run
# All runs go at the same time on one card. After a stop a run goes on from its last checkpoint until its time is up.
# HOURS=1       for each run
# SEARCH=10     universal: a new order of beads and charges every 10 steps or a little later (GMX5X_SEARCH); empty: as planned
# CHARGES=      universal: as planned. Otherwise always with lists of charges (GMX5X_CHARGES=bricks), which this test is about. RC1 stops with them if the charges crowd together (HELD_22)
# NSTLIST=50    the same for V78's loop, as mdrun -nstlist; the other settings of V78 are those of the launcher for ring models: PRUNE=8 EXTRA=0
# PAUSE=1000    every 1,000 steps the card waits for the host, which writes the positions of the ions. V73's faults ended 25 to 45 ms after such pauses (ATLAS), and 1,000 steps take
#               50 to 100 ms. 0: never
set -uo pipefail
[ $# -ge 4 ] || { sed -n '4,16s/^# \{0,1\}//p' "$0"; exit 2; }
gmx=$(realpath "$1") boxes=$(realpath "$2"); mkdir -p "$3"; out=$(realpath "$3"); shift 3
hours=${HOURS:-1} search=${SEARCH-10} nstlist=${NSTLIST:-50} prune=${PRUNE:-8} extra=${EXTRA:-0} pause=${PAUSE:-1000} charges=${CHARGES-bricks}
export CUDA_DISABLE_PTX_JIT=1 GMX_DD_SINGLE_RANK=0 OMP_NUM_THREADS=1 GMX_MAXBACKUP=-1
common=(-ntmpi 1 -ntomp 1 -pin off -nb gpu -bonded cpu -update cpu -pme cpu -notunepme)

equilibrate() { # BOX: once, for all its runs
  local d=$out/$1.eq; [ ! -e "$d/eq.gro" ] || return 0; mkdir -p "$d"
  (cd "$d" && GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_LOOP=universal "$gmx" -quiet mdrun -s "$boxes/$1.tpr" -deffnm eq ${EQ_STEPS:+-nsteps $EQ_STEPS} "${common[@]}" > eq.txt 2>&1) && return 0
  echo "$1: the equilibration failed: $(tail -c 400 "$d/eq.txt" | tr '\n' ' ')" | tee -a "$out/summary.txt"; return 1
}
number() { grep -ohE "$1[0-9]+" "${@:2}" 2> /dev/null | grep -oE '[0-9]+$' | awk '{s += $1} END {printf "%d", s}'; }
one() { # BOX LOOP SEED
  local d=$out/$1.$2.$3 t0=$SECONDS end x=0 stops=0 left from; mkdir -p "$d"; cd "$d" || return
  sed "s/^ld-seed .*/ld-seed = $((71000 + $3))/; s/^nstxout-compressed .*/nstxout-compressed = $pause\ncompressed-x-grps = ION_M/" "$boxes/$1.mdp" > prod.mdp
  "$gmx" -quiet grompp -f prod.mdp -c "../$1.eq/eq.gro" -t "../$1.eq/eq.cpt" -p "$boxes/$1.top" -o prod.tpr -maxwarn 1 > grompp.txt 2>&1 || { echo "$1 $2 $3: grompp failed" >> "$out/summary.txt"; return; }
  if [ "$2" = classic ]; then export GMX5X_PRUNE=$prune GMX5X_SHD_EXTRA_BRICKS=$extra GMX5X_EWALD_TIER=spme; set -- "$@" -nstlist "$nstlist"
  else export GMX5X_EWALD=mesh ${charges:+GMX5X_CHARGES=$charges} ${search:+GMX5X_SEARCH=$search}; fi
  export GMX5X_NATIVE=graph GMX5X_FULL=1 GMX5X_LOOP=$2
  end=$(awk -v h="$hours" -v t=$SECONDS 'BEGIN {printf "%d", t + 3600 * h}')
  for ((part = 1; SECONDS < end && stops < 50; ++part)); do
    left=$(awk -v s=$((end - SECONDS)) 'BEGIN {printf "%.4f", s / 3600 / 0.99}') # mdrun ends at 99 % of -maxh
    from=(); [ ! -e md.cpt ] || from=(-cpi md.cpt) # V78 refuses -cpi without a file
    "$gmx" -quiet mdrun -s prod.tpr -deffnm md "${from[@]}" -cpt 5 -maxh "$left" "${@:4}" "${common[@]}" > "part$part.txt" 2>&1; x=$?
    [ $x != 0 ] || break
    stops=$((stops + 1)); [ ! -e md.log ] || cp -p md.log "stop$stops.log"; [ ! -e md_stop.trr ] || mv md_stop.trr "stop$stops.trr"
    grep -hE 'STOP step=|failure_flags=0x[1-9a-f]|REFUSE|Fatal' "part$part.txt" | sort -u | head -3 | sed "s/^/    /" >> stops.txt
  done
  echo "$1 $2 seed $3: $((SECONDS - t0)) s, $(number 'GMX5X_SUMMARY steps=' part*.txt) steps, $(number 'searches=' md.log) searches, $stops stops, last exit code $x, card_faults=$(number 'card_faults=' md.log)," \
    "$(awk '/^Performance:/ {p = $2} END {print p}' md.log) ns/day | $(cat stops.txt 2> /dev/null | sort | uniq -c | head -3 | tr -s ' \n' ' ')" >> "$out/summary.txt"
}

echo "=== $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2> /dev/null | head -1), $hours h, SEARCH=$search PAUSE=$pause NSTLIST=$nstlist PRUNE=$prune EXTRA=$extra" >> "$out/summary.txt"
ready=()
for run in "$@"; do IFS=: read -r box _ _ <<< "$run"; equilibrate "$box" && ready+=("$run"); done
for run in "${ready[@]}"; do IFS=: read -r box loop seed <<< "$run"; (one "$box" "$loop" "$seed") & done
wait
cat "$out/summary.txt"
