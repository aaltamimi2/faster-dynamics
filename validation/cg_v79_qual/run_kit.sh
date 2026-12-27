#!/bin/bash
# Everything of this folder that needs a card, as one command. OUT/receipts belongs into the release folder of the gate.
#
#   run_kit.sh KIT OUT CARD [census|refusals|taken|crowd|workflow|plumed|control ...]        exit code = number of parts that failed
#
# KIT has the folders states, suite, refuse, taken and crowd (made by equilibrate.sh + harvest.py, suite.py, refusals.py and crowd.py). CARD is a name of gate_spec.json (rtx4080, v100 ...).
# A part that has passed is not repeated, so after a break the same command goes on: workflow box by box, the other parts from their beginning.
# OUT/PART.txt has what a part printed, OUT/PART.before1.txt and so on what its former starts printed: a failure that a second start doesn't show again stays visible.
# Environment: LAUNCHER = command of the release (".../gmx5x_hpc_run.sh"), GMX = its gmx (without ENGINE's settings it is stock), IMAGE_SHA256, PLUMED, PLUMED_KERNEL.
# crowd needs a control: before it, start this script with the same KIT, OUT and CARD and the part `control` in the image of the LAST release, with LAUNCHER, GMX and IMAGE_SHA256 of that image. It has to stop there.
set -uo pipefail
[ $# -ge 3 ] || { sed -n '2,11p' "$0"; exit 2; }
: "${LAUNCHER:?}" "${GMX:?}" "${IMAGE_SHA256:?}"
export GMX5X_REQUIRE_NATIVE=1    # from V79.2 on the launcher hands what the engine refuses to GROMACS's own code. Here it has to stop instead. Only the launcher reads this, not gmx
here=$(dirname "$(readlink -f "$0")"); kit=$(readlink -f "$1"); mkdir -p "$2"; out=$(readlink -f "$2"); card=$3; shift 3
to=$out/receipts; mkdir -p "$to"/{census,refusals,taken,crowd,workflow,plumed}
[ $# -gt 0 ] || set -- census refusals taken crowd workflow plumed
for python in python3 "${GMX5X_ROOT:-/opt/gmx5x}/py39/bin/python3" ""; do "$python" -B -I -c 'import numpy' 2> /dev/null && break; done     # the image has one, but not in its PATH
[ -n "$python" ] || { echo "no python3 with numpy, and none in ${GMX5X_ROOT:-/opt/gmx5x}/py39/bin"; exit 2; }
py() { "$python" -B -I "$here/$1" "${@:2}"; }

part()
{
    local bad=0
    case $1 in
        census)   py census.py --json "$kit"/{refuse,taken,crowd,suite}/*.tpr "$kit"/states/*/run.tpr > "$to/census/kit.json" ;;
        refusals) py refusals.py run "$kit/refuse" "$to/refusals/$card.json" ;;
        taken)    py refusals.py take "$kit/taken" "$to/taken/$card.json" ;;
        control)  py crowd.py control "$kit/crowd" "$out/crowd" ;;
        crowd)    py crowd.py run "$kit/crowd" "$out/crowd" || bad=1
                  py crowd.py check "$kit/crowd" "$out/crowd" "$to/crowd/$card.json" ;;
        workflow) py qualify.py run "$kit/states" "$out/workflow" || bad=1
                  py qualify.py check "$kit/states" "$out/workflow" "$to/workflow/$card.json" ;;
        plumed)   py plumed_kit.py make "$kit/states" "$out/plumed" && py census.py --json "$out"/plumed/*/w0/plumed.dat > "$to/census/plumed.json" || return 1
                  py plumed_kit.py run "$out/plumed" || bad=1
                  py plumed_kit.py check "$out/plumed" --json "$to/plumed/$card.json" ;;
        *)        echo "there is no part $1"; false ;;
    esac && [ $bad = 0 ]                                       # what failed is scored all the same, so that the receipt shows it
}

failed=0
for p; do
    [ -e "$out/$p.ok" ] && { echo "$p passed before"; continue; }
    if [ -e "$out/$p.txt" ]; then
        n=1; while [ -e "$out/$p.before$n.txt" ]; do n=$((n + 1)); done
        mv "$out/$p.txt" "$out/$p.before$n.txt"; echo "$p: start number $((n + 1)), the former one was cut off or failed"
    fi
    echo "$(date +%T) $p"
    if part "$p" > "$out/$p.txt" 2>&1; then
        touch "$out/$p.ok"; echo "$(date +%T) $p passed"
    else
        failed=$((failed + 1)); echo "$(date +%T) $p FAILED, the end of $out/$p.txt:"; tail -n 6 "$out/$p.txt"
    fi
done
exit $failed
