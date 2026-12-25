#!/usr/bin/env bash
# Equilibrates the CG-V79 test boxes with stock GROMACS on one NVIDIA GPU. In the package this file is called run.sh.
#
#   ./run.sh                  all boxes. Can be started again at any time: finished stages are kept, a broken one goes on from its checkpoint.
#   ./run.sh SLAB_1 VES_1     only these boxes
#
# Needs: Linux x86-64, NVIDIA driver 535 or later, 4 CPU cores, 3 GB of disk. GROMACS and its libraries are in this folder.
# Result: results.tar.gz and results.tar.gz.sha256, also if a box failed. Exit code = number of boxes that did not finish.
# Settings: JOBS = boxes at the same time, LIMIT = minutes after which running stages stop cleanly and no new one starts (default 60),
#           GMX = another gmx (2026 or later), TEST=1 = the whole script on the CPU with zero steps.
set -u -o pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 99
for v in ${!GMX_@} ${!GMX5X_@}; do unset "$v"; done
export GMX_MAXBACKUP=-1 GMX=${GMX:-$PWD/gmx/gmx} LIMIT=${LIMIT:-60} START=$(date +%s)
boxes=("$@")
[ $# -gt 0 ] || boxes=($(cat boxes/ORDER))

cores=$(nproc)                                                    # a rented machine often shows more cores than it grants
if read -r quota period 2>/dev/null < /sys/fs/cgroup/cpu.max && [ "$quota" != max ] && [ $((quota / period)) -gt 0 ] && [ $((quota / period)) -lt "$cores" ]; then cores=$((quota / period)); fi
if [ "${TEST:-0}" = 1 ]; then
    JOBS=1 THREADS=2 HOW="-nb cpu -nsteps 0"
else
    JOBS=${JOBS:-$((cores >= 18 ? 3 : cores >= 8 ? 2 : 1))}
    THREADS=$((cores / JOBS > 8 ? 8 : cores / JOBS > 0 ? cores / JOBS : 1)) HOW="-nb gpu"
    nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv,noheader || { echo "no NVIDIA GPU here"; exit 99; }
fi
export THREADS HOW TEST=${TEST:-0}
sha256sum -c --quiet MANIFEST.sha256 || { echo "the package is damaged, copy it again"; exit 99; }
"$GMX" --version > version.txt 2>&1 || { echo "gmx does not start:"; tail -5 version.txt; exit 99; }
echo "$(date +%T) $(grep -m1 'GROMACS version' version.txt | tr -s ' '), $cores cores, $JOBS boxes at a time with $THREADS threads, ${#boxes[@]} boxes, limit $LIMIT min"

box() {
    local b=$1 d=boxes/$1 before=start stage left from ref=() code
    [ -d "$d" ] || { echo "$b: there is no such box"; return 1; }
    [ -e "$d/ref.g96" ] && ref=(-r "$d/ref.g96")
    for stage in nvt press relax run; do
        if [ ! -e "$d/$stage.ok" ]; then
            left=$((LIMIT * 60 + START - $(date +%s)))
            [ "$left" -gt 60 ] || { echo "$(date +%T) $b: no time left for $stage"; return 1; }
            if [ -s "$d/$stage.tpr" ] && [ -s "$d/$stage.cpt" ]; then
                from=(-cpi "$d/$stage.cpt") code=0
            else
                from=(-c "$d/$before.g96")
                [ -s "$d/$before.cpt" ] && from+=(-t "$d/$before.cpt")
                "$GMX" -quiet grompp -f "$d/$stage.mdp" -p "$d/topol.top" "${from[@]}" "${ref[@]}" -o "$d/$stage.tpr" -po "$d/$stage.out.mdp" > "$d/$stage.txt" 2>&1
                code=$? from=()
            fi
            [ $code = 0 ] && { "$GMX" -quiet mdrun -s "$d/$stage.tpr" -deffnm "$d/$stage" -c "$d/$stage.g96" "${from[@]}" -ntmpi 1 -ntomp "$THREADS" -pin off $HOW -maxh "$(awk "BEGIN{print $left / 3600}")" >> "$d/$stage.txt" 2>&1; code=$?; }
            [ $code = 0 ] || { echo "$(date +%T) $b: $stage FAILED with exit code $code, from $d/$stage.txt:"; { grep -A4 -E '^(ERROR|WARNING) [0-9]|^(Fatal|System|Internal) |^Assertion|LINCS WARNING' "$d/$stage.txt" || tail -8 "$d/$stage.txt"; } | grep -v -i seed | head -16; return 1; }
            [ "$TEST" = 1 ] && cp "$d/$before.g96" "$d/$stage.g96"      # a run of zero steps leaves no final structure
            [ -s "$d/$stage.g96" ] || { echo "$(date +%T) $b: $stage stopped at the time limit, its checkpoint is kept"; return 1; }
            touch "$d/$stage.ok"
            echo "$(date +%T) $b $stage done, $(awk '/^Performance:/{print $2}' "$d/$stage.log") ns/day"
        fi
        before=$stage
    done
}
export -f box
printf '%s\n' "${boxes[@]}" | xargs -P "$JOBS" -I{} bash -c 'box {}'

bad=0
for b in "${boxes[@]}"; do [ -e "boxes/$b/run.ok" ] || { bad=$((bad + 1)); echo "NOT FINISHED: $b"; }; done
find boxes version.txt \( -name '*.log' -o -name '*.edr' -o -name '*.txt' -o -name '*.xtc' -o -name '*.ok' -o -name 'run.tpr' -o -name 'run.cpt' -o -name 'run.g96' \) -print0 | tar --null -czf results.tar.gz -T - && sha256sum results.tar.gz > results.tar.gz.sha256
echo "$(date +%T) FINISHED: $((${#boxes[@]} - bad)) of ${#boxes[@]} boxes, $((($(date +%s) - START + 30) / 60)) min, $(ls -sh results.tar.gz)"
exit $bad
