#!/usr/bin/env bash
# pack.sh NAME: the package for a machine with a card, see run_on_card.sh: $SCRATCH/atlas/NAME.tar.gz with its checksum. SCRATCH: /mnt/r/gmx5x-lab/cg_v79_scratch,
# with the run inputs of the stress suite in stress_suite_cases/. V78=FOLDER with old/ (V78's headers and bench_bricks.cu, lab_common.cuh, need.h of its lab) adds a comparison with V78.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); src=$(cd "$here/../../../src/v79" && pwd); S=${SCRATCH:-/mnt/r/gmx5x-lab/cg_v79_scratch}; name=$1
[ -d "$S/atlas" ] || { echo "no $S/atlas"; exit 1; }
T=$(mktemp -d "${TMPDIR:-/tmp}/pack79.XXXXXX"); P=$T/$name; mkdir -p "$P/src" "$P/lab" "$P/tpr"
cp "$src"/atlas_v79_* "$src"/orion_v79_{system,raw,buffer,import,tpr}.hpp "$src"/orion_v79_{state,half}.cuh "$src"/solis_v79_sums.cuh "$P/src/"
cp "$here"/{bench79.cuh,clock79.cuh,forces79.cuh,lists79.cuh,old79.cuh,tpr79.cuh,t_pairs.cu,t_time.cu,k_pairs.cu,cases_*.txt} "$P/lab/"; cp "$here/run_on_card.sh" "$P/run.sh"; chmod +x "$P/run.sh"
[ -z "${V78:-}" ] || { cp -r "$V78/old" "$P/old" && cp "$here/old_time.cu" "$P/old/"; }
grep -o 'tpr=tpr/[^ ]*' "$here/cases_tpr.txt" | sed 's|tpr=tpr/||' | sort -u | while read -r f; do cp "$S"/stress_suite_cases/"${f%%_*}"_*/tpr/"${f#*_}" "$P/tpr/$f"; done
(cd "$P" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
tar -C "$T" -czf "$T/$name.tar.gz" "$name"; cp "$T/$name.tar.gz" "$S/atlas/$name.tar.gz.part"; mv "$S/atlas/$name.tar.gz.part" "$S/atlas/$name.tar.gz"
a=$(sha256sum < "$T/$name.tar.gz"); b=$(sha256sum < "$S/atlas/$name.tar.gz"); [ "$a" = "$b" ] || { echo "copy differs"; exit 1; }
echo "$S/atlas/$name.tar.gz ${a%% *} $(stat -c %s "$S/atlas/$name.tar.gz") bytes, $(wc -l < "$P/SHA256SUMS") files"; rm -r "$T"
