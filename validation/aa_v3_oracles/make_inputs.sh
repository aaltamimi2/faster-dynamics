#!/usr/bin/env bash
# make_inputs.sh FOLDER : the inputs of suite.py. Only convert-tpr, pdb2gmx and grompp run, no mdrun.
#   GMX=.../bin/gmx GMX_TOP=.../share/top    GROMACS 2025 or later in single precision, and its force fields
#   AA3_DATA    folder with the public systems (reference/, hecbiosim/, charmm_gui/), default .work/aa_v3/shared
#   GMX_D       optional, GROMACS 2021 or later in double precision: adds boxes that aren't rectangular (make_tilted.py; AA3_AQUAPORIN adds the published membrane)
#   AA3_MORE    folder with OPUS's popc/base.tpr and tip4pew/base.tpr, default .work/aa_v3/opus/inputs
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); work=$(realpath "$here/../..")/.work/aa_v3
A=${AA3_DATA:-$work/shared}; M=${AA3_MORE:-$work/opus/inputs}; mkdir -p "$1"; cd "$1"; export OMP_NUM_THREADS=1
for f in dhfr:reference/dhfr/bench mix:reference/mix/bench tip4p:reference/a99/npt_semi opls:reference/opl/one crambin:hecbiosim/crambin_20k gbp:hecbiosim/gbp_70k egfr:hecbiosim/egfr_membrane_465k; do
  "$GMX" -quiet convert-tpr -s "$A/${f#*:}.tpr" -o "${f%%:*}.tpr" -nsteps 5000 > convert.log 2>&1 || { cat convert.log; exit 1; } # half the size of the double precision files
done
cp "$M/popc/base.tpr" popc.tpr; cp "$M/tip4pew/base.tpr" water.tpr; cp "$A/charmm_gui/step7.tpr" porin.tpr; cp "$A/charmm_gui/step6.3.tpr" porin-held.tpr
python3 -B "$here/make_opc.py" "$A/reference/dhfr/bench.tpr" opc "$A/reference/a99"
mv opc/{opc,opc4,bonds,rest,rest-all,rest-com,small}.tpr .
if [ -n "${GMX_D:-}" ]; then
  python3 -B "$here/make_tilted.py" tilted
  for f in $(cd tilted && ls ./*.tpr); do f=$(basename "$f" .tpr); "$GMX" -quiet convert-tpr -s tilted/$f.tpr -o $f.tpr -nsteps 5000 > convert.log 2>&1 || { cat convert.log; exit 1; }; done
fi
sha256sum ./*.tpr > SHA256SUMS; cut -c1-12,65- SHA256SUMS
