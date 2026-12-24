#!/usr/bin/env bash
# CPU test of thermostat, barostat and removal of centre-of-mass motion against the text of stock GROMACS (made for 2026.4).
# usage: aa_v3_coupling_test.sh GROMACS_SOURCE [runs]
set -euo pipefail
stock=$(realpath "$1"); cd "$(dirname "${BASH_SOURCE[0]}")"; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
python3 -B -I aa_v3_stock_text.py "$stock" "$W/stock"
cuda_on_cpu/build.sh aa_v3_coupling_test.cu "$W/test" -I"$W/stock"
"$W/test" "${2:-200000}"
if WRONG=1 "$W/test" 500 > "$W/wrong"; then echo "FAIL the planted mistakes were not seen"; exit 1; fi
echo "ok   planted mistakes are seen by $(grep -c FAIL "$W/wrong") checks"
