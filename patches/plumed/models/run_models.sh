#!/usr/bin/env bash
# PYTORCH_MODEL without LibTorch in every step: a few seconds on one processor, after "make install".
#   bash run_models.sh PREFIX [MODEL.ptc]     exit 0: the patch is in the library and works. MODEL.ptc: another model with five inputs, such as p2r1's
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); where=$(realpath "${1:?PREFIX}"); more=${2:+$(realpath "$2")}
work=$(mktemp -d "${TMPDIR:-/tmp}/modeltest_XXXXXX"); cd "$work"; echo "work folder: $work"
export PLUMED_KERNEL=$where/lib/libplumedKernel.so PLUMED_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH="$where/lib:/opt/libtorch/lib:${LD_LIBRARY_PATH:-}"
# six beads that wander about: 600 frames, five distances
awk 'BEGIN { srand(5); for (i = 0; i < 18; ++i) x[i] = 9 * rand(); for (f = 0; f < 600; ++f) { print 6; print "90 90 90"; for (i = 0; i < 6; ++i) { for (k = 0; k < 3; ++k) x[3 * i + k] += 0.8 * (rand() - 0.5); printf "X %.4f %.4f %.4f\n", x[3 * i], x[3 * i + 1], x[3 * i + 2] } } }' > path.xyz
bad=0
one() { # one MODEL.ptc plain|torch: which way it has to go
  for i in 1 2 3 4 5; do echo "d$i: DISTANCE ATOMS=1,$((i + 1))"; done > in.dat
  printf 'net: PYTORCH_MODEL FILE=%s ARG=d1,d2,d3,d4,d5\nwall: UPPER_WALLS ARG=net.node-0 AT=0 KAPPA=2 EXP=2\nPRINT ARG=net.*,wall.bias FILE=COLVAR FMT=%%.6g\nDUMPDERIVATIVES ARG=net.node-0 FILE=DERIV FMT=%%.5g\n' "$1" >> in.dat
  for way in 0 1 2; do
    mkdir -p "$way"; (cd "$way" && GMX5X_PLUMED_MODEL=$way "$where/bin/plumed" driver --plumed ../in.dat --ixyz ../path.xyz --length-units A > log 2>&1) || { echo "FAILED: $1 with GMX5X_PLUMED_MODEL=$way"; grep -i -A3 "error\|instead" "$way/log" | head -5; bad=1; return; }
  done
  local want="calculated without LibTorch"; [ "$2" = torch ] && want="calculated by LibTorch in every step"
  grep -q "$want" 1/log || { echo "FAILED: $1 isn't $want. Is the patch in this PLUMED?"; bad=1; return; }
  grep -q "WARNING.*LibTorch" 1/log && { echo "FAILED: $(grep 'WARNING.*LibTorch' 1/log | cut -c1-300)"; bad=1; return; }
  # LibTorch's own rounding (32 bits) allows for a difference in the last digits
  paste <(grep -v '#' 0/COLVAR 0/DERIV -h) <(grep -v '#' 1/COLVAR 1/DERIV -h) | awk -v name="$(basename "$1")" '{ n = NF / 2; for (i = 2; i <= n; ++i) { a = $i; b = $(i + n); d = a > b ? a - b : b - a; s = (a < 0 ? -a : a) + 1e-2; if (d / s > m) m = d / s; ++k; same += a == b } } END { printf "%-22s %d numbers, %.1f %% the same in all printed digits, largest difference %.1e\n", name, k, 100 * same / k, m; exit !(k > 0 && m < 2e-4) }' || { echo "FAILED: $1 differs from LibTorch"; bad=1; }
}
one "$here/formula_in5.ptc" plain; one "$here/mixed_in5.ptc" plain; one "$here/sigmoid_in5.ptc" plain; one "$here/no_branch_in5.ptc" torch
[ -z "$more" ] || one "$more" plain
[ $bad = 0 ] && echo "all models pass" || exit 1
