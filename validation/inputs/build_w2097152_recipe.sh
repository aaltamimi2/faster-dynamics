#!/usr/bin/env bash
# Build W2097152 (2,097,152 Martini W beads) by 2x2x2 replication of an
# equilibrated cubic W262144 parent, then re-randomize velocities and
# re-equilibrate on latest stable stock GROMACS 2026.4 (section 07).
# Run ONLY on a remote GPU host with ample scratch (NEVER locally).
set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <GMX_2026.4_BIN> <W262144_EQ_GRO> <FF_DIR> <MDP_DIR> <OUT_DIR> [BASE_SEED=317101] [NTOMP=8]" >&2
  exit 2
fi

GMX="$1"
PARENT_GRO="$2"
FF_DIR="$3"
MDP_DIR="$4"
OUT_DIR="$5"
BASE_SEED="${6:-317101}"
NTOMP="${7:-8}"

mkdir -p "$OUT_DIR"
ln -sfn "$(realpath "$FF_DIR")" "$OUT_DIR/ff"

# Derive deterministic 31-bit seeds via src/nova_common.py (matches freeze_manifest.json).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
read -r GEN_SEED LD_EQ1 LD_EQ2 LD_EQ3 < <(python3 -B - "$REPO_ROOT/src" "$BASE_SEED" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from nova_common import derive_seed
s = int(sys.argv[2])
print(
    derive_seed(s, "W2097152", "gen_vel_eq"),
    derive_seed(s, "W2097152", "ld_eq1"),
    derive_seed(s, "W2097152", "ld_eq2"),
    derive_seed(s, "W2097152", "ld_eq3"),
)
PY
)

# Confirm parent is cubic and exactly 262,144 beads.
python3 -B - "$PARENT_GRO" <<'PY'
import sys
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
n = int(lines[1].strip())
assert n == 262144, f"Expected 262144 beads in parent, got {n}"
box = [float(x) for x in lines[2 + n].split()]
assert len(box) == 3, f"Expected orthorhombic parent box, got {box}"
assert max(box) - min(box) < 1e-4, f"Expected cubic W262144 parent, got {box}"
print(f"Parent verified: N={n}, L={box[0]:.5f} nm")
PY

"$GMX" --version | head -n 5 > "$OUT_DIR/gmx_version.txt"
sha256sum "$PARENT_GRO" > "$OUT_DIR/parent.sha256"

# 2x2x2 replication (262,144 * 8 = 2,097,152 beads).
"$GMX" genconf -f "$PARENT_GRO" -o "$OUT_DIR/replicated.gro" -nbox 2 2 2 -renumber

cat > "$OUT_DIR/system.top" <<'EOF'
; W2097152 — 2x2x2 replicated from equilibrated cubic W262144 parent
#include "ff/martini_v3.0.0.itp"
#include "ff/martini_v3.0.0_solvents_v1.itp"

[ system ]
W2097152 pure Martini 3 water

[ molecules ]
W 2097152
EOF

render_mdp() {
  local tpl="$1" dst="$2" gs="$3" ls="$4"
  sed -e "s/__GEN_SEED__/$gs/g" -e "s/__LD_SEED__/$ls/g" -e "s/__XTC_GRP__/System/g" "$tpl" > "$dst"
}

render_mdp "$MDP_DIR/cg_eq1_nvt_5fs.mdp" "$OUT_DIR/eq1.mdp" "$GEN_SEED" "$LD_EQ1"
render_mdp "$MDP_DIR/cg_eq2_npt_10fs.mdp" "$OUT_DIR/eq2.mdp" "$GEN_SEED" "$LD_EQ2"
render_mdp "$MDP_DIR/cg_eq3_npt_20fs.mdp" "$OUT_DIR/eq3.mdp" "$GEN_SEED" "$LD_EQ3"

# Re-randomize velocities and relax on stock GROMACS (clear any GMX5X_* variables).
env -u GMX5X_NATIVE "$GMX" grompp -f "$OUT_DIR/eq1.mdp" -c "$OUT_DIR/replicated.gro" -p "$OUT_DIR/system.top" -o "$OUT_DIR/eq1.tpr" -po "$OUT_DIR/eq1.mdout.mdp" -maxwarn 0
env -u GMX5X_NATIVE "$GMX" mdrun -s "$OUT_DIR/eq1.tpr" -deffnm "$OUT_DIR/eq1" -ntmpi 1 -ntomp "$NTOMP" -pin on -nb gpu

env -u GMX5X_NATIVE "$GMX" grompp -f "$OUT_DIR/eq2.mdp" -c "$OUT_DIR/eq1.gro" -t "$OUT_DIR/eq1.cpt" -p "$OUT_DIR/system.top" -o "$OUT_DIR/eq2.tpr" -po "$OUT_DIR/eq2.mdout.mdp" -maxwarn 0
env -u GMX5X_NATIVE "$GMX" mdrun -s "$OUT_DIR/eq2.tpr" -deffnm "$OUT_DIR/eq2" -ntmpi 1 -ntomp "$NTOMP" -pin on -nb gpu

env -u GMX5X_NATIVE "$GMX" grompp -f "$OUT_DIR/eq3.mdp" -c "$OUT_DIR/eq2.gro" -t "$OUT_DIR/eq2.cpt" -p "$OUT_DIR/system.top" -o "$OUT_DIR/eq3.tpr" -po "$OUT_DIR/eq3.mdout.mdp" -maxwarn 0
env -u GMX5X_NATIVE "$GMX" mdrun -s "$OUT_DIR/eq3.tpr" -deffnm "$OUT_DIR/eq3" -ntmpi 1 -ntomp "$NTOMP" -pin on -nb gpu

sha256sum "$OUT_DIR/replicated.gro" "$OUT_DIR/eq3.gro" "$OUT_DIR/eq3.cpt" "$OUT_DIR/system.top" > "$OUT_DIR/SHA256SUMS.txt"
echo "W2097152 prep complete in $OUT_DIR"
