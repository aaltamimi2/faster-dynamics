#!/usr/bin/env bash
# Generate 6 independent velocity-randomized + 20 ns stock-relaxed starts for A and/or B
# (GROMACS-validation.md section 13, common-basin velocity-randomized cohort).
# Uses canonical seeds 317101, 317203, 317309, 317419, 317509, 317621 via src/nova_common.py.
# Refuses execution on local WSL unless --dry-run is passed.
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage: prepare_ab_starts.sh --system <A|B|BOTH> --gmx <GMX_2026.4_BIN> \
  --repo <FD_REPO> --out <OUT_DIR> [--ntomp 8] [--prod-nsteps 5000000] \
  [--seeds "317101 317203 317309 317419 317509 317621"] [--dry-run]
EOF
  exit 2
}

SYSTEM=""
GMX=""
FD_REPO=""
OUT_DIR=""
NTOMP="8"
PROD_NSTEPS="5000000"
SEEDS="317101 317203 317309 317419 317509 317621"
DRY_RUN="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --system) SYSTEM="$2"; shift 2 ;;
    --gmx) GMX="$2"; shift 2 ;;
    --repo) FD_REPO="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --ntomp) NTOMP="$2"; shift 2 ;;
    --prod-nsteps) PROD_NSTEPS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --dry-run) DRY_RUN="1"; shift ;;
    *) usage ;;
  esac
done

[[ -n "$SYSTEM" && -n "$GMX" && -n "$FD_REPO" && -n "$OUT_DIR" ]] || usage

if [[ "$DRY_RUN" != "1" ]] && grep -qi microsoft /proc/version 2>/dev/null; then
  echo "ERROR: Refusing to run 20 ns stock relaxation inside local WSL (use an authorized remote host)." >&2
  exit 1
fi

case "$SYSTEM" in
  A) SYS_LIST=(A) ;;
  B) SYS_LIST=(B) ;;
  BOTH) SYS_LIST=(A B) ;;
  *) usage ;;
esac

# Always clear GMX5X_* variables; start preparation runs on unmodified stock GROMACS 2026.4 ONLY.
unset GMX5X_NATIVE GMX5X_FULL GMX5X_CI GMX5X_CELLS GMX5X_PRUNE GMX5X_EWALD_SPLITJ

MDP_DIR="$FD_REPO/validation/inputs/mdp"

if [[ "$DRY_RUN" != "1" ]]; then
  VER="$("$GMX" --version 2>&1 | head -n 10)"
  if ! grep -q "2026\.4" <<<"$VER"; then
    echo "ERROR: Expected GROMACS 2026.4 binary for start preparation, got: $(head -n 1 <<<"$VER")" >&2
    exit 1
  fi
fi

mkdir -p "$OUT_DIR"

for SYS in "${SYS_LIST[@]}"; do
  if [[ "$SYS" == "A" ]]; then
    BDIR="$FD_REPO/benchmarks/sc_membrane_1x1_cg"
    INIT_GRO="prod_unrestr.gro"
    RELAX_TPL="$MDP_DIR/cg_relax_A_20ns.mdp"
    PROD_TPL="$MDP_DIR/cg_prod_A.mdp"
    XTC_GRP="System"
  else
    BDIR="$FD_REPO/benchmarks/sp2_surf1268_rf"
    INIT_GRO="prod.gro"
    RELAX_TPL="$MDP_DIR/cg_relax_B_20ns.mdp"
    PROD_TPL="$MDP_DIR/cg_prod_B.mdp"
    XTC_GRP="NONWATER"
  fi

  # Verify benchmark SHA256SUMS.txt before staging any start.
  (cd "$BDIR" && sha256sum -c SHA256SUMS.txt >/dev/null)

  for SEED in $SEEDS; do
    read -r GEN_SEED LD_RELAX LD_PROD < <(python3 -B - "$FD_REPO/src" "$SYS" "$SEED" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from nova_common import CANONICAL_SEEDS, derive_seed
sys_id = sys.argv[2]
s = int(sys.argv[3])
assert s in CANONICAL_SEEDS, f"Non-canonical seed {s}"
print(
    derive_seed(s, sys_id, "gen_vel_relax"),
    derive_seed(s, sys_id, "ld_relax"),
    derive_seed(s, sys_id, "ld_prod"),
)
PY
)
    SDIR="$OUT_DIR/$SYS/seed_$SEED"
    if [[ "$DRY_RUN" == "1" ]]; then
      echo "DRY-RUN sys=$SYS seed=$SEED gen_seed=$GEN_SEED ld_relax=$LD_RELAX ld_prod=$LD_PROD prod_nsteps=$PROD_NSTEPS -> $SDIR"
      continue
    fi
    mkdir -p "$SDIR"
    ln -sfn "$(realpath "$BDIR/ff")" "$SDIR/ff"
    [[ -d "$BDIR/surf" ]] && ln -sfn "$(realpath "$BDIR/surf")" "$SDIR/surf"
    cp "$BDIR/system.top" "$SDIR/system.top"
    cp "$BDIR/index.ndx" "$SDIR/index.ndx"
    cp "$BDIR/$INIT_GRO" "$SDIR/source.gro"

    sed -e "s/__GEN_SEED__/$GEN_SEED/g" -e "s/__LD_SEED__/$LD_RELAX/g" "$RELAX_TPL" > "$SDIR/relax.mdp"
    sed -e "s/__NSTEPS__/$PROD_NSTEPS/g" -e "s/__LD_SEED__/$LD_PROD/g" -e "s/__XTC_GRP__/$XTC_GRP/g" "$PROD_TPL" > "$SDIR/prod.mdp"

    (
      cd "$SDIR"
      "$GMX" grompp -f relax.mdp -c source.gro -p system.top -n index.ndx \
        -o relax.tpr -po relax.mdout.mdp -pp relax.processed.top -maxwarn 0
      "$GMX" mdrun -s relax.tpr -deffnm relax -ntmpi 1 -ntomp "$NTOMP" -pin on -nb gpu
      grep -q "Finished mdrun on rank 0" relax.log
      # Branch shared full-precision production TPR from relax.cpt (preserves coords, vels, box, phase).
      "$GMX" grompp -f prod.mdp -c relax.gro -t relax.cpt -p system.top -n index.ndx \
        -o prod.tpr -po prod.mdout.mdp -pp prod.processed.top -maxwarn 0
      "$GMX" dump -s prod.tpr > prod.tpr.dump
      sha256sum source.gro relax.mdp relax.tpr relax.cpt relax.gro prod.mdp prod.tpr > .SHA256SUMS.txt.part
      mv .SHA256SUMS.txt.part SHA256SUMS.txt
    )
    echo "PREPARED sys=$SYS seed=$SEED cohort=common_basin_velocity_randomized -> $SDIR/prod.tpr"
  done
done
