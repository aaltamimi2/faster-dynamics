#!/usr/bin/env python3
"""Deterministic offline builder & remote prep recipe for WAT (10,000 rigid TIP3P = 30,000 atoms).

Implements GROMACS-validation.md section 15:
  - 10,000 rigid three-site TIP3P molecules in amber99sb-ildn.ff (no ions).
  - 3 independent starts using the first 3 canonical seeds (317101, 317203, 317309).
  - Exact TIP3P geometry: r_OH = 0.09572 nm, angle_HOH = 104.52 deg.
  - Emits init.gro, system.top, rendered MDPs (em, heat 0.2 ns NVT 1 fs, NPT 5 ns 2 fs,
    NVE 10 ns 2 fs, NVE 1 ns 1 fs), and a remote run_wat_prep.sh recipe.

Stock GROMACS 2026.4 control + G0 forced-native refusal only (RF engine cannot enter NVE).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
INPUTS_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(INPUTS_DIR) not in sys.path:
    sys.path.insert(0, str(INPUTS_DIR))

from build_cg_fixtures import _random_rotation_matrix, _wrap_gro_coords, _write_gro, render_mdp  # noqa: E402
from nova_common import (  # noqa: E402
    REF_WATER_DENSITY_KG_M3,
    WAT_SEEDS,
    atomic_write_text,
    box_length_for_density_nm,
    density_kg_m3,
    derive_seed,
    sha256_file,
    write_json,
)

MDP_DIR = INPUTS_DIR / "mdp"

# Exact rigid TIP3P geometry matching amber99sb-ildn.ff/tip3p.itp
TIP3P_R_OH_NM = 0.09572
TIP3P_ANGLE_DEG = 104.52
# amber99sb-ildn.ff atom masses: OW=16.000, HW=1.008 -> 18.016 Da (nominal 18.0154 Da)
TIP3P_MASS_AMBER_DA = 16.000 + 2.0 * 1.008
TIP3P_N_MOL_DEFAULT = 10000
TIP3P_INIT_SCALE = 1.06
TIP3P_CHARGE_OW = -0.834
TIP3P_CHARGE_HW = 0.417


def tip3p_template_nm() -> np.ndarray:
    """Three-site TIP3P template [OW, HW1, HW2] in nm, oxygen at origin."""
    half = math.radians(TIP3P_ANGLE_DEG / 2.0)
    dx = TIP3P_R_OH_NM * math.sin(half)
    dy = TIP3P_R_OH_NM * math.cos(half)
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [dx, dy, 0.0],
            [-dx, dy, 0.0],
        ],
        dtype=np.float64,
    )


def build_wat_start(
    seed: int,
    out_dir: Path,
    n_mol: int = TIP3P_N_MOL_DEFAULT,
    allow_noncanonical: bool = False,
) -> dict[str, Any]:
    if not allow_noncanonical and seed not in WAT_SEEDS:
        raise ValueError(f"WAT seed {seed} not in {list(WAT_SEEDS)}")
    if n_mol <= 0:
        raise ValueError(f"n_mol must be positive, got {n_mol}")
    pack_seed = derive_seed(seed, "WAT", "pack")
    rng = np.random.default_rng(pack_seed)
    total_mass = n_mol * TIP3P_MASS_AMBER_DA
    l_ref = box_length_for_density_nm(total_mass, REF_WATER_DENSITY_KG_M3)
    box_l = round(TIP3P_INIT_SCALE * l_ref, 5)

    n_side = int(math.ceil(n_mol ** (1.0 / 3.0)))
    a = box_l / n_side
    # Keep OW-OW >= 0.28 nm after jitter and rounding; jitter <= 0.08 * a.
    jitter_amp = min(0.08 * a, max(0.0, 0.5 * (a - 0.28 - 0.004)))
    lin = (np.arange(n_side, dtype=np.float64) + 0.5) * a
    gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
    centers = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    if n_mol < len(centers):
        sel = rng.choice(len(centers), size=n_mol, replace=False)
        sel.sort()
        centers = centers[sel]
    if jitter_amp > 0:
        centers += rng.uniform(-jitter_amp, jitter_amp, size=centers.shape)

    tpl = tip3p_template_nm()
    natoms = 3 * n_mol
    coords = np.empty((natoms, 3), dtype=np.float64)
    for i in range(n_mol):
        rot = _random_rotation_matrix(rng)
        coords[3 * i : 3 * i + 3] = centers[i] + tpl @ rot.T
    coords = _wrap_gro_coords(coords, box_l)

    ow = coords[0::3]
    if n_mol >= 2:
        tree = cKDTree(ow, boxsize=box_l)
        d_nn, _ = tree.query(ow, k=2)
        min_ow_ow = float(d_nn[:, 1].min())
        if min_ow_ow < 0.24:
            raise RuntimeError(f"WAT OW-OW clash: {min_ow_ow:.4f} nm")
    else:
        min_ow_ow = float("inf")

    resnrs = np.repeat(np.arange(1, n_mol + 1, dtype=np.int64), 3)
    resnames = ["SOL"] * natoms
    atomnames = ["OW", "HW1", "HW2"] * n_mol
    out_dir.mkdir(parents=True, exist_ok=True)
    gro_path = out_dir / "init.gro"
    _write_gro(gro_path, f"WAT {n_mol} TIP3P seed={seed} pack_seed={pack_seed}", resnrs, resnames, atomnames, coords, box_l)

    top_text = (
        f"; WAT — {n_mol} rigid TIP3P molecules ({natoms} atoms, amber99sb-ildn.ff, seed={seed})\n"
        "; Verify charges (-0.834/+0.417), SETTLE, LJ, and zero ions via gmx dump -s on 2026.4.\n"
        '#include "amber99sb-ildn.ff/forcefield.itp"\n'
        '#include "amber99sb-ildn.ff/tip3p.itp"\n\n'
        "[ system ]\n"
        f"WAT {n_mol} rigid TIP3P in amber99sb-ildn\n\n"
        "[ molecules ]\n"
        f"SOL {n_mol}\n"
    )
    atomic_write_text(out_dir / "system.top", top_text)

    derived = {
        role: derive_seed(seed, "WAT", role)
        for role in ("pack", "gen_vel_heat", "ld_heat", "ld_npt", "ld_nve_2fs", "ld_nve_1fs")
    }
    if (MDP_DIR / "wat_em.mdp").is_file():
        mdp_out = out_dir / "mdp"
        mdp_out.mkdir(exist_ok=True)
        render_mdp(MDP_DIR / "wat_em.mdp", mdp_out / "em.mdp", {})
        render_mdp(
            MDP_DIR / "wat_nvt_heat_200ps.mdp",
            mdp_out / "heat.mdp",
            {"GEN_SEED": derived["gen_vel_heat"], "LD_SEED": derived["ld_heat"]},
        )
        render_mdp(MDP_DIR / "wat_npt_5ns.mdp", mdp_out / "npt.mdp", {"LD_SEED": derived["ld_npt"]})
        render_mdp(MDP_DIR / "wat_nve_10ns_2fs.mdp", mdp_out / "nve_2fs.mdp", {})
        render_mdp(MDP_DIR / "wat_nve_1ns_1fs.mdp", mdp_out / "nve_1fs.mdp", {})

    recipe = f"""#!/usr/bin/env bash
# Remote stock GROMACS 2026.4 preparation & production sequence for WAT seed={seed} (section 15).
set -euo pipefail
GMX="${{1:?Usage: $0 <GMX_2026.4_BIN> [NTOMP=8]}}"
NTOMP="${{2:-8}}"
DIR="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
cd "$DIR"

# Ensure GMX5X_* variables are unset; WAT is a stock control only.
unset GMX5X_NATIVE GMX5X_FULL GMX5X_CI GMX5X_CELLS GMX5X_PRUNE

"$GMX" grompp -f mdp/em.mdp -c init.gro -p system.top -o em.tpr -po em.mdout.mdp -maxwarn 0
"$GMX" mdrun -s em.tpr -deffnm em -ntmpi 1 -ntomp "$NTOMP" -pin on

"$GMX" grompp -f mdp/heat.mdp -c em.gro -p system.top -o heat.tpr -po heat.mdout.mdp -maxwarn 0
"$GMX" mdrun -s heat.tpr -deffnm heat -ntmpi 1 -ntomp "$NTOMP" -pin on -nb gpu

"$GMX" grompp -f mdp/npt.mdp -c heat.gro -t heat.cpt -p system.top -o npt.tpr -po npt.mdout.mdp -maxwarn 0
"$GMX" dump -s npt.tpr > npt.tpr.dump
# Branch both NVE arms (2 fs 10 ns and 1 fs 1 ns) from the exact same equilibrated NPT checkpoint/state
# AFTER running NPT and removing COM momentum once (use gmx traj/python or 1-step COM-zero check).
echo "WAT prep TPRs ready; run npt.tpr with tuned S, then generate nve_2fs.tpr and nve_1fs.tpr from npt.cpt."
"""
    atomic_write_text(out_dir / "run_wat_prep.sh", recipe)
    (out_dir / "run_wat_prep.sh").chmod(0o755)

    meta = {
        "schema": "nova.fixture_build.1",
        "fixture_id": "WAT",
        "base_seed": seed,
        "pack_seed": pack_seed,
        "n_molecules": n_mol,
        "natoms": natoms,
        "forcefield": "amber99sb-ildn.ff",
        "water_model": "TIP3P (rigid, SETTLE)",
        "dof_nominal": 6 * n_mol,  # 60,000 for 10,000 rigid TIP3P (before -3 COM removal; verify in TPR/log)
        "total_mass_amber_da": round(total_mass, 4),
        "total_charge_e": round(n_mol * (TIP3P_CHARGE_OW + 2.0 * TIP3P_CHARGE_HW), 12),
        "box_l_ref_nm": round(l_ref, 5),
        "box_l_nm": box_l,
        "init_density_kg_m3": round(density_kg_m3(total_mass, box_l ** 3), 6),
        "verified_min_ow_ow_nm": round(min_ow_ow, 6) if math.isfinite(min_ow_ow) else None,
        "gro_sha256": sha256_file(gro_path),
        "top_sha256": sha256_file(out_dir / "system.top"),
        "derived_seeds": derived,
    }
    write_json(out_dir / "fixture_meta.json", meta)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(WAT_SEEDS))
    ap.add_argument("--n-mol", type=int, default=TIP3P_N_MOL_DEFAULT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-noncanonical-seed", action="store_true")
    args = ap.parse_args()
    out = []
    for s in args.seeds:
        m = build_wat_start(s, args.out / "WAT" / f"seed_{s}", n_mol=args.n_mol, allow_noncanonical=args.allow_noncanonical_seed)
        out.append(m)
        print(f"BUILT WAT seed={s} N={m['natoms']} L={m['box_l_nm']} nm min_OW_OW={m['verified_min_ow_ow_nm']}")
    write_json(args.out / "WAT" / "build_summary.json", {"count": len(out), "builds": out})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
