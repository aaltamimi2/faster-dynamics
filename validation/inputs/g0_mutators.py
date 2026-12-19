#!/usr/bin/env python3
"""G0 negative-control single-field mutators (GROMACS-validation.md section 10).

Each mutator changes exactly one field of a valid production A or B input so that
stock GROMACS 2026.4 grompp still accepts it, while V71.3 forced native mode
(`GMX5X_NATIVE=graph`) must reject it with `GMX5X_START_REFUSED before init_mdoutf`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import atomic_write_text, sha256_file  # noqa: E402


@dataclass(frozen=True)
class G0Mutant:
    name: str
    kind: str  # "mdp", "gro", "top"
    profile: str  # "A", "B", or "both"
    description: str
    updates: dict[str, str]


MDP_MUTANTS: tuple[G0Mutant, ...] = (
    G0Mutant("bad_dt_15fs", "mdp", "both", "Change dt from 0.02 to 0.015 ps", {"dt": "0.015"}),
    G0Mutant("bad_rvdw_12", "mdp", "both", "Change rvdw from 1.1 to 1.2 nm", {"rvdw": "1.2"}),
    G0Mutant("bad_rcoulomb_12", "mdp", "both", "Change rcoulomb from 1.1 to 1.2 nm", {"rcoulomb": "1.2"}),
    G0Mutant("bad_coulomb_pme", "mdp", "both", "Switch reaction-field to PME", {"coulombtype": "PME", "fourierspacing": "0.12"}),
    G0Mutant("bad_dispcorr", "mdp", "both", "Enable DispCorr = EnerPres", {"DispCorr": "EnerPres"}),
    G0Mutant("bad_tcoupl_berendsen", "mdp", "both", "Change thermostat to Berendsen", {"tcoupl": "Berendsen"}),
    G0Mutant("bad_pcoupl_pr", "mdp", "both", "Change barostat to Parrinello-Rahman", {"pcoupl": "Parrinello-Rahman"}),
    G0Mutant("bad_nve_uncoupled", "mdp", "both", "Disable tcoupl and pcoupl (NVE)", {"tcoupl": "no", "pcoupl": "no"}),
    G0Mutant("bad_nstxout_nonzero", "mdp", "both", "Enable uncompressed TRR output", {"nstxout": "1000"}),
    G0Mutant("bad_nstvout_nonzero", "mdp", "both", "Enable TRR velocity output", {"nstvout": "1000"}),
    G0Mutant("bad_nstfout_nonzero", "mdp", "both", "Enable TRR force output", {"nstfout": "1000"}),
    G0Mutant("bad_xtc_stride", "mdp", "B", "Change nstxout-compressed from 10000 to 5000", {"nstxout-compressed": "5000"}),
    G0Mutant("bad_xtc_stride_A", "mdp", "A", "Change nstxout-compressed from 25000 to 10000", {"nstxout-compressed": "10000"}),
    G0Mutant("bad_edr_stride", "mdp", "B", "Change nstenergy from 25000 to 5000", {"nstenergy": "5000"}),
    G0Mutant("bad_nstlist", "mdp", "B", "Change nstlist from 50 to 40", {"nstlist": "40"}),
    G0Mutant("bad_nstcalcenergy", "mdp", "B", "Change nstcalcenergy from 1000 to 500", {"nstcalcenergy": "500"}),
    G0Mutant("bad_pull_on", "mdp", "both", "Enable pull code", {"pull": "yes", "pull-ncoords": "1", "pull-ngroups": "1", "pull-group1-name": "System", "pull-coord1-type": "umbrella", "pull-coord1-geometry": "direction-periodic", "pull-coord1-groups": "0 1", "pull-coord1-origin": "0 0 0", "pull-coord1-vec": "0 0 1", "pull-coord1-start": "yes", "pull-coord1-k": "10"}),
    G0Mutant("bad_fep_on", "mdp", "both", "Enable free-energy perturbation", {"free-energy": "yes", "init-lambda": "0.0", "delta-lambda": "0.0"}),
    G0Mutant("bad_constraints_all", "mdp", "B", "Enable constraints = all-bonds on isotropic B-like", {"constraints": "all-bonds"}),
    G0Mutant("bad_lincs_order_A", "mdp", "A", "Change lincs-order from 8 to 4 on A", {"lincs-order": "4"}),
)


def _norm_mdp_key(key: str) -> str:
    return key.strip().lower().replace("_", "-")


def mutate_mdp_text(base_text: str, updates: dict[str, str], label: str) -> str:
    """Replace or append MDP keys case/underscore-insensitively while preserving other lines."""
    norm_updates = {_norm_mdp_key(k): (k, v) for k, v in updates.items()}
    seen: set[str] = set()
    out_lines = [f"; G0 negative-control mutant: {label}"]
    for line in base_text.splitlines():
        m = re.match(r"^(\s*)([A-Za-z0-9_-]+)(\s*=\s*)(.*)$", line)
        if m:
            nk = _norm_mdp_key(m.group(2))
            if nk in norm_updates:
                orig_k, val = norm_updates[nk]
                out_lines.append(f"{orig_k:<24s} = {val}")
                seen.add(nk)
                continue
        out_lines.append(line)
    for nk, (orig_k, val) in norm_updates.items():
        if nk not in seen:
            out_lines.append(f"{orig_k:<24s} = {val}")
    return "\n".join(out_lines) + "\n"


def tilt_gro_box_text(base_text: str, tilt_xy_nm: float = 0.50) -> str:
    """Convert an orthorhombic GRO box line to a valid triclinic 9-component box line."""
    lines = base_text.splitlines()
    if len(lines) < 3:
        raise ValueError("Invalid GRO text")
    box_vals = [float(x) for x in lines[-1].split()]
    if len(box_vals) < 3:
        raise ValueError(f"Expected >= 3 box components, got {box_vals}")
    v1x, v2y, v3z = box_vals[0], box_vals[1], box_vals[2]
    lines[0] = f"{lines[0]} [G0 triclinic tilt_xy={tilt_xy_nm}]"
    lines[-1] = f"{v1x:10.5f}{v2y:10.5f}{v3z:10.5f}{0.0:10.5f}{0.0:10.5f}{tilt_xy_nm:10.5f}{0.0:10.5f}{0.0:10.5f}{0.0:10.5f}"
    return "\n".join(lines) + "\n"


def build_balanced_charged_w_itp(charge_e: float = 0.1) -> str:
    """Create a net-neutral 2-bead molecule with +q/-q for G0 nonzero-charge refusal test."""
    if charge_e == 0.0:
        raise ValueError("charge_e must be nonzero")
    return (
        f"; G0 negative-control: net-neutral +/-{charge_e} e test pair\n"
        "[ moleculetype ]\n"
        "G0_QPAIR  1\n\n"
        "[ atoms ]\n"
        f"  1  W  1  G0Q  WP  1  {charge_e:+.3f}  72.000\n"
        f"  2  W  1  G0Q  WN  2  {-charge_e:+.3f}  72.000\n"
    )


def build_seventeen_lj_types_itp(
    types: tuple[str, ...] = (
        "P6", "P5", "P4", "P3", "P2", "P1",
        "N6", "N5", "N4", "N3", "N2", "N1",
        "C6", "C5", "C4", "C3", "C2",
    ),
) -> str:
    """Create a 17-bead molecule spanning 17 distinct Martini LJ atomtypes (exceeds kMaxLjTypes=16)."""
    if len(types) < 17:
        raise ValueError("Need at least 17 distinct LJ types")
    if len(set(types)) < 17:
        raise ValueError("Types must be distinct")
    lines = [
        "; G0 negative-control: 17 distinct neutral LJ types (exceeds V71.3 limit of 16)",
        "[ moleculetype ]",
        "G0_LJ17  1",
        "",
        "[ atoms ]",
    ]
    for i, t in enumerate(types, start=1):
        lines.append(f"  {i:2d}  {t:<4s}  1  G17  B{i:02d}  {i:2d}  0.000  72.000")
    return "\n".join(lines) + "\n"


def materialize_mdp_mutants(base_mdp: Path, profile: str, out_dir: Path) -> list[dict[str, Any]]:
    base_text = base_mdp.read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for m in MDP_MUTANTS:
        if m.profile not in ("both", profile):
            continue
        dst = out_dir / f"{m.name}.mdp"
        mutated = mutate_mdp_text(base_text, m.updates, m.name)
        atomic_write_text(dst, mutated)
        records.append({
            "name": m.name,
            "profile": profile,
            "description": m.description,
            "updates": m.updates,
            "path": str(dst),
            "sha256": sha256_file(dst),
        })
    return records
