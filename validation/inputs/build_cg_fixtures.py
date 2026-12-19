#!/usr/bin/env python3
"""Deterministic offline builder for Martini 3 CG validation fixtures (W ladder, M, Y).

Implements GROMACS-validation.md sections 05, 06, 07, and 13:
  - W ladder: W8192, W16384, W32767, W32768, W32769, W65536, W131071, W131072,
    W131073, W262144, W1048576 (plus 2x2x2 replication of W262144 -> W2097152).
  - M: 1,024 DMSO (SC6-TP6, 90 Da/mol) + 30,720 W (72 Da/bead) = 32,768 beads, 1.10x box.
  - Y: 256 Y8 (8 beads, 576 Da/mol) + 47,104 W (72 Da/bead) = 49,152 beads, 1.10x box.

Never generates TPRs with local legacy gmx_mpi; preprocess on remote host with GROMACS 2026.4.
Keep local dry-runs small (<= 10 MB under .work/pub/test/).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    CANONICAL_SEEDS,
    MARTINI_CORE_ITP_SHA256,
    MARTINI_MASSES_DA,
    MARTINI_SOLVENTS_ITP_SHA256,
    REF_WATER_DENSITY_KG_M3,
    atomic_write_text,
    box_length_for_density_nm,
    build_seed_table,
    density_kg_m3,
    derive_seed,
    sha256_file,
    write_json,
)

INPUTS_DIR = Path(__file__).resolve().parent
Y8_ITP_PATH = INPUTS_DIR / "ff" / "Y8.itp"

W_LADDER_COUNTS: tuple[int, ...] = (
    8192,
    16384,
    32767,
    32768,
    32769,
    65536,
    131071,
    131072,
    131073,
    262144,
    1048576,
)
W_LADDER_IDS: tuple[str, ...] = tuple(f"W{n}" for n in W_LADDER_COUNTS)

DMSO_MASS_DA = MARTINI_MASSES_DA["SC6"] + MARTINI_MASSES_DA["TP6"]  # 54 + 36 = 90 Da
DMSO_BOND_NM = 0.300
Y8_MASS_DA = 8.0 * 72.0  # 576 Da
Y8_ATOM_SPECS: tuple[tuple[str, str, float], ...] = (
    ("P01", "P1", 72.0),
    ("P02", "P1", 72.0),
    ("C03", "C2", 72.0),
    ("C04", "C1", 72.0),
    ("C05", "C1", 72.0),
    ("C06", "C1", 72.0),
    ("C07", "C1", 72.0),
    ("C08", "C1", 72.0),
)
Y8_BONDS: tuple[tuple[int, int, float, float], ...] = (
    (1, 2, 0.470, 2500.0),
    (2, 3, 0.470, 2500.0),
    (3, 4, 0.470, 2500.0),
    (4, 5, 0.470, 2500.0),
    (3, 6, 0.470, 2500.0),
    (6, 7, 0.470, 2500.0),
    (7, 8, 0.470, 2500.0),
)
Y8_ANGLES: tuple[tuple[int, int, int, float, float], ...] = (
    (2, 3, 4, 120.0, 25.0),
    (2, 3, 6, 120.0, 25.0),
    (4, 3, 6, 120.0, 25.0),
    (1, 2, 3, 160.0, 25.0),
    (3, 4, 5, 160.0, 25.0),
    (3, 6, 7, 160.0, 25.0),
    (6, 7, 8, 160.0, 25.0),
)


@dataclass(frozen=True)
class MixedSpec:
    fixture_id: str
    molname: str
    resname: str
    n_solute: int
    n_water: int
    beads_per_solute: int
    box_scale: float
    xtc_group: str


M_SPEC = MixedSpec("M", "DMSO", "DMS", 1024, 30720, 2, 1.10, "System")
Y_SPEC = MixedSpec("Y", "Y8", "Y8", 256, 47104, 8, 1.10, "Y8")


def _wrap_gro_coords(coords: np.ndarray, box_l: float) -> np.ndarray:
    """Round coordinates to GRO 0.001 nm precision and wrap strictly inside [0, box_l)."""
    wrapped = np.mod(coords, box_l)
    rounded = np.round(wrapped, 3)
    # Guard against rounding up to or past box_l (breaks cKDTree boxsize and periodic seams).
    rounded = np.where(rounded >= box_l - 1e-6, 0.0, rounded)
    rounded = np.where(rounded == -0.0, 0.0, rounded)
    return rounded


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    """Uniform random proper rotation in SO(3) via Shoemake quaternion method."""
    u1, u2, u3 = rng.random(3)
    s1 = math.sqrt(1.0 - u1)
    s2 = math.sqrt(u1)
    t1 = 2.0 * math.pi * u2
    t2 = 2.0 * math.pi * u3
    w = s2 * math.cos(t2)
    x = s1 * math.sin(t1)
    y = s1 * math.cos(t1)
    z = s2 * math.sin(t2)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def dmso_template_nm() -> np.ndarray:
    """Two-bead DMSO template (S1=SC6, O2=TP6) centered at origin with b0=0.300 nm."""
    return np.array([[-0.150, 0.0, 0.0], [0.150, 0.0, 0.0]], dtype=np.float64)


def y8_template_nm() -> np.ndarray:
    """Eight-bead Y8 template matching exact 0.470 nm bonds and 120/160 deg angles."""
    b = 0.470

    def unit(deg: float) -> np.ndarray:
        r = math.radians(deg)
        return np.array([math.cos(r), math.sin(r), 0.0], dtype=np.float64)

    p3 = np.zeros(3, dtype=np.float64)
    p2 = p3 + b * unit(90.0)
    p1 = p2 + b * unit(110.0)
    p4 = p3 + b * unit(210.0)
    p5 = p4 + b * unit(230.0)
    p6 = p3 + b * unit(330.0)
    p7 = p6 + b * unit(310.0)
    p8 = p7 + b * unit(290.0)
    pts = np.vstack([p1, p2, p3, p4, p5, p6, p7, p8])
    return pts - pts.mean(axis=0)


def validate_y8_itp(path: Path = Y8_ITP_PATH) -> dict[str, Any]:
    """Parse and strictly validate Y8.itp against section 06 of the protocol."""
    section: str | None = None
    atoms: list[tuple[str, str, float, float]] = []
    bonds: list[tuple[int, int, int, float, float]] = []
    angles: list[tuple[int, int, int, int, float, float]] = []
    nrexcl: int | None = None
    forbidden_sections: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            if section in ("dihedrals", "constraints", "virtual_sites3", "pairs"):
                forbidden_sections.append(section)
            continue
        toks = line.split()
        if section == "moleculetype":
            if toks[0] != "Y8":
                raise ValueError(f"Expected moleculetype Y8, got {toks[0]!r}")
            nrexcl = int(toks[1])
        elif section == "atoms":
            atoms.append((toks[4], toks[1], float(toks[6]), float(toks[7])))
        elif section == "bonds":
            bonds.append((int(toks[0]), int(toks[1]), int(toks[2]), float(toks[3]), float(toks[4])))
        elif section == "angles":
            angles.append((int(toks[0]), int(toks[1]), int(toks[2]), int(toks[3]), float(toks[4]), float(toks[5])))
    if forbidden_sections:
        raise ValueError(f"Y8.itp contains forbidden sections: {forbidden_sections}")
    if nrexcl != 1:
        raise ValueError(f"Y8.itp nrexcl={nrexcl}, expected 1")
    if len(atoms) != 8:
        raise ValueError(f"Y8.itp has {len(atoms)} atoms, expected 8")
    expected_types = [s[1] for s in Y8_ATOM_SPECS]
    actual_types = [a[1] for a in atoms]
    if actual_types != expected_types:
        raise ValueError(f"Y8.itp atom types {actual_types} != {expected_types}")
    if any(abs(a[2]) > 0.0 for a in atoms):
        raise ValueError("Y8.itp contains nonzero charge")
    if any(abs(a[3] - 72.0) > 1e-9 for a in atoms):
        raise ValueError("Y8.itp atom masses must all be 72.0 Da")
    if len(bonds) != 7:
        raise ValueError(f"Y8.itp has {len(bonds)} bonds, expected 7")
    exp_b = {(i, j, 1, b0, kb) for i, j, b0, kb in Y8_BONDS}
    act_b = {(min(i, j), max(i, j), f, round(b0, 6), round(kb, 6)) for i, j, f, b0, kb in bonds}
    if act_b != exp_b:
        raise ValueError(f"Y8.itp bonds mismatch: {act_b} != {exp_b}")
    if len(angles) != 7:
        raise ValueError(f"Y8.itp has {len(angles)} angles, expected 7")
    exp_a = {(min(i, k), j, max(i, k), 1, th, kt) for i, j, k, th, kt in Y8_ANGLES}
    act_a = {(min(i, k), j, max(i, k), f, round(th, 6), round(kt, 6)) for i, j, k, f, th, kt in angles}
    if act_a != exp_a:
        raise ValueError(f"Y8.itp angles mismatch: {act_a} != {exp_a}")
    return {
        "natoms": len(atoms),
        "nrexcl": nrexcl,
        "nbonds": len(bonds),
        "nangles": len(angles),
        "total_mass_da": sum(a[3] for a in atoms),
        "total_charge_e": sum(a[2] for a in atoms),
        "sha256": sha256_file(path),
    }


def min_intermolecular_distance_pbc(
    coords: np.ndarray,
    mol_ids: np.ndarray,
    box_l: float,
    cutoff_nm: float = 0.60,
) -> float:
    """Compute exact minimum PBC distance between distinct molecules (and return +inf if none < cutoff)."""
    if len(coords) < 2:
        return float("inf")
    tree = cKDTree(coords, boxsize=box_l)
    pairs = tree.query_pairs(r=cutoff_nm, output_type="ndarray")
    if len(pairs) == 0:
        return float(cutoff_nm)
    inter = pairs[mol_ids[pairs[:, 0]] != mol_ids[pairs[:, 1]]]
    if len(inter) == 0:
        return float(cutoff_nm)
    diff = coords[inter[:, 0]] - coords[inter[:, 1]]
    diff -= box_l * np.round(diff / box_l)
    d = np.linalg.norm(diff, axis=1)
    return float(d.min())


def _write_gro(
    path: Path,
    title: str,
    resnrs: np.ndarray,
    resnames: list[str] | np.ndarray,
    atomnames: list[str] | np.ndarray,
    coords: np.ndarray,
    box_l: float,
    chunk_size: int = 50000,
) -> None:
    """Write a fixed-column GROMACS .gro file atomically (wrapping indices mod 100000)."""
    n = len(coords)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.part"
    try:
        with open(tmp, "w", encoding="utf-8", buffering=1 << 20) as fh:
            fh.write(f"{title}\n{n:d}\n")
            for start in range(0, n, chunk_size):
                end = min(n, start + chunk_size)
                lines = [
                    f"{int(resnrs[i]) % 100000:5d}{resnames[i]:<5s}{atomnames[i]:>5s}"
                    f"{(i + 1) % 100000:5d}{coords[i, 0]:8.3f}{coords[i, 1]:8.3f}{coords[i, 2]:8.3f}\n"
                    for i in range(start, end)
                ]
                fh.writelines(lines)
            fh.write(f"{box_l:10.5f}{box_l:10.5f}{box_l:10.5f}\n")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _write_ndx(path: Path, groups: dict[str, np.ndarray]) -> None:
    parts: list[str] = []
    for name, idx in groups.items():
        parts.append(f"[ {name} ]\n")
        vals = idx.tolist()
        for i in range(0, len(vals), 15):
            parts.append(" ".join(str(v) for v in vals[i : i + 15]) + "\n")
    atomic_write_text(path, "".join(parts))


def _place_solutes(
    template: np.ndarray,
    n_mol: int,
    box_l: float,
    min_dist_nm: float,
    rng: np.random.Generator,
    max_attempts_per_mol: int = 20000,
) -> np.ndarray:
    """Place whole rigid-template molecules with random SO(3) rotations and zero PBC overlaps."""
    if n_mol == 0:
        return np.zeros((0, 3), dtype=np.float64)
    cell_size = max(min_dist_nm, 0.40)
    nc = max(1, int(math.floor(box_l / cell_size)))
    actual_cell = box_l / nc
    grid: dict[tuple[int, int, int], list[np.ndarray]] = {}
    min_d2 = min_dist_nm * min_dist_nm
    placed: list[np.ndarray] = []
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for m in range(n_mol):
        ok = False
        for _ in range(max_attempts_per_mol):
            rot = _random_rotation_matrix(rng)
            com = rng.uniform(0.0, box_l, size=3)
            cand = _wrap_gro_coords(template @ rot.T + com, box_l)
            clash = False
            for pt in cand:
                cx = int(pt[0] / actual_cell) % nc
                cy = int(pt[1] / actual_cell) % nc
                cz = int(pt[2] / actual_cell) % nc
                for dx, dy, dz in offsets:
                    bucket = grid.get(((cx + dx) % nc, (cy + dy) % nc, (cz + dz) % nc))
                    if not bucket:
                        continue
                    for other in bucket:
                        d = pt - other
                        d -= box_l * np.round(d / box_l)
                        if float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < min_d2:
                            clash = True
                            break
                    if clash:
                        break
                if clash:
                    break
            if not clash:
                placed.append(cand)
                for pt in cand:
                    key = (int(pt[0] / actual_cell) % nc, int(pt[1] / actual_cell) % nc, int(pt[2] / actual_cell) % nc)
                    grid.setdefault(key, []).append(pt)
                ok = True
                break
        if not ok:
            raise RuntimeError(
                f"Failed to pack solute molecule {m + 1}/{n_mol} in L={box_l:.4f} nm at min_dist={min_dist_nm:.3f} nm"
            )
    return np.vstack(placed)


def _place_waters_avoiding_solutes(
    n_water: int,
    solute_coords: np.ndarray,
    box_l: float,
    min_dist_nm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place W beads on a jittered cubic lattice with deterministic shuffle, avoiding solute overlaps."""
    if n_water == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # Choose coarsest grid that comfortably leaves > n_water slots after solute exclusion while keeping a >= min_dist/0.8.
    max_n_side = max(1, int(math.floor(box_l / (min_dist_nm / 0.80))))
    target_slots = int(math.ceil((n_water + 2.2 * len(solute_coords)) * 1.15))
    n_side = min(max_n_side, max(1, int(math.ceil(target_slots ** (1.0 / 3.0)))))
    for ns in (n_side, max_n_side):
        a = box_l / ns
        jitter_amp = max(0.0, 0.5 * (a - min_dist_nm - 0.004))
        jitter_amp = min(jitter_amp, 0.10 * a)
        lin = (np.arange(ns, dtype=np.float64) + 0.5) * a
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        if jitter_amp > 0:
            pts = pts + rng.uniform(-jitter_amp, jitter_amp, size=pts.shape)
        pts = _wrap_gro_coords(pts, box_l)
        if len(solute_coords) > 0:
            stree = cKDTree(solute_coords, boxsize=box_l)
            dists, _ = stree.query(pts, k=1)
            free_pts = pts[dists >= min_dist_nm + 0.002]
        else:
            free_pts = pts
        if len(free_pts) >= n_water:
            choice = rng.choice(len(free_pts), size=n_water, replace=False)
            return free_pts[choice]
    raise RuntimeError(
        f"Insufficient free lattice slots to place {n_water} W beads around {len(solute_coords)} "
        f"solute beads in L={box_l:.4f} nm at min_dist={min_dist_nm:.3f} nm"
    )


def _check_canonical_seed(seed: int, allow_noncanonical: bool) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
        raise ValueError(f"Seed must be a positive int, got {seed!r}")
    if not allow_noncanonical and seed not in CANONICAL_SEEDS:
        raise ValueError(
            f"Seed {seed} is not in canonical protocol seeds {list(CANONICAL_SEEDS)} "
            "(pass allow_noncanonical=True only for tests)."
        )


def build_pure_w(
    n_beads: int,
    seed: int,
    out_dir: Path,
    fixture_id: str | None = None,
    density_target: float = REF_WATER_DENSITY_KG_M3,
    allow_noncanonical: bool = False,
    verify_exact_pbc: bool | None = None,
) -> dict[str, Any]:
    """Generate a deterministic pure Martini W box on a jittered cubic lattice at 997 kg/m^3."""
    _check_canonical_seed(seed, allow_noncanonical)
    if n_beads <= 0:
        raise ValueError(f"n_beads must be positive, got {n_beads}")
    fid = fixture_id or f"W{n_beads}"
    pack_seed = derive_seed(seed, fid, "pack")
    rng = np.random.default_rng(pack_seed)
    total_mass = float(n_beads) * MARTINI_MASSES_DA["W"]
    box_l = round(box_length_for_density_nm(total_mass, density_target), 5)
    n_side = int(math.ceil(n_beads ** (1.0 / 3.0)))
    a = box_l / n_side
    jitter_amp = 0.10 * a
    n_slots = n_side ** 3
    if n_beads == n_slots:
        sel = np.arange(n_slots, dtype=np.int64)
    else:
        sel = rng.choice(n_slots, size=n_beads, replace=False)
        sel.sort()
    ix = sel // (n_side * n_side)
    rem = sel % (n_side * n_side)
    iy = rem // n_side
    iz = rem % n_side
    coords = np.column_stack([(ix + 0.5) * a, (iy + 0.5) * a, (iz + 0.5) * a])
    coords += rng.uniform(-jitter_amp, jitter_amp, size=coords.shape)
    coords = _wrap_gro_coords(coords, box_l)

    out_dir.mkdir(parents=True, exist_ok=True)
    gro_path = out_dir / "init.gro"
    resnrs = np.arange(1, n_beads + 1, dtype=np.int64)
    resnames = ["W"] * n_beads
    atomnames = ["W"] * n_beads
    _write_gro(gro_path, f"{fid} seed={seed} pack_seed={pack_seed} rho_init={density_target:.1f}", resnrs, resnames, atomnames, coords, box_l)

    top_text = (
        f"; {fid} — pure Martini 3 W ({n_beads} beads, seed={seed})\n"
        f"; Requires pinned martini_v3.0.0.itp (sha256={MARTINI_CORE_ITP_SHA256[:16]}...)\n"
        f"; and martini_v3.0.0_solvents_v1.itp (sha256={MARTINI_SOLVENTS_ITP_SHA256[:16]}...)\n"
        '#include "ff/martini_v3.0.0.itp"\n'
        '#include "ff/martini_v3.0.0_solvents_v1.itp"\n\n'
        "[ system ]\n"
        f"{fid} pure Martini 3 water\n\n"
        "[ molecules ]\n"
        f"W {n_beads}\n"
    )
    atomic_write_text(out_dir / "system.top", top_text)
    if n_beads <= 262144:
        _write_ndx(out_dir / "index.ndx", {"System": resnrs, "W": resnrs})

    do_verify = (n_beads <= 65536) if verify_exact_pbc is None else verify_exact_pbc
    analytical_min = 0.80 * a - 0.002
    min_d = min_intermolecular_distance_pbc(coords, resnrs, box_l, cutoff_nm=max(0.45, a)) if do_verify else None
    if min_d is not None and min_d < 0.30:
        raise RuntimeError(f"Overlap detected in {fid}: min_d={min_d:.4f} nm")

    meta = {
        "schema": "nova.fixture_build.1",
        "fixture_id": fid,
        "base_seed": seed,
        "pack_seed": pack_seed,
        "natoms": n_beads,
        "molecules": {"W": n_beads},
        "total_mass_da": total_mass,
        "total_charge_e": 0.0,
        "box_l_nm": box_l,
        "box_scale": 1.0,
        "init_density_kg_m3": round(density_kg_m3(total_mass, box_l ** 3), 6),
        "xtc_group": "System",
        "lattice_n_side": n_side,
        "lattice_spacing_nm": round(a, 6),
        "analytical_min_dist_nm": round(analytical_min, 6),
        "verified_min_dist_nm": round(min_d, 6) if min_d is not None else None,
        "gro_sha256": sha256_file(gro_path),
        "top_sha256": sha256_file(out_dir / "system.top"),
        "derived_seeds": {
            role: derive_seed(seed, fid, role)
            for role in ("pack", "gen_vel_eq", "ld_eq1", "ld_eq2", "ld_eq3", "ld_prod")
        },
    }
    write_json(out_dir / "fixture_meta.json", meta)
    return meta


def build_mixed(
    spec: MixedSpec,
    seed: int,
    out_dir: Path,
    min_dist_nm: float = 0.34,
    allow_noncanonical: bool = False,
) -> dict[str, Any]:
    """Generate a deterministic M (DMSO+W) or Y (Y8+W) box with 1.10x initial length."""
    _check_canonical_seed(seed, allow_noncanonical)
    fid = spec.fixture_id
    pack_seed = derive_seed(seed, fid, "pack")
    rng = np.random.default_rng(pack_seed)
    if spec.molname == "DMSO":
        template = dmso_template_nm()
        mol_mass = DMSO_MASS_DA
        atom_labels = ("S1", "O2")
        extra_include = ""
    elif spec.molname == "Y8":
        validate_y8_itp(Y8_ITP_PATH)
        template = y8_template_nm()
        mol_mass = Y8_MASS_DA
        atom_labels = tuple(s[0] for s in Y8_ATOM_SPECS)
        extra_include = '#include "ff/Y8.itp"\n'
    else:
        raise ValueError(f"Unsupported mixed solute {spec.molname!r}")

    total_mass = spec.n_solute * mol_mass + spec.n_water * MARTINI_MASSES_DA["W"]
    l_ref = box_length_for_density_nm(total_mass, REF_WATER_DENSITY_KG_M3)
    box_l = round(spec.box_scale * l_ref, 5)
    solute_coords = _place_solutes(template, spec.n_solute, box_l, min_dist_nm=max(min_dist_nm, 0.36), rng=rng)
    water_coords = _place_waters_avoiding_solutes(spec.n_water, solute_coords, box_l, min_dist_nm=min_dist_nm, rng=rng)
    coords = np.vstack([solute_coords, water_coords]) if len(solute_coords) else water_coords
    natoms = spec.n_solute * spec.beads_per_solute + spec.n_water
    assert len(coords) == natoms

    mol_ids = np.empty(natoms, dtype=np.int64)
    resnrs = np.empty(natoms, dtype=np.int64)
    resnames: list[str] = []
    atomnames: list[str] = []
    idx = 0
    for m in range(1, spec.n_solute + 1):
        for an in atom_labels:
            mol_ids[idx] = m
            resnrs[idx] = m
            resnames.append(spec.resname)
            atomnames.append(an)
            idx += 1
    for w in range(spec.n_solute + 1, spec.n_solute + spec.n_water + 1):
        mol_ids[idx] = w
        resnrs[idx] = w
        resnames.append("W")
        atomnames.append("W")
        idx += 1

    min_d = min_intermolecular_distance_pbc(coords, mol_ids, box_l, cutoff_nm=0.50)
    if min_d < min_dist_nm - 0.002:
        raise RuntimeError(f"Overlap detected in {fid}: min_intermol_d={min_d:.4f} nm < {min_dist_nm}")

    out_dir.mkdir(parents=True, exist_ok=True)
    gro_path = out_dir / "init.gro"
    _write_gro(gro_path, f"{fid} seed={seed} pack_seed={pack_seed} scale={spec.box_scale:.2f}", resnrs, resnames, atomnames, coords, box_l)

    top_text = (
        f"; {fid} — {spec.n_solute} {spec.molname} + {spec.n_water} W ({natoms} beads, seed={seed})\n"
        f"; Holdout validation fixture; NEVER use for tuning frozen V71.3.\n"
        '#include "ff/martini_v3.0.0.itp"\n'
        '#include "ff/martini_v3.0.0_solvents_v1.itp"\n'
        f"{extra_include}\n"
        "[ system ]\n"
        f"{fid} ({spec.n_solute} {spec.molname} + {spec.n_water} W)\n\n"
        "[ molecules ]\n"
        f"{spec.molname} {spec.n_solute}\n"
        f"W {spec.n_water}\n"
    )
    atomic_write_text(out_dir / "system.top", top_text)
    if spec.molname == "Y8":
        ff_dir = out_dir / "ff"
        ff_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Y8_ITP_PATH, ff_dir / "Y8.itp")

    n_sol_atoms = spec.n_solute * spec.beads_per_solute
    _write_ndx(
        out_dir / "index.ndx",
        {
            "System": np.arange(1, natoms + 1, dtype=np.int64),
            spec.molname: np.arange(1, n_sol_atoms + 1, dtype=np.int64),
            "W": np.arange(n_sol_atoms + 1, natoms + 1, dtype=np.int64),
        },
    )

    meta = {
        "schema": "nova.fixture_build.1",
        "fixture_id": fid,
        "base_seed": seed,
        "pack_seed": pack_seed,
        "natoms": natoms,
        "molecules": {spec.molname: spec.n_solute, "W": spec.n_water},
        "total_mass_da": total_mass,
        "total_charge_e": 0.0,
        "box_l_ref_nm": round(l_ref, 5),
        "box_l_nm": box_l,
        "box_scale": spec.box_scale,
        "init_density_kg_m3": round(density_kg_m3(total_mass, box_l ** 3), 6),
        "xtc_group": spec.xtc_group,
        "verified_min_intermol_dist_nm": round(min_d, 6),
        "gro_sha256": sha256_file(gro_path),
        "top_sha256": sha256_file(out_dir / "system.top"),
        "ndx_sha256": sha256_file(out_dir / "index.ndx"),
        "y8_itp_sha256": sha256_file(Y8_ITP_PATH) if spec.molname == "Y8" else None,
        "derived_seeds": {
            role: derive_seed(seed, fid, role)
            for role in ("pack", "gen_vel_eq", "ld_eq1", "ld_eq2", "ld_eq3", "ld_prod")
        },
    }
    write_json(out_dir / "fixture_meta.json", meta)
    return meta


def render_mdp(template_path: Path, out_path: Path, substitutions: dict[str, Any]) -> str:
    """Render an MDP template with strict placeholder replacement (no leftover __TOKENS__)."""
    text = template_path.read_text(encoding="utf-8")
    for k, v in substitutions.items():
        text = text.replace(f"__{k}__", str(v))
    if "__" in text:
        import re

        leftover = re.findall(r"__[A-Z0-9_]+__", text)
        if leftover:
            raise ValueError(f"Unreplaced MDP placeholders in {template_path.name}: {sorted(set(leftover))}")
    atomic_write_text(out_path, text)
    return sha256_file(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixtures", nargs="+", required=True, help="Fixture IDs (W8192..W1048576, M, Y) or 'seed-table'.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[CANONICAL_SEEDS[0]], help="Canonical base seeds.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (use remote scratch for large runs).")
    ap.add_argument("--allow-noncanonical-seed", action="store_true", help="Allow non-canonical seed (tests only).")
    args = ap.parse_args()

    if args.fixtures == ["seed-table"]:
        write_json(args.out / "seed_table.json", build_seed_table())
        print(f"Wrote {args.out / 'seed_table.json'}")
        return 0

    built: list[dict[str, Any]] = []
    for fid in args.fixtures:
        for seed in args.seeds:
            dest = args.out / fid / f"seed_{seed}"
            if fid in W_LADDER_IDS:
                meta = build_pure_w(int(fid[1:]), seed, dest, fixture_id=fid, allow_noncanonical=args.allow_noncanonical_seed)
            elif fid == "M":
                meta = build_mixed(M_SPEC, seed, dest, allow_noncanonical=args.allow_noncanonical_seed)
            elif fid == "Y":
                meta = build_mixed(Y_SPEC, seed, dest, allow_noncanonical=args.allow_noncanonical_seed)
            elif fid == "W2097152":
                raise SystemExit("Use build_w2097152_recipe.sh to 2x2x2-replicate an equilibrated W262144 parent.")
            else:
                raise SystemExit(f"Unknown fixture ID: {fid!r}")
            built.append(meta)
            print(f"BUILT {fid} seed={seed} N={meta['natoms']} L={meta['box_l_nm']} nm gro_sha256={meta['gro_sha256'][:12]}")
    write_json(args.out / "build_summary.json", {"count": len(built), "builds": built})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
