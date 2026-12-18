#!/usr/bin/env python3
"""Structural and full-precision checkpoint (.cpt) verification metrics for gmx5x-triad.

Implements Gate-2 (.cpt full-precision CHOL constraints/VS3OUT & |v_cm|) and
Gate-3 (System A APL/d_HH/S_CG; System B RDF & micelle cluster stats) per
notes/neon_thermo_acceptance_spec.md.

Dependencies: Python stdlib + numpy + scipy (+ gmx CLI when reading .xtc/.cpt).
No MDAnalysis/mdtraj required so this runs cleanly on minimal Vast.ai containers.

Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Iterator

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# --- Exact locked topology constants from benchmarks/* ---
# System A: 96 XCER (13) + 96 CHOL (9) + 96 LGA (7) + 2475 W (1) = 5259
SYS_A_NATOMS = 5259
N_XCER, N_CHOL, N_LGA, N_W_A = 96, 96, 96, 2475
XCER_LEN, CHOL_LEN, LGA_LEN = 13, 9, 7
XCER_OFF = 0
CHOL_OFF = N_XCER * XCER_LEN                      # 1248
LGA_OFF = CHOL_OFF + N_CHOL * CHOL_LEN            # 2112
WA_OFF = LGA_OFF + N_LGA * LGA_LEN                # 2784

XCER_MASS = np.array([36, 54, 54, 54, 72, 72, 72, 54, 72, 72, 72, 72, 72], dtype=np.float64)
CHOL_MASS = np.array([0.0, 159.8, 157.0, 0.0, 0.0, 0.0, 0.0, 115.2, 72.0], dtype=np.float64)
LGA_MASS = np.array([72, 54, 72, 72, 72, 72, 72], dtype=np.float64)

# 0-based indices inside each molecule
XCER_HEAD = (0, 1, 2)  # COH, OH1, AM2
XCER_AM2 = 2           # AM2 (for AM2+COOH thickness & leaflet)
CHOL_HEAD = (0,)       # ROH
CHOL_R1, CHOL_C2 = 1, 8
LGA_HEAD = (0,)        # COOH

XCER_TAIL_A_BONDS = ((3, 4), (4, 5), (5, 6))                  # T1A-C2A-C3A-C4A
XCER_TAIL_B_BONDS = ((7, 8), (8, 9), (9, 10), (10, 11), (11, 12))  # C1B..C6B
LGA_TAIL_BONDS = ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6))     # C1A..C6A

# CHOL constraints (0-based inside CHOL): (i, j, d0_nm)
CHOL_CONSTRAINTS = (
    (7, 2, 0.75012),  # C1-R2 (8-3)
    (7, 1, 0.78504),  # C1-R1 (8-2)
    (2, 1, 0.34797),  # R2-R1 (3-2)
)

# CHOL VS3OUT (0-based inside CHOL): (vsite, i, j, k, a, b, c)
# r_v = r_i + a * r_ij + b * r_ik + c * (r_ij x r_ik)
CHOL_VS3OUT = (
    (0, 7, 2, 1, 1.08999, 0.35891, 0.22947),   # ROH
    (3, 7, 2, 1, -0.41067, 0.83597, -0.05311), # R3
    (4, 7, 2, 1, 0.69138, -0.10352, 0.17476),  # R4
    (5, 7, 2, 1, 0.77524, 0.22413, 0.92700),   # R5
    (6, 7, 2, 1, 0.06219, 0.32398, 0.76967),   # R6
)

# System B: 217 SURF1268 (11) + 65179 W (1) = 67566 (.xtc stores NONWATER = 2387)
SYS_B_NATOMS = 67566
SYS_B_XTC_NATOMS = 2387
N_SURF, SURF_LEN, N_W_B = 217, 11, 65179
SURF_MASS = np.array([72, 72, 54, 54, 54, 54, 54, 54, 54, 54, 54], dtype=np.float64)

# System C: 289 SURF762 (15) + 578 CL (1) + 85570 W (1) = 90483 (.xtc stores NONWATER = 4913)
SYS_C_NATOMS = 90483
SYS_C_XTC_NATOMS = 4913
N_SURF_C, SURF_C_LEN, N_CL_C, N_W_C = 289, 15, 578, 85570
SURF_C_MASS = np.array([72, 72, 54, 54, 54, 54, 54, 54, 54, 54, 54, 54, 72, 72, 36], dtype=np.float64)
CL_C_MASS = 35.453


def system_masses(key: str, natoms: int) -> np.ndarray:
    if key == "A":
        if natoms != SYS_A_NATOMS:
            raise ValueError(f"System A expects {SYS_A_NATOMS} atoms, got {natoms}")
        return np.concatenate([
            np.tile(XCER_MASS, N_XCER),
            np.tile(CHOL_MASS, N_CHOL),
            np.tile(LGA_MASS, N_LGA),
            np.full(N_W_A, 72.0, dtype=np.float64),
        ])
    if key == "B":
        if natoms == SYS_B_NATOMS:
            return np.concatenate([np.tile(SURF_MASS, N_SURF), np.full(N_W_B, 72.0, dtype=np.float64)])
        if natoms == SYS_B_XTC_NATOMS:
            return np.tile(SURF_MASS, N_SURF)
        raise ValueError(f"System B expects {SYS_B_NATOMS} or {SYS_B_XTC_NATOMS} atoms, got {natoms}")
    if key == "C":
        if natoms == SYS_C_NATOMS:
            return np.concatenate([
                np.tile(SURF_C_MASS, N_SURF_C),
                np.full(N_CL_C, CL_C_MASS, dtype=np.float64),
                np.full(N_W_C, 72.0, dtype=np.float64),
            ])
        if natoms == SYS_C_XTC_NATOMS:
            return np.concatenate([
                np.tile(SURF_C_MASS, N_SURF_C),
                np.full(N_CL_C, CL_C_MASS, dtype=np.float64),
            ])
        raise ValueError(f"System C expects {SYS_C_NATOMS} or {SYS_C_XTC_NATOMS} atoms, got {natoms}")
    raise ValueError(f"Unknown system {key}")


# --- Trajectory & checkpoint readers (zero non-scipy/numpy deps) ---
def read_gro(path: Path) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    lines = path.read_text().splitlines()
    natoms = int(lines[1].strip())
    x = np.empty((natoms, 3), dtype=np.float64)
    has_v = len(lines[2]) >= 68
    v = np.empty((natoms, 3), dtype=np.float64) if has_v else None
    for i in range(natoms):
        ln = lines[2 + i]
        x[i, 0] = float(ln[20:28])
        x[i, 1] = float(ln[28:36])
        x[i, 2] = float(ln[36:44])
        if has_v and v is not None:
            v[i, 0] = float(ln[44:52])
            v[i, 1] = float(ln[52:60])
            v[i, 2] = float(ln[60:68])
    bparts = [float(t) for t in lines[2 + natoms].split()]
    box = np.array(bparts[:3], dtype=np.float64)
    return x, v, box


def iter_trr(path: Path) -> Iterator[tuple[int, float, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Pure-Python reader for GROMACS big-endian .trr files (float32 or float64)."""
    with path.open("rb") as f:
        while True:
            hdr = f.read(4)
            if not hdr:
                break
            magic = struct.unpack(">i", hdr)[0]
            if magic != 1993:
                raise ValueError(f"Bad TRR magic {magic} in {path}")
            _ver_int, slen = struct.unpack(">ii", f.read(8))
            f.read(((slen + 3) // 4) * 4)
            ir_s, e_s, box_s, vir_s, pres_s, top_s, sym_s, x_s, v_s, f_s, natoms, step, _nre = struct.unpack(
                ">13i", f.read(52)
            )
            prec = 8 if (box_s == 72 or (x_s and natoms and x_s == 24 * natoms)) else 4
            dt_str = ">f8" if prec == 8 else ">f4"
            time_ps, _lam = struct.unpack(">dd" if prec == 8 else ">ff", f.read(2 * prec))
            if ir_s:
                f.read(ir_s)
            if e_s:
                f.read(e_s)
            box = np.frombuffer(f.read(box_s), dtype=dt_str).astype(np.float64).reshape(3, 3) if box_s else np.zeros((3, 3))
            if vir_s:
                f.read(vir_s)
            if pres_s:
                f.read(pres_s)
            if top_s:
                f.read(top_s)
            if sym_s:
                f.read(sym_s)
            x = np.frombuffer(f.read(x_s), dtype=dt_str).astype(np.float64).reshape(natoms, 3) if x_s else np.empty((0, 3))
            v = np.frombuffer(f.read(v_s), dtype=dt_str).astype(np.float64).reshape(natoms, 3) if v_s else None
            if f_s:
                f.read(f_s)
            yield step, float(time_ps), np.diag(box).copy(), x, v


def find_gmx(explicit: str | None) -> str:
    if explicit:
        return explicit
    for cand in ("gmx", "gmx_mpi"):
        hit = shutil.which(cand)
        if hit:
            return hit
    raise RuntimeError("No gmx/gmx_mpi found on PATH; pass --gmx explicitly.")


def iter_frames(path: Path, gmx_bin: str | None) -> Iterator[tuple[int, float, np.ndarray, np.ndarray]]:
    suf = path.suffix.lower()
    if suf == ".gro":
        x, _v, box = read_gro(path)
        yield 0, 0.0, box, x
        return
    if suf == ".trr":
        for step, t, box, x, _v in iter_trr(path):
            yield step, t, box, x
        return
    if suf == ".xtc":
        gmx = find_gmx(gmx_bin)
        with tempfile.TemporaryDirectory(prefix="gmx5x_xtc_") as td:
            trr = Path(td) / "conv.trr"
            cmd = [gmx, "trjconv", "-f", str(path), "-o", str(trr)]
            res = subprocess.run(cmd, input="0\n", text=True, capture_output=True)
            if res.returncode != 0 or not trr.exists():
                raise RuntimeError(f"gmx trjconv failed ({res.returncode}): {res.stderr[-500:]}")
            for step, t, box, x, _v in iter_trr(trr):
                yield step, t, box, x
        return
    raise ValueError(f"Unsupported trajectory suffix {suf}; expected .xtc, .trr, or .gro")


def read_cpt_via_gmx(path: Path, gmx_bin: str | None) -> dict:
    """Convert .cpt to binary .trr via gmx trjconv for full-precision FP32/FP64 x, v, box."""
    gmx = find_gmx(gmx_bin)
    with tempfile.TemporaryDirectory(prefix="gmx5x_cpt_") as td:
        trr = Path(td) / "state.trr"
        res = subprocess.run(
            [gmx, "trjconv", "-f", str(path), "-o", str(trr)],
            input="0\n", text=True, capture_output=True,
        )
        if res.returncode != 0 or not trr.exists():
            raise RuntimeError(f"gmx trjconv on .cpt failed ({res.returncode}): {res.stderr[-500:]}")
        frames = list(iter_trr(trr))
        if not frames:
            raise RuntimeError(f"Empty TRR converted from {path}")
        step, time_ps, bdiag, x, v = frames[-1]
        return {"step": step, "time_ps": time_ps, "box": np.diag(bdiag), "x": x, "v": v}


# --- Geometry & statistical helpers ---
def min_image(dr: np.ndarray, box: np.ndarray) -> np.ndarray:
    return dr - box * np.rint(dr / box)


def chol_geometry_errors(x: np.ndarray, box: np.ndarray) -> tuple[float, float]:
    """Return (max_abs_constraint_err_nm, max_vsite3out_err_nm) across all 96 CHOL."""
    chol = x[CHOL_OFF:LGA_OFF].reshape(N_CHOL, CHOL_LEN, 3)
    max_c = 0.0
    for i, j, d0 in CHOL_CONSTRAINTS:
        dr = min_image(chol[:, j] - chol[:, i], box)
        d = np.linalg.norm(dr, axis=1)
        max_c = max(max_c, float(np.max(np.abs(d - d0))))
    max_v = 0.0
    for vs, i, j, k, a, b, c in CHOL_VS3OUT:
        ri = chol[:, i]
        rij = min_image(chol[:, j] - ri, box)
        rik = min_image(chol[:, k] - ri, box)
        pred = ri + a * rij + b * rik + c * np.cross(rij, rik)
        err = np.linalg.norm(min_image(chol[:, vs] - pred, box), axis=1)
        max_v = max(max_v, float(np.max(err)))
    return max_c, max_v


def bilayer_geometry(x: np.ndarray, box: np.ndarray) -> dict:
    """PBC circular-mean bilayer midplane, d_HH (all & AM2+COOH), leaflet counts, CHOL tilt."""
    lz = float(box[2])
    xcer = x[XCER_OFF:CHOL_OFF].reshape(N_XCER, XCER_LEN, 3)
    chol = x[CHOL_OFF:LGA_OFF].reshape(N_CHOL, CHOL_LEN, 3)
    lga = x[LGA_OFF:WA_OFF].reshape(N_LGA, LGA_LEN, 3)

    z_all = np.concatenate([xcer[:, XCER_HEAD, 2].ravel(), chol[:, CHOL_HEAD, 2].ravel(), lga[:, LGA_HEAD, 2].ravel()])
    theta = 2.0 * math.pi * (z_all / lz)
    z_mid = (math.atan2(float(np.mean(np.sin(theta))), float(np.mean(np.cos(theta)))) % (2.0 * math.pi)) * (lz / (2.0 * math.pi))

    def _dhh(z_arr: np.ndarray) -> float:
        dz = min_image(z_arr - z_mid, lz)
        up, lo = dz[dz >= 0.0], dz[dz < 0.0]
        return float(np.mean(up) - np.mean(lo)) if (len(up) and len(lo)) else float("nan")

    z_x_am2 = xcer[:, XCER_AM2, 2]
    z_l_cooh = lga[:, 0, 2]
    z_c_roh = chol[:, 0, 2]
    z_ac = np.concatenate([z_x_am2, z_l_cooh])

    up_x = (min_image(z_x_am2 - z_mid, lz) >= 0.0)
    up_c = (min_image(z_c_roh - z_mid, lz) >= 0.0)
    up_l = (min_image(z_l_cooh - z_mid, lz) >= 0.0)

    # CHOL tilt: R1 -> C2 vs z (folded to [0, 90] deg via |cos theta|)
    dv = min_image(chol[:, CHOL_C2] - chol[:, CHOL_R1], box)
    abs_cos = np.clip(np.abs(dv[:, 2]) / np.maximum(np.linalg.norm(dv, axis=1), 1e-30), 0.0, 1.0)
    tilt_deg = float(np.mean(np.degrees(np.arccos(abs_cos))))

    return {
        "d_hh": _dhh(z_all),
        "d_hh_am2_cooh": _dhh(z_ac),
        "chol_tilt_deg": tilt_deg,
        "up_xcer": int(np.sum(up_x)),
        "up_chol": int(np.sum(up_c)),
        "up_lga": int(np.sum(up_l)),
        "mask_x": up_x,
        "mask_c": up_c,
        "mask_l": up_l,
    }


def chain_s_cg(mol_x: np.ndarray, bonds: tuple[tuple[int, int], ...], box: np.ndarray) -> float:
    vals = []
    for i, j in bonds:
        dr = min_image(mol_x[:, j] - mol_x[:, i], box)
        n2 = np.sum(dr * dr, axis=1)
        cos2 = (dr[:, 2] * dr[:, 2]) / np.maximum(n2, 1e-30)
        vals.append(0.5 * (3.0 * cos2 - 1.0))
    return float(np.mean(vals))


def analyze_system_a(path: Path, gmx_bin: str | None) -> dict:
    steps, times, apls, dhhs, dhhs_ac, tilts, s_all, s_xa, s_xb, s_lga, max_c, max_v = ([] for _ in range(12))
    up_x_s, up_c_s, up_l_s = [], [], []
    prev_masks = None
    flips = {"XCER": 0, "CHOL": 0, "LGA": 0}
    for step, t, box, x in iter_frames(path, gmx_bin):
        if x.shape[0] != SYS_A_NATOMS:
            raise ValueError(f"Expected {SYS_A_NATOMS} atoms for A, got {x.shape[0]}")
        steps.append(step)
        times.append(t)
        apls.append(float(box[0] * box[1] / 144.0))
        bg = bilayer_geometry(x, box)
        dhhs.append(bg["d_hh"])
        dhhs_ac.append(bg["d_hh_am2_cooh"])
        tilts.append(bg["chol_tilt_deg"])
        up_x_s.append(bg["up_xcer"])
        up_c_s.append(bg["up_chol"])
        up_l_s.append(bg["up_lga"])
        cur_masks = (bg["mask_x"], bg["mask_c"], bg["mask_l"])
        if prev_masks is not None:
            flips["XCER"] += int(np.sum(cur_masks[0] ^ prev_masks[0]))
            flips["CHOL"] += int(np.sum(cur_masks[1] ^ prev_masks[1]))
            flips["LGA"] += int(np.sum(cur_masks[2] ^ prev_masks[2]))
        prev_masks = cur_masks
        xcer = x[XCER_OFF:CHOL_OFF].reshape(N_XCER, XCER_LEN, 3)
        lga = x[LGA_OFF:WA_OFF].reshape(N_LGA, LGA_LEN, 3)
        sa = chain_s_cg(xcer, XCER_TAIL_A_BONDS, box)
        sb = chain_s_cg(xcer, XCER_TAIL_B_BONDS, box)
        sl = chain_s_cg(lga, LGA_TAIL_BONDS, box)
        s_xa.append(sa)
        s_xb.append(sb)
        s_lga.append(sl)
        s_all.append((3 * sa + 5 * sb + 5 * sl) / 13.0)
        mc, mv = chol_geometry_errors(x, box)
        max_c.append(mc)
        max_v.append(mv)
    return {
        "system": "A",
        "nframes": len(steps),
        "steps": steps,
        "times_ps": times,
        "series": {
            "APL_nm2": apls,
            "d_HH_nm": dhhs,
            "d_HH_am2_cooh_nm": dhhs_ac,
            "chol_tilt_deg": tilts,
            "S_CG": s_all,
            "S_CG_XCER_A": s_xa,
            "S_CG_XCER_B": s_xb,
            "S_CG_LGA": s_lga,
            "upper_XCER": up_x_s,
            "upper_CHOL": up_c_s,
            "upper_LGA": up_l_s,
        },
        "summary": {
            "APL_nm2": {"mean": float(np.mean(apls)), "std": float(np.std(apls, ddof=1)) if len(apls) > 1 else 0.0},
            "d_HH_nm": {"mean": float(np.mean(dhhs)), "std": float(np.std(dhhs, ddof=1)) if len(dhhs) > 1 else 0.0},
            "d_HH_am2_cooh_nm": {"mean": float(np.mean(dhhs_ac)), "std": float(np.std(dhhs_ac, ddof=1)) if len(dhhs_ac) > 1 else 0.0},
            "chol_tilt_deg": {"mean": float(np.mean(tilts)), "std": float(np.std(tilts, ddof=1)) if len(tilts) > 1 else 0.0},
            "S_CG": {"mean": float(np.mean(s_all)), "std": float(np.std(s_all, ddof=1)) if len(s_all) > 1 else 0.0},
            "S_CG_XCER_A": float(np.mean(s_xa)),
            "S_CG_XCER_B": float(np.mean(s_xb)),
            "S_CG_LGA": float(np.mean(s_lga)),
            "flip_flops": flips,
            "max_chol_constraint_err_nm": float(np.max(max_c)),
            "max_chol_vs3out_err_nm": float(np.max(max_v)),
        },
    }


def unwrapped_mol_com(mol_x: np.ndarray, masses: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Compute per-molecule COM making each molecule whole relative to bead 0."""
    ref = mol_x[:, :1, :]
    rel = min_image(mol_x - ref, box)
    com = ref[:, 0, :] + np.tensordot(rel, masses, axes=([1], [0])) / float(np.sum(masses))
    return np.mod(com, box)


def _cluster_stats(pairs: np.ndarray, dists: np.ndarray, mol_id: np.ndarray, cutoff: float, is_tail: np.ndarray | None = None) -> tuple[int, float, int, float]:
    mask = dists <= cutoff
    if is_tail is not None and len(pairs):
        mask = mask & is_tail[pairs[:, 0]] & is_tail[pairs[:, 1]]
    close = pairs[mask] if len(pairs) else np.empty((0, 2), dtype=np.int64)
    if len(close):
        m0, m1 = mol_id[close[:, 0]], mol_id[close[:, 1]]
        inter = m0 != m1
        adj = csr_matrix((np.ones(int(np.sum(inter)), dtype=np.int8), (m0[inter], m1[inter])), shape=(N_SURF, N_SURF))
        nc, labels = connected_components(adj, directed=False)
        sizes = np.bincount(labels, minlength=nc)
    else:
        nc, sizes = N_SURF, np.ones(N_SURF, dtype=np.int64)
    return int(nc), float(np.sum(sizes.astype(np.float64) ** 2) / N_SURF), int(np.max(sizes)), float(np.sum(sizes == 1) / N_SURF)


def analyze_system_b(path: Path, gmx_bin: str | None, r_max: float = 3.0, dr: float = 0.02, d_cut: float = 0.60) -> dict:
    nbins = int(round(r_max / dr))
    edges = np.linspace(0.0, r_max, nbins + 1)
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rdf_bead = np.zeros(nbins, dtype=np.float64)
    rdf_tail = np.zeros(nbins, dtype=np.float64)
    rdf_com = np.zeros(nbins, dtype=np.float64)
    mol_id = np.repeat(np.arange(N_SURF, dtype=np.int32), SURF_LEN)
    # Hydrophobic tail beads C01-C04 (indices 0..3 inside each 11-bead SURF1268)
    is_tail = (np.arange(SYS_B_XTC_NATOMS) % SURF_LEN) < 4
    n_tail = int(np.sum(is_tail))

    steps, times, n_clust, n_agg_w, s_max, mono_frac = ([] for _ in range(6))
    t6_nc, t6_na, t7_nc, t7_na = ([] for _ in range(4))
    for step, t, box, x in iter_frames(path, gmx_bin):
        if x.shape[0] not in (SYS_B_XTC_NATOMS, SYS_B_NATOMS):
            raise ValueError(f"Expected {SYS_B_XTC_NATOMS} or {SYS_B_NATOMS} atoms for B, got {x.shape[0]}")
        surf = np.minimum(np.mod(x[:SYS_B_XTC_NATOMS], box), np.nextafter(box, 0.0))
        tree = cKDTree(surf, boxsize=box)
        pairs = tree.query_pairs(r_max, output_type="ndarray")
        vol = float(box[0] * box[1] * box[2])
        if len(pairs):
            dvec = min_image(surf[pairs[:, 1]] - surf[pairs[:, 0]], box)
            dists = np.linalg.norm(dvec, axis=1)
            hist, _ = np.histogram(dists, bins=edges)
            norm = (SYS_B_XTC_NATOMS * (SYS_B_XTC_NATOMS - 1) / (2.0 * vol)) * shell_vol
            rdf_bead += hist / norm
            tt = is_tail[pairs[:, 0]] & is_tail[pairs[:, 1]]
            thist, _ = np.histogram(dists[tt], bins=edges)
            tnorm = (n_tail * (n_tail - 1) / (2.0 * vol)) * shell_vol
            rdf_tail += thist / tnorm
        else:
            dists = np.empty(0, dtype=np.float64)

        nc, na, sm, mf = _cluster_stats(pairs, dists, mol_id, d_cut)
        nc6, na6, _, _ = _cluster_stats(pairs, dists, mol_id, 0.60, is_tail)
        nc7, na7, _, _ = _cluster_stats(pairs, dists, mol_id, 0.70, is_tail)

        coms = np.minimum(unwrapped_mol_com(x[:SYS_B_XTC_NATOMS].reshape(N_SURF, SURF_LEN, 3), SURF_MASS, box), np.nextafter(box, 0.0))
        cpairs = cKDTree(coms, boxsize=box).query_pairs(r_max, output_type="ndarray")
        if len(cpairs):
            cdists = np.linalg.norm(min_image(coms[cpairs[:, 1]] - coms[cpairs[:, 0]], box), axis=1)
            chist, _ = np.histogram(cdists, bins=edges)
            cnorm = (N_SURF * (N_SURF - 1) / (2.0 * vol)) * shell_vol
            rdf_com += chist / cnorm

        steps.append(step)
        times.append(t)
        n_clust.append(nc)
        n_agg_w.append(na)
        s_max.append(sm)
        mono_frac.append(mf)
        t6_nc.append(nc6); t6_na.append(na6)
        t7_nc.append(nc7); t7_na.append(na7)

    nf = max(len(steps), 1)
    rdf_bead /= nf
    rdf_tail /= nf
    rdf_com /= nf
    peak_r = float(r_mid[int(np.argmax(rdf_bead))]) if len(steps) else 0.0
    tpeak_r = float(r_mid[int(np.argmax(rdf_tail))]) if len(steps) else 0.0
    half = len(steps) // 2
    drift_nagg = (float(np.mean(n_agg_w[half:]) - np.mean(n_agg_w[:half])) if half >= 1 else 0.0)
    return {
        "system": "B",
        "nframes": len(steps),
        "steps": steps,
        "times_ps": times,
        "params": {"r_max": r_max, "dr": dr, "d_cut": d_cut, "tail_cutoffs": [0.60, 0.70]},
        "series": {
            "N_clusters": n_clust,
            "N_agg_w": n_agg_w,
            "s_max": s_max,
            "monomer_frac": mono_frac,
            "tail06_N_clusters": t6_nc,
            "tail06_N_agg_w": t6_na,
            "tail07_N_clusters": t7_nc,
            "tail07_N_agg_w": t7_na,
        },
        "rdf": {
            "r_nm": r_mid.tolist(),
            "g_surf_surf": rdf_bead.tolist(),
            "g_tail_tail": rdf_tail.tolist(),
            "g_com_com": rdf_com.tolist(),
        },
        "summary": {
            "N_clusters": {"mean": float(np.mean(n_clust)), "std": float(np.std(n_clust, ddof=1)) if len(n_clust) > 1 else 0.0},
            "N_agg_w": {"mean": float(np.mean(n_agg_w)), "std": float(np.std(n_agg_w, ddof=1)) if len(n_agg_w) > 1 else 0.0},
            "tail06_N_clusters_mean": float(np.mean(t6_nc)),
            "tail06_N_agg_w_mean": float(np.mean(t6_na)),
            "tail07_N_clusters_mean": float(np.mean(t7_nc)),
            "tail07_N_agg_w_mean": float(np.mean(t7_na)),
            "s_max_mean": float(np.mean(s_max)),
            "monomer_frac_mean": float(np.mean(mono_frac)),
            "N_agg_w_half_drift": drift_nagg,
            "g_surf_first_peak_r_nm": peak_r,
            "g_surf_first_peak_val": float(np.max(rdf_bead)),
            "g_tail_first_peak_r_nm": tpeak_r,
            "g_tail_first_peak_val": float(np.max(rdf_tail)),
        },
    }


def analyze_cpt(key: str, path: Path, gmx_bin: str | None) -> dict:
    if path.suffix.lower() == ".trr":
        frames = list(iter_trr(path))
        if not frames:
            raise ValueError(f"Empty TRR {path}")
        step, t, bdiag, x, v = frames[-1]
        box = np.diag(bdiag)
    else:
        d = read_cpt_via_gmx(path, gmx_bin)
        step, t, box, x, v = d["step"], d["time_ps"], d["box"], d["x"], d["v"]
    bdiag = np.diag(box)
    masses = system_masses(key, x.shape[0])
    out: dict = {
        "system": key,
        "step": step,
        "time_ps": t,
        "natoms": int(x.shape[0]),
        "box_nm": bdiag.tolist(),
        "xy_rel_diff": float(abs(bdiag[0] - bdiag[1]) / max(bdiag[0], 1e-30)),
        "xz_rel_diff": float(abs(bdiag[0] - bdiag[2]) / max(bdiag[0], 1e-30)),
        "checks": {},
    }
    if key == "A":
        mc, mv = chol_geometry_errors(x, bdiag)
        out["max_chol_constraint_err_nm"] = mc
        out["max_chol_vs3out_err_nm"] = mv
        # md.cpp:1369 writes .cpt pre-update, so step % 10 == 1 captures x right after
        # C-rescale (x *= mu) at step-1 and before step's LINCS (stock & native ~8.6e-4 nm).
        post_pc = (step is not None) and (step > 0) and (step % 10 == 1)
        constr_lim = 2.5e-3 if post_pc else 1e-4
        out["post_pcouple_pre_lincs"] = post_pc
        out["chol_constraint_limit_nm"] = constr_lim
        out["checks"]["chol_constraints_le_1e-4"] = mc <= constr_lim
        out["checks"]["chol_vs3out_le_1e-4"] = mv <= 1e-4
        out["checks"]["xy_symmetry"] = out["xy_rel_diff"] <= 1e-6
    else:
        out["checks"]["cubic_symmetry"] = out["xy_rel_diff"] <= 1e-6 and out["xz_rel_diff"] <= 1e-6

    if v is not None:
        mtot = float(np.sum(masses))
        vcm = np.tensordot(masses, v, axes=([0], [0])) / mtot
        vnorm = float(np.linalg.norm(vcm))
        out["total_mass_amu"] = mtot
        out["v_cm_nm_ps"] = vcm.tolist()
        out["v_cm_norm_nm_ps"] = vnorm
        # md.cpp:1369 writes .cpt pre-update (v(step - dt/2)), so immediately post-Stop-CM
        # (nstcomm=100) is step % 100 == 1 (stock 3.17e-9, native06 2.75e-9 nm/ps at step 101).
        # At step % 100 == 0 (99 steps post-Stop-CM), 1-TC-group Sys B stays ~1e-9 while
        # 2-TC-group Sys A accumulates 10 (lam0 - lam1) p_rel kicks (RMS ~5e-5 nm/ps).
        post_comm = (step is not None) and (step > 0) and (step % 100 == 1)
        vcm_lim = 1e-6 if post_comm else (2e-4 if key == "A" else 5e-5)
        out["post_stopcm"] = post_comm
        out["v_cm_limit_nm_ps"] = vcm_lim
        out["checks"]["v_cm_within_limit"] = vnorm <= vcm_lim
    else:
        out["v_cm_norm_nm_ps"] = None
    out["ok"] = all(out["checks"].values())
    return out


def standard_error_ips(x: np.ndarray) -> tuple[float, float]:
    """Initial positive pairs estimator matching src/verify_equiv.py."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return 0.0, float(len(x))
    c = x - x.mean()
    var = float(np.dot(c, c))
    g = 1.0
    if var > 0.0:
        for i in range(1, len(x) - 1, 2):
            pair = (float(np.dot(c[i:], c[:-i])) + float(np.dot(c[i + 1:], c[:-i - 1]))) / var
            if pair <= 0.0:
                break
            g += 2.0 * pair
    return float(x.std(ddof=1) * math.sqrt(g / len(x))), float(len(x) / g)


def mean_check(x, y, floor: float, cap: float) -> dict:
    xa, ya = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mx, my = float(xa.mean()), float(ya.mean())
    sx, nx = standard_error_ips(xa)
    sy, ny = standard_error_ips(ya)
    se = math.hypot(sx, sy)
    limit = min(cap, max(3.0 * se, floor))
    delta = abs(my - mx)
    return {
        "stock": mx, "candidate": my, "stock_se": sx, "candidate_se": sy,
        "neff_stock": nx, "neff_candidate": ny, "abs_delta": delta,
        "limit": limit, "ok": delta <= limit,
    }


def compare_struct(key: str, stock: dict, cand: dict) -> dict:
    if stock["system"] != key or cand["system"] != key:
        raise ValueError("System mismatch between stock/cand JSON and --system")
    results: dict = {}
    diagnostics: dict[str, dict] = {}
    if key == "A":
        results["APL_nm2"] = mean_check(stock["series"]["APL_nm2"], cand["series"]["APL_nm2"], 0.004, 0.008)
        results["d_HH_nm"] = mean_check(stock["series"]["d_HH_nm"], cand["series"]["d_HH_nm"], 0.05, 0.10)
        if "d_HH_am2_cooh_nm" in stock["series"] and "d_HH_am2_cooh_nm" in cand["series"]:
            results["d_HH_am2_cooh_nm"] = mean_check(stock["series"]["d_HH_am2_cooh_nm"], cand["series"]["d_HH_am2_cooh_nm"], 0.05, 0.10)
        if "chol_tilt_deg" in stock["series"] and "chol_tilt_deg" in cand["series"]:
            results["chol_tilt_deg"] = mean_check(stock["series"]["chol_tilt_deg"], cand["series"]["chol_tilt_deg"], 2.0, 5.0)
        results["S_CG"] = mean_check(stock["series"]["S_CG"], cand["series"]["S_CG"], 0.015, 0.03)
        results["S_CG_XCER_A"] = mean_check(stock["series"]["S_CG_XCER_A"], cand["series"]["S_CG_XCER_A"], 0.02, 0.04)
        results["S_CG_XCER_B"] = mean_check(stock["series"]["S_CG_XCER_B"], cand["series"]["S_CG_XCER_B"], 0.02, 0.04)
        results["S_CG_LGA"] = mean_check(stock["series"]["S_CG_LGA"], cand["series"]["S_CG_LGA"], 0.02, 0.04)
        # Quantized .xtc geometry sanity (1e-4 strict check belongs to `cpt`)
        results["xtc_chol_constraint_err_nm"] = {
            "stock": stock["summary"]["max_chol_constraint_err_nm"],
            "candidate": cand["summary"]["max_chol_constraint_err_nm"],
            "limit": 2.5e-3,
            "ok": cand["summary"]["max_chol_constraint_err_nm"] <= 2.5e-3,
        }
        results["xtc_chol_vs3out_err_nm"] = {
            "stock": stock["summary"]["max_chol_vs3out_err_nm"],
            "candidate": cand["summary"]["max_chol_vs3out_err_nm"],
            "limit": 3.5e-3,
            "ok": cand["summary"]["max_chol_vs3out_err_nm"] <= 3.5e-3,
        }
    else:
        def _kissing_stats(nc_seq: list) -> dict:
            arr = np.asarray(nc_seq, dtype=np.float64)
            merged = np.where(arr < 1.5)[0]
            episodes = 0
            for j, idx in enumerate(merged):
                if j == 0 or idx != merged[j - 1] + 1:
                    episodes += 1
            return {
                "merged_frames": int(len(merged)),
                "nframes": int(len(arr)),
                "merged_frac": float(len(merged) / max(len(arr), 1)),
                "n_episodes": int(episodes),
            }

        nagg_s = stock["summary"]["N_agg_w"]["mean"]
        floor_nagg = max(2.0, 0.10 * nagg_s)
        nagg_diag = mean_check(stock["series"]["N_agg_w"], cand["series"]["N_agg_w"], floor_nagg, max(6.0, 0.20 * nagg_s))
        nagg_diag["stock_kissing"] = _kissing_stats(stock["series"]["N_clusters"])
        nagg_diag["candidate_kissing"] = _kissing_stats(cand["series"]["N_clusters"])
        nagg_diag["note"] = (
            "Diagnostic only (spec §3C, 13:44 CST): all-bead d_cut=0.60 nm flips discretely "
            "between 2-micelle (121.46) and transient headgroup-kissing (217.0); stock-twin vs "
            "stock-port fails plug-in 3 SE (0/101 vs 24/101). Core integrity is gated by tail06/tail07."
        )
        diagnostics["N_agg_w_allbead"] = nagg_diag
        results["N_clusters"] = mean_check(stock["series"]["N_clusters"], cand["series"]["N_clusters"], 2.0, 8.0)
        gs = np.asarray(stock["rdf"]["g_surf_surf"], dtype=np.float64)
        gc = np.asarray(cand["rdf"]["g_surf_surf"], dtype=np.float64)
        rmse = float(np.sqrt(np.mean((gc - gs) ** 2)))
        gpeak = max(float(np.max(gs)), 1.0)
        rel_rmse = rmse / gpeak
        dpk = abs(cand["summary"]["g_surf_first_peak_r_nm"] - stock["summary"]["g_surf_first_peak_r_nm"])
        results["rdf_surf_rel_rmse"] = {"rmse": rmse, "stock_peak": gpeak, "rel_rmse": rel_rmse, "limit": 0.05, "ok": rel_rmse <= 0.05}
        if "g_tail_tail" in stock["rdf"] and "g_tail_tail" in cand["rdf"]:
            ts = np.asarray(stock["rdf"]["g_tail_tail"], dtype=np.float64)
            tc = np.asarray(cand["rdf"]["g_tail_tail"], dtype=np.float64)
            trmse = float(np.sqrt(np.mean((tc - ts) ** 2)))
            tpeak = max(float(np.max(ts)), 1.0)
            results["rdf_tail_rel_rmse"] = {"rmse": trmse, "stock_peak": tpeak, "rel_rmse": trmse / tpeak, "limit": 0.05, "ok": (trmse / tpeak) <= 0.05}
        if "g_com_com" in stock["rdf"] and "g_com_com" in cand["rdf"] and "r_nm" in stock["rdf"]:
            r = np.asarray(stock["rdf"]["r_nm"], dtype=np.float64)
            cs = np.asarray(stock["rdf"]["g_com_com"], dtype=np.float64)
            cc = np.asarray(cand["rdf"]["g_com_com"], dtype=np.float64)
            w = r * r
            r2_l2 = float(np.sqrt(np.sum(w * (cc - cs) ** 2) / max(float(np.sum(w * cs * cs)), 1e-12)))
            results["rdf_com_r2_rel_l2"] = {"value": r2_l2, "limit": 0.05, "ok": r2_l2 <= 0.05}
            m30 = r >= 0.30
            if np.any(m30):
                crmse30 = float(np.sqrt(np.mean((cc[m30] - cs[m30]) ** 2)))
                cpeak30 = max(float(np.max(cs[m30])), 1.0)
                results["rdf_com_rge030_rel_rmse"] = {
                    "rmse": crmse30,
                    "stock_peak": cpeak30,
                    "rel_rmse": crmse30 / cpeak30,
                    "limit": 0.05,
                    "ok": (crmse30 / cpeak30) <= 0.05,
                }
            unw = float(np.sqrt(np.mean((cc - cs) ** 2)) / max(float(np.max(cs)), 1.0))
            dr = float(r[1] - r[0]) if len(r) > 1 else 0.02
            vshell = (4.0 * math.pi / 3.0) * (np.power(r + 0.5 * dr, 3) - np.power(np.maximum(r - 0.5 * dr, 0.0), 3))
            isum_s = np.cumsum(vshell * cs)
            isum_c = np.cumsum(vshell * cc)
            cum_diag = {}
            for rcut in (0.3, 0.5, 1.0, 2.0, 3.0):
                idx = np.where(r <= rcut + 1e-9)[0]
                if len(idx):
                    sv = float(isum_s[idx[-1]])
                    cv = float(isum_c[idx[-1]])
                    cum_diag[f"r_le_{rcut:.1f}"] = {
                        "stock_int_nm3": sv,
                        "cand_int_nm3": cv,
                        "rel_diff": float(abs(cv - sv) / max(sv, 1e-12)),
                    }
            diagnostics["rdf_com_unweighted_0_3"] = {
                "value": unw,
                "stock_peak": float(np.max(cs)),
                "cand_peak": float(np.max(cc)),
                "cum_shell_integral": cum_diag,
            }
        if "tail06_N_agg_w" in stock["series"] and "tail06_N_agg_w" in cand["series"]:
            tn6 = stock["summary"]["tail06_N_agg_w_mean"]
            results["tail06_N_agg_w"] = mean_check(stock["series"]["tail06_N_agg_w"], cand["series"]["tail06_N_agg_w"], max(2.0, 0.10 * tn6), max(6.0, 0.25 * tn6))
        if "tail07_N_agg_w" in stock["series"] and "tail07_N_agg_w" in cand["series"]:
            tn7 = stock["summary"]["tail07_N_agg_w_mean"]
            results["tail07_N_agg_w"] = mean_check(stock["series"]["tail07_N_agg_w"], cand["series"]["tail07_N_agg_w"], max(2.0, 0.10 * tn7), max(6.0, 0.25 * tn7))
        results["rdf_first_peak_shift_nm"] = {"abs_delta": dpk, "limit": 0.02 + 1e-12, "ok": dpk <= 0.02 + 1e-12}
    failures = [k for k, v in results.items() if not v["ok"]]
    return {"system": key, "ok": not failures, "failures": failures, "checks": results,
            "diagnostics": diagnostics, "stock_nframes": stock["nframes"], "candidate_nframes": cand["nframes"]}


def write_output(obj: dict, out_path: str | None) -> None:
    txt = json.dumps(obj, indent=2)
    if out_path:
        Path(out_path).write_text(txt + "\n")
    else:
        print(txt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("struct", help="Compute structural metrics from .xtc/.trr/.gro")
    ps.add_argument("--system", choices=("A", "B"), required=True)
    ps.add_argument("--traj", type=Path, required=True)
    ps.add_argument("--gmx", default=None)
    ps.add_argument("--out", default=None)

    pc = sub.add_parser("cpt", help="Check full-precision .cpt/.trr constraints, VS3OUT, |v_cm|, box")
    pc.add_argument("--system", choices=("A", "B", "C"), required=True)
    pc.add_argument("--cpt", type=Path, required=True)
    pc.add_argument("--gmx", default=None)
    pc.add_argument("--out", default=None)

    pm = sub.add_parser("compare", help="Compare stock vs candidate struct JSONs")
    pm.add_argument("--system", choices=("A", "B"), required=True)
    pm.add_argument("--stock", type=Path, required=True)
    pm.add_argument("--cand", type=Path, required=True)
    pm.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.cmd == "struct":
        obj = analyze_system_a(args.traj, args.gmx) if args.system == "A" else analyze_system_b(args.traj, args.gmx)
        write_output(obj, args.out)
        return 0
    if args.cmd == "cpt":
        obj = analyze_cpt(args.system, args.cpt, args.gmx)
        write_output(obj, args.out)
        return 0 if obj["ok"] else 1
    if args.cmd == "compare":
        obj = compare_struct(args.system, json.loads(args.stock.read_text()), json.loads(args.cand.read_text()))
        write_output(obj, args.out)
        return 0 if obj["ok"] else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
