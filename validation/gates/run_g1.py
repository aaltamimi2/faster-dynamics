#!/usr/bin/env python3
"""Executable G1 periodic-seam and neighbor-list driver (GROMACS-validation.md section 10).

Provides:
  1. Independent FP64 periodic brute-force and periodic cell-enumeration oracles returning
     directed pairs (i, j, sx, sy, sz) with ||x_j + s*L - x_i|| <= r_cut (excluding exclusions).
  2. FP32 nextafter micro-probes around 0, L, cell edges, rc, and list radii, plus +/-1
     box/corner translations, anisotropic orthorhombic boxes, empty cells, high occupancy,
     and the exact archived W32768 step-4100 seam geometry (y=15.8341703414917, Ly=15.834171295166016).
  3. Hard-stop directed-pair comparator (0 missing, spurious, duplicated, or wrong-shift).
  4. Historical W32768 seam-4100 extraction & replay helper (verifies pinned SHA-256s
     355f22a6... for 4100.cpt and 7f87ae20... for prod.tpr).
  5. Threshold W ladder runner (W8192..W131072 accept; W131073 refusal).
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    K_MAX_LIST_ATOMS,
    scan_text_for_privacy,
    sha256_file,
    write_json,
)
from nova_remote_runner import (  # noqa: E402
    assert_execution_allowed,
    build_native_p_spec,
    parse_mdrun_log,
)

SEAM_4100_CPT_SHA256 = "355f22a628df03b50d26d963c94be19babcc57a56f0526024eb0e2626e6792ef"
SEAM_4100_TPR_SHA256 = "7f87ae204cd96ad710ae1d95c901d492d116119f6b512d16fa931d4c02b64a5e"
SEAM_4100_CPT_MEMBER = "results/astra_s2/v71-04-diag2/pair_01_s4100/md.cpt"
SEAM_4100_TPR_MEMBER = "results/astra_s2/v71-04/fixtures/runs/B_water_32768/prep/prod.tpr"
SEAM_4100_LY = 15.834171295166016
SEAM_4100_Y = 15.8341703414917
SEAM_4100_BEAD = 23523

LADDER_ACCEPT_IDS: tuple[str, ...] = ("W8192", "W16384", "W32767", "W32768", "W32769", "W65536", "W131071", "W131072")
LADDER_REFUSE_IDS: tuple[str, ...] = ("W131073",)


DirectedPair = tuple[int, int, int, int, int]  # (i, j, sx, sy, sz)


def _norm_exclusions(exclusions: Iterable[tuple[int, int]] | None) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if exclusions:
        for i, j in exclusions:
            out.add((int(i), int(j)))
            out.add((int(j), int(i)))
    return out


def v713_cell_key_fp32(coord: float, box_l: float, n_cells: int, *, buggy_v712: bool = False) -> int:
    """Reference FP32 1D cell key illustrating the V71.2 wrap bug vs V71.3 primary-image clamp."""
    c32 = np.float32(coord)
    l32 = np.float32(box_l)
    inv_l = np.float32(np.float32(1.0) / l32)
    if not buggy_v712 and np.float32(0.0) <= c32 < l32:
        k = int(math.floor(float(np.float32(c32 * inv_l)) * n_cells))
        return min(max(k, 0), n_cells - 1)
    # Fractional-part fallback (V71.2 used this even for primary-image coords in [0, L))
    frac = float(np.float32(c32 * inv_l))
    frac = frac - math.floor(frac)
    k = int(math.floor(frac * n_cells))
    return min(max(k, 0), n_cells - 1)


def enumerate_pairs_fp64_brute(
    coords: np.ndarray,
    box: np.ndarray,
    r_cut: float,
    *,
    exclusions: Iterable[tuple[int, int]] | None = None,
) -> list[DirectedPair]:
    """Exact FP64 minimum-image brute-force directed pair list for small orthorhombic tiles.

    Requires 2 * r_cut < min(box) so minimum-image shifts are unique.
    """
    x = np.asarray(coords, dtype=np.float64)
    L = np.asarray(box, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or L.shape != (3,):
        raise ValueError("Expected coords (N, 3) and orthorhombic box (3,)")
    if np.any(L <= 2.0 * r_cut):
        raise ValueError(f"Minimum-image requires L > 2*r_cut (L={L.tolist()}, r_cut={r_cut})")
    excl = _norm_exclusions(exclusions)
    r2 = float(r_cut) * float(r_cut)
    n = len(x)
    pairs: list[DirectedPair] = []
    for i in range(n):
        for j in range(n):
            if i == j or (i, j) in excl:
                continue
            d = x[j] - x[i]
            shift = -np.round(d / L).astype(int)
            d_img = d + shift * L
            if float(np.dot(d_img, d_img)) <= r2:
                pairs.append((i, j, int(shift[0]), int(shift[1]), int(shift[2])))
    pairs.sort()
    return pairs


def enumerate_pairs_fp64_cell(
    coords: np.ndarray,
    box: np.ndarray,
    r_cut: float,
    *,
    cells_per_rlist: int = 2,
    exclusions: Iterable[tuple[int, int]] | None = None,
) -> list[DirectedPair]:
    """Independent FP64 periodic cell-list enumeration with primary-image wrap and exact shifts."""
    x_raw = np.asarray(coords, dtype=np.float64)
    L = np.asarray(box, dtype=np.float64)
    if np.any(L <= 2.0 * r_cut):
        raise ValueError("Minimum-image requires L > 2*r_cut")
    excl = _norm_exclusions(exclusions)
    # Track integer box images so shifts match raw (possibly unwrapped) coordinates
    img = np.floor(x_raw / L).astype(int)
    x = x_raw - img * L
    # Clamp any exact-L float rounding into [0, L)
    at_top = x >= L
    img += at_top.astype(int)
    x = np.where(at_top, 0.0, x)

    nc = np.maximum(3, np.floor(L * cells_per_rlist / r_cut).astype(int))
    reach = cells_per_rlist  # neighbor stencil radius in cells
    if np.any(2 * reach + 1 > nc):
        nc = np.maximum(3, np.floor(L / r_cut).astype(int))
        reach = 1
    cell_w = L / nc
    grid: dict[tuple[int, int, int], list[int]] = {}
    atom_cell = np.empty((len(x), 3), dtype=int)
    for i in range(len(x)):
        c = np.minimum(np.maximum(np.floor(x[i] / cell_w).astype(int), 0), nc - 1)
        atom_cell[i] = c
        grid.setdefault((int(c[0]), int(c[1]), int(c[2])), []).append(i)

    r2 = float(r_cut) * float(r_cut)
    offsets = range(-reach, reach + 1)
    pairs: list[DirectedPair] = []
    for i in range(len(x)):
        cx, cy, cz = int(atom_cell[i, 0]), int(atom_cell[i, 1]), int(atom_cell[i, 2])
        xi = x_raw[i]
        seen_cells: set[tuple[int, int, int]] = set()
        for dx in offsets:
            nx = (cx + dx) % int(nc[0])
            for dy in offsets:
                ny = (cy + dy) % int(nc[1])
                for dz in offsets:
                    nz = (cz + dz) % int(nc[2])
                    key = (nx, ny, nz)
                    if key in seen_cells:
                        continue
                    seen_cells.add(key)
                    for j in grid.get(key, ()):
                        if i == j or (i, j) in excl:
                            continue
                        d = x_raw[j] - xi
                        shift = -np.round(d / L).astype(int)
                        d_img = d + shift * L
                        if float(np.dot(d_img, d_img)) <= r2:
                            pairs.append((i, j, int(shift[0]), int(shift[1]), int(shift[2])))
    pairs.sort()
    return pairs


def compare_directed_pairs(ref: list[DirectedPair], cand: list[DirectedPair]) -> dict[str, Any]:
    """Hard-stop directed-pair comparator (section 10): zero missing/spurious/dup/wrong-shift."""
    cand_counts = Counter(cand)
    duplicated = sorted(p for p, c in cand_counts.items() if c > 1)
    ref_set = set(ref)
    cand_set = set(cand)
    missing_exact = sorted(ref_set - cand_set)
    spurious_exact = sorted(cand_set - ref_set)

    # Separate shift mismatches from genuinely missing/spurious (i, j)
    ref_ij = {(p[0], p[1]): p for p in ref_set}
    cand_ij = {(p[0], p[1]): p for p in cand_set}
    wrong_shift = []
    missing = []
    for p in missing_exact:
        ij = (p[0], p[1])
        if ij in cand_ij:
            wrong_shift.append({"ref": list(p), "cand": list(cand_ij[ij])})
        else:
            missing.append(list(p))
    spurious = [list(p) for p in spurious_exact if (p[0], p[1]) not in ref_ij]
    ok = (len(missing) == 0 and len(spurious) == 0 and len(duplicated) == 0 and len(wrong_shift) == 0)
    first_disc = None
    if not ok:
        first_disc = (
            {"kind": "missing", "entry": missing[0]} if missing else
            {"kind": "spurious", "entry": spurious[0]} if spurious else
            {"kind": "duplicated", "entry": list(duplicated[0])} if duplicated else
            {"kind": "wrong_shift", "entry": wrong_shift[0]}
        )
    return {
        "ok": ok,
        "ref_count": len(ref),
        "cand_count": len(cand),
        "missing_count": len(missing),
        "spurious_count": len(spurious),
        "duplicated_count": len(duplicated),
        "wrong_shift_count": len(wrong_shift),
        "first_discrepancy": first_disc,
    }


def run_nextafter_microprobes(seed: int = 18122026) -> dict[str, Any]:
    """Run deterministic offline FP32 nextafter & FP64 oracle probes (section 10)."""
    checks: list[dict[str, Any]] = []

    # 1. Exact archived W32768 step-4100 seam reproduction (n_cells=17)
    l32 = np.float32(SEAM_4100_LY)
    y32 = np.nextafter(l32, np.float32(0.0))
    prod32 = float(np.float32(y32 * np.float32(np.float32(1.0) / l32)))
    k_v712 = v713_cell_key_fp32(float(y32), float(l32), 17, buggy_v712=True)
    k_v713 = v713_cell_key_fp32(float(y32), float(l32), 17, buggy_v712=False)
    checks.append({
        "name": "seam_4100_fp32_clamp",
        "ok": (prod32 == 1.0 and k_v712 == 0 and k_v713 == 16),
        "y32": float(y32),
        "l32": float(l32),
        "y_times_invL_fp32": prod32,
        "v712_key": k_v712,
        "v713_key": k_v713,
    })

    # 2. nextafter on both sides of 0, L, cell edges, plus +/-1 box and corner translations
    box = np.array([10.0, 12.0, 14.0], dtype=np.float64)  # anisotropic orthorhombic
    r_cut = 1.35
    n_cells = 14
    edge_vals = [0.0, float(np.nextafter(np.float32(0.0), np.float32(1.0))), float(np.nextafter(np.float32(0.0), np.float32(-1.0)))]
    for k in range(1, n_cells + 1):
        e = np.float32(k * 10.0 / n_cells)
        edge_vals.extend([float(np.nextafter(e, np.float32(-1.0))), float(e), float(np.nextafter(e, np.float32(20.0)))])
    # Check primary-image clamp stays valid [0, n_cells-1] and monotone on [0, L)
    prim_keys = [v713_cell_key_fp32(v, 10.0, n_cells) for v in sorted(v for v in edge_vals if 0.0 <= v < 10.0)]
    checks.append({
        "name": "nextafter_cell_edges_monotone",
        "ok": all(0 <= k < n_cells for k in prim_keys) and prim_keys == sorted(prim_keys),
        "tested_points": len(prim_keys),
    })

    # 3. FP64 cell vs brute oracle on tile with exclusions, empty cells, high occupancy, and +/-1 corner translations
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0.0, 1.0, size=(36, 3)) * box
    # Inject boundary & corner cluster (high occupancy near 0 and L)
    pts[0] = [1e-6, 1e-6, 1e-6]
    pts[1] = [box[0] - 1e-6, box[1] - 1e-6, box[2] - 1e-6]
    pts[2] = [0.0, box[1] - 0.5, 0.2]
    pts[3] = [0.3, 0.1, 0.2]
    pts[4] = [0.0, 0.0, 0.0]
    pts[5] = [r_cut - 1e-6, 0.0, 0.0]  # just inside rc
    pts[6] = [r_cut + 1e-6, 0.0, 0.0]  # just outside rc
    excls = [(0, 1), (2, 3)]
    ref_base = enumerate_pairs_fp64_brute(pts, box, r_cut, exclusions=excls)
    cell_base = enumerate_pairs_fp64_cell(pts, box, r_cut, cells_per_rlist=2, exclusions=excls)
    cmp_base = compare_directed_pairs(ref_base, cell_base)
    # Confirm (4, 5) in and (4, 6) out and (0, 1) excluded
    ij_set = {(p[0], p[1]) for p in ref_base}
    rc_ok = ((4, 5) in ij_set) and ((4, 6) not in ij_set) and ((0, 1) not in ij_set)
    checks.append({"name": "fp64_cell_vs_brute_anisotropic", "ok": cmp_base["ok"] and rc_ok, "cmp": cmp_base, "rc_and_excl_ok": rc_ok})

    # Translate atom 1 by (-1, -1, -1) and atom 0 by (+1, 0, -1) and verify exact invariant pair set after shift delta
    pts_tr = pts.copy()
    shifts_applied = np.zeros_like(pts_tr, dtype=int)
    shifts_applied[0] = [1, 0, -1]
    shifts_applied[1] = [-1, -1, -1]
    shifts_applied[5] = [0, 1, 0]
    pts_tr += shifts_applied * box
    cell_tr = enumerate_pairs_fp64_cell(pts_tr, box, r_cut, cells_per_rlist=2, exclusions=excls)
    expected_tr = sorted(
        (i, j, sx - int(shifts_applied[j, 0] - shifts_applied[i, 0]), sy - int(shifts_applied[j, 1] - shifts_applied[i, 1]), sz - int(shifts_applied[j, 2] - shifts_applied[i, 2]))
        for i, j, sx, sy, sz in ref_base
    )
    cmp_tr = compare_directed_pairs(expected_tr, cell_tr)
    checks.append({"name": "fp64_box_corner_translations", "ok": cmp_tr["ok"], "cmp": cmp_tr})

    # 4. Anisotropic rescaling check (simulating semi-isotropic C-rescale step)
    scale = np.array([1.002, 1.002, 0.996])
    pts_sc = pts * scale
    box_sc = box * scale
    cmp_sc = compare_directed_pairs(
        enumerate_pairs_fp64_brute(pts_sc, box_sc, r_cut, exclusions=excls),
        enumerate_pairs_fp64_cell(pts_sc, box_sc, r_cut, cells_per_rlist=1, exclusions=excls),
    )
    checks.append({"name": "fp64_anisotropic_rescaling", "ok": cmp_sc["ok"], "cmp": cmp_sc})

    return {"ok": all(c["ok"] for c in checks), "checks": checks}


def extract_seam_4100_from_archive(archive_zst: Path, out_dir: Path) -> dict[str, Any]:
    """Extract pinned seam-4100 CPT and TPR from R: forensic tarball and verify SHA-256."""
    if not archive_zst.is_file():
        raise FileNotFoundError(f"Missing forensic archive: {archive_zst}")
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "--zstd", "-xf", str(archive_zst), "-C", str(out_dir), SEAM_4100_CPT_MEMBER, SEAM_4100_TPR_MEMBER],
        check=True,
    )
    cpt = out_dir / SEAM_4100_CPT_MEMBER
    tpr = out_dir / SEAM_4100_TPR_MEMBER
    cpt_sha = sha256_file(cpt)
    tpr_sha = sha256_file(tpr)
    if cpt_sha != SEAM_4100_CPT_SHA256:
        raise ValueError(f"seam-4100 CPT SHA mismatch: {cpt_sha} != {SEAM_4100_CPT_SHA256}")
    if tpr_sha != SEAM_4100_TPR_SHA256:
        raise ValueError(f"seam-4100 TPR SHA mismatch: {tpr_sha} != {SEAM_4100_TPR_SHA256}")
    return {"cpt": str(cpt), "tpr": str(tpr), "cpt_sha256": cpt_sha, "tpr_sha256": tpr_sha}


def run_g1_suite(
    *,
    out_dir: Path,
    p_bin: str | None = None,
    seam_cpt: Path | None = None,
    seam_tpr: Path | None = None,
    ladder_dir: Path | None = None,
    ntomp: int = 4,
    offline_probes_only: bool = False,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    probes = run_nextafter_microprobes()
    rep: dict[str, Any] = {
        "schema": "nova.g1_report.1",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline_microprobes": probes,
        "seam_4100_replay": None,
        "threshold_ladder": [],
    }
    if offline_probes_only or dry_run or not execute_on_approved_host:
        rep["mode"] = "offline-probes-only" if offline_probes_only else "dry-run"
        rep["planned_ladder_accept"] = list(LADDER_ACCEPT_IDS)
        rep["planned_ladder_refuse"] = list(LADDER_REFUSE_IDS)
        rep["ok"] = probes["ok"]
        write_json(out_dir / "g1_report.json", rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    if not p_bin:
        raise ValueError("--p-bin required when executing GPU seam/ladder checks")
    rep["mode"] = "executed"
    all_ok = probes["ok"]

    def _exec(spec, wdir: Path) -> tuple[int, dict[str, Any], str]:
        wdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        for k in spec.env_unset:
            env.pop(k, None)
        env.update(spec.env_set)
        proc = subprocess.run(list(spec.argv), cwd=str(wdir), env=env, capture_output=True, text=True, check=False)
        log_files = sorted(wdir.glob("md*.log"))
        log = log_files[-1].read_text(encoding="utf-8", errors="replace") if log_files else (proc.stdout + proc.stderr)
        return proc.returncode, parse_mdrun_log(log), log

    if seam_cpt is not None and seam_tpr is not None:
        if sha256_file(seam_cpt) != SEAM_4100_CPT_SHA256:
            raise ValueError("Provided seam_cpt SHA-256 does not match pinned 355f22a6...")
        if sha256_file(seam_tpr) != SEAM_4100_TPR_SHA256:
            raise ValueError("Provided seam_tpr SHA-256 does not match pinned 7f87ae20...")
        seam_runs = []
        for arm in ("P10", "P4"):
            spec = build_native_p_spec(p_bin, str(seam_tpr), arm=arm, profile="B", ntomp=ntomp, nsteps=200)
            spec = type(spec)(spec.arm, spec.argv + ("-cpi", str(seam_cpt), "-noappend"), spec.env_set, spec.env_unset, spec.offload_rank, spec.label)
            rc, parsed, _ = _exec(spec, out_dir / f"seam4100_{arm}")
            ok = rc == 0 and parsed["finished"] and parsed["actual_path"] == "native_graph" and not parsed["fatals"]
            seam_runs.append({"arm": arm, "rc": rc, "ok": ok, "actual_path": parsed["actual_path"], "native_complete": parsed["native_complete"]})
            all_ok = all_ok and ok
        rep["seam_4100_replay"] = {"ok": all(r["ok"] for r in seam_runs), "runs": seam_runs}

    if ladder_dir is not None and ladder_dir.is_dir():
        for fid in (*LADDER_ACCEPT_IDS, *LADDER_REFUSE_IDS):
            tpr = ladder_dir / f"{fid}.tpr"
            if not tpr.is_file():
                rep["threshold_ladder"].append({"fixture": fid, "status": "MISSING_TPR", "ok": False})
                all_ok = False
                continue
            expect_accept = int(fid[1:]) <= K_MAX_LIST_ATOMS
            spec = build_native_p_spec(p_bin, str(tpr), arm="P10", profile="B", ntomp=ntomp, nsteps=200)
            rc, parsed, raw = _exec(spec, out_dir / f"ladder_{fid}")
            if expect_accept:
                ok = rc == 0 and parsed["finished"] and parsed["actual_path"] == "native_graph"
            else:
                ok = rc != 0 and ("GMX5X_START_REFUSED" in raw) and parsed["native_active"] is None
            rep["threshold_ladder"].append({"fixture": fid, "expect_accept": expect_accept, "rc": rc, "actual_path": parsed["actual_path"], "ok": ok})
            all_ok = all_ok and ok

    rep["ok"] = all_ok
    if scan_text_for_privacy(json.dumps(rep)):
        raise RuntimeError("Privacy leak in g1_report")
    write_json(out_dir / "g1_report.json", rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--p-bin", default=None)
    ap.add_argument("--seam-cpt", type=Path, default=None)
    ap.add_argument("--seam-tpr", type=Path, default=None)
    ap.add_argument("--ladder-dir", type=Path, default=None)
    ap.add_argument("--ntomp", type=int, default=4)
    ap.add_argument("--offline-probes-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()
    rep = run_g1_suite(
        out_dir=args.out, p_bin=args.p_bin, seam_cpt=args.seam_cpt, seam_tpr=args.seam_tpr,
        ladder_dir=args.ladder_dir, ntomp=args.ntomp, offline_probes_only=args.offline_probes_only,
        execute_on_approved_host=args.execute_on_approved_host, dry_run=args.dry_run,
    )
    print(f"G1 mode={rep['mode']} ok={rep['ok']} -> {args.out / 'g1_report.json'}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
