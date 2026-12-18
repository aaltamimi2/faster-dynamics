#!/usr/bin/env python3
"""CHOL-internal coordinates on the saved System A trajectories (CPU only, post hoc).

No MD, no TPR change, no GPU, no acceptance gate. For every A trial listed by
astra_rescore.inputs() (13 with the pre-registered a48p4 cohort) this reads
results/astra_gpu/{version}/A/{name}/thermo/md.xtc through the TPR's own stock
`gmx trjconv` (temporary TRR) and computes, per frame and per CHOL:

  bond      C1-C2        topology 8-9      [ bonds ]      funct 1
  angle     R4-R3-C2     topology 5-4-9    [ angles ]     funct 1
  improper  R6-R4-R3-C2  topology 7-5-4-9  [ dihedrals ]  funct 2

with the parameters parsed from the CHOL moleculetype (ordering asserted), the
analytic energies of those terms (GROMACS bond_angle / dih_angle conventions),
CHOL tilt and S_CG exactly as neon_struct_metrics defines them, and the EDR
"Improper Dih." at the same step from the sibling energy.xvg (all 96 impropers
of A are CHOL impropers, so the analytic total is directly comparable).

Frame 0 is the starting structure shared by every trial of a TPR; it is checked
against the pinned GRO and excluded from all statistics. Halves are 0.5-25 ns and
25.5-50 ns. Frames are 0.5 ns apart and are not independent samples.

Outputs (refuses to overwrite without --force):
  <out>/summary.json   small: trial index, provenance, stats, histograms, series
  <out>/series.npz     per-molecule, per-frame arrays for archival
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as _dt
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_equiv as eq  # noqa: E402
from astra_rescore import inputs  # noqa: E402
import neon_struct_metrics as nsm  # noqa: E402

SP = eq.SYSTEMS["A"]
N_CHOL, CHOL_LEN, CHOL_OFF, LGA_OFF = nsm.N_CHOL, nsm.CHOL_LEN, nsm.CHOL_OFF, nsm.LGA_OFF
CHOL_NAMES = ("ROH", "R1", "R2", "R3", "R4", "R5", "R6", "C1", "C2")
# Exact 1-based orderings the topology must contain (Astra: preserve 5-4-9 and 7-5-4-9).
WANT_BOND, WANT_ANGLE, WANT_IMPROPER = (8, 9), (5, 4, 9), (7, 5, 4, 9)
KIND = {"stock-port": "stock_tuned", "stock-f4": "stock_tuned", "stock-outer": "stock_static",
        "stock-outer50": "stock_static", "a48paired": "native", "a48cross": "native",
        "a48fresh": "native_fresh", "a48p4": "native_p4"}
BINS = {"improper_dp_deg": np.arange(-90.0, 90.0 + 1e-9, 2.0),
        "angle549_deg": np.arange(50.0, 150.0 + 1e-9, 1.0),
        "bond89_nm": np.arange(0.38, 0.50 + 1e-9, 0.002),
        "tilt_deg": np.arange(0.0, 90.0 + 1e-9, 2.0)}
TILT_COND_EDGES = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50, 90], dtype=float)
TERM = "Improper Dih."


def fail(msg: str) -> None:
    raise SystemExit(f"opus_chol: {msg}")


def r7(v):
    """Round floats for a compact JSON (7 significant digits); keep None/ints."""
    if isinstance(v, (list, tuple)):
        return [r7(x) for x in v]
    if isinstance(v, np.ndarray):
        return [r7(x) for x in v.tolist()]
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else float(f"{f:.7g}")
    if isinstance(v, np.integer):
        return int(v)
    return v


# ---------------------------------------------------------------- topology / GRO
def find_chol_itp(top_dir: Path) -> Path:
    hits = [p for p in sorted((top_dir / "ff").glob("*.itp"))
            if re.search(r"(?ms)^\s*\[\s*moleculetype\s*\][^\[]*?^\s*CHOL\s", p.read_text())]
    if len(hits) != 1:
        fail(f"expected exactly one itp defining CHOL under {top_dir / 'ff'}, found {hits}")
    return hits[0]


def parse_chol(itp: Path) -> dict:
    """Active sections of moleculetype CHOL with no preprocessor defines (production MDP has none)."""
    sections = {k: [] for k in ("atoms", "bonds", "constraints", "angles", "dihedrals", "virtual_sites3")}
    in_mol, section, skip = False, None, []
    for raw in itp.read_text().splitlines():
        line = raw.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            tok = line.split()
            if tok[0] == "#ifdef":
                skip.append(True)
            elif tok[0] == "#ifndef":
                skip.append(False)
            elif tok[0] == "#else":
                skip[-1] = not skip[-1]
            elif tok[0] == "#endif":
                skip.pop()
            continue
        if any(skip):
            continue
        m = re.match(r"^\[\s*(\w+)\s*\]$", line)
        if m:
            section = m[1]
            continue
        if section == "moleculetype":
            in_mol = line.split()[0] == "CHOL"
            continue
        if in_mol and section in sections:
            sections[section].append(line.split())
    names = tuple(a[4] for a in sections["atoms"])
    if names != CHOL_NAMES:
        fail(f"CHOL atom names {names} != {CHOL_NAMES}")

    def pick(rows, atoms, funct):
        got = [r for r in rows if tuple(int(t) for t in r[:len(atoms)]) == atoms]
        if len(got) != 1 or int(got[0][len(atoms)]) != funct:
            fail(f"topology must contain exactly one {atoms} funct {funct}; found {got}")
        return float(got[0][len(atoms) + 1]), float(got[0][len(atoms) + 2])

    b0, kb = pick(sections["bonds"], WANT_BOND, 1)
    th0, kth = pick(sections["angles"], WANT_ANGLE, 1)
    xi0, kxi = pick(sections["dihedrals"], WANT_IMPROPER, 2)
    if len(sections["bonds"]) != 1 or len(sections["angles"]) != 1 or len(sections["dihedrals"]) != 1:
        fail("CHOL has more than one active bond/angle/dihedral; extend opus_chol before use")
    # Cross-check constraints and vsites against neon_struct_metrics (used for geometry errors)
    cons = sorted((int(r[0]) - 1, int(r[1]) - 1, float(r[3])) for r in sections["constraints"])
    want_cons = sorted(nsm.CHOL_CONSTRAINTS)
    vs = sorted((int(r[0]) - 1, int(r[1]) - 1, int(r[2]) - 1, int(r[3]) - 1, *map(float, r[5:8]))
                for r in sections["virtual_sites3"] if int(r[4]) == 4)
    if cons != want_cons or vs != sorted(nsm.CHOL_VS3OUT):
        fail("CHOL constraints/vsites in the itp differ from neon_struct_metrics constants")
    return {"itp": str(itp), "itp_sha256": eq.sha256(itp),
            "bond": {"atoms_1based": WANT_BOND, "b0_nm": b0, "k": kb},
            "angle": {"atoms_1based": WANT_ANGLE, "theta0_deg": th0, "k": kth},
            "improper": {"atoms_1based": WANT_IMPROPER, "xi0_deg": xi0, "k": kxi},
            "constraints_ok": True, "vsites_ok": True}


def gro_names(gro: Path):
    lines = gro.read_text().splitlines()
    n = int(lines[1].strip())
    return n, [ln[5:10].strip() for ln in lines[2:2 + n]], [ln[10:15].strip() for ln in lines[2:2 + n]]


# ---------------------------------------------------------------- geometry
def mi(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    return d - box * np.rint(d / box)


def _norm(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def chol_terms(X: np.ndarray, box: np.ndarray, top: dict) -> dict:
    """X (F, natoms, 3), box (F, 3) -> per (frame, CHOL) arrays. 0-based atoms inside CHOL."""
    c = X[:, CHOL_OFF:LGA_OFF].reshape(X.shape[0], N_CHOL, CHOL_LEN, 3)
    B = box[:, None, :]
    bi, bj = (a - 1 for a in WANT_BOND)
    ai, aj, ak = (a - 1 for a in WANT_ANGLE)
    di, dj, dk, dl = (a - 1 for a in WANT_IMPROPER)
    d = _norm(mi(c[:, :, bj] - c[:, :, bi], B))
    # GROMACS bond_angle: r_ij = x_i - x_j, r_kj = x_k - x_j, theta = gmx_angle(r_ij, r_kj)
    rij, rkj = mi(c[:, :, ai] - c[:, :, aj], B), mi(c[:, :, ak] - c[:, :, aj], B)
    theta = np.arctan2(_norm(np.cross(rij, rkj)), np.sum(rij * rkj, axis=-1))
    # GROMACS dih_angle: r_ij = xi-xj, r_kj = xk-xj, r_kl = xk-xl; m = r_ij x r_kj; n = r_kj x r_kl
    r_ij, r_kj, r_kl = (mi(c[:, :, di] - c[:, :, dj], B), mi(c[:, :, dk] - c[:, :, dj], B),
                        mi(c[:, :, dk] - c[:, :, dl], B))
    m, n = np.cross(r_ij, r_kj), np.cross(r_kj, r_kl)
    phi = np.arctan2(_norm(np.cross(m, n)), np.sum(m * n, axis=-1))
    phi = np.where(np.sum(r_ij * n, axis=-1) < 0.0, -phi, phi)
    dp = phi - math.radians(top["improper"]["xi0_deg"])
    dp = np.where(dp >= math.pi, dp - 2 * math.pi, np.where(dp < -math.pi, dp + 2 * math.pi, dp))
    # neon_struct_metrics CHOL tilt: R1 -> C2 vs z, folded with |cos|
    dv = mi(c[:, :, nsm.CHOL_C2] - c[:, :, nsm.CHOL_R1], B)
    tilt = np.degrees(np.arccos(np.clip(np.abs(dv[..., 2]) / np.maximum(_norm(dv), 1e-30), 0.0, 1.0)))
    return {"bond_nm": d, "angle_rad": theta, "dp_rad": dp, "tilt_deg": tilt,
            "E_bond": 0.5 * top["bond"]["k"] * (d - top["bond"]["b0_nm"]) ** 2,
            "E_angle": 0.5 * top["angle"]["k"] * (theta - math.radians(top["angle"]["theta0_deg"])) ** 2,
            "E_improper": 0.5 * top["improper"]["k"] * dp ** 2}


def s_cg(X: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Per-frame S_CG = (3 sa + 5 sb + 5 sl) / 13 as in neon_struct_metrics.analyze_system_a."""
    B = box[:, None, :]
    xcer = X[:, nsm.XCER_OFF:CHOL_OFF].reshape(X.shape[0], nsm.N_XCER, nsm.XCER_LEN, 3)
    lga = X[:, LGA_OFF:nsm.WA_OFF].reshape(X.shape[0], nsm.N_LGA, nsm.LGA_LEN, 3)

    def chain(mol, bonds):
        vals = []
        for i, j in bonds:
            dr = mi(mol[:, :, j] - mol[:, :, i], B)
            cos2 = dr[..., 2] ** 2 / np.maximum(np.sum(dr * dr, axis=-1), 1e-30)
            vals.append(0.5 * (3.0 * cos2 - 1.0))
        return np.mean(np.stack(vals, axis=1), axis=(1, 2))

    sa, sb, sl = chain(xcer, nsm.XCER_TAIL_A_BONDS), chain(xcer, nsm.XCER_TAIL_B_BONDS), chain(lga, nsm.LGA_TAIL_BONDS)
    return (3 * sa + 5 * sb + 5 * sl) / 13.0


# ---------------------------------------------------------------- inputs
def clean_env(tmp: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GMX", "OMP_", "KMP_", "GOMP_"))
           and k not in ("LD_PRELOAD", "LD_AUDIT", "CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS")}
    env.update(LC_ALL="C", GMX_MAXBACKUP="-1", TMPDIR=str(tmp), XDG_CACHE_HOME=str(tmp),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


def convert(gmx: str, xtc: Path, trr: Path, env: dict) -> str | None:
    res = subprocess.run([gmx, "trjconv", "-f", str(xtc), "-o", str(trr)], input="0\n", text=True,
                         capture_output=True, env=env, timeout=120)
    if res.returncode != 0 or not trr.exists():
        return f"trjconv rc={res.returncode}: {res.stderr[-400:]}"
    return None


def read_xvg_term(path: Path, term: str):
    if not path.exists():
        return None, "energy.xvg missing"
    names, rows = [], []
    for line in path.read_text().splitlines():
        found = re.match(r'^@\s+s(\d+)\s+legend\s+"(.*)"\s*$', line)
        if found:
            names.append(found[2])
        elif line.strip() and not line.lstrip().startswith(("@", "#", "&")):
            rows.append([float(x) for x in line.split()])
    if term not in names:
        return None, f"'{term}' not in energy.xvg legends"
    data = np.asarray(rows, dtype=np.float64)
    return (data[:, 0], data[:, 1 + names.index(term)]), None


def trial_list(data_root: Path, only: set[str] | None):
    out = []
    for version, seed, names in inputs():
        for name in names:
            key = f"{version}:{name}"
            if only and key not in only:
                continue
            base = data_root / "results/astra_gpu" / version / "A"
            out.append(dict(version=version, seed=int(seed), name=name, key=key, kind=KIND.get(name, "unknown"),
                            folder=base / name / "thermo", input_json=base / "input/input.json"))
    return out


# ---------------------------------------------------------------- statistics
def block_stats(arrs: dict, mask: np.ndarray, edr_diff: np.ndarray | None) -> dict:
    sel = lambda a: a[mask]  # noqa: E731
    dp_deg = np.degrees(sel(arrs["dp_rad"]))
    tot = lambda k: np.sum(sel(arrs[k]), axis=1)  # noqa: E731  per-frame totals over 96 CHOL
    out = {"frames": int(mask.sum()),
           "improper_dp_mean_deg": float(dp_deg.mean()), "improper_dp_sd_deg": float(dp_deg.std(ddof=1)),
           "improper_E_total_mean": float(tot("E_improper").mean()),
           "improper_E_total_sd_frames": float(tot("E_improper").std(ddof=1)),
           "angle549_mean_deg": float(np.degrees(sel(arrs["angle_rad"])).mean()),
           "angle549_sd_deg": float(np.degrees(sel(arrs["angle_rad"])).std(ddof=1)),
           "angle549_E_total_mean": float(tot("E_angle").mean()),
           "bond89_mean_nm": float(sel(arrs["bond_nm"]).mean()), "bond89_sd_nm": float(sel(arrs["bond_nm"]).std(ddof=1)),
           "bond89_E_total_mean": float(tot("E_bond").mean()),
           "tilt_mean_deg": float(sel(arrs["tilt_deg"]).mean()), "tilt_sd_deg": float(sel(arrs["tilt_deg"]).std(ddof=1)),
           "S_CG_mean": float(arrs["S_CG"][mask].mean())}
    if edr_diff is not None:
        dd = edr_diff[mask]
        out.update(edr_minus_analytic_mean=float(np.nanmean(dd)), edr_minus_analytic_sd=float(np.nanstd(dd, ddof=1)),
                   edr_improper_mean=float(np.nanmean(arrs["edr_improper"][mask])))
    return out


def regress(x, y):
    if len(x) < 3 or np.std(x) == 0:
        return {"slope": None, "r": None}
    b = np.polyfit(x, y, 1)[0]
    return {"slope": float(b), "r": float(np.corrcoef(x, y)[0, 1])}


def analyse(t: dict, top: dict, gro_x: np.ndarray, tmp: Path) -> dict:
    rec = {k: t[k] for k in ("key", "version", "name", "kind", "seed")}
    xtc, run_json = t["folder"] / "md.xtc", t["folder"] / "run.json"
    try:
        rec["xtc"] = str(xtc.relative_to(t["data_root"]))
    except ValueError:
        rec["xtc"] = str(xtc)
    run = json.loads(run_json.read_text()) if run_json.exists() else {}
    inp = json.loads(t["input_json"].read_text())
    rec["xtc_sha256"] = eq.sha256(xtc)
    rec["xtc_sha256_matches_run_json"] = run.get("sha256", {}).get("md.xtc") == rec["xtc_sha256"]
    rec["tpr_sha256"] = run.get("tpr_sha256")
    rec["tpr_matches_input"] = run.get("tpr_sha256") == inp.get("tpr_sha256")
    rec["gmx"] = inp["stock"]["gmx"]
    frames = list(nsm.iter_trr(t["trr"]))
    steps = np.array([f[0] for f in frames], dtype=np.int64)
    box = np.stack([f[2] for f in frames])
    X = np.stack([f[3] for f in frames])
    if X.shape[1] != SP.atoms:
        raise ValueError(f"{t['key']}: {X.shape[1]} atoms, expected {SP.atoms}")
    arrs = chol_terms(X, box, top)
    arrs["S_CG"] = s_cg(X, box)
    tns = steps * eq.DT / 1000.0
    rec.update(nframes=int(len(steps)), first_step=int(steps[0]), last_step=int(steps[-1]))
    # Frame 0 vs the pinned GRO; geometry invariants on the rounded XTC
    rec["frame0_vs_gro_max_nm"] = float(np.max(np.abs(mi(X[0] - gro_x, box[0])))) if steps[0] == 0 else None
    ge = [nsm.chol_geometry_errors(X[i], box[i]) for i in range(len(steps))]
    rec["xtc_max_constraint_err_nm"] = float(max(g[0] for g in ge))
    rec["xtc_max_vs3out_err_nm"] = float(max(g[1] for g in ge))
    # Consistency with neon_struct_metrics on the last frame
    bg = nsm.bilayer_geometry(X[-1], box[-1])
    xc = X[-1, nsm.XCER_OFF:CHOL_OFF].reshape(nsm.N_XCER, nsm.XCER_LEN, 3)
    lg = X[-1, LGA_OFF:nsm.WA_OFF].reshape(nsm.N_LGA, nsm.LGA_LEN, 3)
    s_ref = (3 * nsm.chain_s_cg(xc, nsm.XCER_TAIL_A_BONDS, box[-1]) + 5 * nsm.chain_s_cg(xc, nsm.XCER_TAIL_B_BONDS, box[-1])
             + 5 * nsm.chain_s_cg(lg, nsm.LGA_TAIL_BONDS, box[-1])) / 13.0
    rec["neon_consistency"] = {"tilt_abs_diff": abs(float(arrs["tilt_deg"][-1].mean()) - bg["chol_tilt_deg"]),
                               "S_CG_abs_diff": abs(float(arrs["S_CG"][-1]) - float(s_ref))}
    # EDR "Improper Dih." at the XTC steps
    edr, why = read_xvg_term(t["folder"] / "energy.xvg", TERM)
    edr_at = np.full(len(steps), np.nan)
    if edr is not None:
        tt, vv = edr
        for i, s in enumerate(steps):
            j = int(np.argmin(np.abs(tt - s * eq.DT)))
            if abs(tt[j] - s * eq.DT) < 1e-3:
                edr_at[i] = vv[j]
    rec["edr_note"] = why
    arrs["edr_improper"] = edr_at
    e_tot = arrs["E_improper"].sum(axis=1)
    edr_diff = None if np.all(np.isnan(edr_at)) else edr_at - e_tot
    post = steps > 0
    h1, h2 = post & (tns <= 25.0 + 1e-9), tns > 25.0 + 1e-9
    rec["stats"] = {"all": block_stats(arrs, post, edr_diff), "h1_0.5-25ns": block_stats(arrs, h1, edr_diff),
                    "h2_25.5-50ns": block_stats(arrs, h2, edr_diff)}
    # Histograms over frames > 0 (counts; 96 CHOL x frames)
    rec["hist"] = {
        "improper_dp_deg": np.histogram(np.degrees(arrs["dp_rad"][post]), BINS["improper_dp_deg"])[0].tolist(),
        "angle549_deg": np.histogram(np.degrees(arrs["angle_rad"][post]), BINS["angle549_deg"])[0].tolist(),
        "bond89_nm": np.histogram(arrs["bond_nm"][post], BINS["bond89_nm"])[0].tolist(),
        "tilt_deg": np.histogram(arrs["tilt_deg"][post], BINS["tilt_deg"])[0].tolist()}
    # Improper energy per CHOL conditioned on that CHOL's tilt (frames > 0)
    tb = np.digitize(arrs["tilt_deg"][post], TILT_COND_EDGES) - 1
    ei = arrs["E_improper"][post]
    cnt = [int(np.sum(tb == b)) for b in range(len(TILT_COND_EDGES) - 1)]
    rec["improper_by_tilt"] = {"count": cnt,
                               "E_mean": [float(ei[tb == b].mean()) if cnt[b] else None
                                          for b in range(len(TILT_COND_EDGES) - 1)]}
    # Within-run coupling across frames > 0
    ft = arrs["tilt_deg"].mean(axis=1)
    rec["within_run"] = {"Eimp_vs_tilt": regress(ft[post], e_tot[post]), "Eimp_vs_S_CG": regress(arrs["S_CG"][post], e_tot[post]),
                         "tilt_vs_S_CG": regress(arrs["S_CG"][post], ft[post])}
    rec["series"] = {"t_ns": tns.tolist(), "S_CG": arrs["S_CG"].tolist(), "tilt_deg": ft.tolist(),
                     "E_improper_total": e_tot.tolist(), "edr_improper": edr_at.tolist(),
                     "E_angle549_total": arrs["E_angle"].sum(axis=1).tolist(),
                     "E_bond89_total": arrs["E_bond"].sum(axis=1).tolist(),
                     "improper_dp_sd_deg": np.degrees(arrs["dp_rad"]).std(axis=1, ddof=1).tolist(),
                     "improper_dp_mean_deg": np.degrees(arrs["dp_rad"]).mean(axis=1).tolist()}
    npz = {f"{t['version']}__{t['name']}__{k}": np.asarray(v, dtype=np.float32)
           for k, v in arrs.items() if k in ("dp_rad", "angle_rad", "bond_nm", "tilt_deg")}
    npz[f"{t['version']}__{t['name']}__steps"] = steps
    npz[f"{t['version']}__{t['name']}__box"] = box.astype(np.float32)
    return rec, npz, arrs


def comparisons(trials: list[dict], arrs_by_key: dict) -> dict:
    """Native/fresh/p4 minus static and tuned stock per TPR; tilt-conditioned improper residuals."""
    by = {(r["version"], r["name"]): r for r in trials}
    keys = ("improper_E_total_mean", "improper_dp_sd_deg", "improper_dp_mean_deg", "angle549_E_total_mean",
            "bond89_E_total_mean", "tilt_mean_deg", "S_CG_mean", "edr_improper_mean", "edr_minus_analytic_mean")
    out = {"pairs": []}
    for (version, name), r in by.items():
        if not r["kind"].startswith("native"):
            continue
        for ref_kind in ("stock_static", "stock_tuned"):
            refs = [x for (v, _n), x in by.items() if v == version and x["kind"] == ref_kind]
            for ref in refs:
                row = {"version": version, "candidate": name, "reference": ref["name"], "reference_kind": ref_kind}
                for half in ("all", "h1_0.5-25ns", "h2_25.5-50ns"):
                    a, b = r["stats"][half], ref["stats"][half]
                    row[half] = {k: (a[k] - b[k]) if (k in a and k in b and a[k] is not None and b[k] is not None) else None
                                 for k in keys}
                out["pairs"].append(row)
    # Pooled static-stock E_improper(tilt) curve -> expected total for each trial's own tilt distribution
    ref_e, ref_n = np.zeros(len(TILT_COND_EDGES) - 1), np.zeros(len(TILT_COND_EDGES) - 1)
    for (v, n), r in by.items():
        if r["kind"] == "stock_static":
            for b, (c, e) in enumerate(zip(r["improper_by_tilt"]["count"], r["improper_by_tilt"]["E_mean"])):
                if c:
                    ref_e[b] += c * e
                    ref_n[b] += c
    curve = np.where(ref_n > 0, ref_e / np.maximum(ref_n, 1), np.nan)
    out["static_stock_improper_by_tilt"] = {"edges_deg": TILT_COND_EDGES.tolist(), "E_mean": curve.tolist(),
                                            "count": ref_n.astype(int).tolist()}
    resid = {}
    for (v, n), r in by.items():
        a = arrs_by_key.get((v, n))
        if a is None or np.all(np.isnan(curve)):
            continue
        post = a["steps"] > 0
        tb = np.clip(np.digitize(a["tilt_deg"][post], TILT_COND_EDGES) - 1, 0, len(curve) - 1)
        covered = ~np.isnan(curve[tb])
        pred = np.where(covered, curve[tb], a["E_improper"][post]).sum(axis=1).mean()  # own value where uncovered
        resid[f"{v}:{n}"] = {"kind": r["kind"], "actual_E_total": float(a["E_improper"][post].sum(axis=1).mean()),
                             "tilt_predicted_E_total": float(pred),
                             "residual": float(a["E_improper"][post].sum(axis=1).mean() - pred),
                             "uncovered_fraction": float(1.0 - covered.mean())}
    out["tilt_conditioned_improper"] = resid
    return out


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, help="output folder (default <root>/results/opus_chol)")
    ap.add_argument("--data-root", default=None, help="root holding results/astra_gpu (default verify_equiv.ROOT)")
    ap.add_argument("--only", nargs="*", default=None, help="subset as version:name")
    ap.add_argument("--workers", type=int, default=4, help="parallel trjconv conversions")
    ap.add_argument("--force", action="store_true", help="overwrite an existing summary.json")
    args = ap.parse_args()
    t0 = time.time()
    data_root = Path(args.data_root).resolve() if args.data_root else eq.ROOT
    out = Path(args.out).resolve() if args.out else eq.ROOT / "results/opus_chol"
    if (out / "summary.json").exists() and not args.force:
        fail(f"{out / 'summary.json'} exists; use --force or a new --out")
    out.mkdir(parents=True, exist_ok=True)

    top_dir = eq.ROOT / "benchmarks" / SP.directory
    top = parse_chol(find_chol_itp(top_dir))
    gro = top_dir / SP.gro
    n, res, names = gro_names(gro)
    if n != SP.atoms:
        fail(f"pinned GRO has {n} atoms, expected {SP.atoms}")
    chol_ok = all(res[CHOL_OFF + CHOL_LEN * m + i] == "CHOL" and names[CHOL_OFF + CHOL_LEN * m + i] == CHOL_NAMES[i]
                  for m in range(N_CHOL) for i in range(CHOL_LEN))
    if not chol_ok or res[CHOL_OFF - 1] == "CHOL" or res[LGA_OFF] == "CHOL":
        fail("pinned GRO CHOL block does not match CHOL_OFF/CHOL_LEN/atom names")
    gx, _gv, gbox = nsm.read_gro(gro)
    g = chol_terms(gx[None], gbox[None], top)
    gro_info = {"path": str(gro.relative_to(eq.ROOT)), "sha256": eq.sha256(gro), "chol_block_ok": True,
                "geometry_errors_nm": dict(zip(("constraint", "vs3out"), nsm.chol_geometry_errors(gx, gbox))),
                "analytic_improper_total": float(g["E_improper"].sum()),
                "analytic_angle549_total": float(g["E_angle"].sum()),
                "analytic_bond89_total": float(g["E_bond"].sum()),
                "note": "step-0 stock 'Improper Dih.' on the v2026.4 TPR was 53.054829 (timing_A_v2026.4.json)"}

    trials = trial_list(data_root, set(args.only) if args.only else None)
    present = [t for t in trials if (t["folder"] / "md.xtc").exists()]
    missing = [t["key"] for t in trials if t not in present]
    records, npz, arrs_by_key, errors = [], {}, {}, {}
    with tempfile.TemporaryDirectory(prefix="opus_chol_", dir=out) as td:
        tmp = Path(td)
        env = clean_env(tmp)
        for t in present:
            t["data_root"] = data_root
            t["trr"] = tmp / f"{t['version']}__{t['name']}.trr"
            t["gmx"] = json.loads(t["input_json"].read_text())["stock"]["gmx"]
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            conv = dict(zip([t["key"] for t in present],
                            pool.map(lambda t: convert(t["gmx"], t["folder"] / "md.xtc", t["trr"], env), present)))
        for t in present:
            if conv[t["key"]]:
                errors[t["key"]] = conv[t["key"]]
                continue
            try:
                rec, z, a = analyse(t, top, gx, tmp)
            except Exception as exc:  # record and continue: one bad trial must not lose the rest
                errors[t["key"]] = f"{type(exc).__name__}: {exc}"
                continue
            finally:
                t["trr"].unlink(missing_ok=True)
            a["steps"] = np.array([int(round(s * 1000.0 / eq.DT)) for s in rec["series"]["t_ns"]])
            records.append(rec)
            npz.update(z)
            arrs_by_key[(t["version"], t["name"])] = a
    summary = {"tool": "opus_chol.py", "schema": 1, "created": _dt.datetime.now(_dt.timezone.utc).isoformat(),
               "root": str(eq.ROOT), "data_root": str(data_root), "diagnostic_only": True,
               "topology": top, "pinned_gro": gro_info,
               "bins": {k: v.tolist() for k, v in BINS.items()}, "tilt_condition_edges_deg": TILT_COND_EDGES.tolist(),
               "notes": ["frame 0 (shared start) excluded from stats/histograms; halves 0.5-25 and 25.5-50 ns",
                         "frames are 0.5 ns apart and correlated; treat one trial as one unit",
                         "edr_minus_analytic = EDR 'Improper Dih.' at the XTC step minus the analytic total on the "
                         "0.001 nm XTC coordinates (rounding noise only if accounting matches)"],
               "trials": records, "missing": missing, "errors": errors,
               "comparisons": comparisons(records, arrs_by_key) if records else {}}
    summary["runtime_s"] = round(time.time() - t0, 2)
    (out / "summary.json").write_text(json.dumps(r7_tree(summary), indent=1))
    np.savez_compressed(out / "series.npz", **npz)
    print(f"opus_chol: {len(records)}/{len(trials)} trials, missing {missing}, errors {list(errors)}, "
          f"{summary['runtime_s']} s -> {out / 'summary.json'}")
    return 0 if records and not errors else 1


def r7_tree(o):
    if isinstance(o, dict):
        return {str(k): r7_tree(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [r7_tree(v) for v in o]
    return r7(o)


if __name__ == "__main__":
    sys.exit(main())
