#!/usr/bin/env python3
"""System C structural + ionic validation metrics (sparse-charge ionic Martini 3 micelles), gmx5x Gate-3.

Owner: OPUS. API confirmed with ASTRA/NEON (inbox 2026-12-17 22:05):
  analyze_system_c(path, gmx_bin=None, top=None, **params) -> dict
      keys: system="C", tool, schema, nframes, steps[int], times_ps, natoms, params, topology,
            series{name: list[float]} (all finite), rdf{r_nm, r_qcl_nm, g_*}, summary, finite
  compare_struct("C", ref, cand) -> dict
      keys: system, mode ("short" | "ensemble"), ok, failures[str], checks{name: {..., ok}}, diagnostics,
            stock_nframes, candidate_nframes
CLI:
  python3 src/opus_c_metrics.py struct --traj X.xtc [--gmx G] [--top T] [--out O]
  python3 src/opus_c_metrics.py compare --stock S.json --cand C.json [--out O]      (exit 0 ok / 1 fail)

Nothing about the system is hardcoded. The topology (.top/.itp via src/opus_ewald_ref.parse_topology) defines:
  amphiphiles  = multi-bead molecule types that carry charged beads AND apolar tail beads
  Q beads      = charged beads of amphiphiles;   tail beads = amphiphile beads whose atomtype matches tail_regex
  counterions  = single-bead molecules whose charge sign is opposite to the amphiphile net charge
A trajectory may hold the whole system or a leading block of whole molecules (e.g. NONWATER); every atom left
out must be neutral (checked). Frames come from neon_struct_metrics.iter_frames (same gmx trjconv path), and
the means and SEs come from neon_struct_metrics.mean_check / standard_error_ips (the IPS estimator of
verify_equiv).

Metrics per frame:
  micelles: contact clustering of amphiphiles via tail beads at d_tail (0.60 primary, 0.70 alt) and all beads
            at d_all (diagnostic: headgroup "kissing"); N_clusters, n_agg (mean size of clusters with >= 2
            members), N_agg_w = sum s^2 / sum s, s_max, f_max = s_max/N, f_monomer
  R_g       mass-weighted radius of gyration of each primary micelle with >= rg_min_size members (unwrapped about
            its circular-mean centre); number mean and size-weighted mean
  ionic:    beta_counterion = fraction of counterions whose nearest Q bead is within r_cond;
            N_coord_QCL = Q-counterion pairs within r_cond per Q bead; beta at diagnostic cutoffs
  RDFs:     g_com_com (amphiphile COM), g_tail_tail, g_Q_CL (fine bins), g_Q_Q, g_CL_CL
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from neon_struct_metrics import iter_frames, mean_check, min_image, standard_error_ips  # noqa: E402
from opus_ewald_ref import parse_topology  # noqa: E402

ROOT = HERE.parent
DEFAULT_TOP = ROOT / "benchmarks" / "sp2_surf762_pme" / "system.top"
SCHEMA = 1
DEFAULT_PARAMS = {
    "r_max": 3.0,            # nm, RDF range
    "dr": 0.02,              # nm, RDF bin (com, tail, Q-Q, CL-CL)
    "dr_qcl": 0.01,          # nm, g_Q_CL bin (sharp first shell at ~0.375 nm)
    "d_tail": [0.60, 0.70],  # nm, tail-contact clustering (first = primary)
    "d_all": 0.60,           # nm, all-bead clustering (diagnostic only)
    "r_cond": 0.58,          # nm, condensation cutoff = first minimum of g_Q_CL (prod.gro); lock before candidates
    "r_cond_diag": [0.50, 0.70, 0.80],
    "rg_min_size": 5,
    "tail_regex": r"^[ST]?C[1-4]$",  # Martini 3 apolar C1-C4 (incl. S/T sizes)
    "min_frames_ensemble": 20,
}
# Proposed gates (NEON locks exact values before any candidate run): name -> (rel_floor, rel_cap, abs_floor, abs_cap)
GATES_MEAN = {
    "n_agg": (0.05, 0.15, 0.0, 0.0),
    "N_agg_w": (0.05, 0.15, 0.0, 0.0),
    "N_clusters": (0.05, 0.15, 1.0, 3.0),
    "f_max": (0.05, 0.15, None, None),  # abs floor/cap = 2/N, 6/N (discreteness)
    "f_monomer": (0.05, 0.15, 0.01, 0.03),
    "R_g_mean_nm": (0.05, 0.15, 0.0, 0.0),
    "tail07_N_agg_w": (0.05, 0.15, 0.0, 0.0),
    "beta_counterion": (0.0, 0.0, 0.03, 0.09),
    "N_coord_QCL": (0.05, 0.15, 0.0, 0.0),
}
GATE_RDF_L2 = 0.05
GATE_RDF_BIN_NM = 0.10  # L2/RMSE gates compare shell-volume re-binned RDFs (fine bins kept for peaks)
GATE_PEAK_SHIFT_NM = 0.02


# ---------------------------------------------------------------------------------------------- topology
def classify(top: Path, natoms_traj: int, tail_regex: str) -> dict:
    t = parse_topology(top)
    q, types, masses, molid, molname = t["q"], t["types"], t["masses"], t["molid"], t["molname"]
    ntot = len(q)
    if natoms_traj > ntot:
        raise ValueError(f"trajectory has {natoms_traj} atoms > topology {ntot}")
    if natoms_traj < ntot:
        if molid[natoms_traj - 1] == molid[natoms_traj]:
            raise ValueError("trajectory subset splits a molecule")
        if np.any(q[natoms_traj:] != 0.0):
            raise ValueError("atoms missing from the trajectory carry charge; cannot analyse ionic structure")
    sub = slice(0, natoms_traj)
    q, molid = q[sub], molid[sub]
    types, masses, molname = types[:natoms_traj], masses[:natoms_traj], molname[:natoms_traj]
    tail_re = re.compile(tail_regex)
    is_tail_type = np.array([bool(tail_re.match(ty)) for ty in types])
    # amphiphile molecule types
    amph_types = []
    for name in dict.fromkeys(molname):
        m = np.array([mn == name for mn in molname])
        nper = t["mol_natoms"][name]
        if nper >= 2 and np.any(q[m] != 0.0) and np.any(is_tail_type[m]):
            amph_types.append(name)
    if len(amph_types) != 1:
        raise ValueError(f"expected exactly one amphiphile molecule type, found {amph_types}")
    amph = amph_types[0]
    is_amph = np.array([mn == amph for mn in molname])
    amph_atoms = np.flatnonzero(is_amph)
    nper = t["mol_natoms"][amph]
    if len(amph_atoms) % nper or np.any(np.diff(amph_atoms) != 1):
        raise ValueError("amphiphile atoms must be contiguous whole molecules")
    n_amph = len(amph_atoms) // nper
    q_net = float(np.sum(q[amph_atoms[:nper]]))
    sign = np.sign(q_net)
    ci_types = sorted({molname[i] for i in range(natoms_traj)
                       if t["mol_natoms"][molname[i]] == 1 and q[i] != 0.0 and np.sign(q[i]) == -sign})
    ci = np.flatnonzero(np.array([mn in ci_types for mn in molname]))
    qb = amph_atoms[q[amph_atoms] != 0.0]
    tail = amph_atoms[is_tail_type[amph_atoms]]
    local = np.arange(nper)
    return {
        "natoms_total": ntot, "natoms_traj": natoms_traj, "amph_moltype": amph, "n_amph": n_amph,
        "beads_per_amph": nper, "amph_net_charge": q_net, "amph_first": int(amph_atoms[0]),
        "q_local": [int(i) for i in local[q[amph_atoms[:nper]] != 0.0]],
        "tail_local": [int(i) for i in local[is_tail_type[amph_atoms[:nper]]]],
        "tail_types": sorted({types[i] for i in tail}), "counterion_moltypes": ci_types,
        "n_Q": int(len(qb)), "n_counterions": int(len(ci)), "n_tail": int(len(tail)),
        "_amph_atoms": amph_atoms, "_qb": qb, "_ci": ci, "_tail": tail, "_masses": masses,
    }


# ---------------------------------------------------------------------------------------------- per frame
def _clusters(pairs_mol: np.ndarray, n: int) -> np.ndarray:
    if len(pairs_mol):
        adj = csr_matrix((np.ones(len(pairs_mol), dtype=np.int8), (pairs_mol[:, 0], pairs_mol[:, 1])), shape=(n, n))
        _, lab = connected_components(adj, directed=False)
    else:
        lab = np.arange(n)
    return np.bincount(lab)


def _cluster_series(sizes: np.ndarray, n: int) -> dict:
    mic = sizes[sizes >= 2]
    return {"N_clusters": float(len(sizes)), "n_agg": float(mic.mean()) if len(mic) else 1.0,
            "N_agg_w": float(np.sum(sizes.astype(np.float64) ** 2) / n), "s_max": float(sizes.max()),
            "f_max": float(sizes.max() / n), "f_monomer": float(np.sum(sizes == 1) / n)}


def _mol_pairs(xs, idx, molof, cut, box):
    tree = cKDTree(xs[idx], boxsize=box)
    pr = tree.query_pairs(cut, output_type="ndarray")
    if not len(pr):
        return np.empty((0, 2), dtype=np.int64), np.empty(0)
    d = np.linalg.norm(min_image(xs[idx[pr[:, 1]]] - xs[idx[pr[:, 0]]], box), axis=1)
    mp = np.stack([molof[idx[pr[:, 0]]], molof[idx[pr[:, 1]]]], 1)
    keep = mp[:, 0] != mp[:, 1]
    return mp[keep], d[keep]


def _rg(xs, atoms, masses, box):
    x = xs[atoms]
    th = 2.0 * math.pi * x / box
    centre = box * (np.arctan2(-np.mean(np.sin(th), 0), -np.mean(np.cos(th), 0)) + math.pi) / (2.0 * math.pi)
    d = min_image(x - centre, box)
    m = masses[atoms]
    com = (m[:, None] * d).sum(0) / m.sum()
    return float(math.sqrt(max(float((m * ((d - com) ** 2).sum(1)).sum() / m.sum()), 0.0)))


def _dtag(d: float) -> str:
    """0.60 -> '06', 0.70 -> '07' (System B naming); 0.65 -> '065'."""
    c = int(round(100.0 * float(d)))
    return f"{c // 10:02d}" if c % 10 == 0 else f"{c:03d}"


def _qinterp(r, g, i) -> float:
    """Vertex of the parabola through bins i-1, i, i+1 (bin centre at the edges of the range)."""
    if i <= 0 or i >= len(g) - 1:
        return float(r[i])
    den = g[i - 1] - 2.0 * g[i] + g[i + 1]
    off = 0.5 * (g[i - 1] - g[i + 1]) / den if den != 0.0 else 0.0
    return float(r[i] + max(-0.5, min(0.5, off)) * (r[1] - r[0]))


def _rebin(r, g, width):
    """Shell-volume-weighted re-binning of a fine RDF (exact for the underlying pair counts)."""
    r, g = np.asarray(r, dtype=np.float64), np.asarray(g, dtype=np.float64)
    dr = float(r[1] - r[0])
    f = max(1, int(round(width / dr)))
    n = (len(r) // f) * f
    lo, hi = r[:n] - 0.5 * dr, r[:n] + 0.5 * dr
    vol = (hi ** 3 - lo ** 3).reshape(-1, f)
    return r[:n].reshape(-1, f).mean(1), (g[:n].reshape(-1, f) * vol).sum(1) / vol.sum(1)


def _hist_pairs(d, edges):
    h, _ = np.histogram(d, bins=edges)
    return h.astype(np.float64)


def analyze_system_c(path: Path, gmx_bin: str | None = None, top: Path | None = None, **params) -> dict:
    P = dict(DEFAULT_PARAMS)
    P.update({k: v for k, v in params.items() if v is not None})
    top = Path(top) if top is not None else DEFAULT_TOP
    edges = np.arange(0.0, P["r_max"] + 0.5 * P["dr"], P["dr"])
    edges_q = np.arange(0.0, P["r_max"] + 0.5 * P["dr_qcl"], P["dr_qcl"])
    shell = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    shell_q = (4.0 / 3.0) * math.pi * (edges_q[1:] ** 3 - edges_q[:-1] ** 3)
    acc = {k: np.zeros(len(shell)) for k in ("g_com_com", "g_tail_tail", "g_Q_Q", "g_CL_CL")}
    acc["g_Q_CL"] = np.zeros(len(shell_q))
    T = None
    steps, times, series = [], [], {}
    d_tail = [float(v) for v in P["d_tail"]]
    tags = [f"tail{_dtag(d)}" for d in d_tail]
    if len(set(tags)) != len(tags):
        raise ValueError(f"d_tail values collide in series names: {d_tail}")

    def put(k, v):
        series.setdefault(k, []).append(float(v))

    for step, t, box, x in iter_frames(Path(path), gmx_bin):
        box = np.asarray(box, dtype=np.float64).reshape(-1)[:3]
        if T is None:
            T = classify(top, x.shape[0], P["tail_regex"])
            amph, qb, ci, tail, masses = T["_amph_atoms"], T["_qb"], T["_ci"], T["_tail"], T["_masses"]
            n, nper = T["n_amph"], T["beads_per_amph"]
            molof = np.full(x.shape[0], -1, dtype=np.int64)
            molof[amph] = (amph - amph[0]) // nper
        if x.shape[0] != T["natoms_traj"]:
            raise ValueError(f"frame atom count changed: {x.shape[0]} vs {T['natoms_traj']}")
        xs = np.minimum(np.mod(x, box), np.nextafter(box, 0.0))
        vol = float(np.prod(box))
        # clustering (tail contacts at each d_tail; all-bead diagnostic)
        mp, md = _mol_pairs(xs, tail, molof, max(d_tail), box)
        primary_sizes, primary_lab = None, None
        for d, tag in zip(d_tail, tags):
            sel = mp[md <= d]
            sizes = _clusters(sel, n)
            for k, v in _cluster_series(sizes, n).items():
                put(f"{tag}_{k}", v)
            if primary_sizes is None:
                primary_sizes = sizes
                if len(sel):
                    adj = csr_matrix((np.ones(len(sel), dtype=np.int8), (sel[:, 0], sel[:, 1])), shape=(n, n))
                    _, primary_lab = connected_components(adj, directed=False)
                else:
                    primary_lab = np.arange(n)
        amp, amd = _mol_pairs(xs, amph, molof, P["d_all"], box)
        for k, v in _cluster_series(_clusters(amp[amd <= P["d_all"]], n), n).items():
            put(f"all{_dtag(P['d_all'])}_{k}", v)
        # R_g of primary micelles
        rgs, ws = [], []
        for lab in np.flatnonzero(primary_sizes >= P["rg_min_size"]):
            mols = np.flatnonzero(primary_lab == lab)
            atoms = (amph[0] + mols[:, None] * nper + np.arange(nper)[None, :]).reshape(-1)
            rgs.append(_rg(xs, atoms, masses, box))
            ws.append(len(mols))
        put("R_g_mean_nm", np.mean(rgs) if rgs else 0.0)
        put("R_g_w_nm", np.average(rgs, weights=ws) if rgs else 0.0)
        put("n_micelles_rg", len(rgs))
        # COM-COM, tail-tail, Q-Q, CL-CL RDFs
        mx = xs[amph].reshape(n, nper, 3)
        rel = min_image(mx - mx[:, :1, :], box)
        mw = masses[amph[:nper]]
        com = np.minimum(np.mod(mx[:, 0, :] + np.tensordot(rel, mw, axes=([1], [0])) / mw.sum(), box), np.nextafter(box, 0.0))
        for key, pts in (("g_com_com", com), ("g_tail_tail", xs[tail]), ("g_Q_Q", xs[qb]), ("g_CL_CL", xs[ci])):
            pr = cKDTree(pts, boxsize=box).query_pairs(P["r_max"], output_type="ndarray")
            npts = len(pts)
            if len(pr):
                d = np.linalg.norm(min_image(pts[pr[:, 1]] - pts[pr[:, 0]], box), axis=1)
                acc[key] += _hist_pairs(d, edges) / ((npts * (npts - 1) / (2.0 * vol)) * shell)
        # Q-counterion RDF, condensation, coordination
        tq = cKDTree(xs[qb], boxsize=box)
        sdm = tq.sparse_distance_matrix(cKDTree(xs[ci], boxsize=box), P["r_max"], output_type="ndarray")
        dqc = sdm["v"]
        acc["g_Q_CL"] += _hist_pairs(dqc, edges_q) / ((len(qb) * len(ci) / vol) * shell_q)
        dn, _ = tq.query(xs[ci], k=1)
        put("beta_counterion", np.mean(dn <= P["r_cond"]))
        put("N_coord_QCL", np.sum(dqc <= P["r_cond"]) / len(qb))
        for rc in P["r_cond_diag"]:
            put(f"beta_r{int(round(100 * rc)):03d}", np.mean(dn <= rc))
        put("volume_nm3", vol)
        steps.append(int(step))
        times.append(float(t))
    if T is None:
        raise ValueError(f"no frames in {path}")
    nf = len(steps)
    rdf = {k: (v / nf).tolist() for k, v in acc.items()}
    r_mid = 0.5 * (edges[1:] + edges[:-1])
    rq_mid = 0.5 * (edges_q[1:] + edges_q[:-1])
    # aliases for the primary clustering
    prim = tags[0]
    for k in ("N_clusters", "n_agg", "N_agg_w", "s_max", "f_max", "f_monomer"):
        series[k] = list(series[f"{prim}_{k}"])
    gq = np.asarray(rdf["g_Q_CL"])
    gsm = np.convolve(gq, np.ones(5) / 5.0, mode="same")
    ipk = int(np.argmax(gsm))
    win = max(1, int(round(0.3 / P["dr_qcl"])))
    imin = ipk + int(np.argmin(gsm[ipk:ipk + win])) if ipk + 1 < len(gsm) else ipk
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                   "se_ips": standard_error_ips(np.asarray(v))[0]} for k, v in series.items()}
    gc, gt = np.asarray(rdf["g_com_com"]), np.asarray(rdf["g_tail_tail"])
    summary.update({
        "g_Q_CL_first_peak_r_nm": _qinterp(rq_mid, gsm, ipk), "g_Q_CL_first_peak_val": float(gq[ipk]),
        "g_Q_CL_first_min_r_nm": _qinterp(rq_mid, gsm, imin), "g_Q_CL_first_min_val_smoothed": float(gsm[imin]),
        "g_com_first_peak_r_nm": float(r_mid[int(np.argmax(gc))]),
        "g_tail_first_peak_r_nm": float(r_mid[int(np.argmax(gt))]),
    })
    finite = all(np.all(np.isfinite(np.asarray(v, dtype=np.float64))) for v in series.values()) and all(
        np.all(np.isfinite(np.asarray(v))) for v in rdf.values())
    topo = {k: v for k, v in T.items() if not k.startswith("_")}
    return {"system": "C", "tool": "src/opus_c_metrics.py", "schema": SCHEMA, "source": str(path),
            "nframes": nf, "steps": steps, "times_ps": times, "natoms": int(T["natoms_traj"]),
            "params": P, "topology": topo, "series": series,
            "rdf": {"r_nm": r_mid.tolist(), "r_qcl_nm": rq_mid.tolist(), **rdf}, "summary": summary, "finite": bool(finite)}


# ---------------------------------------------------------------------------------------------- compare
def _r2_rel_l2(r, a, b):
    w = np.asarray(r) ** 2
    a, b = np.asarray(a), np.asarray(b)
    return float(math.sqrt(np.sum(w * (b - a) ** 2) / max(float(np.sum(w * a * a)), 1e-12)))


def compare_struct(key: str, stock: dict, cand: dict) -> dict:
    if key != "C" or stock.get("system") != "C" or cand.get("system") != "C":
        raise ValueError("compare_struct here handles System C JSONs only")
    checks: dict[str, dict] = {}
    diag: dict[str, dict] = {}
    ns, nc = int(stock["nframes"]), int(cand["nframes"])
    checks["xtc_natoms"] = {"stock": stock["natoms"], "candidate": cand["natoms"], "ok": stock["natoms"] == cand["natoms"]}
    checks["xtc_nframes"] = {"stock": ns, "candidate": nc, "ok": ns == nc}
    checks["xtc_steps"] = {"stock_first_last": [stock["steps"][0], stock["steps"][-1]],
                           "candidate_first_last": [cand["steps"][0], cand["steps"][-1]],
                           "ok": list(stock["steps"]) == list(cand["steps"])}

    def cadence(st):
        d = np.diff(np.asarray(st, dtype=np.int64))
        return (int(d[0]) if len(d) else None), bool(len(d) == 0 or np.all(d == d[0]))

    cs, us = cadence(stock["steps"])
    cc, uc = cadence(cand["steps"])
    checks["xtc_cadence"] = {"stock": cs, "candidate": cc, "uniform": [us, uc], "ok": us and uc and cs == cc}
    fin_c = bool(cand.get("finite", False)) and all(
        np.all(np.isfinite(np.asarray(v, dtype=np.float64))) for v in cand["series"].values())
    checks["xtc_finite"] = {"candidate": fin_c, "stock": bool(stock.get("finite", False)), "ok": fin_c}
    if stock["steps"] and cand["steps"] and stock["steps"][0] == cand["steps"][0]:
        worst, worst_k = 0.0, None
        for k, v in stock["series"].items():
            if k in cand["series"] and len(cand["series"][k]):
                a, b = float(v[0]), float(cand["series"][k][0])
                e = abs(a - b) / max(1.0, abs(a))
                if e > worst:
                    worst, worst_k = e, k
        checks["xtc_step0_match"] = {"step": stock["steps"][0], "max_rel_diff": worst, "worst": worst_k,
                                     "limit": 1e-6, "ok": worst <= 1e-6}
    mode = "ensemble" if min(ns, nc) >= int(stock["params"].get("min_frames_ensemble", 20)) else "short"
    if mode == "short":
        diag["per_frame"] = {k: {"stock": stock["series"][k], "candidate": cand["series"].get(k)}
                             for k in ("n_agg", "N_agg_w", "N_clusters", "R_g_mean_nm", "beta_counterion", "N_coord_QCL")
                             if k in stock["series"]}
    else:
        n_amph = int(stock["topology"]["n_amph"])
        for k, (rf, rc, af, ac) in GATES_MEAN.items():
            if k not in stock["series"] or k not in cand["series"]:
                checks[k] = {"ok": False, "reason": "series missing"}
                continue
            m = abs(float(np.mean(stock["series"][k])))
            if k == "f_max":
                af, ac = 2.0 / n_amph, 6.0 / n_amph
            floor, cap = max(rf * m, af), max(rc * m, ac)
            res = mean_check(stock["series"][k], cand["series"][k], floor, cap)
            res.update({"floor": floor, "cap": cap})
            checks[k] = res
        r, rq = stock["rdf"]["r_nm"], stock["rdf"]["r_qcl_nm"]
        if list(r) != list(cand["rdf"]["r_nm"]) or list(rq) != list(cand["rdf"]["r_qcl_nm"]):
            raise ValueError("stock and candidate RDF grids differ (different params)")
        w = GATE_RDF_BIN_NM

        def rb(key, grid):
            rr, a = _rebin(grid, stock["rdf"][key], w)
            return rr, a, _rebin(grid, cand["rdf"][key], w)[1]

        v = _r2_rel_l2(*rb("g_com_com", r))
        checks["rdf_com_r2_rel_l2"] = {"value": v, "limit": GATE_RDF_L2, "bin_nm": w, "ok": v <= GATE_RDF_L2}
        _, ts, tc = rb("g_tail_tail", r)
        rel = float(np.sqrt(np.mean((tc - ts) ** 2)) / max(float(ts.max()), 1.0))
        checks["rdf_tail_rel_rmse"] = {"value": rel, "limit": GATE_RDF_L2, "bin_nm": w, "ok": rel <= GATE_RDF_L2}
        v = _r2_rel_l2(*rb("g_Q_CL", rq))
        checks["rdf_qcl_r2_rel_l2"] = {"value": v, "limit": GATE_RDF_L2, "bin_nm": w, "ok": v <= GATE_RDF_L2}
        diag["rdf_fine_bins"] = {k: _r2_rel_l2(rq if k == "g_Q_CL" else r, stock["rdf"][k], cand["rdf"][k])
                                 for k in ("g_com_com", "g_Q_CL")}
        dpk = abs(cand["summary"]["g_Q_CL_first_peak_r_nm"] - stock["summary"]["g_Q_CL_first_peak_r_nm"])
        checks["rdf_qcl_first_peak_shift_nm"] = {"abs_delta": dpk, "limit": GATE_PEAK_SHIFT_NM,
                                                 "ok": dpk <= GATE_PEAK_SHIFT_NM + 1e-12}
        for g in ("g_Q_Q", "g_CL_CL"):
            diag[f"rdf_{g}_r2_rel_l2"] = {"value": _r2_rel_l2(*rb(g, r))}
        for k in stock["series"]:
            if (k.startswith("all") or k.startswith("beta_r")) and k in cand["series"]:
                m = abs(float(np.mean(stock["series"][k])))
                diag[k] = mean_check(stock["series"][k], cand["series"][k], max(0.05 * m, 1e-12), max(0.15 * m, 1e-12))
    failures = [k for k, v in checks.items() if not v.get("ok", False)]
    return {"system": "C", "mode": mode, "ok": not failures, "failures": failures, "checks": checks,
            "diagnostics": diag, "stock_nframes": ns, "candidate_nframes": nc}


# ---------------------------------------------------------------------------------------------- CLI
def _write(obj: dict, out: str | None) -> None:
    txt = json.dumps(obj, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    if out:
        p = Path(out)
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
        p.write_text(txt + "\n")
    else:
        print(txt)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("struct")
    ps.add_argument("--system", choices=("C",), default="C")
    ps.add_argument("--traj", type=Path, required=True)
    ps.add_argument("--gmx", default=None)
    ps.add_argument("--top", type=Path, default=None)
    ps.add_argument("--r-cond", type=float, default=None)
    ps.add_argument("--out", default=None)
    pc = sub.add_parser("compare")
    pc.add_argument("--system", choices=("C",), default="C")
    pc.add_argument("--stock", type=Path, required=True)
    pc.add_argument("--cand", type=Path, required=True)
    pc.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "struct":
        obj = analyze_system_c(a.traj, a.gmx, a.top, r_cond=a.r_cond)
        _write(obj, a.out)
        return 0 if obj["finite"] else 1
    obj = compare_struct("C", json.loads(a.stock.read_text()), json.loads(a.cand.read_text()))
    _write(obj, a.out)
    return 0 if obj["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
