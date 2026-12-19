#!/usr/bin/env python3
"""G4 multi-seed TOST equivalence scorer, WAT TIP3P NPT/NVE scorer, and RDF/cluster helpers.

Implements GROMACS-validation.md sections 13, 14, and 15:
  - Positive-paired-sum integrated autocorrelation (Geyer IPS) -> ESS (require >= 20/trace).
  - Half-window difference & sustained-trend stationarity check + blocking SE plateau.
  - Paired 90% two-sided t CI (alpha=0.05 TOST) + 95% estimation CI + LOSO + seed bootstrap.
  - Three outcomes: PASS (all primary 90% CIs strictly inside bands & prerequisites hold),
    FAIL (hard defect or interval wholly beyond a boundary), INCONCLUSIVE (otherwise).
  - Intersection across all primary endpoints per system; Holm-Bonferroni for selected families.
  - Separate S-L and P-L diagnostic reporting (NEVER substitutes L for a failed S comparison!).
  - WAT TIP3P NVE drift [E(t) - E(20 ps)] / [60,000 * R * 300] and NPT density vs 997 kg/m^3.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import R_KJ_MOL_K, write_json  # noqa: E402
from thresholds import (  # noqa: E402
    EquivalenceEndpoint,
    G4_CI_ALPHA_EQUIV,
    G4_CI_ALPHA_EST,
    G4_CONFIRMATORY_N,
    G4_ENDPOINT_MAP,
    G4_MIN_ESS_PER_TRACE,
    WAT_DOF_NOMINAL,
    WAT_IAPWS_DENSITY_300K,
    WAT_NVE_REF_PS,
    WAT_TEMP_K,
    primary_endpoints_for_system,
)


def ess_geyer_ips(series: np.ndarray) -> dict[str, float]:
    """Estimate integrated autocorrelation and ESS via Geyer initial positive paired sums."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    if n < 4 or not np.all(np.isfinite(x)):
        return {"n": float(n), "tau_int": float("nan"), "ess": 0.0}
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    if var <= 1e-30:
        # Degenerate constant trace
        return {"n": float(n), "tau_int": float("nan"), "ess": 0.0}
    # FFT autocorrelation (exact O(n log n))
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, n=nfft)
    acf_full = np.fft.irfft(f * np.conjugate(f), n=nfft)[:n]
    acf = acf_full / (np.arange(n, 0, -1) * var)
    # Initial positive sequence over adjacent pairs Gamma_k = rho_{2k} + rho_{2k+1}
    gamma_sum = 0.0
    for k in range(n // 2):
        g = float(acf[2 * k] + acf[2 * k + 1])
        if g <= 0.0:
            break
        gamma_sum += g
    g_int = max(1.0, -1.0 + 2.0 * gamma_sum)  # statistical inefficiency g = 1 + 2*sum_{t>=1} rho_t
    return {"n": float(n), "tau_int": 0.5 * g_int, "g": g_int, "ess": float(n / g_int)}


def blocking_se_plateau(series: np.ndarray) -> dict[str, Any]:
    """Double block length until standard error plateaus (section 13)."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    levels: list[dict[str, float]] = []
    b = 1
    while n // b >= 4:
        nb = n // b
        means = x[: nb * b].reshape(nb, b).mean(axis=1)
        se = float(np.std(means, ddof=1) / math.sqrt(nb))
        levels.append({"block_len": float(b), "n_blocks": float(nb), "se": se})
        b *= 2
    plateau_se = max((lv["se"] for lv in levels), default=float("nan"))
    plateaued = False
    for i in range(1, len(levels)):
        if levels[i - 1]["se"] > 0 and abs(levels[i]["se"] - levels[i - 1]["se"]) / levels[i - 1]["se"] <= 0.10:
            plateaued = True
            plateau_se = levels[i]["se"]
    return {"levels": levels, "plateaued": plateaued, "se": plateau_se}


def trace_stationarity(series: np.ndarray, margin_halfwidth: float) -> dict[str, Any]:
    """Check ESS >= 20 and half-window / linear-trend drift <= practical margin."""
    x = np.asarray(series, dtype=np.float64)
    n = len(x)
    ess_info = ess_geyer_ips(x)
    mid = n // 2
    half_diff = float(abs(np.mean(x[mid:]) - np.mean(x[:mid]))) if mid >= 2 else float("inf")
    t_norm = np.linspace(0.0, 1.0, n)
    slope = float(np.polyfit(t_norm, x, 1)[0]) if n >= 3 else float("inf")
    trend_span = abs(slope)  # total linear shift across retained window
    ok_ess = math.isfinite(ess_info["ess"]) and ess_info["ess"] >= G4_MIN_ESS_PER_TRACE
    ok_stat = half_diff <= margin_halfwidth and trend_span <= margin_halfwidth
    return {
        "n": n,
        "mean": float(np.mean(x)) if n else float("nan"),
        "sd": float(np.std(x, ddof=1)) if n > 1 else float("nan"),
        "ess": ess_info["ess"],
        "tau_int": ess_info["tau_int"],
        "half_window_abs_diff": half_diff,
        "linear_trend_span": trend_span,
        "ok_ess": ok_ess,
        "ok_stationary": ok_stat,
        "ok": ok_ess and ok_stat,
    }


def score_paired_endpoint(
    endpoint: EquivalenceEndpoint,
    s_means: list[float],
    p_means: list[float],
    *,
    min_trace_ess: float | None = None,
    stationary_ok: bool = True,
    hard_defect: bool = False,
    n_boot: int = 2000,
    boot_seed: int = 18122026,
    confirmatory_n: int = G4_CONFIRMATORY_N,
) -> dict[str, Any]:
    """Evaluate one endpoint across matched independent seeds with TOST 90% paired t CI."""
    if hard_defect:
        return {"endpoint": endpoint.key, "verdict": "FAIL", "reason": "hard_defect", "n": min(len(s_means), len(p_means))}
    if len(s_means) != len(p_means) or len(s_means) < 2:
        return {"endpoint": endpoint.key, "verdict": "INCONCLUSIVE", "reason": "insufficient_or_unmatched_pairs", "n": min(len(s_means), len(p_means))}
    sa = np.asarray(s_means, dtype=np.float64)
    pa = np.asarray(p_means, dtype=np.float64)
    if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(pa))):
        return {"endpoint": endpoint.key, "verdict": "INCONCLUSIVE", "reason": "nonfinite_values", "n": len(sa)}

    n = len(sa)
    df = n - 1
    if endpoint.kind == "ratio":
        if np.any(sa <= 0) or np.any(pa <= 0):
            return {"endpoint": endpoint.key, "verdict": "INCONCLUSIVE", "reason": "nonpositive_ratio_value", "n": n}
        d = np.log(pa / sa)
        lo_band = math.log(endpoint.low)
        hi_band = math.log(endpoint.high)
    else:
        d = pa - sa
        lo_band = endpoint.low
        hi_band = endpoint.high

    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    if not math.isfinite(sd_d):
        return {"endpoint": endpoint.key, "verdict": "INCONCLUSIVE", "reason": "nonfinite_sd", "n": n}

    se = sd_d / math.sqrt(n)
    t90 = float(student_t.ppf(1.0 - G4_CI_ALPHA_EQUIV / 2.0, df))
    t95 = float(student_t.ppf(1.0 - G4_CI_ALPHA_EST / 2.0, df))
    lo90, hi90 = mean_d - t90 * se, mean_d + t90 * se
    lo95, hi95 = mean_d - t95 * se, mean_d + t95 * se

    # TOST p-value (max of two one-sided t-tests)
    if se > 0:
        t_low = (mean_d - lo_band) / se
        t_high = (hi_band - mean_d) / se
        p_tost = float(max(student_t.sf(t_low, df), student_t.sf(t_high, df)))
    else:
        p_tost = 0.0 if (lo_band < mean_d < hi_band) else 1.0

    # Leave-one-seed-out direction
    loso_means = [float(np.mean(np.delete(d, i))) for i in range(n)]
    loso_same_sign = all((m >= 0) == (mean_d >= 0) for m in loso_means) or all(m == 0 for m in loso_means)

    # Deterministic seed-level bootstrap 90% percentile CI
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = d[idx].mean(axis=1)
    blo90, bhi90 = float(np.percentile(bmeans, 5.0)), float(np.percentile(bmeans, 95.0))

    def xf(v: float) -> float:
        return math.exp(v) if endpoint.kind == "ratio" else v

    worst_idx = int(np.argmax(np.abs(d)))
    reasons: list[str] = []
    if n < confirmatory_n:
        reasons.append(f"n={n}<{confirmatory_n}")
    if sd_d == 0.0 and not (lo_band < mean_d < hi_band):
        reasons.append("degenerate_zero_sd_outside_band")
    elif sd_d == 0.0:
        reasons.append("degenerate_zero_sd")
    if min_trace_ess is not None and min_trace_ess < G4_MIN_ESS_PER_TRACE:
        reasons.append(f"low_ess:{min_trace_ess:.2f}<{G4_MIN_ESS_PER_TRACE}")
    if not stationary_ok:
        reasons.append("nonstationary_or_trend")

    wholly_outside = (hi90 < lo_band) or (lo90 > hi_band)
    strictly_inside = (lo90 > lo_band) and (hi90 < hi_band)

    if wholly_outside and n >= confirmatory_n and stationary_ok and (min_trace_ess is None or min_trace_ess >= G4_MIN_ESS_PER_TRACE):
        verdict = "FAIL"
        reasons.append("ci90_wholly_outside_band")
    elif strictly_inside and not reasons:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
        if not strictly_inside and not reasons:
            reasons.append("ci90_overlaps_boundary")

    return {
        "endpoint": endpoint.key,
        "kind": endpoint.kind,
        "units": endpoint.units,
        "primary": endpoint.primary,
        "n": n,
        "s_mean": float(np.mean(sa)),
        "p_mean": float(np.mean(pa)),
        "effect": xf(mean_d),
        "ci90": [xf(lo90), xf(hi90)],
        "ci95": [xf(lo95), xf(hi95)],
        "boot_ci90": [xf(blo90), xf(bhi90)],
        "margin": [endpoint.low, endpoint.high],
        "worst_seed_index": worst_idx,
        "worst_seed_effect": xf(float(d[worst_idx])),
        "p_tost": p_tost,
        "loso_same_sign": loso_same_sign,
        "min_trace_ess": min_trace_ess,
        "stationary_ok": stationary_ok,
        "verdict": verdict,
        "reasons": reasons,
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for selected family claims."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def score_system_g4(
    system: str,
    endpoint_data: dict[str, dict[str, Any]],
    *,
    hard_defect: bool = False,
    l_diagnostics: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Intersection-union G4 verdict across ALL primary endpoints for one system.

    l_diagnostics (S-L and P-L) are reported strictly as separate columns and NEVER
    overwrite or rescue a failed/inconclusive P-S verdict.
    """
    if hard_defect:
        return {"system": system, "verdict": "FAIL", "reason": "hard_defect", "endpoints": {}}
    req = primary_endpoints_for_system(system)
    results: dict[str, Any] = {}
    missing_primary: list[str] = []
    for ep in req:
        if ep.key not in endpoint_data:
            missing_primary.append(ep.key)
            results[ep.key] = {"endpoint": ep.key, "primary": True, "verdict": "INCONCLUSIVE", "reasons": ["missing_endpoint"]}
            continue
        d = endpoint_data[ep.key]
        results[ep.key] = score_paired_endpoint(
            ep,
            d["s_means"],
            d["p_means"],
            min_trace_ess=d.get("min_trace_ess"),
            stationary_ok=bool(d.get("stationary_ok", True)),
            hard_defect=bool(d.get("hard_defect", False)),
        )
    # Include any non-primary (e.g., micelle assembly) endpoints separately
    secondary: dict[str, Any] = {}
    for k, d in endpoint_data.items():
        if k in G4_ENDPOINT_MAP and not G4_ENDPOINT_MAP[k].primary:
            secondary[k] = score_paired_endpoint(
                G4_ENDPOINT_MAP[k], d["s_means"], d["p_means"],
                min_trace_ess=d.get("min_trace_ess"),
                stationary_ok=bool(d.get("stationary_ok", True)),
            )

    prim_verdicts = [results[ep.key]["verdict"] for ep in req]
    if any(v == "FAIL" for v in prim_verdicts):
        overall = "FAIL"
    elif all(v == "PASS" for v in prim_verdicts) and not missing_primary:
        overall = "PASS"
    else:
        overall = "INCONCLUSIVE"

    pvals = {k: v["p_tost"] for k, v in results.items() if "p_tost" in v}
    holm = holm_bonferroni(pvals) if pvals else {}

    return {
        "system": system,
        "verdict": overall,
        "missing_primary": missing_primary,
        "primary_endpoints": results,
        "secondary_endpoints": secondary,
        "holm_adjusted_p": holm,
        "l_control_diagnostics": l_diagnostics or {},
        "note": "Primary verdict uses P vs S strictly; L diagnostics never rescue a failed S comparison.",
    }


def score_wat_npt_nve(
    *,
    npt_densities_kg_m3: list[float],
    nve_traces: list[dict[str, Any]],
    n_atoms: int = 30000,
    dof: int = WAT_DOF_NOMINAL,
) -> dict[str, Any]:
    """Score WAT TIP3P NPT density vs IAPWS 997 kg/m^3 and NVE normalized drift (section 15).

    Each nve_trace expects: seed, dt_fs, t_ps (list), e_total_kj_mol (list).
    """
    dens = np.asarray(npt_densities_kg_m3, dtype=np.float64)
    npt_summary = {
        "n_seeds": len(dens),
        "mean_kg_m3": float(np.mean(dens)) if len(dens) else None,
        "sd_kg_m3": float(np.std(dens, ddof=1)) if len(dens) > 1 else None,
        "iapws_ref_kg_m3": WAT_IAPWS_DENSITY_300K,
        "deviation_from_iapws_kg_m3": float(np.mean(dens) - WAT_IAPWS_DENSITY_300K) if len(dens) else None,
    }
    denom = float(dof) * R_KJ_MOL_K * WAT_TEMP_K
    nve_out = []
    for tr in nve_traces:
        t_ps = np.asarray(tr["t_ps"], dtype=np.float64)
        e = np.asarray(tr["e_total_kj_mol"], dtype=np.float64)
        mask = t_ps >= WAT_NVE_REF_PS
        if np.sum(mask) < 3:
            nve_out.append({"seed": tr["seed"], "dt_fs": tr["dt_fs"], "ok": False, "reason": "too_few_points_ge_20ps"})
            continue
        t_ns = (t_ps[mask] - t_ps[mask][0]) / 1000.0
        e_shift = e[mask] - e[mask][0]
        slope_kj_per_ns = float(np.polyfit(t_ns, e_shift, 1)[0])
        slope_norm_per_ns = slope_kj_per_ns / denom
        slope_kj_per_atom_ns = slope_kj_per_ns / float(n_atoms)
        nve_out.append({
            "seed": tr["seed"],
            "dt_fs": tr["dt_fs"],
            "ok": True,
            "t_start_ps": float(t_ps[mask][0]),
            "t_end_ps": float(t_ps[mask][-1]),
            "dof": dof,
            "denom_dof_RT": denom,
            "slope_kj_mol_per_ns": slope_kj_per_ns,
            "slope_norm_per_ns": slope_norm_per_ns,
            "slope_kj_mol_per_atom_ns": slope_kj_per_atom_ns,
        })
    return {"schema": "nova.wat_score.1", "npt": npt_summary, "nve": nve_out}


def compute_rdf_pbc(
    coords: np.ndarray,
    box_l: float,
    *,
    r_max: float = 3.0,
    dr: float = 0.02,
    mol_ids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute intermolecular g(r) using exact shell volumes and cKDTree under cubic PBC."""
    pts = np.mod(np.asarray(coords, dtype=np.float64), box_l)
    n = len(pts)
    edges = np.arange(0.0, r_max + 0.5 * dr, dr)
    centers = 0.5 * (edges[:-1] + edges[1:])
    tree = cKDTree(pts, boxsize=box_l)
    pairs = tree.query_pairs(r=r_max, output_type="ndarray")
    if len(pairs) > 0 and mol_ids is not None:
        mids = np.asarray(mol_ids)
        pairs = pairs[mids[pairs[:, 0]] != mids[pairs[:, 1]]]
    if len(pairs) > 0:
        d = pts[pairs[:, 0]] - pts[pairs[:, 1]]
        d -= box_l * np.round(d / box_l)
        dists = np.linalg.norm(d, axis=1)
    else:
        dists = np.empty(0, dtype=np.float64)
    counts, _ = np.histogram(dists, bins=edges)
    # Count distinct pairs once; normalize by n_allowable_pairs * shell_vol / V
    vol = box_l ** 3
    if mol_ids is not None:
        _, mol_sizes = np.unique(mol_ids, return_counts=True)
        n_excl_pairs = int(np.sum(mol_sizes * (mol_sizes - 1) // 2))
    else:
        n_excl_pairs = 0
    n_allow = max(1, n * (n - 1) // 2 - n_excl_pairs)
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    gr = counts / (n_allow * shell_vol / vol)
    peak_idx = int(np.argmax(gr)) if len(gr) else 0
    # Cumulative coordination per particle (2 * counts / n)
    cum_coord = np.cumsum(2.0 * counts / max(1, n))
    return {
        "r_nm": centers.tolist(),
        "g_r": gr.tolist(),
        "cum_coord": cum_coord.tolist(),
        "peak_r_nm": float(centers[peak_idx]) if len(centers) else float("nan"),
        "peak_g": float(gr[peak_idx]) if len(gr) else float("nan"),
    }


def compute_micelle_clusters(
    tail_coords: np.ndarray,
    mol_ids: np.ndarray,
    box_l: float,
    cutoff_nm: float = 0.60,
) -> dict[str, Any]:
    """PBC-aware connected-component cluster metrics on tail contacts (section 14)."""
    pts = np.mod(np.asarray(tail_coords, dtype=np.float64), box_l)
    mids = np.asarray(mol_ids, dtype=np.int64)
    uniq, inv = np.unique(mids, return_inverse=True)
    n_mol = len(uniq)
    if n_mol == 0:
        return {"n_molecules": 0, "n_clusters": 0, "monomer_frac": 0.0, "largest": 0, "weight_avg_size": 0.0}
    tree = cKDTree(pts, boxsize=box_l)
    pairs = tree.query_pairs(r=cutoff_nm, output_type="ndarray")
    if len(pairs) > 0:
        u = inv[pairs[:, 0]]
        v = inv[pairs[:, 1]]
        mask = u != v
        u, v = u[mask], v[mask]
        adj = csr_matrix((np.ones(len(u) * 2), (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n_mol, n_mol))
    else:
        adj = csr_matrix((n_mol, n_mol))
    n_comp, labels = connected_components(adj, directed=False)
    _, sizes = np.unique(labels, return_counts=True)
    monomers = int(np.sum(sizes == 1))
    return {
        "n_molecules": n_mol,
        "n_clusters": int(n_comp),
        "monomer_frac": float(monomers / n_mol),
        "largest": int(np.max(sizes)),
        "weight_avg_size": float(np.sum(sizes ** 2) / np.sum(sizes)),
        "sizes": sorted(int(s) for s in sizes),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="JSON mapping system -> {endpoints: ..., l_diagnostics: ...}.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    out = {
        sys_id: score_system_g4(sys_id, payload.get("endpoints", {}), hard_defect=bool(payload.get("hard_defect", False)), l_diagnostics=payload.get("l_diagnostics"))
        for sys_id, payload in data.items()
    }
    write_json(args.out, {"schema": "nova.g4_score.1", "systems": out})
    print(f"G4 scored {len(out)} systems -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
