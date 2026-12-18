#!/usr/bin/env python3
"""OPUS exploratory (NOT a gate): CL- and surfactant-COM mean-squared displacement and diffusion, System C.

Inputs are the NONWATER md.xtc files (compressed-x-grps = NONWATER; 0.2 ns frames). Frames are read with the locked
neon_struct_metrics.iter_frames (gmx trjconv -> TRR in a temporary directory; set TMPDIR). Atom roles come from the
locked opus_c_metrics.classify, used read-only.

Unwrapping uses the toroidal-view-preserving scheme for constant-pressure runs (Bullerjahn, von Buelow and Hummer,
J. Chem. Phys. 153, 024116 (2020)), per component:  u[i+1] = u[i] + d - L[i+1] * round(d / L[i+1]),  d = x[i+1] - x[i].
Checks reported:
  - the largest single-frame minimum-image displacement of any CL- (and any surfactant COM), which must stay far below
    L/2 = 11 nm for the unwrapping to be unambiguous;
  - an exact stride-2 identity: for every particle and frame pair, the image count of the 2-frame displacement equals the
    sum of the two 1-frame image counts (round((d1+d2)/L2) == round(d1/L1) + round(d2/L2)). It fails if any 0.4 ns
    displacement is ambiguous. The remaining stride-1 vs stride-2 coordinate difference, sum (L2 - L1) n1, comes only
    from box-length changes at wrap events and is reported.
COM treatment: the mdp sets no comm-* options, so GROMACS defaults apply (comm-mode Linear, nstcomm 100, comm-grps
System). The whole-system COM velocity is removed, so the lab frame is the system COM frame and the primary result has
no subtraction. The COM of the saved NONWATER subset is reported as a diagnostic (its own MSD), and D(CL-) with that COM
subtracted is reported as a sensitivity check.
Not measurable: water. W is not in compressed-x-grps and nstxout = 0, so no water positions are saved.
D is the raw periodic-box value in simulation time: no Martini time scaling and no Yeh-Hummer finite-size correction
(all arms share the same box, so that correction cancels in the comparison).

Usage:
  TMPDIR=<scratch> python3 src/opus_c_msd.py --xtc name=path [name=path ...] --stock name,name,... [--out msd.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import neon_struct_metrics as nsm  # noqa: E402  (locked, read-only)
import opus_c_metrics as cm  # noqa: E402  (locked, read-only)

FIT_FULL_NS = (1.0, 10.0)    # full-run fit window, fixed before any 50 ns data were read
FIT_BLOCK_NS = (0.4, 4.0)    # per-block fit window
FIT_LONG_NS = (10.0, 25.0)   # diagnostic only: is the long-lag regime diffusive (log-log slope near 1)?
N_BLOCKS = 5


def tor_unwrap(x: np.ndarray, L: np.ndarray):
    """x (F,N,3) wrapped, L (F,3) box lengths -> unwrapped (F,N,3) and per-frame minimum-image displacements (F-1,N,3)."""
    d = np.diff(x, axis=0)
    d = d - L[1:, None, :] * np.round(d / L[1:, None, :])
    u = np.empty_like(x)
    u[0] = x[0]
    u[1:] = x[0][None] + np.cumsum(d, axis=0)
    return u, d


def stride2_identity(x: np.ndarray, L: np.ndarray) -> dict:
    """x (F,N,3) wrapped, L (F,3): exact image-count consistency of 1-frame vs 2-frame minimum-image displacements."""
    k = (x.shape[0] - 1) // 2
    x0, x1, x2 = x[0:2 * k:2], x[1:2 * k:2], x[2:2 * k + 1:2]
    L1, L2 = L[1:2 * k:2][:, None, :], L[2:2 * k + 1:2][:, None, :]
    d1, d2 = x1 - x0, x2 - x1
    n1, n2, n12 = np.round(d1 / L1), np.round(d2 / L2), np.round((d1 + d2) / L2)
    return {"identity_holds": bool(np.array_equal(n12, n1 + n2)), "n_mismatch": int((n12 != n1 + n2).sum()),
            "wrap_events": int(np.abs(n1).sum() + np.abs(n2).sum()),
            "max_abs_box_term_nm": float(np.abs(np.cumsum((L2 - L1) * n1, axis=0)).max()) if k else 0.0}


def msd_fft(u: np.ndarray) -> np.ndarray:
    """All-origin MSD(m), m = 0..F-1, averaged over particles; u (F,N,3)."""
    F = u.shape[0]
    r2 = np.einsum("fnk,fnk->fn", u, u)
    D = np.concatenate([r2, np.zeros((1, r2.shape[1]))])
    S1 = np.zeros(F)
    Q = 2.0 * r2.sum(axis=0)
    for m in range(F):
        Q = Q - D[m - 1] - D[F - m]
        S1[m] = float(np.sum(Q)) / (F - m) / r2.shape[1]
    n2 = 1 << (2 * F - 1).bit_length()
    S2 = np.zeros(F)
    for k in range(3):
        f = np.fft.rfft(u[:, :, k], n=n2, axis=0)
        ac = np.fft.irfft(f * np.conj(f), n=n2, axis=0)[:F]
        S2 += ac.mean(axis=1) / (F - np.arange(F))
    return S1 - 2.0 * S2


def fit_D(tau_ns: np.ndarray, msd: np.ndarray, win: tuple[float, float]) -> dict:
    m = (tau_ns >= win[0] - 1e-9) & (tau_ns <= win[1] + 1e-9)
    if m.sum() < 3:
        return {"D_nm2_per_ns": None, "n_points": int(m.sum())}
    A = np.stack([tau_ns[m], np.ones(m.sum())], 1)
    (slope, icpt), *_ = np.linalg.lstsq(A, msd[m], rcond=None)
    lo, hi = np.flatnonzero(m)[[0, -1]]
    alpha = math.log(msd[hi] / msd[lo]) / math.log(tau_ns[hi] / tau_ns[lo]) if msd[lo] > 0 else None
    return {"D_nm2_per_ns": float(slope) / 6.0, "D_cm2_per_s": float(slope) / 6.0 * 1e-5, "intercept_nm2": float(icpt),
            "loglog_slope": alpha, "window_ns": list(win), "n_points": int(m.sum())}


def blocks_D(u: np.ndarray, dt_ns: float) -> dict:
    F = u.shape[0]
    edges = np.linspace(0, F, N_BLOCKS + 1).astype(int)
    vals = []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        ub = u[b0:b1]
        tau = np.arange(ub.shape[0]) * dt_ns
        vals.append(fit_D(tau, msd_fft(ub - ub[0]), FIT_BLOCK_NS)["D_nm2_per_ns"])
    v = np.array([np.nan if x is None else x for x in vals])
    ok = np.isfinite(v)
    return {"per_block": [None if not np.isfinite(x) else float(x) for x in v], "window_ns": list(FIT_BLOCK_NS),
            "mean": float(np.mean(v[ok])) if ok.any() else None,
            "se": float(np.std(v[ok], ddof=1) / math.sqrt(ok.sum())) if ok.sum() > 1 else None}


def analyse(xtc: Path, top: Path, gmx: str | None) -> dict:
    X, B, T, steps = [], [], [], []
    for step, t, box, x in nsm.iter_frames(xtc, gmx):
        box = np.asarray(box, float)
        if box.size == 9:
            box = box.reshape(3, 3)
            if np.abs(box - np.diag(np.diag(box))).max() > 0:
                raise SystemExit("non-orthorhombic box")
            box = np.diag(box)
        elif box.size != 3:
            raise SystemExit(f"unexpected box shape {box.shape}")
        X.append(np.asarray(x, float))
        B.append(box.reshape(3))
        T.append(float(t))
        steps.append(int(step))
    X, B, T = np.asarray(X), np.asarray(B), np.asarray(T)
    dts = np.diff(T)  # ps (GROMACS time unit)
    dt = float(np.median(dts))
    if np.abs(dts - dt).max() > 1e-3:
        raise SystemExit(f"{xtc}: uneven frame spacing {dts.min()}..{dts.max()} ps")
    cls = cm.classify(top, X.shape[1], cm.DEFAULT_PARAMS["tail_regex"])
    ci, amph, nper, n_amph, mass = cls["_ci"], cls["_amph_atoms"], cls["beads_per_amph"], cls["n_amph"], cls["_masses"]
    Xw = np.mod(X, B[:, None, :])
    # surfactant COM: make each molecule whole about its first bead, then mass-weighted COM
    xm = Xw[:, amph].reshape(len(T), n_amph, nper, 3)
    dm = xm - xm[:, :, :1]
    dm -= B[:, None, None, :] * np.round(dm / B[:, None, None, :])
    w = np.asarray(mass, float)[amph[:nper]]
    com = xm[:, :, 0] + np.einsum("fmbk,b->fmk", dm, w) / w.sum()
    span = float(np.sqrt(np.einsum("fmbk,fmbk->fmb", dm, dm)).max())
    u_ci, d_ci = tor_unwrap(Xw[:, ci], B)
    u_com, d_com = tor_unwrap(np.mod(com, B[:, None, :]), B)
    u_all, _ = tor_unwrap(Xw, B)
    mall = np.asarray(mass, float)
    sub_com = np.einsum("fnk,n->fk", u_all, mall) / mall.sum()
    # stride-2 identity on CL- and on the surfactant COM; residual coordinate difference vs a stride-2 re-unwrap
    u2, _ = tor_unwrap(Xw[::2][:, ci], B[::2])
    s2 = float(np.abs(u2 - u_ci[::2]).max())
    id_ci = stride2_identity(Xw[:, ci], B)
    id_com = stride2_identity(np.mod(com, B[:, None, :]), B)
    out = {"xtc": str(xtc), "frames": int(len(T)), "dt_ns": dt / 1000.0, "t_first_ps": float(T[0]),
           "t_last_ps": float(T[-1]), "box_mean_nm": B.mean(0).tolist(), "box_min_nm": B.min(0).tolist(),
           "box_max_nm": B.max(0).tolist(), "n_CL": int(len(ci)), "n_surf": int(n_amph), "beads_per_surf": int(nper),
           "max_molecule_span_nm": span}
    dt_ns = out["dt_ns"]
    tau_ns = np.arange(len(T)) * dt_ns
    r_ci = np.sqrt(np.einsum("fnk,fnk->fn", d_ci, d_ci))
    jmax = {"CL_max_component_nm": float(np.abs(d_ci).max()), "CL_max_3d_nm": float(r_ci.max()),
            "CL_jump_percentiles_nm": dict(zip(("p50", "p99", "p99.9", "max"),
                                               np.percentile(r_ci, [50, 99, 99.9, 100]).round(4).tolist())),
            "COM_max_3d_nm": float(np.sqrt(np.einsum("fnk,fnk->fn", d_com, d_com)).max()),
            "half_box_min_nm": float(B.min() / 2.0), "max_box_change_per_frame_nm": float(np.abs(np.diff(B, axis=0)).max()),
            "stride2_CL": id_ci, "stride2_surf_COM": id_com, "stride2_coord_diff_max_nm": s2}
    jmax["unwrap_ok"] = bool(jmax["CL_max_3d_nm"] < jmax["half_box_min_nm"] and jmax["COM_max_3d_nm"] < jmax["half_box_min_nm"]
                             and id_ci["identity_holds"] and id_com["identity_holds"])
    out["unwrap_check"] = jmax
    res = {}
    for name, u in (("CL", u_ci), ("surf_COM", u_com), ("CL_minus_subsetCOM", u_ci - sub_com[:, None, :])):
        msd = msd_fft(u - u[0])
        res[name] = {"fit_full": fit_D(tau_ns, msd, FIT_FULL_NS), "fit_long_diagnostic": fit_D(tau_ns, msd, FIT_LONG_NS),
                     "blocks": blocks_D(u, dt_ns),
                     "msd_at_ns": {f"{v:g}": float(np.interp(v, tau_ns, msd)) for v in (0.2, 1, 2, 5, 10, 20, 40)
                                   if v <= tau_ns[-1]}}
    dc = sub_com - sub_com[0]
    res["subset_COM"] = {"final_displacement_nm": float(np.linalg.norm(dc[-1])),
                         "max_displacement_nm": float(np.sqrt((dc ** 2).sum(1)).max()),
                         "msd_like_nm2_at_end": float((dc[-1] ** 2).sum())}
    out["results"] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xtc", nargs="+", required=True, help="name=path entries")
    ap.add_argument("--stock", default="", help="comma-separated names forming the stock ensemble")
    ap.add_argument("--top", type=Path, default=SRC.parent / "benchmarks" / "sp2_surf762_pme" / "system.top")
    ap.add_argument("--gmx", default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    t0 = time.time()
    runs = {}
    for item in a.xtc:
        name, path = item.split("=", 1)
        runs[name] = analyse(Path(path), a.top, a.gmx)
        r = runs[name]
        u = r["unwrap_check"]
        print(f"[msd] {name}: {r['frames']} frames dt {r['dt_ns']} ns | max CL jump {u['CL_max_3d_nm']:.3f} nm "
              f"(L/2 {u['half_box_min_nm']:.2f}; p99.9 {u['CL_jump_percentiles_nm']['p99.9']:.2f}) stride-2 identity "
              f"{u['stride2_CL']['identity_holds']}/{u['stride2_surf_COM']['identity_holds']} "
              f"({u['stride2_CL']['wrap_events']} CL wraps) ok={u['unwrap_ok']} | "
              + " | ".join(f"{k} D {v['fit_full']['D_nm2_per_ns']:.4g} nm2/ns (blocks {v['blocks']['mean']:.4g} "
                           f"+- {v['blocks']['se'] if v['blocks']['se'] is not None else float('nan'):.2g}; "
                           f"loglog {v['fit_full']['loglog_slope']:.2f})"
                           for k, v in r["results"].items() if "fit_full" in k or "fit_full" in v)
              + f" | subset COM end {r['results']['subset_COM']['final_displacement_nm']:.3f} nm", flush=True)
    stock = [s for s in a.stock.split(",") if s]
    comp = {}
    if len(stock) >= 2:
        for sp in ("CL", "surf_COM", "CL_minus_subsetCOM"):
            sv = np.array([runs[s]["results"][sp]["fit_full"]["D_nm2_per_ns"] for s in stock])
            mu, sd = float(sv.mean()), float(sv.std(ddof=1))
            comp[sp] = {"stock_runs": dict(zip(stock, sv.tolist())), "stock_mean": mu, "stock_sd": sd, "cand": {}}
            for n in runs:
                if n in stock:
                    continue
                x = runs[n]["results"][sp]["fit_full"]["D_nm2_per_ns"]
                comp[sp]["cand"][n] = {"D": x, "z": (x - mu) / sd if sd > 0 else None,
                                       "z_pred": (x - mu) / (sd * math.sqrt(1 + 1 / len(sv))) if sd > 0 else None}
            print(f"[msd] {sp}: stock mean {mu:.4g} sd {sd:.2g} (n={len(sv)}) | "
                  + " ".join(f"{n} {c['D']:.4g} z={c['z']:+.2f}" for n, c in comp[sp]["cand"].items()), flush=True)
    doc = {"tool": "src/opus_c_msd.py (OPUS exploratory, not a gate)", "fit_full_ns": list(FIT_FULL_NS),
           "fit_long_diagnostic_ns": list(FIT_LONG_NS),
           "fit_block_ns": list(FIT_BLOCK_NS), "n_blocks": N_BLOCKS,
           "z_definitions": {"z": "(D - mean_stock) / sd_stock (ddof 1), as in the ionic watch",
                             "z_pred": "(D - mean_stock) / (sd_stock * sqrt(1 + 1/n_stock)), prediction-interval form"},
           "com_treatment": "primary: lab frame = system COM frame (default comm-mode Linear, nstcomm 100, System); "
                            "sensitivity: CL- minus the saved NONWATER subset COM",
           "water": "not measurable: W absent from compressed-x-grps (NONWATER), nstxout = 0",
           "runs": runs, "comparison": comp, "seconds": round(time.time() - t0, 1)}
    if a.out is not None:
        tmp = a.out.with_suffix(".part")
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.rename(a.out)
        print(f"[msd] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
