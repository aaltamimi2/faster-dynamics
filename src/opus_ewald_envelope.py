#!/usr/bin/env python3
"""OPUS exploratory (NOT a gate): does the C03 runtime Ewald rule (chooseRecipParams: rcElec = 0.45 L_min,
alpha = erfcinv(1.94 tol)/rcElec, mMax = sqrt(-ln(2.45 tol)) alpha/pi (1+0.03)/1.03, tol 1e-6, integer k-set frozen
in the setup box) keep its FP64 truncation error at the System C level for other (L, M, q)?

Also scores stock SPME (beta from ewald-rtol 1e-5 at rc 1.1, grompp grid at 0.12 nm, order 4) against the same exact sum.
Model vs exact Ewald (two converged splittings), both pure FP64 via the read-only oracle classes
(src/opus_ewald_ref.py Sys, src/opus_ewald_ref_v2.py kernel_params/kernel_kset). CPU only.
Usage: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python3 src/opus_ewald_envelope.py <out.json>   (~40 s, < 1 GB RAM)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import opus_ewald_ref as v1  # noqa: E402  (read-only use)
import opus_ewald_ref_v2 as v2  # noqa: E402  (read-only use)

KE = float(np.float32(v1.ONE_4PI_EPS0 / 15.0))
BENCH = SRC.parent / "benchmarks" / "sp2_surf762_pme"


def place(n, L, rng, dmin, pts=None, gen=None):
    """Random sequential addition with periodic min distance dmin; gen() proposes a point."""
    pts = [] if pts is None else list(pts)
    gen = gen or (lambda: rng.random(3) * L)
    tries = 0
    while len(pts) < n:
        c = np.mod(gen(), L)
        tries += 1
        if tries > 200 * n + 10000:
            raise RuntimeError("placement failed")
        if pts:
            d = np.asarray(pts) - c
            d -= L * np.round(d / L)
            if (np.einsum("ij,ij->i", d, d) < dmin * dmin).any():
                continue
        pts.append(c)
    return np.asarray(pts)


def sys_C():
    top = v1.parse_topology(BENCH / "system.top")
    x_all, H, _ = v1.read_gro(BENCH / "prod.gro")
    q_all = top["q"]
    ch = np.flatnonzero(q_all != 0.0)
    pos = {int(a): k for k, a in enumerate(ch)}
    ex = np.array(sorted((pos[a], pos[b]) for a, b in top["excl_orig"]), dtype=np.int64).reshape(-1, 2)
    return x_all[ch], np.asarray(H, float), q_all[ch].astype(float), ex


def ions(L, M, seed, dmin=0.4, val=1.0):
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float)
    x = place(M, L, rng, dmin)
    q = np.where(np.arange(M) % 2 == 0, val, -val)
    return x, np.diag(L), q, np.zeros((0, 2), dtype=np.int64)


def micelles(L, nmic, nhead, qhead, seed, R=2.0):
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float)
    centers = place(nmic, L, rng, 2 * R + 1.6)
    heads = []
    for c in centers:
        heads.extend(place(nhead, L, rng, 0.45, gen=lambda c=c: c + R * (v := rng.normal(size=3)) / np.linalg.norm(v)))
    heads = np.asarray(heads)
    ncount = int(round(nhead * nmic * qhead))
    pts = list(heads)
    for k in range(ncount):
        if rng.random() < 0.8:
            c = centers[rng.integers(nmic)]
            gen = lambda c=c: c + rng.uniform(R + 0.4, R + 1.2) * (v := rng.normal(size=3)) / np.linalg.norm(v)
        else:
            gen = None
        pts = list(place(len(pts) + 1, L, rng, 0.4, pts=pts, gen=gen))
    x = np.asarray(pts)
    q = np.concatenate([np.full(len(heads), qhead), np.full(ncount, -1.0)])
    return x, np.diag(L), q, np.zeros((0, 2), dtype=np.int64)


def dipoles(L, nd, seed, qd=0.5, b=0.3):
    rng = np.random.default_rng(seed)
    L = np.asarray(L, float)
    c = place(nd, L, rng, 0.7)
    u = rng.normal(size=(nd, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    x = np.empty((2 * nd, 3))
    x[0::2] = c + 0.5 * b * u
    x[1::2] = c - 0.5 * b * u
    q = np.tile([qd, -qd], nd)
    ex = np.stack([np.arange(0, 2 * nd, 2), np.arange(1, 2 * nd, 2)], 1).astype(np.int64)
    return np.mod(x, L), np.diag(L), q, ex


def replicate_z(x, H, q, ex):
    Lz = H[2, 2]
    x2 = np.concatenate([x, x + np.array([0, 0, Lz])])
    H2 = H.copy()
    H2[2, 2] = 2 * Lz
    ex2 = np.concatenate([ex, ex + len(q)]) if len(ex) else ex
    return x2, H2, np.concatenate([q, q]), ex2


def exact(S):
    out = []
    lmin = float(np.diag(S.H).min())
    for aL in (11.0, 12.32):
        a = aL / lmin
        rc = 0.4995 * lmin
        mm = a * math.sqrt(math.log(1e18)) / math.pi
        ns = S.kset(mm)
        out.append(S.total(a, rc, ns))
    R0, R1 = out
    conv = {"dE": R1["E"] - R0["E"], "dF_rel_rms": v1.err_stats(R1["F"], R0["F"])["rel_rms"],
            "dVir": float(np.abs(R1["vir"] - R0["vir"]).max())}
    return R0, conv


def model_err(S, p, ns, R):
    Rm = S.total(p["alpha"], p["rcElec"], ns)
    e = v1.err_stats(Rm["F"], R["F"])
    dv = float(np.abs(Rm["vir"] - R["vir"]).max())
    return {"F_rel_rms": e["rel_rms"], "F_rel_max": e["rel_max"], "F_ref_rms": e["ref_rms"], "dE": Rm["E"] - R["E"],
            "dE_rel": (Rm["E"] - R["E"]) / abs(R["E"]), "dVir_abs_max": dv,
            "dVir_rel": dv / float(np.abs(R["vir"]).max())}


def stock_err(S, R):
    rc = float(np.float32(1.1))
    beta = v1.calc_ewaldcoeff_q_float(rc, 1e-5)
    grid = v2.calc_fft_grid(S.H, 0.12)
    Er, Fr, Vr = S.real_space(beta, rc)
    Ex, Fx, Vx = S.excl_erf(beta)
    P = S.spme(beta, grid, 4)
    F = Fr + Fx + P["F"]
    E = Er + Ex + P["E"] + S.self_energy(beta) + S.net_charge(beta)[0]
    e = v1.err_stats(F, R["F"])
    return {"grid": [int(g) for g in grid], "beta": beta, "F_rel_rms": e["rel_rms"], "F_rel_max": e["rel_max"],
            "dE": E - R["E"]}


def run(name, x, H, q, ex, strain=False, stock=True):
    t0 = time.time()
    L = np.diag(H).astype(float)
    S = v1.Sys(np.asarray(x, float), np.asarray(H, float), np.asarray(q, float), ex, KE)
    p = v2.kernel_params(float(L.min()))
    ns = v2.kernel_kset(p["mMax"], L)
    cols = len({(int(a), int(b)) for a, b in ns[:, :2]})
    npair = int((S.r < p["rcElec"]).sum())
    R, conv = exact(S)
    row = {"system": name, "M": int(len(q)), "L": L.round(3).tolist(), "sum_q": float(np.sum(q)), "n_excl": int(len(ex)),
           "alpha": p["alpha"], "rcElec": p["rcElec"], "mMax": p["mMax"], "K_half": int(len(ns)), "columns": cols,
           "pairs_in_rcElec": npair, "exact_conv": conv, "setup": model_err(S, p, ns, R)}
    if strain:
        for s in (0.97, 1.03):
            Ss = S.strained((s - 1.0) * np.eye(3))
            Rs, _ = exact(Ss)
            row[f"box_x{s}"] = model_err(Ss, p, ns, Rs)  # frozen setup k-set, setup alpha/rcElec (as the kernel)
    if stock:
        row["stock"] = stock_err(S, R)
        row["ratio_rms_c03_over_stock"] = row["setup"]["F_rel_rms"] / row["stock"]["F_rel_rms"]
    row["seconds"] = round(time.time() - t0, 1)
    m = row["setup"]
    print(f"[env] {name:16s} M={row['M']:5d} L={row['L']} K_half={row['K_half']:5d} cols={cols:4d} pairs={npair:8d} "
          f"| F rel_rms {m['F_rel_rms']:.2e} rel_max {m['F_rel_max']:.2e} dE {m['dE']:+.2e} vir_rel {m['dVir_rel']:.1e} "
          f"| exact conv dF {conv['dF_rel_rms']:.1e}"
          + "".join(f" | x{s}: rms {row[f'box_x{s}']['F_rel_rms']:.2e} max {row[f'box_x{s}']['F_rel_max']:.2e}"
                    for s in (0.97, 1.03) if f"box_x{s}" in row)
          + (f" | stock {row['stock']['grid']} rms {row['stock']['F_rel_rms']:.2e} max {row['stock']['F_rel_max']:.2e} "
             f"ratio {row['ratio_rms_c03_over_stock']:.1e}" if "stock" in row else "") + f" ({row['seconds']} s)", flush=True)
    return row


def main():
    out_path = Path(sys.argv[1])
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    rows = []
    xc, Hc, qc, exc = sys_C()
    rows.append(run("C_actual", xc, Hc, qc, exc, strain=True))
    rows.append(run("ions_L12_M200", *ions([12, 12, 12], 200, 1), strain=True))
    rows.append(run("ions_L22_M1156", *ions([22, 22, 22], 1156, 2), strain=True))
    rows.append(run("ions_L22_M3000", *ions([22, 22, 22], 3000, 3)))
    rows.append(run("ions_L40_M1156", *ions([40, 40, 40], 1156, 4), stock=False))
    rows.append(run("mic_div_L22", *micelles([22, 22, 22], 14, 20, 2.0, 5), strain=True))
    rows.append(run("dipoles_L22_M2000", *dipoles([22, 22, 22], 1000, 6)))
    rows.append(run("slab_A_geom_M200", *ions([6.913, 6.913, 11.294], 200, 7), strain=True))
    rows.append(run("long_10x10x30_M600", *ions([10, 10, 30], 600, 8)))
    rows.append(run("C_doubled_z", *replicate_z(xc, Hc, qc, exc)))
    # k-set size vs aspect ratio (no forces): the K3 smem limit is 8 numK + 16 numCols <= 48 KB (design note s6)
    aspect = []
    for r in (1.0, 1.5, 2.0, 3.0, 3.5, 4.0, 5.0):
        L = np.array([10.0, 10.0, 10.0 * r])
        p = v2.kernel_params(float(L.min()))
        ns = v2.kernel_kset(p["mMax"], L)
        cols = len({(int(a), int(b)) for a, b in ns[:, :2]})
        aspect.append({"Lz_over_Lmin": r, "K_half": int(len(ns)), "columns": cols, "smem_bytes": 8 * len(ns) + 16 * cols,
                       "fits_48KB": 8 * len(ns) + 16 * cols <= 48 * 1024})
    print("[env] aspect:", " ".join(f"{a['Lz_over_Lmin']}:{a['K_half']}/{a['smem_bytes']}B{'' if a['fits_48KB'] else '(OVER)'}"
                                     for a in aspect))
    tmp = out_path.with_suffix(".part")
    tmp.write_text(json.dumps({"tool": "src/opus_ewald_envelope.py (OPUS exploratory, not a gate)", "tol": 1e-6, "rows": rows,
                               "aspect": aspect, "ke": KE}, indent=1))
    tmp.rename(out_path)
    print(f"[env] wrote {out_path}")


if __name__ == "__main__":
    main()
