#!/usr/bin/env python3
"""FP64 Ewald oracle v2 for System C (OPUS): GROMACS-exact PME grid + kernel-parameter reciprocal reference.

v1 (src/opus_ewald_ref.py, outputs results/opus_sysC_ewald_ref.json + results/opus_sysC/ FROZEN by ASTRA) stays
untouched: the locked Gate-3 tool src/opus_c_metrics.py imports its parse_topology. v2 only adds:
  1. calc_fft_grid(): line-for-line port of GROMACS calcFftGrid (src/gromacs/fft/calcgrid.cpp). v1 used a
     2,3,5,7-smooth size (189^3 here); GROMACS picks 192^3 (grid_base x 2^k, factor 4 required, 140 banned).
  2. Stock-emulated SPME at that grid (beta = float32 calc_ewaldcoeff_q, order from mdp) vs the exact Ewald sum:
     energy, per-charge forces, virial; cross-checked against NEON's results/neon_sysC_pme_control_20261217.json.
  3. Reciprocal-only FP64 reference at the GPU kernel's parameters (same formulas as chooseRecipParams /
     buildRecipKSet in src/opus_ewald_recip_v2.cuh, positions quantised to the u32 grid like coordToU32): the
     reference for GPU force dumps (opus_recip_bench_v2 --dump), independent of the bench's own host reference.
  4. Reproducibility check of the frozen v1 exact forces (results/opus_sysC/coul_forces_exact.f64).
Outputs (refuses to overwrite): results/opus_sysC_ewald_ref_v2.json, results/opus_sysC_v2/coul_forces_*_v2.{tsv,f64}.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erfcinv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import opus_ewald_ref as v1  # noqa: E402

ROOT = HERE.parent
GRID_INIT = (6, 8, 10, 12, 14, 16, 20, 24, 25, 28, 32, 36, 40, 42, 44)
GRID_BASE = (45, 48, 50, 52, 54, 56, 60, 64, 70, 72, 75, 80, 81, 84)
# opus_ewald_recip(_v2).cuh constants (keep in sync; asserted against the header text below)
C_REAL_RATIO, C_K_RATIO = 1.94, 2.45


def calc_fft_grid(box_rows: np.ndarray, spacing: float, min_points: int = 2 * 4 - 1) -> list[int]:
    """GROMACS calcFftGrid (mixed precision: `real` = float32). min_points = 2*(pme_order-1)+1 is passed by grompp
    as minGridPointsPerDim(pme_order); irrelevant here (n >> 7) but kept for fidelity."""
    out = []
    for d in range(3):
        box_size = np.float32(math.sqrt(sum(float(np.float32(box_rows[d][i])) ** 2 for i in range(3))))
        nmin = int(np.float32(box_size / np.float32(spacing)) + np.float32(0.999))
        nmin = max(nmin, min_points)
        i = len(GRID_INIT) - 1
        if GRID_INIT[i] >= nmin:
            while i > 0 and GRID_INIT[i - 1] >= nmin:
                i -= 1
            n = GRID_INIT[i]
        else:
            fac2, i = 1, len(GRID_BASE) - 1
            while fac2 * GRID_BASE[i] < nmin:
                fac2 *= 2
            n = None
            while True:  # do { ... } while (i > 0): grid_base[0] is never tried (GROMACS quirk, kept)
                attempt = fac2 * GRID_BASE[i]
                if ((attempt % 4 == 0 and attempt != 140) or attempt == 90) and attempt >= nmin:
                    n = attempt
                i -= 1
                if not i > 0:
                    break
        out.append(int(n))
    return out


def kernel_params(l_min: float, tol: float = 1e-6, rc_frac: float = 0.45, margin: float = 0.03) -> dict:
    rc = rc_frac * l_min
    alpha = float(erfcinv(C_REAL_RATIO * tol)) / rc
    mmax = math.sqrt(-math.log(C_K_RATIO * tol)) * alpha / math.pi * (1.0 + margin) / 1.03
    return {"alpha": alpha, "rcElec": rc, "mMax": mmax, "margin": margin, "tol": tol, "rc_frac": rc_frac}


def kernel_kset(mmax: float, L: np.ndarray) -> np.ndarray:
    """buildRecipKSet integer set (orthorhombic setup box): half-space, |m| <= mMax, sorted like the kernel is
    irrelevant for sums; returned as (K,3) ints."""
    nb = [int(math.floor(mmax * L[a])) for a in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-b, b + 1) for b in nb], indexing="ij"), -1).reshape(-1, 3)
    half = (g[:, 0] > 0) | ((g[:, 0] == 0) & (g[:, 1] > 0)) | ((g[:, 0] == 0) & (g[:, 1] == 0) & (g[:, 2] > 0))
    g = g[half]
    m2 = ((g / L[None, :]) ** 2).sum(1)
    return g[m2 <= mmax * mmax]


def quantize_u32(x: np.ndarray, L: np.ndarray) -> np.ndarray:
    s = x / L[None, :]
    s = s - np.floor(s)
    u = (s * 4294967296.0).astype(np.uint64) & np.uint64(0xFFFFFFFF)
    return u.astype(np.float64) / 4294967296.0 * L[None, :]


def recip_direct(xq, q, L, ke, alpha, nset):
    m = nset / L[None, :]
    m2 = (m ** 2).sum(1)
    G = np.exp(-(math.pi ** 2) * m2 / alpha ** 2) / m2
    V = float(np.prod(L))
    ph = 2.0 * math.pi * (xq @ m.T)
    C, S = np.cos(ph), np.sin(ph)
    Sr, Si = q @ C, q @ S
    Ek = ke / (math.pi * V) * G * (Sr ** 2 + Si ** 2)
    F = (4.0 * ke / V) * q[:, None] * ((Sr[None, :] * S - Si[None, :] * C) * G[None, :]) @ m
    w = Ek * (1.0 / m2 + math.pi ** 2 / alpha ** 2)
    vir = -0.5 * Ek.sum() * np.eye(3) + np.einsum("k,ka,kb->ab", w, m, m)
    return float(Ek.sum()), F, vir


def write_forces_v2(force_dir: Path, tag: str, charged, q, F, N: int) -> dict:
    for suf in ("tsv", "f64"):
        p = force_dir / f"coul_forces_{tag}.{suf}"
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    return v1.write_forces(force_dir, tag, charged, q, F, N)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", type=Path, default=v1.DEFAULT_BENCH)
    ap.add_argument("--gro", default="prod.gro")
    ap.add_argument("--top", default="system.top")
    ap.add_argument("--mdp", default="prod.mdp")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "opus_sysC_ewald_ref_v2.json")
    ap.add_argument("--force-dir", type=Path, default=ROOT / "results" / "opus_sysC_v2")
    ap.add_argument("--frozen-json", type=Path, default=ROOT / "results" / "opus_sysC_ewald_ref.json")
    ap.add_argument("--frozen-exact", type=Path, default=ROOT / "results" / "opus_sysC" / "coul_forces_exact.f64")
    ap.add_argument("--neon-control", type=Path, default=ROOT / "results" / "neon_sysC_pme_control_20261217.json")
    ap.add_argument("--gpu-dump", type=Path, nargs="*", default=[ROOT / "results" / "opus_sysC_v2" / "opus_recip_gpu_F_v2.f64",
                                                               ROOT / "results" / "opus_sysC_v2" / "opus_recip_gpu_F.f64"])
    ap.add_argument("--header", type=Path, default=HERE / "opus_ewald_recip_v2.cuh")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    t0 = time.time()
    hdr = args.header.read_text()
    for tok in (f"c_recipRealRatio = {C_REAL_RATIO}", f"c_recipKRatio    = {C_K_RATIO}"):
        if tok not in hdr:
            raise SystemExit(f"constant drift vs {args.header}: '{tok}' not found")

    top = v1.parse_topology(args.bench / args.top)
    x_all, H, _names = v1.read_gro(args.bench / args.gro)
    mdp = v1.read_mdp(args.bench / args.mdp)
    N = len(x_all)
    qall = top["q"]
    charged = np.flatnonzero(qall != 0.0)
    q = qall[charged]
    if abs(float(qall.sum())) > 1e-5:
        raise SystemExit(f"net charge {qall.sum()} (oracle assumes a neutral box)")
    if np.any(np.abs(H - np.diag(np.diag(H))) > 0):
        raise SystemExit("orthorhombic boxes only (kernel and this oracle)")
    eps_r = float(mdp.get("epsilon-r", "1"))
    ke = float(np.float32(v1.ONE_4PI_EPS0 / eps_r))
    rc_stock = float(np.float32(float(mdp["rcoulomb"])))
    rtol = float(mdp.get("ewald-rtol", "1e-5"))
    order = int(mdp.get("pme-order", "4"))
    beta32 = v1.calc_ewaldcoeff_q_float(rc_stock, rtol)
    excl = []
    pos = {int(a): k for k, a in enumerate(charged)}
    for a, b in top["excl_orig"]:
        excl.append((pos[a], pos[b]))
    excl = np.array(sorted(excl), dtype=np.int64).reshape(-1, 2)
    xs = x_all[charged]
    S0 = v1.Sys(xs, H, q, excl, ke)
    L = np.diag(H).astype(np.float64)
    out = {"tool": "src/opus_ewald_ref_v2.py", "schema": 2, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "inputs": {"gro_sha256": v1.sha256(args.bench / args.gro), "top_sha256": v1.sha256(args.bench / args.top),
                      "mdp_sha256": v1.sha256(args.bench / args.mdp), "N": N, "M": int(len(charged)),
                      "box_nm": L.tolist(), "ke": ke, "beta_stock_float32": beta32, "rc_stock": rc_stock,
                      "pme_order": order, "header": str(args.header), "header_sha256": v1.sha256(args.header),
                      "v1_tool_sha256": v1.sha256(HERE / "opus_ewald_ref.py")}}

    # ---- exact reference (alpha = 0.5 splitting of v1) + frozen-file reproducibility ----
    a_t, rc_t = 0.50, 0.4995 * float(L.min())
    ns = S0.kset(a_t * math.sqrt(math.log(1e18)) / math.pi)
    REF = S0.total(a_t, rc_t, ns)
    rep = {"E_total": REF["E"]}
    if args.frozen_json.is_file():
        fz = json.loads(args.frozen_json.read_text())
        rep["frozen_E_total"] = fz["exact"]["E_total"]
        rep["dE_vs_frozen"] = REF["E"] - fz["exact"]["E_total"]
        rep["frozen_json_sha256"] = v1.sha256(args.frozen_json)
    if args.frozen_exact.is_file():
        Ff = np.fromfile(args.frozen_exact, dtype="<f8").reshape(-1, 3)[charged]
        rep["dF_vs_frozen_max_abs"] = float(np.abs(REF["F"] - Ff).max())
        rep["frozen_exact_sha256"] = v1.sha256(args.frozen_exact)
    out["exact"] = {"alpha": a_t, "rc": rc_t, "K_half": int(len(ns)), "E_total": REF["E"],
                    "virial6": v1.vir6(REF["vir"]), "F_rms": math.sqrt(float(np.mean((REF["F"] ** 2).sum(1)))),
                    "reproducibility": rep}
    print(f"[oracle-v2] exact E={REF['E']:.10f} reproducibility {rep} ({time.time()-t0:.1f}s)", flush=True)

    # ---- stock-emulated SPME at the GROMACS grid ----
    if mdp.get("fourier-nx"):
        mesh = [int(mdp["fourier-nx"]), int(mdp["fourier-ny"]), int(mdp["fourier-nz"])]
        mesh_src = "mdp fourier-n*"
    else:
        mesh = calc_fft_grid(H, float(mdp.get("fourierspacing", "0.12")), 2 * (order - 1) + 1)
        mesh_src = "calcFftGrid(fourierspacing)"
    Esr, Fsr, Vsr = S0.real_space(beta32, rc_stock, shift=0.0)
    m_in = (S0.r < rc_stock) & ~S0.is_excl
    shift = math.erfc(beta32 * rc_stock) / rc_stock
    E_shift = -ke * shift * float(np.sum(S0.qq[m_in]))
    Eex, Fex, Vex = S0.excl_erf(beta32, rc=rc_stock)
    Eself = S0.self_energy(beta32)
    En, Vn = S0.net_charge(beta32)
    tt = time.time()
    P = S0.spme(beta32, mesh, order)
    coul_sr = Esr + E_shift + Eex + Eself
    F_stock = Fsr + Fex + P["F"]
    V_stock = Vsr + Vex + P["vir"] + Vn
    st = {"mesh": mesh, "mesh_source": mesh_src, "spme_s": round(time.time() - tt, 2),
          "Coulomb_SR_pred": coul_sr, "Coul_recip_pred": P["E"] + En, "Coul_total_pred": coul_sr + P["E"] + En,
          "Coul_total_pred_minus_exact": coul_sr + P["E"] + En - REF["E"],
          "Coul_total_unshifted_minus_exact": coul_sr - E_shift + P["E"] + En - REF["E"],
          "E_half_Q_phi_check": P["E_half_Q_phi"] - P["E"],
          "force_err_vs_exact": v1.err_stats(F_stock, REF["F"]),
          "virial6_err_vs_exact": v1.vir6(V_stock - REF["vir"])}
    out["stock_emulated"] = st
    out["force_files"] = {"stock_emulated_v2": write_forces_v2(args.force_dir, f"stock_emulated_{mesh[0]}_v2", charged, q, F_stock, N)}
    print(f"[oracle-v2] SPME {mesh} ({mesh_src}): total-exact {st['Coul_total_pred_minus_exact']:+.6f} "
          f"F rel_rms {st['force_err_vs_exact']['rel_rms']:.3e} abs_rms {st['force_err_vs_exact']['abs_rms']:.4f} "
          f"vir {np.round(st['virial6_err_vs_exact'], 3).tolist()}", flush=True)
    if args.neon_control.is_file():
        nc = json.loads(args.neon_control.read_text())
        out["neon_control_crosscheck"] = {"file": str(args.neon_control), "sha256": v1.sha256(args.neon_control),
                                          "pme_192_rc1p100": nc.get("pme_192_rc1p100"),
                                          "comparisons": nc.get("comparisons")}

    # ---- reciprocal-only FP64 reference at the GPU kernel parameters ----
    kp = kernel_params(float(L.min()))
    nset = kernel_kset(kp["mMax"], L)
    xq = quantize_u32(xs, L)
    Ek, Fk, Vk = recip_direct(xq, q, L, ke, kp["alpha"], nset)
    kr = {**kp, "K_half": int(len(nset)), "E_recip_raw": Ek, "virial6": v1.vir6(Vk), "trace": float(np.trace(Vk)),
          "F_rms": math.sqrt(float(np.mean((Fk ** 2).sum(1)))), "positions": "u32-quantised fractional (coordToU32)"}
    out["recip_kernel_fp64"] = kr
    out["force_files"]["recip_kernel_fp64_v2"] = write_forces_v2(args.force_dir, "recip_kernel_fp64_v2", charged, q, Fk, N)
    dumps = {}
    for p in args.gpu_dump:
        if p.is_file():
            g = np.fromfile(p, dtype="<f8").reshape(-1, 3)
            if g.shape[0] == len(charged):
                dumps[p.name] = {"sha256": v1.sha256(p), **v1.err_stats(g, Fk), "sum_F_norm": float(np.linalg.norm(g.sum(0)))}
    kr["gpu_dump_checks"] = dumps
    print(f"[oracle-v2] kernel recip FP64: alpha={kp['alpha']:.12f} mMax={kp['mMax']:.12f} K={len(nset)} "
          f"E={Ek:.10f} F_rms={kr['F_rms']:.6f}; GPU dumps: "
          + ", ".join(f"{k} rel_rms {v['rel_rms']:.3e} rel_max {v['rel_max']:.3e}" for k, v in dumps.items()), flush=True)
    v1.write(out, args.out, t0)
    print(f"[oracle-v2] wrote {args.out} ({time.time()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
