#!/usr/bin/env python3
"""Reproducible FP64 dual-reference PME/Ewald control table for System C step 0.

Reads TPR-native results/astra_sysC/reference/{charges.tsv,lj_bond_angle.*} and
stock step-0 outputs ({main,v2026.4,v2025.6}/C/stock-probe/step0/{forces.f32,energy.xvg}),
evaluates:
  - exact continuum Ewald at two independent (alpha, rc, kmax) splits (invariance check),
  - FP64 smooth PME at K=192, p=4, rc=1.1 (unmodified -notunepme TPR parameters),
  - FP64 smooth PME at K=144, p=4, rc=1.401 (both exact-bisected beta and 1/beta=0.448
    from the original campaign ref_prod_tail.log step 25M -tunepme state),
  - stock-vs-stock, stock-vs-PME, stock-vs-Ewald, and 144^3-vs-192^3 energy/force/virial diffs.

Writes machine-readable JSON for the System C dual-reference Gate-1 validator.
Owner lock in BOARD.md: src/neon_* ([NEON], 2026-12-17).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ONE_4PI_EPS0 = 138.93545764438198
EPS_R = 15.0
KE = ONE_4PI_EPS0 / EPS_R
EWALD_RTOL = 1e-5
RC_STOCK = 1.1
NATOMS_C = 90483
VIR_KEYS = ("Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ")
VIR9_KEYS = ("Vir-XX", "Vir-XY", "Vir-XZ", "Vir-YX", "Vir-YY", "Vir-YZ", "Vir-ZX", "Vir-ZY", "Vir-ZZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bisect_ewald_beta(rc: float, rtol: float = EWALD_RTOL) -> float:
    lo, hi = 0.0, 1.0
    while math.erfc(hi * rc) > rtol:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if math.erfc(mid * rc) > rtol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def parse_xvg_step0(path: Path) -> dict[str, float]:
    names: list[str] = []
    vals: list[float] | None = None
    for ln in path.read_text().splitlines():
        m = re.match(r'^@\s+s(\d+)\s+legend\s+"(.*)"\s*$', ln)
        if m:
            names.append(m.group(2))
        elif ln.strip() and not ln.lstrip().startswith(("@", "#")):
            vals = [float(x) for x in ln.split()][1:]
            break
    assert vals is not None and len(vals) == len(names), f"Bad XVG: {path}"
    return dict(zip(names, vals))


def load_charges(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids, qs, xs = [], [], []
    lines = path.read_text().splitlines()
    for ln in lines[1:]:
        if not ln.strip():
            continue
        p = ln.split()
        ids.append(int(p[0]))
        qs.append(float(p[1]))
        xs.append([float(p[2]), float(p[3]), float(p[4])])
    return np.asarray(ids, dtype=np.int64), np.asarray(qs, dtype=np.float64), np.asarray(xs, dtype=np.float64)


def load_lj_ba_row(path: Path, mode: str) -> dict[str, float]:
    lines = path.read_text().splitlines()
    hdr = lines[0].split("\t")
    for ln in lines[1:]:
        cols = ln.split("\t")
        if cols[0] == mode:
            return {k: (int(v) if k in ("pairs", "near_rc2") else float(v)) for k, v in zip(hdr[1:], cols[1:])}
    raise KeyError(mode)


def real_space_ewald(xs: np.ndarray, qs: np.ndarray, box: np.ndarray, alpha: float, rc: float):
    """Exact FP64 real-space Ewald: unshifted/shifted energy, forces, GROMACS virial (-0.5 sum r x f)."""
    m_n = len(qs)
    f = np.zeros_like(xs)
    vir = np.zeros(6, dtype=np.float64)
    e_unsh = 0.0
    sum_kqq = 0.0
    npairs = 0
    rc2 = rc * rc
    c2 = 2.0 / math.sqrt(math.pi)
    shift = math.erfc(alpha * rc) / rc
    for i in range(m_n):
        d = xs[i] - xs
        d -= box * np.round(d / box)
        r2 = np.sum(d * d, axis=1)
        mask = (np.arange(m_n) > i) & (r2 < rc2)
        if not np.any(mask):
            continue
        dm = d[mask]
        r2m = r2[mask]
        rm = np.sqrt(r2m)
        ar = alpha * rm
        ec = np.fromiter((math.erfc(v) for v in ar), dtype=np.float64, count=len(rm))
        ff = ec + c2 * ar * np.exp(-ar * ar)
        kqq = KE * qs[i] * qs[mask]
        e_unsh += float(np.sum(kqq * ec / rm))
        sum_kqq += float(np.sum(kqq))
        npairs += int(len(rm))
        fscal = kqq * ff / (rm * r2m)
        fij = fscal[:, None] * dm
        f[i] += np.sum(fij, axis=0)
        f[mask] -= fij
        # GROMACS virial: -0.5 * sum_{i<j} r_ij (x) f_ij
        vir[0] -= 0.5 * float(np.sum(dm[:, 0] * fij[:, 0]))
        vir[1] -= 0.5 * float(np.sum(dm[:, 1] * fij[:, 1]))
        vir[2] -= 0.5 * float(np.sum(dm[:, 2] * fij[:, 2]))
        vir[3] -= 0.5 * float(np.sum(dm[:, 0] * fij[:, 1]))
        vir[4] -= 0.5 * float(np.sum(dm[:, 0] * fij[:, 2]))
        vir[5] -= 0.5 * float(np.sum(dm[:, 1] * fij[:, 2]))
    e_shift = sum_kqq * shift
    e_self = KE * (alpha / math.sqrt(math.pi)) * float(np.sum(qs * qs))
    return dict(
        e_sr_unshifted=e_unsh,
        e_shift=e_shift,
        e_sr_shifted=e_unsh - e_shift,
        e_self=e_self,
        shift=shift,
        npairs=npairs,
        forces=f,
        virial=vir,
    )


def exact_ewald(xs: np.ndarray, qs: np.ndarray, box: np.ndarray, alpha: float, rc: float, kmax: int):
    sr = real_space_ewald(xs, qs, box, alpha, rc)
    vol = float(np.prod(box))
    inv4a2 = 1.0 / (4.0 * alpha * alpha)
    g = np.arange(-kmax, kmax + 1)
    hx, hy, hz = np.meshgrid(g, g, g, indexing="ij")
    half = (hx > 0) | ((hx == 0) & (hy > 0)) | ((hx == 0) & (hy == 0) & (hz > 0))
    sel = half & (hx * hx + hy * hy + hz * hz <= kmax * kmax)
    hs = np.stack([hx[sel], hy[sel], hz[sel]], axis=-1).astype(np.float64)
    kv = 2.0 * math.pi * hs / box
    k2 = np.sum(kv * kv, axis=1)
    # Half-space factor = 2 * (2*pi/V) = 4*pi/V
    fac = (4.0 * math.pi / vol) * np.exp(-k2 * inv4a2) / k2
    phase = (hs @ (xs / box).T) * (2.0 * math.pi)
    cp, sp = np.cos(phase), np.sin(phase)
    rr = cp @ qs
    ri = sp @ qs
    s2 = rr * rr + ri * ri
    ek = KE * fac * s2
    e_rec = float(np.sum(ek))
    # Forces: F_i = -dE/dx_i = 2 * KE * q_i * sum_{k in half} fac_k * k * (sin*rr - cos*ri)
    f_rec = (2.0 * KE * qs[:, None]) * (((sp.T * rr - cp.T * ri) * fac) @ kv)
    # GROMACS reciprocal virial: Xi_ab = -0.5 * sum_{k in half} E_k * (delta_ab - 2*(1/k^2 + 1/(4a^2))*k_a*k_b)
    # Check trace: sum_a (delta_aa - 2*(1 + k^2/4a^2)) = 1 - k^2/(2a^2), and -0.5 * (e_rec + ...) -> Tr(Vir_tot) = -0.5 * E_tot!
    beta_k = 2.0 * (1.0 / k2 + inv4a2)
    vir_rec = np.array([
        -0.5 * float(np.sum(ek * (1.0 - beta_k * kv[:, 0] * kv[:, 0]))),
        -0.5 * float(np.sum(ek * (1.0 - beta_k * kv[:, 1] * kv[:, 1]))),
        -0.5 * float(np.sum(ek * (1.0 - beta_k * kv[:, 2] * kv[:, 2]))),
        -0.5 * float(np.sum(ek * (-beta_k * kv[:, 0] * kv[:, 1]))),
        -0.5 * float(np.sum(ek * (-beta_k * kv[:, 0] * kv[:, 2]))),
        -0.5 * float(np.sum(ek * (-beta_k * kv[:, 1] * kv[:, 2]))),
    ], dtype=np.float64)
    e_tot = sr["e_sr_unshifted"] + e_rec - sr["e_self"]
    vir_tot = sr["virial"] + vir_rec
    return dict(
        alpha=alpha,
        rc=rc,
        kmax=kmax,
        n_kvec=int(len(hs)),
        e_sr_unshifted=sr["e_sr_unshifted"],
        e_rec=e_rec,
        e_self=sr["e_self"],
        e_tot=e_tot,
        vir_sr=sr["virial"],
        vir_rec=vir_rec,
        vir_tot=vir_tot,
        euler_vir_trace_rel_err=abs(float(np.sum(vir_tot[:3])) - (-0.5 * e_tot)) / abs(-0.5 * e_tot),
        forces=sr["forces"] + f_rec,
    )


def smooth_pme(xs: np.ndarray, qs: np.ndarray, box: np.ndarray, kgrid: int, beta: float, rc: float):
    """Exact FP64 order-4 smooth PME (K^3, tin-foil)."""
    sr = real_space_ewald(xs, qs, box, beta, rc)
    vol = float(np.prod(box))
    inv4b2 = 1.0 / (4.0 * beta * beta)
    k = kgrid

    def bs4(u: np.ndarray):
        w = np.stack([(1.0 - u) ** 3, 3 * u**3 - 6 * u**2 + 4, -3 * u**3 + 3 * u**2 + 3 * u + 1, u**3], axis=1) / 6.0
        dw = np.stack([-3 * (1.0 - u) ** 2, 9 * u**2 - 12 * u, -9 * u**2 + 6 * u + 3, 3 * u**2], axis=1) / 6.0
        return w, dw

    grid = np.zeros((k, k, k), dtype=np.float64)
    s = (xs / box) * k
    idx = np.floor(s).astype(np.int64)
    u = s - idx
    wx, dwx = bs4(u[:, 0])
    wy, dwy = bs4(u[:, 1])
    wz, dwz = bs4(u[:, 2])
    for a in range(4):
        ia = (idx[:, 0] + a) % k
        for b in range(4):
            ib = (idx[:, 1] + b) % k
            wab = qs * wx[:, a] * wy[:, b]
            for c in range(4):
                np.add.at(grid, (ia, ib, (idx[:, 2] + c) % k), wab * wz[:, c])

    fg = np.fft.rfftn(grid)
    mf = np.fft.fftfreq(k) * k
    bm2 = 1.0 / (2.0 / 3.0 + (1.0 / 3.0) * np.cos(2.0 * math.pi * mf / k)) ** 2
    kx_arr = 2.0 * math.pi * mf / box[0]
    ky_arr = 2.0 * math.pi * mf / box[1]
    kz_arr = 2.0 * math.pi * mf[: k // 2 + 1] / box[2]
    wz_f = np.full(k // 2 + 1, 2.0)
    wz_f[0] = 1.0
    wz_f[-1] = 1.0

    e_rec = 0.0
    vir_rec = np.zeros(6, dtype=np.float64)
    for ix in range(k):
        kx = kx_arr[ix]
        k2 = kx * kx + ky_arr[:, None] ** 2 + kz_arr[None, :] ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            c_mat = (2.0 * math.pi / vol) * np.exp(-k2 * inv4b2) / k2
        if ix == 0:
            c_mat[0, 0] = 0.0
        c_mat *= bm2[ix] * bm2[:, None] * bm2[None, : k // 2 + 1]
        ek = KE * c_mat * wz_f[None, :] * (fg[ix].real ** 2 + fg[ix].imag ** 2)
        e_rec += float(np.sum(ek))
        with np.errstate(divide="ignore", invalid="ignore"):
            bk = np.where(k2 > 0.0, 2.0 * (1.0 / k2 + inv4b2), 0.0)
        vir_rec[0] -= 0.5 * float(np.sum(ek * (1.0 - bk * kx * kx)))
        vir_rec[1] -= 0.5 * float(np.sum(ek * (1.0 - bk * (ky_arr[:, None] ** 2))))
        vir_rec[2] -= 0.5 * float(np.sum(ek * (1.0 - bk * (kz_arr[None, :] ** 2))))
        vir_rec[3] -= 0.5 * float(np.sum(ek * (-bk * kx * ky_arr[:, None])))
        vir_rec[4] -= 0.5 * float(np.sum(ek * (-bk * kx * kz_arr[None, :])))
        vir_rec[5] -= 0.5 * float(np.sum(ek * (-bk * ky_arr[:, None] * kz_arr[None, :])))
        fg[ix] *= 2.0 * c_mat

    phi = np.fft.irfftn(fg, s=(k, k, k), axes=(0, 1, 2)) * (k**3) * KE
    f_rec = np.zeros_like(xs)
    for a in range(4):
        ia = (idx[:, 0] + a) % k
        for b in range(4):
            ib = (idx[:, 1] + b) % k
            for c in range(4):
                p = phi[ia, ib, (idx[:, 2] + c) % k]
                f_rec[:, 0] -= qs * dwx[:, a] * wy[:, b] * wz[:, c] * p * (k / box[0])
                f_rec[:, 1] -= qs * wx[:, a] * dwy[:, b] * wz[:, c] * p * (k / box[1])
                f_rec[:, 2] -= qs * wx[:, a] * wy[:, b] * dwz[:, c] * p * (k / box[2])

    return dict(
        kgrid=k,
        pme_order=4,
        beta=beta,
        inv_beta=1.0 / beta,
        rc=rc,
        beta_h=beta * float(box[0]) / k,
        e_sr_unshifted=sr["e_sr_unshifted"],
        e_shift=sr["e_shift"],
        e_sr_shifted=sr["e_sr_shifted"],
        e_self=sr["e_self"],
        gmx_coul_sr_shifted=sr["e_sr_shifted"] - sr["e_self"],
        gmx_coul_sr_unshifted=sr["e_sr_unshifted"] - sr["e_self"],
        e_rec=e_rec,
        e_tot_unshifted=sr["e_sr_unshifted"] - sr["e_self"] + e_rec,
        e_tot_shifted=sr["e_sr_shifted"] - sr["e_self"] + e_rec,
        vir_sr=sr["virial"],
        vir_rec=vir_rec,
        vir_tot=sr["virial"] + vir_rec,
        forces=sr["forces"] + f_rec,
    )


def force_diff_stats(fa: np.ndarray, fb: np.ndarray, norm_ref_c: float, norm_ref_all: float) -> dict:
    df = fa - fb
    an = np.linalg.norm(df, axis=1)
    nrm = float(np.linalg.norm(df))
    return dict(
        l2=nrm,
        rel_l2_vs_ewald_charged=nrm / norm_ref_c,
        rel_l2_vs_all_atoms=nrm / norm_ref_all,
        rms_atom_charged=float(np.sqrt(np.mean(an**2))),
        rms_atom_all_atoms=float(np.sqrt(np.sum(an**2) / NATOMS_C)),
        max_comp=float(np.max(np.abs(df))),
        max_atom=float(np.max(an)),
        mean_xyz=[float(v) for v in np.mean(df, axis=0)],
        std_xyz=[float(v) for v in np.std(df, axis=0)],
    )


def strip_arrays(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if k == "forces":
            continue
        if isinstance(v, np.ndarray):
            out[k] = [float(x) for x in v]
        else:
            out[k] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/neon_sysC_pme_control_20261217.json")
    args = ap.parse_args()

    ref_dir = ROOT / "results/astra_sysC/reference"
    charges_p = ref_dir / "charges.tsv"
    lj_tsv_p = ref_dir / "lj_bond_angle.tsv"
    lj_f_p = ref_dir / "lj_bond_angle.f64.float_images"
    main_dir = ROOT / "results/astra_sysC/main/C/stock-probe/step0"
    v26_dir = ROOT / "results/astra_sysC/v2026.4/C/stock-probe/step0"
    v25_dir = ROOT / "results/astra_sysC/v2025.6/C/stock-probe/step0"

    cids, qs, xs = load_charges(charges_p)
    e_main = parse_xvg_step0(main_dir / "energy.xvg")
    e_v26 = parse_xvg_step0(v26_dir / "energy.xvg")
    e_v25 = parse_xvg_step0(v25_dir / "energy.xvg")
    box = np.array([e_main["Box-X"], e_main["Box-Y"], e_main["Box-Z"]], dtype=np.float64)
    lj_row = load_lj_ba_row(lj_tsv_p, "float_images")
    f_lj = np.fromfile(lj_f_p, dtype="<f8").reshape(NATOMS_C, 3)
    f_main = np.fromfile(main_dir / "forces.f32", dtype="<f4").astype(np.float64).reshape(NATOMS_C, 3)
    f_v26 = np.fromfile(v26_dir / "forces.f32", dtype="<f4").astype(np.float64).reshape(NATOMS_C, 3)
    f_v25 = np.fromfile(v25_dir / "forces.f32", dtype="<f4").astype(np.float64).reshape(NATOMS_C, 3)
    f_main_elec = (f_main - f_lj)[cids]

    vir_lj = np.array([lj_row[k] for k in VIR_KEYS], dtype=np.float64)
    vir_main = np.array([e_main[k] for k in VIR_KEYS], dtype=np.float64)
    vir_main_elec = vir_main - vir_lj
    vir_main_norm9 = float(np.linalg.norm([e_main[k] for k in VIR9_KEYS]))

    ew_045 = exact_ewald(xs, qs, box, 0.45, 9.0, 14)
    ew_035 = exact_ewald(xs, qs, box, 0.35, 10.5, 12)
    beta_110 = bisect_ewald_beta(1.1, EWALD_RTOL)
    sr_stock = real_space_ewald(xs, qs, box, beta_110, 1.1)
    coul_sr_exact_shifted = sr_stock["e_sr_shifted"] - sr_stock["e_self"]
    coul_sr_exact_unshifted = sr_stock["e_sr_unshifted"] - sr_stock["e_self"]
    coul_rec_exact_beta110 = ew_045["e_tot"] - coul_sr_exact_unshifted

    pme_192 = smooth_pme(xs, qs, box, 192, beta_110, 1.1)
    beta_1401 = bisect_ewald_beta(1.401, EWALD_RTOL)
    pme_144_bis = smooth_pme(xs, qs, box, 144, beta_1401, 1.401)
    pme_144_log = smooth_pme(xs, qs, box, 144, 1.0 / 0.448, 1.401)

    norm_ew = float(np.linalg.norm(ew_045["forces"]))
    norm_all = float(np.linalg.norm(f_main))

    def pair_summary(name_a: str, e_a: float, f_a: np.ndarray, v_a: np.ndarray,
                     name_b: str, e_b: float, f_b: np.ndarray, v_b: np.ndarray,
                     extra: dict | None = None) -> dict:
        dv = v_a - v_b
        dv9 = math.sqrt(dv[0]**2 + dv[1]**2 + dv[2]**2 + 2*(dv[3]**2 + dv[4]**2 + dv[5]**2))
        d = dict(
            lhs=name_a,
            rhs=name_b,
            delta_e_tot_kj_mol=float(e_a - e_b),
            rel_delta_e_tot=float((e_a - e_b) / abs(e_b)),
            force_charged=force_diff_stats(f_a, f_b, norm_ew, norm_all),
            delta_virial_6=[float(x) for x in dv],
            delta_virial_frob=dv9,
            rel_delta_virial_vs_main9=dv9 / vir_main_norm9,
        )
        if extra:
            d.update(extra)
        return d

    main_ctot = e_main["Coulomb (SR)"] + e_main["Coul. recip."]
    ew_ctot_sh = ew_045["e_tot"] - sr_stock["e_shift"]

    doc = dict(
        schema=1,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        system="C",
        name="SP2_SURF762_v21",
        natoms=NATOMS_C,
        n_charged=int(len(qs)),
        sum_q=float(np.sum(qs)),
        sum_q2=float(np.sum(qs**2)),
        box_nm=[float(v) for v in box],
        epsfac_kj_mol_nm_e2=KE,
        beta_stock_rc1p1_rtol1e5=beta_110,
        norms=dict(
            f_main_all_atoms=norm_all,
            f_main_charged=float(np.linalg.norm(f_main[cids])),
            f_ewald_charged=norm_ew,
            virial_main_frob9=vir_main_norm9,
        ),
        provenance={
            "charges_tsv": sha256(charges_p),
            "lj_bond_angle_tsv": sha256(lj_tsv_p),
            "lj_bond_angle_float_images": sha256(lj_f_p),
            "main_step0_forces": sha256(main_dir / "forces.f32"),
            "main_step0_energy": sha256(main_dir / "energy.xvg"),
            "v2026_4_step0_forces": sha256(v26_dir / "forces.f32"),
            "v2025_6_step0_forces": sha256(v25_dir / "forces.f32"),
        },
        stock_notunepme_192={
            lbl: dict(
                coul_sr=ev["Coulomb (SR)"],
                coul_recip=ev["Coul. recip."],
                coul_tot=ev["Coulomb (SR)"] + ev["Coul. recip."],
                lj_sr=ev["LJ (SR)"],
                potential=ev["Potential"],
                virial_6=[ev[k] for k in VIR_KEYS],
            )
            for lbl, ev in (("main", e_main), ("v2026.4", e_v26), ("v2025.6", e_v25))
        },
        main_minus_lj_ba_virial_6=[float(x) for x in vir_main_elec],
        exact_ewald_alpha0p45=strip_arrays(ew_045),
        exact_ewald_alpha0p35=strip_arrays(ew_035),
        exact_ewald_stock_beta_split=dict(
            beta=beta_110,
            rc=1.1,
            shift=sr_stock["shift"],
            npairs=sr_stock["npairs"],
            e_sr_unshifted=sr_stock["e_sr_unshifted"],
            e_shift=sr_stock["e_shift"],
            e_self=sr_stock["e_self"],
            gmx_coul_sr_shifted=coul_sr_exact_shifted,
            gmx_coul_sr_unshifted=coul_sr_exact_unshifted,
            gmx_coul_recip_exact=coul_rec_exact_beta110,
            e_tot_unshifted=ew_045["e_tot"],
            e_tot_shifted=ew_ctot_sh,
        ),
        pme_192_rc1p100=strip_arrays(pme_192),
        pme_144_rc1p401_bisect=strip_arrays(pme_144_bis),
        pme_144_rc1p401_logbeta=strip_arrays(pme_144_log),
        comparisons=dict(
            ewald_invariance_0p35_vs_0p45=pair_summary(
                "ewald_0p35", ew_035["e_tot"], ew_035["forces"], ew_035["vir_tot"],
                "ewald_0p45", ew_045["e_tot"], ew_045["forces"], ew_045["vir_tot"],
            ),
            main_vs_pme192=pair_summary(
                "main_192", main_ctot, f_main_elec, vir_main_elec,
                "pme_192", pme_192["e_tot_shifted"], pme_192["forces"], pme_192["vir_tot"],
                extra=dict(
                    delta_coul_sr=e_main["Coulomb (SR)"] - pme_192["gmx_coul_sr_shifted"],
                    delta_coul_recip=e_main["Coul. recip."] - pme_192["e_rec"],
                ),
            ),
            main_vs_exact_ewald=pair_summary(
                "main_192", main_ctot, f_main_elec, vir_main_elec,
                "ewald_0p45_shifted", ew_ctot_sh, ew_045["forces"], ew_045["vir_tot"],
                extra=dict(
                    delta_coul_sr=e_main["Coulomb (SR)"] - coul_sr_exact_shifted,
                    delta_coul_recip=e_main["Coul. recip."] - coul_rec_exact_beta110,
                    delta_e_tot_vs_unshifted=main_ctot - ew_045["e_tot"],
                    note="main_minus_lj_ba_virial_6 includes ~0.1-1 kJ/mol FP32 stock shift/virial roundoff plus the single (21570,82540) LJ pair flip.",
                ),
            ),
            pme192_vs_exact_ewald=pair_summary(
                "pme_192_unshifted", pme_192["e_tot_unshifted"], pme_192["forces"], pme_192["vir_tot"],
                "ewald_0p45_unshifted", ew_045["e_tot"], ew_045["forces"], ew_045["vir_tot"],
                extra=dict(delta_coul_recip=pme_192["e_rec"] - coul_rec_exact_beta110),
            ),
            pme144_bisect_vs_exact_ewald=pair_summary(
                "pme_144_bisect_unshifted", pme_144_bis["e_tot_unshifted"], pme_144_bis["forces"], pme_144_bis["vir_tot"],
                "ewald_0p45_unshifted", ew_045["e_tot"], ew_045["forces"], ew_045["vir_tot"],
            ),
            pme144_logbeta_vs_exact_ewald=pair_summary(
                "pme_144_logbeta_unshifted", pme_144_log["e_tot_unshifted"], pme_144_log["forces"], pme_144_log["vir_tot"],
                "ewald_0p45_unshifted", ew_045["e_tot"], ew_045["forces"], ew_045["vir_tot"],
            ),
            pme144_bisect_vs_pme192=pair_summary(
                "pme_144_bisect_unshifted", pme_144_bis["e_tot_unshifted"], pme_144_bis["forces"], pme_144_bis["vir_tot"],
                "pme_192_unshifted", pme_192["e_tot_unshifted"], pme_192["forces"], pme_192["vir_tot"],
                extra=dict(
                    delta_e_tot_shifted=pme_144_bis["e_tot_shifted"] - pme_192["e_tot_shifted"],
                    delta_coul_sr_shifted=pme_144_bis["gmx_coul_sr_shifted"] - pme_192["gmx_coul_sr_shifted"],
                    delta_coul_recip=pme_144_bis["e_rec"] - pme_192["e_rec"],
                ),
            ),
            pme144_logbeta_vs_pme192=pair_summary(
                "pme_144_logbeta_unshifted", pme_144_log["e_tot_unshifted"], pme_144_log["forces"], pme_144_log["vir_tot"],
                "pme_192_unshifted", pme_192["e_tot_unshifted"], pme_192["forces"], pme_192["vir_tot"],
                extra=dict(
                    delta_e_tot_shifted=pme_144_log["e_tot_shifted"] - pme_192["e_tot_shifted"],
                    delta_coul_sr_shifted=pme_144_log["gmx_coul_sr_shifted"] - pme_192["gmx_coul_sr_shifted"],
                    delta_coul_recip=pme_144_log["e_rec"] - pme_192["e_rec"],
                ),
            ),
            v2026_4_vs_main_charged=force_diff_stats(f_v26[cids], f_main[cids], norm_ew, norm_all),
            v2025_6_vs_main_charged=force_diff_stats(f_v25[cids], f_main[cids], norm_ew, norm_all),
        ),
    )

    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(f"Wrote {args.out} ({args.out.stat().st_size} B) sha256={sha256(args.out)}")
    print(f"Euler trace check: 0.45={ew_045['euler_vir_trace_rel_err']:.3e} 0.35={ew_035['euler_vir_trace_rel_err']:.3e}")
    for k in ("ewald_invariance_0p35_vs_0p45", "main_vs_pme192", "main_vs_exact_ewald",
              "pme192_vs_exact_ewald", "pme144_bisect_vs_exact_ewald",
              "pme144_bisect_vs_pme192", "pme144_logbeta_vs_pme192"):
        c = doc["comparisons"][k]
        fc = c["force_charged"]
        print(f"  {k:32s}: dE={c['delta_e_tot_kj_mol']:+.6f} relF={fc['rel_l2_vs_ewald_charged']:.3e} rms_c={fc['rms_atom_charged']:.3e} max_c={fc['max_comp']:.3e} dVir={c['delta_virial_frob']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
