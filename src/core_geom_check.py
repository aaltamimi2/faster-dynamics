#!/usr/bin/env python3
"""aa_core_geom/1 (LYRA, AA-M5 L5-4 / L5-9 oracle side): FP64 certification of the live Core/Shell split.

NOVA's M5 full water kernel treats a water pair as CoreGuaranteed (all 9 site-site interactions evaluated with no
cut-off masks) when float32 r_OO^2 < rCoreExact^2, rCoreExact = rc - 2*max(dOH, 0.096) - 0.002 = 1.006 nm. That is
exact only if every site pair of every such water pair lies inside rc under the image shift the kernel applies (the
O-O minimum-image shift, applied to all three sites). This tool checks that on real engine frames, in FP64 on the
frame's float32 x: for every water pair with r_OO < rCoreExact + band, the maximum of the 9 site distances (O-O
shift) must be < rc. It also reports the per-frame SETTLE geometry (O-H and H-H extremes) behind the bound
max_site <= r_OO + 2*max dOH, and checks the static pre-registered bound rCoreExact <= 1.00854.

Usage (worktree root): python3 -B .work/lyra/core_geom_check.py batch <archive_root> <out.json>
                       python3 -B .work/lyra/core_geom_check.py controls <trr> <out.json>
Controls (must raise): core radii above the static bound must produce site distances >= rc on a real frame, and a
water whose H is pushed outward along the O-O axis (broken geometry) must be flagged at the nominal radius; the
nominal radius and the static bound must stay clean on the unmodified frame.
Frames: the same G0 / spot TRRs list_mult_check batch reads (m3d, m3f, m3w G0 and G1 spots; g2d spot_0).
"""
import gzip
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

TOOL = "aa_core_geom/1"
RC = 1.2
D_OH_MIN = 0.096       # NOVA's max(dOH, 0.096) floor
MARGIN = 0.002
R_CORE_EXACT = RC - 2.0 * max(0.09572, D_OH_MIN) - MARGIN   # 1.006 (TIP3P dOH 0.09572 < 0.096)
STATIC_BOUND = 1.00854  # LYRA 0930 L5-4 (i)
BAND = 1e-5             # float32 r2 rounding vs FP64 on float32 x (generous)
N_WAT = 7018
SOLUTE = {21054: 0, 21089: 35}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path("src") / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O = _load("aa_fp64_oracle")
G = _load("aa_gate_score")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frame_check(x, H, r_core=R_CORE_EXACT):
    x = np.asarray(x, dtype=np.float64)
    nat = x.shape[0]
    if nat not in SOLUTE:
        raise ValueError(f"unknown system with {nat} atoms")
    off = SOLUTE[nat]
    assert nat - off == 3 * N_WAT
    w = np.arange(N_WAT)
    iO, iH1, iH2 = off + 3 * w, off + 3 * w + 1, off + 3 * w + 2
    Hinv = np.linalg.inv(H)
    # intra-water geometry (minimum image within the molecule)
    dOH1 = np.linalg.norm(O.min_image(x[iH1] - x[iO], H, Hinv), axis=1)
    dOH2 = np.linalg.norm(O.min_image(x[iH2] - x[iO], H, Hinv), axis=1)
    dHH = np.linalg.norm(O.min_image(x[iH2] - x[iH1], H, Hinv), axis=1)
    dOH = np.concatenate([dOH1, dOH2])
    # candidate core pairs on O atoms
    a, b, drOO, r2 = O.find_pairs(x[iO], H, r_core + BAND)
    rOO = np.sqrt(r2)
    # sites of each water relative to its own O (molecule kept whole by minimum image)
    rel = np.stack([np.zeros((N_WAT, 3)), O.min_image(x[iH1] - x[iO], H, Hinv), O.min_image(x[iH2] - x[iO], H, Hinv)], axis=1)
    # site k of water a at rel[a,k]; site l of water b at drOO + rel[b,l]  (O-O shift applied to all sites)
    d = drOO[:, None, None, :] + rel[b][:, None, :, :] - rel[a][:, :, None, :]
    dist = np.sqrt(np.einsum("pklc,pklc->pkl", d, d)).reshape(len(a), 9)
    mx = dist.max(axis=1) if len(a) else np.zeros(0)
    k = int(np.argmax(mx)) if len(a) else -1
    return dict(n_core_candidates=int(len(a)), max_site_dist=float(mx.max()) if len(a) else None,
                margin_to_rc=float(RC - mx.max()) if len(a) else None,
                r_OO_at_max=float(rOO[k]) if k >= 0 else None,
                n_site_ge_rc=int((dist >= RC).sum()),
                bound_rOO_plus_2dOHmax=float(rOO.max() + 2.0 * dOH.max()) if len(a) else None,
                dOH_min=float(dOH.min()), dOH_max=float(dOH.max()), dHH_min=float(dHH.min()), dHH_max=float(dHH.max()),
                ok=bool((dist < RC).all()))



def controls(trr, out):
    fr = G.read_trr_any(trr)[0]
    H = np.asarray(fr["box"], dtype=np.float64)
    x = np.asarray(fr["x"], dtype=np.float64)
    sweep = []
    for rcore, want_clean in ((R_CORE_EXACT, True), (STATIC_BOUND, True), (1.0095, None), (1.012, None), (1.02, False)):
        r = frame_check(x, H, rcore)
        sweep.append(dict(r_core=rcore, n_site_ge_rc=r["n_site_ge_rc"], max_site_dist=r["max_site_dist"],
                          expect=("clean" if want_clean else ("violations" if want_clean is False else "descriptive")),
                          ok=(want_clean is None) or ((r["n_site_ge_rc"] == 0) == want_clean)))
    # broken geometry: the core-candidate pair with the largest r_OO; push water b's H1 outward along the O-O axis
    nat = x.shape[0]; off = SOLUTE[nat]
    iO = off + 3 * np.arange(N_WAT)
    Hinv = np.linalg.inv(H)
    a, b, drOO, r2 = O.find_pairs(x[iO], H, R_CORE_EXACT + BAND)
    k = int(np.argmax(r2))
    u = drOO[k] / np.sqrt(r2[k])
    xb = x.copy()
    hb = off + 3 * int(b[k]) + 1
    xb[hb] = xb[off + 3 * int(b[k])] + u * 0.25  # H1 of water b, 0.25 nm from its O, pointing away from water a
    rb = frame_check(xb, H, R_CORE_EXACT)
    broken = dict(pair=[int(a[k]), int(b[k])], r_OO=float(np.sqrt(r2[k])), pushed_H_index=hb, n_site_ge_rc=rb["n_site_ge_rc"],
                  max_site_dist=rb["max_site_dist"], ok=(rb["n_site_ge_rc"] > 0 and not rb["ok"]))
    res = dict(tool=TOOL, tool_sha256=_sha(__file__), mode="controls", trr_sha256=_sha(trr), frame=str(Path(trr).parent.name) + "/" + Path(trr).name,
               sweep=sweep, broken_geometry=broken,
               controls_ok=bool(all(s["ok"] for s in sweep) and broken["ok"]))
    out = Path(out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for s in sweep:
        print(f"r_core {s['r_core']:.5f}: site>=rc {s['n_site_ge_rc']:>4} max-site {s['max_site_dist']:.6f} expect {s['expect']} ok={s['ok']}")
    print(f"broken geometry (H pushed 0.25 nm outward on the r_OO={broken['r_OO']:.6f} pair): site>=rc {broken['n_site_ge_rc']} ok={broken['ok']}")
    print(f"{TOOL}: controls_ok {res['controls_ok']} | {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
    return 0 if res["controls_ok"] else 1


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "controls":
        return controls(sys.argv[2], sys.argv[3])
    if len(sys.argv) != 4 or sys.argv[1] != "batch":
        raise SystemExit(__doc__)
    root, out = Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    jobs = []
    for d in sorted(list(root.glob("m3?/m3?/g0_*")) + list(root.glob("m3?/m3?/g1_*")) + list(root.glob("g2d/g2d/g2_nvt"))):
        if (d / "g0_step01.trr.gz").is_file():
            jobs.append((d, d / "g0_step01.trr.gz", "g0"))
        for t in sorted(d.glob("spot_*.trr")):
            jobs.append((d, t, t.stem))
    rows = []
    for d, t, lab in jobs:
        fr = G.read_trr_any(t)[0]
        H = np.asarray(fr["box"], dtype=np.float64)
        r = frame_check(fr["x"], H)
        r.update(frame=f"{d.parent.name}/{d.name}/{lab}", trr_sha256=_sha(t))
        rows.append(r)
        print(f"{r['frame']:<44} core-candidates {r['n_core_candidates']:>7} max-site {r['max_site_dist']:.6f} margin {r['margin_to_rc']:.6f} dOH [{r['dOH_min']:.7f},{r['dOH_max']:.7f}] ok={r['ok']}", flush=True)
    res = dict(tool=TOOL, tool_sha256=_sha(__file__), rc=RC, r_core_exact=R_CORE_EXACT, band=BAND,
               static_bound=STATIC_BOUND, static_ok=bool(R_CORE_EXACT <= STATIC_BOUND),
               frames=rows, n_frames=len(rows), all_ok=bool(rows) and all(r["ok"] for r in rows) and R_CORE_EXACT <= STATIC_BOUND,
               min_margin=min(r["margin_to_rc"] for r in rows) if rows else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{TOOL}: frames {len(rows)} all_ok {res['all_ok']} static rCoreExact {R_CORE_EXACT:.6f} <= {STATIC_BOUND} {res['static_ok']} min margin {res['min_margin']} | {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
