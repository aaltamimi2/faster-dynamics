#!/usr/bin/env python3
"""Exploratory micelle-identity / nearest-tail-distance audit from NONWATER xtc (OPUS, System C+). NOT a gate.

Names the start-structure micelles by size (M13, M22a, ...; ties ordered by cluster label), tracks which start
micelles share a tail-contact cluster in every frame (no exchange assumed, verified: "split" flags any start
micelle that breaks up), and records the nearest tail-tail distance (minimum image) for every pair of start
micelles. Uses the locked opus_c_metrics primitives read-only (classify, _mol_pairs; same d_tail default 0.6 nm) and
neon_struct_metrics.iter_frames (gmx trjconv -> TRR in a temporary directory; set TMPDIR to control where).

Usage:
  python3 src/opus_c_pair_audit.py --xtc A/md.xtc B/md.xtc --start-gro benchmarks/sp2_surf762_pme/prod.gro \
      --gmx <gmx> [--pairs M13:M22a,M13:M17] [--out audit.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neon_struct_metrics as nsm  # noqa: E402
import opus_c_metrics as cm  # noqa: E402  (locked; read-only use)
import opus_ewald_ref as v1  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--xtc", type=Path, nargs="+", required=True)
    ap.add_argument("--start-gro", type=Path, required=True)
    ap.add_argument("--top", type=Path, default=Path("benchmarks/sp2_surf762_pme/system.top"))
    ap.add_argument("--gmx", default=None)
    ap.add_argument("--d", type=float, default=0.6, help="tail-contact cutoff (nm), the primary Gate-3 value")
    ap.add_argument("--pairs", default="", help="pairs to summarise, e.g. M13:M22a,M13:M17 (default: t=0 dmin < 1.2 nm)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    t0 = time.time()
    xg, H, _ = v1.read_gro(a.start_gro)
    T = None
    out = {"tool": "src/opus_c_pair_audit.py", "exploratory": True, "d_tail_nm": a.d, "start_gro": str(a.start_gro), "runs": {}}
    for xtc in a.xtc:
        rows = []
        for step, t, box, x in nsm.iter_frames(xtc, a.gmx):
            box = np.asarray(box, float).reshape(-1)[:3]
            x = np.asarray(x, float)
            if T is None:
                T = cm.classify(a.top, x.shape[0], cm.DEFAULT_PARAMS["tail_regex"])
                amph, tail, n, nper = T["_amph_atoms"], T["_tail"], T["n_amph"], T["beads_per_amph"]
                molof = np.full(x.shape[0], -1, dtype=np.int64)
                molof[amph] = (amph - amph[0]) // nper
                tail_mol = molof[tail]

                def labels(xx, bx):
                    xs = np.minimum(np.mod(xx, bx), np.nextafter(bx, 0.0))
                    mp, md = cm._mol_pairs(xs, tail, molof, a.d, bx)
                    sel = mp[md <= a.d]
                    adj = csr_matrix((np.ones(len(sel), dtype=np.int8), (sel[:, 0], sel[:, 1])), shape=(n, n))
                    return connected_components(adj, directed=False)[1], xs

                lab0, _ = labels(np.asarray(xg[: x.shape[0]], float), np.diag(np.asarray(H, float)).copy())
                sizes0 = np.bincount(lab0)
                order = np.lexsort((np.arange(len(sizes0)), sizes0))
                name, seen = {}, {}
                for L in order:
                    s = int(sizes0[L])
                    seen[s] = seen.get(s, 0) + 1
                    name[L] = f"M{s}" + (chr(96 + seen[s]) if (sizes0 == s).sum() > 1 else "")
                mic_of_mol = np.array([name[L] for L in lab0])
                mics = [name[L] for L in order]
                tail_of = {m: tail[np.isin(tail_mol, np.flatnonzero(mic_of_mol == m))] for m in mics}
                out["start_micelles"] = mics
            lab, xs = labels(x, box)
            groups = {}
            for mol in range(n):
                groups.setdefault(int(lab[mol]), set()).add(str(mic_of_mol[mol]))
            split = [m for m in mics if len({int(lab[mol]) for mol in np.flatnonzero(mic_of_mol == m)}) > 1]
            trees = {m: cKDTree(xs[tail_of[m]], boxsize=box) for m in mics}
            dmin = {}
            for i, p in enumerate(mics):
                for q in mics[i + 1:]:
                    dd, _ = trees[p].query(xs[tail_of[q]], k=1)
                    dmin[f"{p}:{q}"] = float(dd.min())
            rows.append({"step": int(step), "t_ns": float(t) / 1000.0, "merged": sorted(sorted(g) for g in groups.values() if len(g) > 1),
                         "split": split, "dmin": dmin})
        want = [p for p in a.pairs.split(",") if p] or [k for k, v in rows[0]["dmin"].items() if v < 1.2]
        summ = {}
        for p in want:
            s = np.array([r["dmin"][p] for r in rows])
            free = s[s > a.d]
            summ[p] = {"t0": float(s[0]), "median_unmerged": float(np.median(free)) if len(free) else None,
                       "min_unmerged": float(free.min()) if len(free) else None, "frames_lt_1nm": int((s < 1.0).sum()),
                       "frames_merged": int((s <= a.d).sum()),
                       "merged_times_ns": [r["t_ns"] for r, v in zip(rows, s) if v <= a.d][:20]}
        firsts = {}
        for r in rows:
            for g in r["merged"]:
                firsts.setdefault("+".join(g), r["t_ns"])
        out["runs"][str(xtc)] = {"frames": len(rows), "merged_first_ns": firsts,
                                 "frames_with_merge": sum(bool(r["merged"]) for r in rows),
                                 "any_start_micelle_split": any(r["split"] for r in rows), "pairs": summ,
                                 "global_closest_median_nm": float(np.median([min(r["dmin"].values()) for r in rows])),
                                 "series": rows}
        print(f"[pairs] {xtc}: merged {firsts or 'none'}; split {any(r['split'] for r in rows)}; "
              + "; ".join(f"{p} t0 {v['t0']:.3f} med {v['median_unmerged']:.3f} merged {v['frames_merged']}" for p, v in summ.items()
                          if v["median_unmerged"] is not None))
    if a.out is not None:
        tmp = a.out.with_suffix(a.out.suffix + ".part")
        tmp.write_text(json.dumps(out))
        tmp.rename(a.out)
        print(f"[pairs] wrote {a.out} ({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
