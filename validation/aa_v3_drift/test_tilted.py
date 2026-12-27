#!/usr/bin/env python3
"""Checks what the kit does in tilted boxes, without the engine: the nearest image against a search, molecules that are cut at slanted faces, and whether planted errors are found.
  test_tilted.py        dodecahedron, octahedron and hexagonal prism of LYRA (.work/aa_v3/lyra/inputs/tilted), double precision GROMACS as in judge.py; about 20 s"""
import os, sys
from pathlib import Path
os.environ["KIT_REHEARSAL"] = "tilted"; sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import frames, gmxfiles, judge, kit, score, tpr


def main():
    rng = np.random.default_rng(1); bad = 0; tell = lambda ok, what: (print(("PASS " if ok else "FAIL ") + what, flush=True), 0 if ok else 1)[1]
    shifts = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)], float)
    for name in kit.SYSTEMS:
        t = tpr.read(kit.base(name)); c = t.box; edges = np.diag(c).copy(); d = rng.uniform(-1, 1, (20000, 3)) @ c; q = gmxfiles.nearest(d, c)
        best = np.min([((q + s) ** 2).sum(1) for s in shifts @ c], 0); near = np.sqrt(best) < 0.5 * edges.min(); bad += tell(np.abs((q ** 2).sum(1) - best)[near].max() < 1e-9 and near.sum() > 1000, f"{name}: nearest image of {near.sum()} vectors")
        F = frames.System(t); x = t.x.astype(float); real = F.real                                    # a frame of the input: virtual sites have no place yet
        if len(F.site): i, j, k, l = F.site.T; x[i] = x[j] + F.ab[:, :1] * (x[k] - x[j]) + F.ab[:, 1:] * (x[l] - x[j])
        frame = lambda y, cell: F.frame({"step": 0, "time": 0.0, "x": y, "v": None, "f": None, "box": np.diag(cell).copy(), "cell": cell}); a = frame(x, c); cut = x + rng.integers(-1, 2, (len(x), 3)) @ c; b = frame(cut, c)
        keys = [k for k in ("constraint_max", "water_max", "site_max_nm") if k in a]; bad += tell(all(abs(a[k] - b[k]) < 1e-12 for k in keys), f"{name}: every atom moved by box vectors of its own, same geometry ({', '.join(f'{k} {b[k]:.1e}' for k in keys)})")
        w = frame(cut, np.diag(edges)); bad += tell(all(w[k] > 1e-3 for k in keys if k != "constraint_max"), f"{name}: planted, the same frame taken as rectangular: found, water off by {w['water_max']:.1f}")
        lean = c.copy(); lean[2, 1] += 1e-5; u = frame(x, lean)["tilt_units"]; bad += tell(a["tilt_units"] == 0 and u > score.LIMITS["tilt"], f"{name}: planted, the tilt changes by 0.00001 nm: {u:.0f} rounding units, limit {score.LIMITS['tilt']:.0f}")
        # forces: the frame in the right box against the same frame in a box whose tilt is wrong by 0.001 (positions as they are)
        wrong = c.copy(); wrong[2, 1] += 0.001 * c[1, 1]; g = [judge.rerun(name, [{"x": x, "box": edges, "cell": k}], name)[1][0]["f"].astype(float) for k in (c, c, wrong)]
        rel = lambda p: float(np.sqrt(((p - g[0]) ** 2).sum() / (g[0] ** 2).sum())); bad += tell(rel(g[1]) < score.LIMITS["force"] / 10 and rel(g[2]) > 5 * score.LIMITS["force"], f"{name}: planted, tilt of the forces wrong by 0.001: {rel(g[2]):.1e}, limit {score.LIMITS['force']:.0e}; the right one twice {rel(g[1]):.1e}")
    print("all tests of tilted boxes PASS" if not bad else f"{bad} tests FAIL"); return bool(bad)


if __name__ == "__main__": sys.exit(main())
