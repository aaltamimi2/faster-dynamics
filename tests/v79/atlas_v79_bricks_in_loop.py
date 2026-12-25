#!/usr/bin/env python3
"""CG-V79, brick lists in the universal loop against stock GROMACS in double precision (ATLAS): ORION's cases (orion_v79_stock_parity.py) in boxes with
edges half as long again, about 2,700 beads, with GMX5X_PAIRS=bricks. In the small boxes every bead meets every other one.

  atlas_v79_bricks_in_loop.py PROGRAM OUT [CASE ...]        PROGRAM: orion_v79_md.cu built with -DREAL_PAIRS; WORKERS=2 cases at a time
  GMX5X_CHARGES=bricks in the environment: lists for the charges as well. They are so few that every one would meet every other one.
"""
import concurrent.futures as cf, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
os.environ["GMX5X_PAIRS"] = "bricks"  # goes to the program through p.ENV
import orion_v79_stock_parity as p

p.BOXES = {name: (tuple(1.5 * v for v in edges), tilt) for name, (edges, tilt) in p.BOXES.items()}
# Single forces have the rounding errors of floats, like those of stock in mixed precision: that is up to 8e-6 away from double precision in a box with 6,600 beads,
# and here comes the grid of the forces on top. Positions beyond 8 nm are rounded to 5e-7 nm in the files.
p.LIMIT = {**p.LIMIT, "x": 4e-6, "f0": p.MIXED["f0"], "f": 4e-4, "box": 2e-6}
p.MIXED = {**p.MIXED, "x": 4e-6, "f": 4e-4, "box": 4e-6}


def edge_pairs(frames, cutoffs):
    """As in the original, a few beads at a time: all pairs at once would take a gigabyte"""
    n = 0
    for f in frames:
        s = f["x"] @ np.linalg.inv(f["box"])
        for i in range(0, len(s), 64):
            d = s[i:i + 64, None] - s[None]
            r = np.sqrt((((d - np.rint(d)) @ f["box"]) ** 2).sum(-1))
            n += sum(int((abs(r - c) < 1.2e-6).sum()) for c in set(cutoffs))
    return n


later = {}  # case: added to the seeds


def make_system(out, shape, charged, seed=7, plain=p.make_system):
    """One bead per line in the index file: grompp reads at most 4,095 characters of a line"""
    plain(out, shape, charged, seed + later.get(out.name, 0))
    lines = (out / "index.ndx").read_text().split("\n")
    (out / "index.ndx").write_text("\n".join(v if v.startswith("[") else v.replace(" ", "\n") for v in lines))


def case(program, root, name, plain=p.case):
    """Up to 95 of 100 starts have a pair at the cutoff, because many beads of the start grid are nearly that far apart. The original tries nine starts."""
    for later[name] in range(0, 200, 10):
        try:
            worst, bad = plain(program, root, name)
            break
        except RuntimeError as e:
            if "no start" not in str(e) or later[name] == 190:
                raise
    path = re.search(r"GMX5X_PATH.*", (root / name / "ours.txt").read_text()).group(0)
    if " bricks=none" in path or (os.environ.get("GMX5X_CHARGES") == "bricks" and "chargebricks=none" in path and "charges=none" not in path):
        bad.append("ran without bricks: " + path)
    return worst, bad


SWITCH = {"vdw-modifier": "Force-switch", "rvdw-switch": "0.9", "rvdw": "1.2", "rcoulomb": "1.2"}
p.CASES.update({"dispersion": ("cube", True, {"DispCorr": "EnerPres"}), "dispersion-energy": ("dodecahedron", True, {"DispCorr": "Ener", "vdw-modifier": "None", **p.SEMI}),
                "dispersion-switch": ("hexagonal", False, {"DispCorr": "EnerPres", **SWITCH})})
p.edge_pairs, p.make_system, p.case = edge_pairs, make_system, case
p.cf = type("cf", (), {"ThreadPoolExecutor": staticmethod(lambda n: cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", n))))})
if __name__ == "__main__":
    sys.exit(p.main())
