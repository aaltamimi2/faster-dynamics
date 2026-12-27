#!/usr/bin/env python3
"""Compares every stage input that kit.py writes with its start file, both read by stock GROMACS (gmx dump). Only the settings of the stage may differ, and positions,
velocities and box have to be those of the state that went in.   test_inputs.py GMX WORKDIR [SYSTEM ...]      (GMX: any gmx that reads run input version 138)"""
import os, re, struct, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import gmxfiles, kit, tpr


def write_trr(path, step, t, box, x, v):
    n = len(x); s = b"GMX_trn_file"; f = lambda a: np.asarray(a, ">f4").tobytes()
    with open(path, "wb") as h:
        h.write(struct.pack(">3i", 1993, len(s) + 1, len(s)) + s + struct.pack(">13i", 0, 0, 36, 0, 0, 0, 0, 12 * n, 12 * n, 0, n, step, 0) + struct.pack(">2f", t, 0.0) + f(box) + f(x) + f(v))


def dump(gmx, path):
    """settings, everything between settings and positions, positions, velocities, box"""
    r = subprocess.run([gmx, "-quiet", "-nobackup", "dump", "-s", str(path)], capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""))
    if r.returncode: raise SystemExit(f"{path}: gmx dump failed\n{r.stderr[-800:]}")
    s = r.stdout.splitlines(); k = next(i for i, q in enumerate(s) if q.startswith("header:") or q.startswith("topology:")); set_, rest = s[1:k], s[k:]
    arr = {"x": [], "v": [], "box": []}; other = []
    for q in rest:
        m = re.match(r"\s+(x|v|box)\[\s*\d+\]=\{\s*(\S+),\s*(\S+),\s*(\S+)\}", q)
        if m: arr[m[1]].append([float(m[j]) for j in (2, 3, 4)])
        else: other.append(q)
    out = {}
    for i, q in enumerate(set_):
        m = re.match(r"\s*([\w-]+)(?:\s*=|:)\s*(.*)$", q)
        if m: out.setdefault(m[1], []).append(m[2].strip())
    return out, other, {k: np.array(v) for k, v in arr.items()}


def without_output(lines):
    """the same lines without the group of the compressed output (column 8 of the group numbers): kit.py writes all atoms, see all_atoms()"""
    return [q.split("=")[0] + " ".join(w for k, w in enumerate(q.split("=")[1].split()) if k != 7) if q.lstrip().startswith("groupnr[") else "Compressed X" if q.lstrip().startswith("Compressed X:") else q for q in lines]


def main():
    gmx, work = sys.argv[1], Path(sys.argv[2]); work.mkdir(parents=True, exist_ok=True); bad = 0
    for system in sys.argv[3:] or kit.SYSTEMS:
        a = dump(gmx, kit.base(system)); rng = np.random.default_rng(5); t = tpr.read(kit.base(system)); n = t.natoms
        x, v, box = t.x + rng.normal(0, 0.01, (n, 3)), rng.normal(0, 0.5, (n, 3)), t.box * [1.001, 1.002, 0.997]
        state = work / "state.trr"; write_trr(state, 500, 1.0, box, x, v); q = gmxfiles.last_state(state); cell = q["cell"] if np.ndim(q["cell"]) == 2 else np.diag(q["cell"])
        if not (np.array_equal(q["x"], np.float32(x)) and np.array_equal(q["v"], np.float32(v)) and np.array_equal(cell, np.float32(box).astype(float))): raise SystemExit("the .trr reader is wrong")
        for stage in kit.STAGES:
            if not kit.length(system, stage): continue
            use = None if stage == "eq" or (stage == "npt" and t.ir.continuation) else state; out = work / f"{system}_{stage}.tpr"; kit.make_input(system, stage, use, out); b = dump(gmx, out)
            diff = {k: (a[0].get(k), b[0].get(k)) for k in sorted(set(a[0]) | set(b[0])) if a[0].get(k) != b[0].get(k)}; want = kit.changes(system, stage, t.ir.dt)
            off = {"pcoupltype", "tau-p", "nstpcouple"} if want.get("pcoupl") == kit.NO else set()                              # gmx dump leaves these lines out without pressure coupling
            wrong = [k for k in diff if k not in want and k not in off]
            for k, w in want.items():
                if k in off: continue
                got = b[0].get(k); w = {0: "No", 6: "V-rescale", 5: "C-rescale"}[w] if k in ("tcoupl", "pcoupl") else {True: "true", False: "false"}[w] if isinstance(w, bool) else w
                if got is None or not all((g == w) if isinstance(w, str) else float(g) == float(w) for g in got): wrong.append(f"{k} is {got}, not {w}")
            same = without_output(a[1]) == without_output(b[1]); g = [q for q in b[1] if q.lstrip().startswith("Compressed X:")]
            if len(g) != 1 or g[0].split()[2] != str(n): wrong.append(f"not all atoms in the compressed output: {g}")
            e = [np.abs(b[2]["x"] - (x if use else a[2]["x"])).max(), np.abs(b[2]["v"] - (v if use else a[2]["v"])).max(), np.abs(b[2]["box"] - (box if use else a[2]["box"])).max()]
            ok = not wrong and same and max(e) < 6e-5 * max(1, np.abs(x).max()); bad += not ok       # gmx dump prints six digits
            print(f"{'PASS' if ok else 'FAIL'} {system:8s} {stage:5s} {len(want)} settings, {len(diff)} of them differ from the start file; topology {'unchanged' if same else 'CHANGED'}; x, v, box off by {e[0]:.0e} {e[1]:.0e} {e[2]:.0e}" + (f"; WRONG: {wrong}" if wrong else ""))
    print("all inputs as intended" if not bad else f"{bad} inputs are wrong"); return bool(bad)


if __name__ == "__main__": sys.exit(main())
