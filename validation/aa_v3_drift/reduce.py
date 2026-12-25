#!/usr/bin/env python3
"""Reads the trajectory files of finished stages and keeps what the scorer needs: reduce.json (numbers of the single frames, comparison with double precision) and
reduce.npz (water structure, shape of the bilayer).   reduce.py OUT [SYSTEM/STAGE ...]"""
import argparse, ctypes, json, math, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import frames, gmxfiles, judge, kit, membrane, tpr

HIST = ctypes.CDLL(os.environ.get("OO_HIST", str(kit.AA / ".work/aa_v3/opus/bin/oo_hist.so"))).oo_hist
EDGE = np.linspace(0.0, 1.0, 501)
JUDGED = {"eq": 0, "nve": 1, "nvt": 2, "probe": 1, "npt": 3}               # frames per stage that double precision GROMACS recalculates


def pairs(x, L):
    h = np.zeros(len(EDGE) - 1, np.int64); w = np.ascontiguousarray(np.mod(x.astype(float), L)); w[w >= L] = 0; dp = ctypes.POINTER(ctypes.c_double)
    r = HIST(w.ctypes.data_as(dp), len(w), np.ascontiguousarray(L, float).ctypes.data_as(dp), ctypes.c_double(EDGE[-1]), len(h), EDGE.ctypes.data_as(dp), h.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)))
    return None if r else h


def reduce(d, info):
    t = tpr.read(d / "in.tpr"); F = frames.System(t); out = {"frames": [F.frame(q) for q in gmxfiles.trr(d / "md.trr")], "dof": F.dof}; arr = {}
    if (d / "md.xtc").exists():
        oxy = F.wat[:, 0]; n = len(oxy); shell = 4 / 3 * math.pi * np.diff(EDGE ** 3); acc, times, shape = [], [], []; M = membrane.Popc(F.S) if info["system"] == "popc" else None; total = sum(1 for _ in gmxfiles.xtc(d / "md.xtc")); every = max(1, total // 400)
        for k, (step, time_, L, x) in enumerate(gmxfiles.xtc(d / "md.xtc")):
            if len(x) != t.natoms: raise SystemExit(f"{d}: md.xtc holds {len(x)} of {t.natoms} atoms")
            if M is not None: shape.append((time_, M.frame(x, L)))
            if k % every == 0 and L.min() >= 3.0:
                h = pairs(x[oxy], L)
                if h is not None: acc.append(h / (n * (n - 1) / 2 / L.prod() * shell)); times.append(time_)
        if acc: b = [q.mean(0) for q in np.array_split(np.array(acc), min(10, len(acc)))]; arr |= {"r": (EDGE[1:] + EDGE[:-1]) / 2, "g": np.mean(acc, 0), "g_blocks": np.array(b), "g_times": np.array(times)}
        if shape:
            arr |= {"shape_time": np.array([q[0] for q in shape]), **{k: np.array([q[1][k] for q in shape]) for k in ("area", "thickness", "order")}}; z = np.array([q[1]["density"] for q in shape]); arr["density_blocks"] = np.array([q.mean(0) for q in np.array_split(z, 10)])
            out["upper"] = sorted({q[1]["upper"] for q in shape}); out["order_names"] = list(M.tail)
    if JUDGED[info["stage"]]:
        judge.run_folder(d, JUDGED[info["stage"]])
    np.savez_compressed(d / "reduce.npz", **arr); (d / "reduce.json").write_text(json.dumps(out))


def main():
    p = argparse.ArgumentParser(); p.add_argument("out", type=Path); p.add_argument("which", nargs="*"); a = p.parse_args()
    for d in ([a.out / w for w in a.which] or sorted(q.parent for q in a.out.glob("*/*/run.json"))):
        info = json.loads((d / "run.json").read_text())
        if info["exit"] != 0: print(f"{d}: not complete, left alone"); continue
        if not (d / "reduce.json").exists():
            b = time.time(); reduce(d, info); print(f"{info['system']} {info['stage']}: reduced in {time.time() - b:.0f} s", flush=True)


if __name__ == "__main__": main()
