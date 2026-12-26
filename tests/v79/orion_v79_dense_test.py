#!/usr/bin/env python3
"""CG-V79: do the lists of neighbours have every pair at very dense spots, too? (ORION)

  orion_v79_dense_test.py GMX OUT [BOX ...]

GMX       gmx with V79, in the image /opt/gmx5x/v79/bin/gmx. GMXLIB has to point to share/gromacs/top if GMX is a CPU build that isn't installed
OUT       work folder, 25 MB for all boxes
BOX       names of the table below, all but the last one if none is given; on a card about 10 s each

Everything within 4 nm of the middle of a box is pulled inwards, until a bead there has up to 550 others within the list radius (1.12 nm); a liquid of normal beads has about 50. Some of them are sites at
the very place of another bead. Every box runs with the lists and over all pairs (GMX5X_PAIRS=bricks|all), and every bead has to get the same force. Beads nearer than about 0.4 nm don't act on
each other here (125 types, by place), because their large forces would hide one lost pair. All others up to the cutoff are worth 0.026 kJ/(mol nm) or more, rounding about 0.001.
The first patch of RC1 (670364cd) loses pairs without a flag from 264 partners on (LYRA's finding of 2026-12-25). In the box "too-dense" a run may stop, but only with a flag for full lists. It makes its lists longer four times before that: a CPU build takes 3 GB of memory, so ask for it by name.
"""
import os, pathlib, re, subprocess, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from orion_v79_loop_test import read_trr

BOXES = {  # name: squeeze (density in the middle: 8 / squeeze^3 per nm^3), share of beads with a site on top, tilt
    "loose": (0.60, 0.0, 0.0), "below-256": (0.45, 0.0, 0.0), "over-256": (0.36, 0.0, 0.0), "over-256-sites": (0.36, 1.0, 0.0), "over-256-tilted": (0.18, 0.3, 0.3),
    "denser": (0.28, 0.0, 0.0), "denser-sites": (0.28, 0.5, 0.0), "densest": (0.22, 0.0, 0.0), "densest-sites": (0.24, 1.0, 0.0),
    "too-dense": (0.08, 0.0, 0.0),
}
EDGE, CELL, CUTOFF, LOST = 10.0, 0.4, 1.1, 0.013  # nm, nm, nm, kJ/(mol nm): half of the weakest pair force
MDP = """integrator = md
dt = 0.001
nsteps = 20
nstlist = 20
nstxout = 10
nstvout = 10
nstfout = 10
nstenergy = 10
nstcalcenergy = 10
cutoff-scheme = Verlet
verlet-buffer-tolerance = 0.005
coulombtype = reaction-field
rcoulomb = 1.1
epsilon-r = 15
epsilon-rf = 0
rvdw = 1.1
vdw-modifier = Potential-shift
tcoupl = V-rescale
tc-grps = System
tau-t = 1
ref-t = 300
gen-vel = no
"""


def make(folder, squeeze, sites, tilt, seed):
    g = np.random.default_rng(seed)
    n = round((8.0 / (1 + sites)) ** (1 / 3) * EDGE)
    box = np.array([[1, 0, 0], [tilt, 1, 0], [tilt, tilt, 1]]) * EDGE
    x = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), axis=-1).reshape(-1, 3) + 0.5 + g.uniform(-0.12, 0.12, (n ** 3, 3))) / n
    e = (x - 0.5) @ box
    r = np.linalg.norm(e, axis=1, keepdims=True)
    x = np.where(r < 4.0, e * (squeeze + (1 - squeeze) * (r / 4.0) ** 2), e) + 0.5 * box.sum(axis=0)
    kind = np.floor((x @ np.linalg.inv(box) % 1.0) @ box / CELL).astype(int) % 5
    two = np.arange(len(x)) >= len(x) - round(sites * len(x))
    rows = [(i, name) for i in range(len(x)) for name in (("A", "V") if two[i] else ("A",))]
    (folder / "x.gro").write_text(f"dense spot\n{len(rows)}\n" + "".join("%5d%-5s%5s%5d%13.8f%13.8f%13.8f\n" % ((i + 1) % 100000, "M", name, (k + 1) % 100000, *x[i]) for k, (i, name) in enumerate(rows))
                                  + " ".join("%.8f" % b for b in (box[0, 0], box[1, 1], box[2, 2], 0, 0, box[1, 0], 0, box[2, 0], box[2, 1])) + "\n")
    cells = np.stack(np.meshgrid(*[np.arange(5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    apart = lambda a, b: any((p - q) % 5 in (2, 3) for p, q in zip(cells[a], cells[b]))  # not the same or neighbouring cells
    top = ["[ defaults ]", "1 1", "[ atomtypes ]", *(f"C{a} 72.0 0.0 A 0.0 0.0" for a in range(125)), "[ nonbond_params ]",
           *(f"C{a} C{b} 1 {'-0.0083' if apart(a, b) else '0.0'} 0.0" for a in range(125) for b in range(a, 125))]
    for a in range(125):
        top += ["[ moleculetype ]", f"ONE{a} 1", "[ atoms ]", f"1 C{a} 1 M A 1 0.0 72.0", "[ moleculetype ]", f"TWO{a} 1", "[ atoms ]", f"1 C{a} 1 M A 1 0.0 72.0", f"2 C{a} 1 M V 2 0.0 0.0",
                "[ bonds ]", "1 2 5", "[ virtual_sitesn ]", "2 1 1", "[ exclusions ]", "1 2"]
    top += ["[ system ]", "dense spot", "[ molecules ]", *(f"{'TWO' if two[i] else 'ONE'}{k[0] * 25 + k[1] * 5 + k[2]} 1" for i, k in enumerate(kind))]
    (folder / "x.top").write_text("\n".join(top) + "\n")
    (folder / "x.mdp").write_text(MDP)
    middle = np.linalg.norm(x - 0.5 * box.sum(axis=0), axis=1) < 1.3
    return len(rows), int((middle * (1 + two)).sum()) - 1


def without(a, b):  # how much force each bead lacks. After some steps the two runs differ in the last digits of the positions, so a pair at the cutoff may count in one and not in the other: no error
    f = np.linalg.norm(a["f"].astype(float) - b["f"].astype(float), axis=1)
    x, box, moved = a["x"].astype(float), np.array(a["box"], float), abs(a["x"].astype(float) - b["x"].astype(float)).max()
    for i in np.flatnonzero(f > LOST)[:200]:
        s = (x - x[i]) @ np.linalg.inv(box)
        if (abs(np.linalg.norm((s - np.rint(s)) @ box, axis=1) - CUTOFF) < 3 * moved + 1e-6).any():
            f[i] = 0
    return f


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    gmx, out, failed = str(pathlib.Path(sys.argv[1]).resolve()), pathlib.Path(sys.argv[2]), 0
    names = sys.argv[3:] or [b for b in BOXES if b != "too-dense"]
    for name in names:
        folder = out / name
        folder.mkdir(parents=True)
        beads, close = make(folder, *BOXES[name], seed=list(BOXES).index(name) + 1)
        env = {**os.environ, "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1"}
        subprocess.run([gmx, "-quiet", "grompp", "-f", "x.mdp", "-c", "x.gro", "-p", "x.top", "-o", "x.tpr", "-maxwarn", "5"], cwd=folder, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        frames, said, ok = {}, "", False
        for way in ("all", "bricks"):
            r = subprocess.run([gmx, "-quiet", "mdrun", "-s", "x.tpr", "-deffnm", way, "-ntmpi", "1", "-ntomp", "1"], cwd=folder, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               env={**env, "GMX5X_NATIVE": "graph", "GMX5X_LOOP": "universal", "GMX5X_PAIRS": way})
            log = (folder / f"{way}.log").read_text() if (folder / f"{way}.log").exists() else ""
            path = re.search(r"GMX5X_PATH loop=universal .*?bricks=(\S+)", log)
            full = re.search(r"GMX5X_V79 STOP .*failure_flags=0x[1-9a-f]00\b.*", r.stdout)
            if name == "too-dense" and way == "bricks" and r.returncode == 1 and full:
                ok, said = True, "stopped, and said why: " + full.group(0)[:200]
                break
            if r.returncode or "GMX5X_PATH_END loop=universal flags=0x0 " not in log or (way == "bricks" and not path):
                said = f"{way}: exit {r.returncode}, " + (r.stdout.strip().splitlines() or ["no output"])[-1][:200]
                break
            frames[way] = read_trr(folder / f"{way}.trr")
        if not said:
            worst = max((without(a, b) for a, b in zip(frames["bricks"], frames["all"])), key=np.max)
            said = f"{(worst > LOST).sum()} beads without all of their forces, largest difference {worst.max():.2g} kJ/(mol nm)"
            ok = len(frames["all"]) == len(frames["bricks"]) == 3 and worst.max() < LOST
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:16s} {beads} beads, {close} within 1.3 nm of the middle; {said}", flush=True)
    print(f"{'PASS' if not failed else 'FAIL'}: {len(names) - failed} of {len(names)}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
