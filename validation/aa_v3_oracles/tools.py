#!/usr/bin/env python3
"""Can GROMACS's own tools read what the program writes, and do they find the same numbers in it?

    GMX=.../bin/gmx GMX_TOP=.../share/top python3 -B tools.py WORK PROGRAM

A peptide in water, 60 steps, stopped by a checkpoint after 30 and continued into the same files, in a cube and in a box that leans over. Then gmx check, energy, trjconv, and grompp with the
last frame of the .trr, which has to give the state of the program to the last bit."""
import os
import re
import sys
from pathlib import Path

import numpy as np

import options
from aa3judge import files, tpr

GMX = os.environ.get("GMX", "gmx")
MDP = {**options.MDP, "nsteps": 60, "nstxout": 20, "nstvout": 20, "nstfout": 20, "nstxout-compressed": 10, "compressed-x-precision": 10000, "compressed-x-grps": "Protein Ion",
       "nstenergy": 10, "nstcalcenergy": 10, "nstlog": 20}
BOXES = {"cube": None, "tilted": "3.0 3.4 3.4 0 0 -0.7 0 1.2 1.6"}                          # last line of the .gro file
bad = []


def say(ok, words):
    print(("ok   " if ok else "FAIL ") + words, flush=True)
    if not ok:
        bad.append(words)


def gmx(d, *args, text=""):
    import subprocess
    r = subprocess.run([GMX, "-quiet", "-nobackup", *args], cwd=d, input=text, capture_output=True, text=True, timeout=120, env={**os.environ, "OMP_NUM_THREADS": "1"})
    return r.returncode, r.stdout + r.stderr


def check(d, program, box):
    d.mkdir(parents=True, exist_ok=True)
    options.start(d, "a99")
    if box:
        gro = (d / "start_a99.gro").read_text().rstrip().split("\n")
        (d / "start_a99.gro").write_text("\n".join([*gro[:-1], box]) + "\n")
    (d / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in MDP.items()))
    (d / "topol.top").write_text((options.DATA / "topol.top").read_text())
    code, out = gmx(d, "grompp", "-f", "md.mdp", "-c", "start_a99.gro", "-p", "topol.top", "-o", "md.tpr", "-maxwarn", "9")
    if code:
        raise SystemExit(out[-900:])
    for more in (["-nsteps", "30"], ["-cpi"]):
        code, out = options.shell([program, "-s", "md.tpr", "-deffnm", "md", *more], d)
        say(code == 0, f"program {' '.join(more)}: exit code {code}" + ("" if code == 0 else ": " + options.last_words(out)))

    trr, edr = list(files.read_trr(d / "md.trr")), files.read_edr(d / "md.edr")
    code, out = gmx(d, "check", "-f", "md.trr")
    n = {k: int(v) for k, v in re.findall(r"(?m)^(Coords|Velocities|Forces|Box)\s+(\d+)", out)}
    say(code == 0 and n == {"Coords": 5, "Velocities": 5, "Forces": 4, "Box": 5} and [f["step"] for f in trr] == [0, 20, 30, 40, 60],    # 30: the last state before the stop
        f"gmx check, .trr: {n}, steps {[f['step'] for f in trr]}")
    code, out = gmx(d, "check", "-f", "md.xtc")
    m = re.search(r"(?m)^Coords\s+(\d+)\s+(\S+)", out)
    say(code == 0 and bool(m) and m.group(1) == "7" and abs(float(m.group(2)) - 0.02) < 1e-6 and "Precision 0.0001" in out, f"gmx check, .xtc: {m.group(0) if m else out[-200:]}")
    code, out = gmx(d, "check", "-e", "md.edr")
    m = re.search(r"Found (\d+) frames with a timestep of (\S+) ps", out)
    say(code == 0 and bool(m) and m.group(1) == "7" and "WARNING" not in out.upper(), f"gmx check, .edr: {m.group(0) if m else out[-300:]}")

    code, out = gmx(d, "energy", "-f", "md.edr", "-o", "e.xvg", "-dp", text="\n".join(map(str, range(1, 60))) + "\n0\n")
    names = re.findall(r'(?m)^@ s\d+ legend "(.*)"', (d / "e.xvg").read_text()) if code == 0 else []
    rows = [[float(v) for v in s.split()] for s in (d / "e.xvg").read_text().split("\n") if s and s[0] not in "#@"] if code == 0 else []
    off = max((abs(r[1 + k] - e[q]) / max(abs(e[q]), 1.0) for r, e in zip(rows, edr) for k, q in enumerate(names) if q in e), default=9.0)
    say(code == 0 and len(rows) == len(edr) == 7 and len([q for q in names if q in edr[0]]) >= 25 and off < 2e-6, f"gmx energy: {len(names)} terms in {len(rows)} frames, largest difference {off:.1e}")

    code, out = gmx(d, "trjconv", "-f", "md.trr", "-s", "md.tpr", "-o", "copy.trr", "-force", text="0\n")
    copy = list(files.read_trr(d / "copy.trr")) if code == 0 else []
    same = len(copy) == len(trr) and all((a[k] == b[k]).all() for a, b in zip(trr, copy) for k in ("x", "v", "f", "box") if a[k] is not None)
    say(same, "gmx trjconv: a copy of the .trr has the same positions, velocities and forces to the last bit")
    code, out = gmx(d, "trjconv", "-f", "md.xtc", "-o", "p.trr")
    got = {f["step"]: f["x"] for f in files.read_trr(d / "p.trr")} if code == 0 else {}
    part = np.r_[0:132, 3532:3542]
    say(all(s in got and got[s].shape[0] == len(part) and np.abs(got[s] - f["x"][part]).max() < 0.6e-4 for s, f in ((f["step"], f) for f in trr)),
        "gmx trjconv: the .xtc has the protein and the ions with the precision asked for" + ("" if code == 0 else ": " + out[-300:]))

    # the usual way to go on: a new run input from the last frame
    code, out = gmx(d, "grompp", "-f", "md.mdp", "-c", "md.gro", "-t", "md.trr", "-p", "topol.top", "-o", "next.tpr", "-maxwarn", "9")
    if code:
        say(False, "gmx grompp -t md.trr: " + options.last_words(out))
    else:
        t = tpr.read(d / "next.tpr")
        say(all((np.asarray(a) == b).all() for a, b in ((t.x, trr[-1]["x"]), (t.v, trr[-1]["v"]), ((t.box if box else np.diag(t.box)).astype(np.float32), trr[-1]["box"].astype(np.float32)))),
            "gmx grompp -t md.trr: the new run input has the last state of the program to the last bit")
    code, out = gmx(d, "editconf", "-f", "md.gro", "-o", "again.gro")
    a, b = ((d / f).read_text().split("\n") for f in ("md.gro", "again.gro"))
    shape = lambda s: [float(v) for v in s[-2].split()]                                     # a rectangular box has three numbers, others nine
    say(code == 0 and len(a) == len(b) and [s[:15] for s in a[2:-2]] == [s[:15] for s in b[2:-2]] and shape(a) == shape(b) and len(shape(a)) == (9 if box else 3), "gmx editconf: reads the .gro, same atoms, same box")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    for name, box in BOXES.items():
        print(name)
        check(Path(sys.argv[1]).resolve() / name, Path(sys.argv[2]).resolve(), box)
    print(f"{'PASS' if not bad else 'FAIL'}: {len(bad)} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
