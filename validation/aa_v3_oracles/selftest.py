#!/usr/bin/env python3
"""What the judge accepts and what it finds: a perfect single-precision engine (aa3judge/fake.py) without and with planted errors.

    python3 -B selftest.py [WORK_FOLDER] [--part K/N] [--only TEXT]

Needs AA3_DATA: folder with reference/c27/npt_iso.tpr (CHARMM with torsion maps, two temperature groups) and reference/a99/npt_semi.tpr (AMBER, TIP4P-Ew,
semi-isotropic pressure, tail correction, two groups for the centre of mass), default .work/aa_v3/shared. And AA3_INPUTS: folder with small.tpr (restraints with
two centres), octahedron.tpr and prism.tpr from make_inputs.sh, default .work/aa_v3/lyra/inputs. About four minutes on two cores."""
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

from aa3judge import fake, follow, judge, tpr  # noqa: E402

DATA = Path(os.environ.get("AA3_DATA", HERE.parents[1] / ".work/aa_v3/shared"))
INPUTS = Path(os.environ.get("AA3_INPUTS", HERE.parents[1] / ".work/aa_v3/lyra/inputs"))
TEN = {"nsttcouple": 10, "nstpcouple": 10, "nstcomm": 10, "tau-t": 0.2, "tau-p": 1.0}
CASES = {  # name: (file, changes, factor for the hydrogens, steps between two mesh calculations)
    "charmm": ("reference/c27/npt_iso.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1}, None, 1),
    "charmm 4 fs": ("reference/c27/npt_iso.tpr", {**TEN, "dt": 0.004, "lincs-order": 6, "lincs-iter": 2}, 3.0, 1),
    "charmm split mesh": ("reference/c27/npt_iso.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 2}, None, 2),
    "amber tip4p semi": ("reference/a99/npt_semi.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1}, None, 1),
    "restraints": ("small.tpr", TEN, None, 1),
    "octahedron": ("octahedron.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1}, None, 1),
    "prism": ("prism.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1}, None, 1),
    "charmm fine Ewald": ("reference/c27/npt_iso.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1, "ewald-rtol": 1e-6}, None, 1),
    # with this tau-p the rounding of the barostat's factors adds up to 5.5 units in the last place of an edge in 20 steps
    "prism coupled in every step": ("prism.tpr", {**TEN, "lincs-order": 4, "lincs-iter": 1, "nstpcouple": 1, "tau-p": 0.9}, None, 1),
}
ALLOWED = "allowed: "                                                                  # an engine may be so
CLEAN = [(c, None, True) for c in CASES if c != "prism coupled in every step"] + [(c, None, False) for c in ("charmm", "amber tip4p semi", "octahedron", "prism")]
PLANTS = [  # case, error, forces in the file
    ("charmm", "one pair lost at 0.8 rc in one step", False),
    ("charmm", "one pair counted twice in one step", False),
    ("charmm", "old list: 5 % of the pairs in the last 2 pm lost at steps 8 and 9 of ten", False),
    ("amber tip4p semi", "old list: 5 % of the pairs in the last 2 pm lost at steps 8 and 9 of ten", True),
    ("charmm", "list without cutoff test: 5 % of the pairs in the first 2 pm beyond it act at steps 8 and 9 of ten", False),
    ("amber tip4p semi", "list without cutoff test: 5 % of the pairs in the first 2 pm beyond it act at steps 8 and 9 of ten", True),
    ("charmm", "mesh forces 0.01 % too large", False),
    ("charmm", "Coulomb constant wrong in the fifth digit", False),
    ("charmm", "mesh with the box of the step before", False),
    ("charmm", "one torsion map read from the neighbour type", False),
    ("charmm", "one 1-4 pair missing", False),
    ("charmm", "correction of one excluded pair missing", False),
    ("charmm", "torsions from the positions of the step before in one step", False),
    ("charmm", "virial of the 1-4 pairs missing", False),
    ("amber tip4p semi", "tail correction missing in the pressure", False),
    ("charmm", "energy of the 1-4 pairs 0.1 % too large", False),
    ("charmm", "thermostat reads the wrong half step", False),
    ("charmm", "thermostat with the random numbers of the next step", False),
    ("charmm", "factors of two temperature groups swapped", False),
    ("charmm 4 fs", "one LINCS correction less", False),
    ("charmm", "one LINCS correction less", False),
    ("charmm 4 fs", "light hydrogens in SETTLE", False),
    ("charmm", "constraint virial 0.1 % too small", False),
    ("amber tip4p semi", "centre of mass keeps moving", False),
    ("amber tip4p semi", "barostat with one random number for all axes", False),
    ("charmm", "one barostat step doesn't scale the velocities", False),
    ("charmm split mesh", "mesh kick with weight one in one step", False),
    ("amber tip4p semi", "massless site 0.1 % too far from the oxygen in the forces", False),
    ("restraints", "references of the restraints don't follow the box", False),
    ("restraints", "one restraint with the centre of the other group", False),
    ("restraints", "virial of the restraints from the displacements only", False),
    ("restraints", "one torsion restraint without its flat part", False),
    ("octahedron", "nearest image along x first in one step", False),
    ("octahedron", "mesh with a tilt off by 0.03 %", False),
    ("octahedron", "one barostat step leaves the tilt of the box as it was", False),
    ("prism", "one barostat step leaves the tilt of the box as it was", False),
    ("prism", "one pair lost at 0.8 rc in one step", False),
    ("prism", "references of the restraints don't follow the box", False),
    ("octahedron", "old list: 5 % of the pairs in the last 2 pm lost at steps 8 and 9 of ten", False),
    ("octahedron", "mesh forces 0.01 % too large", False),
    ("charmm fine Ewald", ALLOWED + "Ewald function of single precision: off by up to 2e-6 of the bare force", True),
    ("charmm fine Ewald", "Ewald function of single precision: off by up to 1e-5 of the bare force", True),
    ("charmm", "Ewald function of single precision: off by up to 1e-5 of the bare force", True),
    ("charmm fine Ewald", "old list: half of the pairs in the last 2 pm lost at steps 8 and 9 of ten", True),
    ("charmm fine Ewald", "one pair lost at 0.8 rc in one step", True),
]
FOLLOW = [  # the same for whole stretches between two frames
    ("charmm 4 fs", None), ("amber tip4p semi", None), ("charmm split mesh", None), ("octahedron", None), ("prism", None),
    ("charmm 4 fs", "thermostat with the random numbers of the next step"),
    ("charmm 4 fs", "one step too many"),
    ("charmm 4 fs", "one water without a kick in one step"),
    ("charmm split mesh", "mesh kick with weight one in one step"),
    ("amber tip4p semi", "barostat with one random number for all axes"),
    ("prism coupled in every step", None),
    ("prism coupled in every step", ALLOWED + "the barostat's factors in double precision"),
    ("prism coupled in every step", "barostat reads a pressure 1 bar too high"),
]
START = [  # case, what is wrong with the first frame
    ("charmm", None), ("amber tip4p semi", None), ("octahedron", None), ("prism", None), ("charmm", "positions as in the input"), ("charmm", "velocities as in the input"),
    ("amber tip4p semi", "centre of mass not at rest"), ("amber tip4p semi", "massless sites as in the input"),
]


def try_start(y, plant):
    """First frame of a run from an input with three digits after the point, as from a .gro file."""
    S, q, f32 = y.S, y.step, np.float32
    rng = np.random.default_rng(3)
    S["x"], S["v"], q.r.continuation = np.round(S["x"], 3), S["v"] + rng.normal(size=S["v"].shape) * 0.02 + 0.01, False
    x, v = q.prepare(S["x"], np.where(q.has[:, None], S["v"], 0.0), S["box"])
    if plant == "positions as in the input":
        x = S["x"]
    if plant == "velocities as in the input":
        v = S["v"]
    if plant == "centre of mass not at rest":
        v = v + 1e-3 * q.has[:, None]
    if "VSITE3" in S:
        x = np.where((S["mass"] == 0)[:, None], S["x"], x) if plant == "massless sites as in the input" else judge.fo.place_sites(S, x, S["box"])
    return judge.start(y, {"x": x.astype(f32).astype(float), "v": v.astype(f32).astype(float), "box": S["box"]})


def make(name, work):
    f, ch, hmr, npme = CASES[name]
    path = work / (name.replace(" ", "_") + ".tpr")
    if not path.exists():
        tpr.edit((DATA if "/" in f else INPUTS) / f, path, ch, hmr=hmr)
    return judge.System(path, npme)


def main():
    a = sys.argv[1:]
    part, only = (0, 1), ""
    if "--part" in a:
        k = a.index("--part")
        i, n = a[k + 1].split("/")
        part = int(i) - 1, int(n)
        del a[k:k + 2]
    if "--only" in a:
        k = a.index("--only")
        only = a[k + 1]
        del a[k:k + 2]
    if [s for s in a if s.startswith("-") and s != "-v"]:
        raise SystemExit(__doc__)
    work = Path(a[0] if a and a[0] != "-v" else HERE / "work")
    work.mkdir(parents=True, exist_ok=True)
    todo = [t for t in CLEAN + PLANTS + [(*t, "follow") for t in FOLLOW] + [(*t, "start") for t in START] if only in f"{t[0]} {t[1]} {t[2]}"][part[0]::part[1]]
    wrong, t0 = 0, time.time()
    for case, plant, forces in todo:
        if forces in ("follow", "start"):
            y = make(case, work)
            if forces == "start":
                results = [try_start(y, plant)[:2]]
            else:
                out, f, allowed = work / f"run{part[0]}", [], bool(plant) and plant.startswith(ALLOWED)
                for seed, p in ((1, plant), (2, plant if allowed else None)):          # the second run is right: a pair of runs has to show the error, too
                    fake.run(y, out, 21, p, False, every=y.step.every, seed=seed)
                    f.append(follow.frames(f"{out}.trr", (0, 20)))
                s = follow.Stretch(y, f[0][0], 20)
                results = [s.check(f[0][20])[:2], s.pair(f[0][20], f[1][20])[:2]]
                if allowed:                                                            # it says something only if the twins alone would have refused it
                    alone = s.box_fits(f[0][20]["box"], s.boxes[1:])[0]
                    results.append((not alone, "the box doesn't fit to the twins alone" if not alone else "its box fits to the twins, too: this test says nothing"))
                    plant = None if not alone else plant
            good = all(ok == (plant is None) for ok, _ in results)
            wrong += not good
            print(f"{'ok ' if good else 'BAD'} {case}, {forces}, {plant or 'no error'}: " + " | ".join(f"{'accepted' if ok else 'REJECTED'} {t[:230]}" for ok, t in results))
            continue
        y = make(case, work)
        out = work / f"run{part[0]}"
        fake.run(y, out, 24, plant, forces, every=y.step.every)                        # energies belong to steps with the mesh
        recs = list(judge.steps(y, f"{out}.trr", f"{out}.edr"))
        ok, text = judge.report(y, recs, case)
        good = ok == (plant is None or plant.startswith(ALLOWED))
        if plant and plant.startswith(ALLOWED):                                        # it says something only if the usual limit would have refused it
            usual = [abs(c) <= judge.SHELL + 6 * se for c, se in judge.pool(recs, "file_force")]
            good = good and not all(usual)
            print(f"{'ok ' if good else 'BAD'} {case}, {plant}: {'accepted' if ok else 'REJECTED'}, {usual.count(False)} shells above the limit for ewald-rtol = 1e-5")
            wrong += not good
            if not good:
                print(text)
            continue
        wrong += not good
        fails = [line.strip()[5:] for line in text.split("\n") if line.strip().startswith("FAIL")]
        if plant is None:
            print(f"{'ok ' if good else 'BAD'} {case}, no error{', forces in the file' if forces else ''}: {'accepted' if ok else 'REJECTED'}")
            if not good or "-v" in sys.argv:
                print(text)
        else:
            print(f"{'ok ' if good else 'BAD'} {case}, {plant}: " + (f"found by {len(fails)}: " + "; ".join(f[:88] for f in fails[:2]) if fails else "NOT FOUND"))
            if not good:
                print(text)
        for e in (".trr", ".edr"):
            os.remove(f"{out}{e}")
    print(f"{len(todo) - wrong} of {len(todo)} as expected, {time.time() - t0:.0f} s")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
