#!/usr/bin/env python3
"""Turns the results of the equilibration (equilibrate.sh) into the folder of states that all other programs here start from, and checks each box.

    harvest.py RESULTS.tar.gz MINIMIZED STATES [NAME ...]      exit code = number of boxes that aren't ready

MINIMIZED is the folder that archetypes.py filled. STATES/BOX then holds box.json, start.top, start.g96 and stock's files, run.g96 and run.cpt among them.
The archive comes from a rented machine, so only plain files with the expected names are taken out of it.
Ready means: all four stages finished, no LINCS or pressure warnings, numbers finite, the run input is that of this box.
Averages that still move in the last 10 ns are only reported (both halves compared as in qualify.py): the engine starts from the same state as stock's run.
Environment: GMX = the gmx program that reads the files.
"""
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import census  # noqa: E402
from qualify import Energies, NAMES, compare, energies  # noqa: E402

STAGES = ("nvt", "press", "relax", "run")
WANTED = re.compile(r"boxes/([A-Z0-9_]+)/((?:nvt|press|relax|run)\.(?:log|edr|txt|xtc|ok|tpr|cpt|g96))|version\.txt")


def put(source, target):
    """Copy without permissions, so that it works on a network drive, too."""
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as f:
        shutil.copyfileobj(source, f, 1 << 20)
    os.replace(part, target)


def unpack(archive, states):
    want = pathlib.Path(f"{archive}.sha256").read_text().split()[0]
    with open(archive, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != want:
            sys.exit("the archive is damaged: other SHA-256 than on the rented machine")
    strange = []
    with tarfile.open(archive) as t:
        for m in t:
            q = WANTED.fullmatch(m.name)
            if not q or not m.isfile() or m.size > 1 << 28:
                strange.append(m.name)
                continue
            target = states / (f"{q.group(1)}/{q.group(2)}" if q.group(1) else m.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            put(t.extractfile(m), target)
    if strange:
        print(f"{len(strange)} entries left in the archive, first: {strange[0]!r}")


def look(folder, info, comparisons):
    """(what is wrong, one line about the box)"""
    wrong = [f"{s} not finished" for s in STAGES if not (folder / f"{s}.ok").exists()]
    if wrong:
        return wrong, ""
    for s in STAGES:
        text = "".join((folder / f"{s}.{q}").read_text(errors="replace") for q in ("log", "txt"))
        wrong += [f"{s}: {n} x {what}" for what in ("LINCS WARNING", "Pressure scaling more than") if (n := text.count(what))]
    c = census.census(folder / "run.tpr")
    if (c["beads"], c["kinds"]) != (info["beads"], len(info["kinds"])):
        wrong.append("run.tpr belongs to another box")
    e = energies(folder / "run.edr")
    if not np.isfinite(e.value).all() or not np.isfinite(e.mean).all():
        return wrong + ["numbers that aren't finite"], ""
    n = (len(e.steps) - 1) // 2
    first, second = (Energies(e.steps[a:z], e.names, e.value[a:z], e.mean[a:z]) for a, z in ((0, n + 1), (n, 2 * n + 1)))
    averages, moved = compare(first, second, comparisons)
    mean = {q: e.mean[1:, e.names.index(q)].mean() for q in ("Temperature", "Pressure", "Density", "Box-X", "Box-Z") if q in e.names}
    speed = re.search(r"^Performance:\s+(\S+)", (folder / "run.log").read_text(errors="replace"), re.M)
    return wrong, (", ".join(f"{k} {v:.5g}" for k, v in mean.items()) + f", {float(speed.group(1)):,.0f} ns/day" * bool(speed)
                   + "".join(f"; still moving: {q} {averages[q][0]:.5g} -> {averages[q][1]:.5g}" for q in moved))


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    archive, minimized, states = map(pathlib.Path, sys.argv[1:4])
    wanted = sys.argv[4:] or sorted(q.parent.name for q in minimized.glob("*/box.json"))
    unpack(archive, states)
    bad = 0
    for name in wanted:
        folder, info = states / name, json.load(open(minimized / name / "box.json"))
        folder.mkdir(parents=True, exist_ok=True)
        for f in ("box.json", "start.top", "start.g96"):
            with open(minimized / name / f, "rb") as source:
                put(source, folder / f)
        wrong, line = look(folder, info, len(NAMES) * len(wanted))
        bad += bool(wrong)
        print(f"{name:9s}{'NOT READY: ' + '; '.join(wrong) if wrong else 'ready'}  {info['beads']:,d} beads  {line}", flush=True)
    print(f"{len(wanted) - bad} of {len(wanted)} boxes ready")
    return bad


if __name__ == "__main__":
    sys.exit(main())
