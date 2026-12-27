#!/usr/bin/env python3
"""Long run in V78's loop with 1,734 charges in one aggregate: V79.2 divides a brick of charges into up to 32 parts, V78 to V79.1 stop with flag 0x80000 if four aren't enough.

    crowd.py make OUT                     CROWD_17_1.tpr to _3.tpr: the box with three starts (CPU, a few minutes)
    crowd.py control KIT OUT [NAME ...]   needs the card, in the image of the LAST release: it has to stop
    crowd.py run KIT OUT [NAME ...]       the same inputs with this release, 40 ns each
    crowd.py check KIT OUT CARD.json      receipt crowd/CARD.json for the gate

A plain long run would prove nothing: in a real box about one list in ten million is too long. This box makes it one in some hundred:
    droplet   289 chains of six small oil beads with charges of +-0.05 e, 3.2 nm in radius. It sits where the order of the charges (Hilbert's curve) cuts it badly
    flyers    six more charges that feel no water, only the oil's repulsion. They fly straight on and are somewhere else after 0.1 ns, where an ion in water needs 10 ns. A brick with a flyer in it is as wide
              as the way to the next charge, sees the droplet in three or four images, and then has more than the 4,095 places of its list
The start itself fits into the lists of all cards. If it didn't, V78 would begin with more bricks, and nothing would happen later on.

Environment: make: MARTINI_ITP, FLUID, GMX as for archetypes.py. run and control: LAUNCHER, GMX and IMAGE_SHA256 of the image, HOURS = limit for each run (default 1), LOCK as in qualify.py"""
import copy
import json
import os
import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census  # noqa: E402
from plumed_kit import repeats, step_of  # noqa: E402
from qualify import start  # noqa: E402

if sys.argv[1:2] == ["make"]:                          # these need scipy, which a card may not have
    import archetypes as a
    import boxes
    from suite import read_g96

EDGE, OIL, FLYERS, NEAR = 17.0, 289, 6, 0.45           # nm, chains, beads, nm: at this distance the repulsion between flyer and oil is kT
STEPS = 2000000                                        # 40 ns
FLAG = 0x80000
STARTS = {                                             # name: centre of the droplet and places of the flyers. In a model of this box, V78 stops after 0.01 to 0.12 ns with 48 or 56 bricks, 0.06 to 0.24 ns with 76 or 80
    "CROWD_17_1": ((13.83, 14.25, 11.1), [(16.6323, 8.3905, 6.471), (3.6458, 0.5395, 1.3192), (13.8448, 4.3367, 5.9268), (6.1922, 11.0887, 9.2545), (0.5135, 10.7586, 4.2439), (7.7189, 10.8755, 15.1138)]),
    "CROWD_17_2": ((11.94, 14.05, 12.28), [(16.8822, 2.0165, 12.7669), (14.5522, 12.1363, 6.6698), (6.7452, 13.4513, 2.8744), (13.7912, 0.3658, 2.5657), (12.2539, 1.4138, 6.6445), (5.5218, 0.8579, 8.8043)]),
    "CROWD_17_3": ((13.35, 7.72, 10.1), [(0.9643, 3.2623, 0.2083), (1.4378, 0.0103, 2.2808), (3.9277, 15.4915, 9.7993), (15.7058, 0.4147, 13.0036), (12.7366, 12.9805, 16.7772), (9.5975, 8.2545, 4.1829)]),
}


def droplet(centre):
    """The droplet in the middle of the solvent at its own density. The flyers come later, because they may be anywhere."""
    b = a.Builder(np.diag([EDGE] * 3), 217)
    d = b.water - centre
    d -= EDGE * np.round(d / EDGE)
    water, b.water = b.water, centre + d * (0.08 / 0.121) ** (1 / 3)               # small beads lie closer together than those of water
    b.near = a.Neighbors(b.cell, b.water)
    k = a.chain("OIL_A", "SC2 SC2 SC2 SC2 SC2 SC2", 6)
    k.terms = [t for t in k.terms if t[0] == "bonds"]
    for i, bead in enumerate(k.beads):
        bead[2] = 0.05 * (-1) ** i
    inside = np.linalg.norm(b.water - centre, axis=1) < 3.75
    chains = [centre + (b.path(k.parent, inside) - centre) * 3.2 / 3.75 for _ in range(OIL)]        # chains need free places next to them, so they get more room at first
    b.water, b.free, b.near = water, np.ones(len(water), bool), a.Neighbors(b.cell, water)
    for x in chains:
        b.put(k, x, gap=0.40)
    return b.finish()


def with_flyers(b, x, rng):
    """The flyers as two more kinds of molecules with a type of their own."""
    t = len(b.c6)
    oil = b.kinds[0].beads[0][0]
    b.c6, b.c12 = (np.pad(q, (0, 1)) for q in (b.c6, b.c12))
    for other in (oil, t):
        b.c12[t, other] = b.c12[other, t] = 0.00831446 * 300 * NEAR ** 12
    for name, q in (("FLY_P", 0.05), ("FLY_M", -0.05)):
        kind = boxes.Kind(name)
        kind.beads = [[t, 72.0, q, False]]
        b.kinds.append(kind)
        b.run.append([len(b.kinds) - 1, FLYERS // 2])
    b.x = np.round(np.concatenate([b.x, x]) / boxes.GRID) * boxes.GRID
    m = np.concatenate([np.tile([q[1] for q in b.kinds[k].beads], c) for k, c in b.run])
    b.v = rng.normal(size=b.x.shape) * np.sqrt(0.00831446 * 300 / m)[:, None]
    b.v -= (b.v * m[:, None]).sum(0) / m.sum()
    b.map = np.arange(len(b.x))
    return b


def make(out):
    out.mkdir(parents=True, exist_ok=True)
    a.FORCE = a.Parameters(os.environ["MARTINI_ITP"])
    source = boxes.read(os.environ["FLUID"])
    a.FLUID = source.x, np.diag(source.h)
    bare, em, bad = droplet(np.full(3, EDGE / 2)), out / "em", 0
    boxes.write(bare, em, a.settings({}, {**boxes.PME, **boxes.STEEP, "nsteps": 2600}))
    boxes.grompp(em)
    boxes.gmx("mdrun", "-s", f"{em}.tpr", "-deffnm", em, "-c", f"{em}.g96", "-ntmpi", 1, "-ntomp", 2, "-nb", "cpu", "-pin", "off")
    print(re.search(r"Maximum force.*", pathlib.Path(f"{em}.log").read_text()).group(0))
    x = read_g96(f"{em}.g96")[0]
    middle = x[0]
    for _ in range(20):
        d = x[:6 * OIL] - middle
        middle = middle + (d - EDGE * np.round(d / EDGE)).mean(0)
    for i, (name, (centre, flyers)) in enumerate(STARTS.items()):
        b = copy.deepcopy(bare)
        b.x = x + np.array(centre) - middle
        b = with_flyers(b, np.array(flyers), np.random.default_rng(7170 + i))
        b.x = np.round((b.x - EDGE * np.floor(b.x / EDGE)) / boxes.GRID) * boxes.GRID
        boxes.write(b, out / name, a.settings({}, {**boxes.PME, "nstlist": 50, "nsteps": STEPS, "nstxout-compressed": 0, "ld-seed": 71700 + i}))
        boxes.grompp(out / name)
        c = census.census(out / f"{name}.tpr")
        decision, why = census.decide(c, json.loads((HERE / "support.json").read_text())["engines"]["v78"])
        fine = c["charged"] == 6 * OIL + FLYERS and c["charged_constraints"] == 0 and decision == "accept"
        bad += not fine
        print(f"{name}: {c['beads']} beads, {c['charged']} charges, V78: {decision} {', '.join(why)}", flush=True)
    for f in out.iterdir():
        if f.suffix != ".tpr" or f.stem == "em":
            f.unlink()
    return bad


def run(kit, out, wanted, which=""):
    """One start of each input. If the control doesn't stop, the box says nothing on this card, and the gate notices it."""
    bad, os.environ["ENGINE"] = 0, os.environ.get("ENGINE", "") + " GMX5X_LOOP=classic GMX5X_EWALD_TIER=spme"
    for name in wanted:
        w = out / (name + which)
        if (w / "end.json").exists():
            print(f"{name}{which}: there already")
            bad += not wanted_end(json.loads((w / "end.json").read_text()), which)
            continue
        if w.exists():
            w.rename(out / f"{w.name}.cut{len(list(out.glob(f'{w.name}.cut*'))) + 1}")
        w.mkdir(parents=True)
        code, stopped, path, route = start(w, (kit / f"{name}.tpr").resolve(), 3600 * float(os.environ.get("HOURS", 1)), False)
        text = "".join(f.read_text(errors="replace") for f in (w / "out.00", w / "run.log") if f.exists())
        at = re.findall(r"GMX5X_FAILURE step=(\d+)", text)
        end = {"image_sha256": os.environ["IMAGE_SHA256"], "exit_code": code, "stopped_by_time": stopped, "path_end": path, "route": route,
               "steps": int(at[0]) if at else step_of(w / "run.cpt") if (w / "run.cpt").exists() else 0}
        if not (stopped and not which):                    # a run that the time limit cuts off starts again
            (w / "end.json").write_text(json.dumps(end, indent=1))
        print(f"{name}{which}: exit code {code}, {end['steps']} steps, {path[:200]}", flush=True)
        bad += not wanted_end(end, which)
    return bad


def wanted_end(end, which):
    return end["exit_code"] and flags(end["path_end"]) & FLAG if which else good(end)


def flags(line):
    m = re.search(r" flags=(0x[0-9a-f]+)", line)
    return int(m.group(1), 16) if m else 0


def good(end):
    return end["steps"] == STEPS and end["exit_code"] == 0 and " flags=0x0 " in end["path_end"] and repeats(end["path_end"]) == 0


def check(kit, out, receipt):
    cases, bad, images = {}, 0, {"": set(), ".control": set()}
    for name in STARTS:
        ends = [json.loads((out / (name + which) / "end.json").read_text()) if (out / (name + which) / "end.json").exists() else {} for which in ("", ".control")]
        if not all(ends):
            print(f"{name}: {' and '.join(w for w, e in zip(('the run', 'the control in the image of the last release'), ends) if not e)} not there or not finished")
            bad += 1
            continue
        for which, end in zip(images, ends):
            images[which].add(end.pop("image_sha256"))
        c = census.census(kit / f"{name}.tpr")
        cases[name] = {"tpr_sha256": c["sha256"], **ends[0], "control": ends[1]}
        fine = good(ends[0]) and ends[1]["exit_code"] and flags(ends[1]["path_end"]) & FLAG
        bad += not fine
        print(f"{name}: {'PASS' if fine else 'FAIL'}  control stopped in step {ends[1]['steps']} with {flags(ends[1]['path_end']):#x}; this release: {ends[0]['steps']} steps, flags {flags(ends[0]['path_end']):#x}")
    receipt.write_text(json.dumps({"card": receipt.stem, **{k: "+".join(sorted(v)) for k, v in zip(("image_sha256", "control_image_sha256"), images.values())}, "cases": cases}, indent=1) + "\n")
    return bad


if __name__ == "__main__":
    here = [pathlib.Path(q).resolve() for q in sys.argv[2:4]]
    if sys.argv[1:2] == ["make"] and len(sys.argv) == 3:
        sys.exit(make(here[0]))
    if sys.argv[1:2] in (["run"], ["control"]) and len(sys.argv) > 3:
        sys.exit(run(*here, sys.argv[4:] or list(STARTS), ".control" if sys.argv[1] == "control" else ""))
    if sys.argv[1:2] == ["check"] and len(sys.argv) == 5:
        sys.exit(check(*here, pathlib.Path(sys.argv[4]).resolve()))
    sys.exit(__doc__)
