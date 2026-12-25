#!/usr/bin/env python3
"""All run inputs of the CG-V79 suite: the boxes of archetypes.py and what can be made from them without dynamics.

    suite.py list
    suite.py make STATES OUT [NAME ...]         NAME.tpr with NAME.json for every row, checked by census.py; STATES/BOX/{box.json,start.g96,run.g96 or em.g96}
    suite.py manifest OUT FILE.json             the rows for paired timing, in the form of the V78 benchmark

NAME.json: "copies" and "twin": each of the copies feels the forces of the twin row. "map": place of every bead in the twin, if beads were reordered (NAME.map.npy).
The boxes and the rows below contain every feature that support.json accepts for V79 (make prints what is missing), except com_partial: beads outside of all comm-grps are in three inputs of the judge.
"""
import copy
import json
import os
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census  # noqa: E402
from archetypes import BOXES, settings  # noqa: E402
from boxes import GRID, Box, Kind, grompp, groups, index, lattice, retype, tile, write  # noqa: E402

RUN = {"nsteps": 1000000, "nstlog": 50000, "nstenergy": 1000, "nstxout-compressed": 100000}


def read_g96(path):
    """Positions, velocities (none if the file has none) and box."""
    part, rows = None, {"POSITION": [], "VELOCITY": [], "BOX": []}
    for line in open(path):
        word = line.strip()
        if word in rows:
            part = word
        elif word == "END":
            part = None
        elif part == "BOX":
            rows[part].append([float(q) for q in line.split()])
        elif part:
            rows[part].append((float(line[-46:-31]), float(line[-31:-16]), float(line[-16:-1])))
    e = rows["BOX"][0] + [0.0] * 6
    return np.array(rows["POSITION"]), np.array(rows["VELOCITY"]), np.array([[e[0], e[3], e[4]], [e[5], e[1], e[6]], [e[7], e[8], e[2]]])


def load(states, name):
    """A box in its equilibrated state (or its minimized one, before the equilibration has come back)."""
    folder = pathlib.Path(states) / name
    info, b = json.load(open(folder / "box.json")), Box()
    for k in info["kinds"]:
        kind = Kind(k["name"])
        kind.beads, kind.terms, kind.excluded = k["beads"], [(s, tuple(a), t) for s, a, t in k["terms"]], {tuple(q) for q in k["excluded"]}
        b.kinds.append(kind)
    b.run = info["run"]
    table, b.top = [], folder / "start.top"
    for line in open(b.top):
        if line.startswith("[ moleculetype ]"):
            break
        q = line.split()
        if len(q) == 5 and q[0][0] == "T" and q[1][0] == "T":
            table.append((int(q[0][1:]), int(q[1][1:]), float(q[3]), float(q[4])))
    b.c6, b.c12 = np.zeros((2, info["types"], info["types"]))
    for i, j, c6, c12 in table:
        b.c6[i, j], b.c12[i, j] = b.c6[j, i], b.c12[j, i] = c6, c12
    state = next(q for q in (folder / "run.g96", folder / "em.g96") if q.exists())
    x, v, h = read_g96(state)
    b.x, b.h = np.round(x / GRID) * GRID, np.round(h / GRID) * GRID
    b.v = v if len(v) else np.zeros_like(b.x)
    b.map, b.reference = np.arange(b.n), folder / "start.g96"
    return b, info["changes"], state.name == "run.g96"


# what a row changes: each function gets the box and returns (box, settings, index file)

def copies(*n):
    return lambda b: (tile(b, *n), {}, "")


def types(n):
    return lambda b: (retype(b, n), {}, "")


def change(mdp, n_t=1, n_com=1):
    def f(b):
        text, more = groups(b, n_t, n_com)
        return b, {**(more if n_t + n_com > 2 else {}), **mdp}, text if n_t + n_com > 2 else ""
    return f


def starts(b, name):
    """Places of all molecules of a kind, as slices."""
    n = {i: len(k.beads) for i, k in enumerate(b.kinds)}
    return [slice(at, at + n[k]) for k, at in b.starts() if b.kinds[k].name == name]


def nearest(b, d):
    d = d @ np.linalg.inv(b.h)
    return (d - np.round(d)) @ b.h


def distance(b, i, j):
    """Between the centres of two groups; each group is put together around its middle bead first."""
    centre = lambda q: (m := b.x[(q.start + q.stop) // 2]) + nearest(b, b.x[q] - m).mean(0)
    return nearest(b, centre(j) - centre(i))


def pull(coordinates, names, more=()):
    """mdp lines for pull coordinates {type, geometry, groups, ...}. Groups are numbered by the list of names."""
    out = {"pull": "yes", "pull-ngroups": len(names), "pull-ncoords": len(coordinates), "pull-nstxout": 100, "pull-nstfout": 100, **dict(more)}
    out.update({f"pull-group{i}-name": n for i, n in enumerate(names, 1)})
    for i, c in enumerate(coordinates, 1):
        c = {"start": "yes", "k": 1000, **c}
        c["groups"] = " ".join(str(g and names.index(g) + 1) for g in c["groups"])                       # 0: a point in space
        out.update({f"pull-coord{i}-{k}": v for k, v in c.items()})
    return out


def near_pairs(b, name, count):
    """The middle 14 beads of two chains that are clearly closer than half the box, every chain at most once."""
    places, free, out = [slice((q.start + q.stop) // 2 - 7, (q.start + q.stop) // 2 + 7) for q in starts(b, name)], set(), []
    limit = 0.38 * min(np.diag(b.h))
    free = set(range(len(places)))
    for i in range(len(places)):
        if i in free:
            j = next((j for j in sorted(free) if j > i and 0.8 < np.linalg.norm(distance(b, places[i], places[j])) < limit), None)
            if j is not None:
                free -= {i, j}
                out.append((places[i], places[j]))
        if len(out) == count:
            return out
    sys.exit(f"{name}: only {len(out)} pairs of molecules are close enough")


def walls(b, pairs, apart=()):
    """Keeps the two groups of these pairs within 0.4 of the box. Without that every pair that isn't held gets to 0.49 sooner or later, and there GROMACS and V79 stop (PULL_4 did in step 17,344).
    Pairs in apart stay 2 nm apart, too: they give the direction of an angle, whose forces have no limit when the two groups lie on top of each other."""
    c = {"geometry": "distance", "k": 1000, "start": "no"}
    return [{"type": "flat-bottom", "init": round(0.4 * min(np.diag(b.h)), 1), **c, "groups": (f"P{i}A", f"P{i}B")} for i in pairs] + [{"type": "flat-bottom-high", "init": 2, **c, "groups": (f"P{i}A", f"P{i}B")} for i in apart]


def pull_distances(b):
    pairs = near_pairs(b, "CHAIN_A", 6)
    parts = {f"P{i}{s}": np.arange(q.start, q.stop) for i, p in enumerate(pairs, 1) for s, q in zip("AB", p)}
    parts["P6A"] = parts["P6A"][:1]                                                                       # one bead
    g = lambda i: {"groups": (f"P{i}A", f"P{i}B")}
    c = [{"type": "umbrella", "geometry": "distance", **g(1)}, {"type": "umbrella", "geometry": "direction", "vec": "1 1 0", "rate": 0.0002, **g(2)},
         {"type": "constant-force", "geometry": "direction", "vec": "0 0 1", "k": -60, **g(3)}, {"type": "constant-force", "geometry": "distance", "k": 40, **g(4)},
         {"type": "flat-bottom", "geometry": "distance", "k": 400, "start": "no", "init": 1.5, **g(5)}, {"type": "flat-bottom", "geometry": "direction", "vec": "0 1 1", "k": 200, "start": "no", "init": -1.0, **g(6)}]
    return b, pull(c + walls(b, (2, 3, 6)), list(parts)), index(parts)


def pull_cylinder(b):
    """Three small molecules against the part of the slab that is below them. The second one is pressed onto it, and the third can't go far away."""
    slab = np.concatenate([np.arange(q.start, q.stop) for q in starts(b, "SUB_A")])
    near = sorted(starts(b, "SURF_A"), key=lambda q: abs(b.x[q].mean(0)[2] - b.x[slab].mean(0)[2]))[:3]
    parts = {"SLAB": slab, **{f"S{i}": np.arange(q.start, q.stop) for i, q in enumerate(near, 1)}}
    g = lambda i: {"groups": ("SLAB", f"S{i}"), "geometry": "cylinder", "vec": "0 0 1"}
    away = lambda i: {"vec": "0 0 1" if b.x[parts[f"S{i}"]].mean(0)[2] > b.x[slab].mean(0)[2] else "0 0 -1"}                     # from the slab to the molecule
    c = [{"type": "umbrella", **g(1)}, {"type": "constant-force", "k": 50, **g(2), **away(2)}, {"type": "flat-bottom", "k": 500, "start": "no", "init": 1.2, **g(3), **away(3)}]
    return b, pull(c, list(parts), {"pull-cylinder-r": 1.5}.items()), index(parts)


def pull_periodic(b):
    """Constant energy and volume, pulled along axes on which distances may grow beyond half the box."""
    pairs = near_pairs(b, "CHAIN_A", 3)
    parts = {f"P{i}{s}": np.arange(q.start, q.stop) for i, p in enumerate(pairs, 1) for s, q in zip("AB", p)}
    g = lambda i, v: {"groups": (f"P{i}A", f"P{i}B"), "geometry": "direction-periodic", "vec": v}
    c = [{"type": "umbrella", "rate": 0.002, **g(1, "0 0 1")}, {"type": "constant-force", "k": -60, **g(2, "1 0 0")}, {"type": "flat-bottom", "k": 200, "start": "no", "init": -1.0, **g(3, "0 1 0")}]
    return b, {**pull(c, list(parts)), "tcoupl": "no", "pcoupl": "no"}, index(parts)


def pull_angles(b):
    """The geometries for angles and for directions between groups, and an absolute reference; averages and components in the output.
    The dihedral turns by 400 degrees in the whole run. It must not turn further: beyond 720 GROMACS doesn't fold its reference back far enough, and the force gets a wrong size and sign (V79 does the same)."""
    pairs = near_pairs(b, "CHAIN_A", 6)
    parts = {f"P{i}{s}": np.arange(q.start, q.stop) for i, p in enumerate(pairs, 1) for s, q in zip("AB", p)}
    g = lambda *n: {"groups": tuple(f"P{i}{s}" for i in n for s in "AB")}
    c = [{"type": "umbrella", "geometry": "angle", "k": 300, **g(1, 2)}, {"type": "umbrella", "geometry": "dihedral", "k": 200, "rate": 0.02, **g(1, 2, 3)}, {"type": "flat-bottom-high", "geometry": "angle-axis", "vec": "0 0 1", "k": 300, "start": "no", "init": 170, **g(4)},
         {"type": "constant-force", "geometry": "direction-relative", "k": 50, **g(5, 6)}, {"type": "flat-bottom-high", "geometry": "distance", "k": 300, "init": 0.5, **g(3)},
         {"type": "umbrella", "geometry": "direction", "vec": "0 0 1", "k": 500, "groups": (0, "P4A")}]
    return b, {**pull(c + walls(b, (1, 2, 3, 4, 5, 6), (1, 2, 4, 6)), list(parts)), **{f"pull-{q}": "yes" for q in ("print-com", "print-ref-value", "print-components", "xout-average", "fout-average")}}, index(parts)


def frozen(b):
    """The middle layer of the substrate is frozen, a second layer only along z. The others are held by restraints with fixed references.
    Each change of the box pulls the beads away from these references, so the barostat reacts to itself. With tau-p = 12 each coupling step answers a deviation three times as strongly as it should, and the run blows up
    after 300 steps (stable below 2). With 500 it is 0.4 times; grompp then couples every 100 steps instead of 20."""
    slab = np.concatenate([np.arange(q.start, q.stop) for q in starts(b, "SUB_A")])
    a, m, c = np.array_split(slab, 3)
    parts = {"LAYER_M": m, "LAYER_A": a, "REST": np.setdiff1d(np.arange(b.n), slab), "SLAB": slab}
    x, _, h = read_g96(b.reference)                      # from the box before the equilibration into that of the run, because nothing scales fixed references
    b.fixed = x @ np.linalg.inv(h) @ b.h
    return b, {"freezegrps": "LAYER_M LAYER_A", "freezedim": "Y Y Y N N Y", "refcoord-scaling": "no", "pcoupl": "Berendsen", "pcoupltype": "anisotropic", "compressibility": "3e-4 3e-4 3e-4 0 0 0", "ref-p": "1 1 1 0 0 0",
               "tau-p": 500, "tc-grps": "SLAB REST", "tau-t": "-1 1.0", "ref-t": "300 300"}, index(parts)


def lincs(b):
    """Constraints of function 2 (grompp makes no exclusions for them, but they are written out in any case), a short expansion, full frames in the output."""
    for k in b.kinds:
        k.terms = [(s, a, "2" + t[1:] if s == "constraints" else t) for s, a, t in k.terms]
    return b, {"lincs-order": 4, "lincs-iter": 1, "pcoupl": "Berendsen", "tau-p": 5, "pcoupltype": "semiisotropic", "compressibility": "3e-4 3e-4", "ref-p": "1.0 1.0", "nstxout": 1000, "nstvout": 1000, "nstfout": 1000}, ""


def terms_64(b):
    """64 types, bonds without a force (function 5), and a short expansion with many iterations for the constraints."""
    b = retype(b, 64, solute_only=True)
    for k in b.kinds:
        if k.name.startswith("G96_A"):
            k.terms.append(("bonds", (0, 2), "5"))
    return b, {"lincs-order": 2, "lincs-iter": 7}, ""


def charged(b):
    """Every positive ion loses its charge, but keeps its size: a box with a net charge."""
    ion = next(k for k in b.kinds if k.name == "ION_P")
    ion.beads = [[a[0], a[1], 0.0] for a in ion.beads]
    return b, {"rcoulomb": 1.4, "pme-order": 6}, ""


def alone(b, name):
    """The first molecule of this kind becomes a kind of its own that occurs once."""
    k = next(k for k, kind in enumerate(b.kinds) if kind.name == name)
    new, i = copy.deepcopy(b.kinds[k]), next(i for i, (kind, _) in enumerate(b.run) if kind == k)
    new.name += "X"
    b.run[i:i + 1] = [[len(b.kinds), 1], [k, b.run[i][1] - 1]]
    b.kinds.append(new)
    return new


def drifting(b):
    """One chain of each charge excludes pairs of its charges that are far apart along the chain, but less than 0.97 nm in space. They soon drift out of the cutoff. There stock's kernels
    no longer take off what the mesh adds for them. grompp refuses a start frame with such a pair, so only a run gets there."""
    for name in ("PELY_N", "PELY_P"):
        new = alone(b, name)
        at, q = next(at for k, at in b.starts() if b.kinds[k] is new), [i for i, a in enumerate(new.beads) if a[2]]
        new.excluded |= {(i, j) for i in q for j in q if j > i + 4 and np.linalg.norm(nearest(b, b.x[at + i] - b.x[at + j])) < 0.97}
    return b, {}, ""


PR = {"pcoupl": "Parrinello-Rahman"}
ROWS = {  # name: (box that it is made from, what is done to it, what it stands for)
    "MIX_1M": ("MIX_1", copies(4, 4, 2), "a million beads of 73 types"),
    "MIX_2M": ("MIX_1", copies(4, 4, 4), "two million beads, near the limit of 2,097,152"),
    "VES_512K": ("VES_1", copies(2, 2, 2), "eight closed shells"),
    "SLAB_157K": ("SLAB_1", copies(4, 2, 1), "a large slab in a tilted cell"),
    "ION_188K": ("ION_1", copies(2, 2, 1), "70,400 charges"),
    "MIX_T512": ("MIX_1", types(512), "512 types"),
    "MIX_T1200": ("MIX_1", types(1200), "1,200 types"),
    "TERM_T64": ("TERM_1", terms_64, "64 types"),
    "SWITCH_1": ("BRANCH_1", change({**PR, "vdw-modifier": "Force-switch", "rvdw-switch": 0.9, "DispCorr": "EnerPres", "ref-p": -780}, 6, 3), "force switch, long-range correction (balanced by the reference pressure), six temperature groups"),
    "PLAIN_1": ("POLY_1", change({"vdw-modifier": "None", "rvdw": 1.2, "rcoulomb": 1.2, "DispCorr": "Ener", "pcoupl": "Berendsen", "tau-p": 5}), "plain cutoff at 1.2 nm"),
    "FIELD_1": ("MIX_1", change({**PR, "verlet-buffer-tolerance": -1, "rlist": 1.35, "epsilon-rf": 80, "epsilon-r": 12, "pcoupltype": "semiisotropic", "compressibility": "3e-4 3e-4", "ref-p": "1.0 1.0"}), "reaction field with a finite outer constant, pair list with a fixed radius"),
    "CHARGED_1": ("PELY_1", charged, "net charge, Ewald cutoff longer than that of Lennard-Jones, mesh of order 6"),
    "LINCS_1": ("RING_1", lincs, "short LINCS expansion, .trr output"),
    "ANISO_1": ("NANO_1", change({**PR, "pcoupltype": "anisotropic", "compressibility": "3e-4 3e-4 3e-4 0 0 0", "ref-p": "1 1 1 0 0 0"}), "three box edges on their own"),
    "TENSION_1": ("FILM_1", change({"pcoupltype": "surface-tension", "ref-p": "100 1.0", "compressibility": "3e-4 3e-4"}), "surface tension"),
    "TENSION_2": ("FILM_1", change({**PR, "tau-p": 12, "pcoupltype": "surface-tension", "ref-p": "100 1.0", "compressibility": "3e-4 3e-4"}), "surface tension with Parrinello-Rahman"),
    "TENSION_3": ("FILM_1", change({"pcoupl": "Berendsen", "pcoupltype": "surface-tension", "ref-p": "100 1.0", "compressibility": "3e-4 3e-4"}), "surface tension with Berendsen"),
    "EXCLUDED_1": ("PELY_1", drifting, "excluded charges that drift out of the cutoff"),
    "EWALD_1": ("PELY_1", change({"coulombtype": "Ewald"}), "plain Ewald sum"),
    "CUTOFF_1": ("MIX_1", change({"coulombtype": "Cut-off", "coulomb-modifier": "None"}), "plain cutoff for the charges"),
    "FROZEN_1": ("FILM_1", frozen, "frozen layers, restraints with fixed references, a group without thermostat"),
    "PULL_1": ("POLY_1", pull_distances, "distances and directions between chains, six pull coordinates and three walls"),
    "PULL_2": ("FILM_1", pull_cylinder, "pulling against a cylinder of the substrate"),
    "PULL_3": ("POLY_1", pull_periodic, "constant energy and volume, pulling beyond half the box"),
    "PULL_4": ("POLY_1", pull_angles, "angles, dihedrals and relative directions, a point in space as reference; stock's own run fails, it never sets one force of direction-relative"),
}
# rows for paired timing against the last release (if it takes them) and stock: steps of the short and the long leg, the same for stock
TIMED = {"MIX_1": (4000, 120000, 1000, 25000), "POLY_1": (4000, 140000, 1000, 30000), "BRANCH_1": (4000, 140000, 1000, 30000), "NET_1": (4000, 150000, 1000, 32000), "RING_1": (4000, 140000, 1000, 25000), "NANO_1": (4000, 130000, 1000, 28000),
         "ION_1": (2000, 40000, 500, 9000), "PELY_1": (3000, 80000, 500, 15000), "GEL_1": (4000, 120000, 1000, 25000), "SLAB_1": (3000, 90000, 1000, 22000), "VES_1": (3000, 80000, 500, 14000), "FILM_1": (3000, 90000, 1000, 22000),
         "MIX_T512": (4000, 110000, 1000, 20000), "SLAB_157K": (1500, 25000, 500, 4000), "MIX_1M": (500, 5000, 200, 900), "TINY_2": (4000, 200000, 1000, 50000)}


def make(states, out, wanted):
    out.mkdir(parents=True, exist_ok=True)
    table, seen, accepted = json.load(open(HERE / "support.json"))["engines"], set(), 0
    for name in wanted:
        source, what, text = ROWS.get(name) or (name, lambda b: (b, {}, ""), "")
        b, changes, equilibrated = load(states, source)
        b, more, groups_text = what(b)
        stem = out / name
        write(b, stem, settings(changes, {**RUN, **more}))
        args = []
        if groups_text:
            pathlib.Path(f"{stem}.ndx").write_text(index({"System": np.arange(b.n)}) + groups_text)
            args += ["-n", f"{stem}.ndx"]
        if hasattr(b, "fixed"):
            b.x, b.reference = b.fixed, f"{stem}.ref.g96"
            write(b, f"{stem}.ref", {})
        if "refcoord-scaling" in {**changes, **more}:
            args += ["-r", b.reference]
        grompp(stem, *args, warnings=3 if name == "FROZEN_1" else 2)                                # Berendsen, a group without thermostat, fixed references: all three on purpose
        for q in ("top", "g96", "ndx", "ref.top", "ref.g96", "ref.mdp"):
            pathlib.Path(f"{stem}.{q}").unlink(missing_ok=True)
        c = census.census(f"{stem}.tpr")
        info = {"name": name, "source": source, "text": text, "beads": b.n, "tpr_sha256": c["sha256"], "equilibrated": equilibrated, "copies": b.made.get("copies", 1), "twin": source if b.made else None, "features": sorted(c["features"]),
                "v78": census.decide(c, table["v78"]), "v79": census.decide(c, table["v79"])}
        if b.made.get("types"):
            np.save(f"{stem}.map.npy", b.map)
        json.dump(info, open(f"{stem}.json", "w"), indent=1)
        seen |= set(c["features"])
        accepted += info["v79"][0] == "accept"
        print(f"{name:11s}{b.n:9,d} beads  V78 {info['v78'][0]:7s} V79 {info['v79'][0]:7s} {'' if equilibrated else '(not equilibrated)  '}{text}{'  ' + '; '.join(info['v79'][1]) if info['v79'][1] else ''}", flush=True)
    missing = sorted(set(table["v79"]["accept"]) - seen)
    print(f"{accepted} of {len(wanted)} rows are inputs for V79. Accepted features in none of them: {', '.join(missing) or 'none'}")
    return len(wanted) - accepted


def manifest(out, path):
    systems = []
    for name, (short, long, stock_short, stock_long) in TIMED.items():
        info = json.load(open(out / f"{name}.json"))
        systems.append({"id": name, "workload": info["text"] or name, "beads_approx": info["beads"], "electrostatics": next((q for q in ("pme", "rf") if q in info["features"]), "none"), "dt_ps": 0.02, "short_steps": short, "long_steps": long,
                        "stock_short_steps": stock_short, "stock_long_steps": stock_long, "last_release_runs_it": info["v78"][0] == "accept", "tpr_sha256": info["tpr_sha256"], "tpr_candidates": [os.path.relpath(out / f"{name}.tpr", pathlib.Path(path).resolve().parent)]})
    json.dump({"schema": "v78_paired_benchmark_manifest/v1", "description": f"CG-V79 suite: {len(systems)} neutral boxes from {min(s['beads_approx'] for s in systems):,} to {max(s['beads_approx'] for s in systems):,} beads for paired timing", "systems": systems}, open(path, "w"), indent=1)
    print(f"{len(systems)} systems, {sum(s['last_release_runs_it'] for s in systems)} of them also for V78")


def main():
    names = [*BOXES, *ROWS]
    if sys.argv[1:2] == ["make"] and len(sys.argv) > 3:
        return make(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4:] or names)
    if sys.argv[1:2] == ["manifest"] and len(sys.argv) == 4:
        return manifest(pathlib.Path(sys.argv[2]).resolve(), sys.argv[3])
    if sys.argv[1:2] == ["list"]:
        for name, (source, _, text) in ROWS.items():
            print(f"{name:11s}from {source:9s}{text}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
