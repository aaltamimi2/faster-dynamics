#!/usr/bin/env python3
"""Boxes of beads for the CG-V79 suite: reading, copying, changing and writing them, without any simulation. A library for archetypes.py and suite.py.

  copies     the box repeated nx * ny * nz times. Every copy feels the same forces as the original, so a million beads need no reference run.
  lattices   the same copies in a tilted cell. Two copies of a cubic box on a face-centered lattice are exactly a rhombic dodecahedron, four on a
             body-centered one a truncated octahedron. Same periodic crystal, so forces, energies per copy and pressure stay what they were.
  types      bead types divided into many with the same parameters: up to 512 types, the same forces.

Coordinates and box edges are rounded to 2^-17 nm, so every copy has the same distances in single precision up to 128 nm.
Environment: GMX = a gmx of the engine's GROMACS version.
"""
import collections
import copy
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

GRID = 2.0 ** -17
SECTION = {"BONDS": ("bonds", 1, "b0A cbA"), "HARMONIC": ("bonds", 6, "b0A cbA"), "ANGLES": ("angles", 1, "thA ctA"), "G96ANGLES": ("angles", 2, "thA ctA"), "RESTRANGLES": ("angles", 10, "costheta0A kthetaA"),
           "CONSTR": ("constraints", 1, "dA"), "CONSTRNC": ("constraints", 2, "dA"), "PDIHS": ("dihedrals", 9, "phiA cpA mult"), "IDIHS": ("dihedrals", 2, "xiA cxA"),
           "RBDIHS": ("dihedrals", 3, "rbcA[0] rbcA[1] rbcA[2] rbcA[3] rbcA[4] rbcA[5]"), "CBTDIHS": ("dihedrals", 11, "kphi cbtcA[0] cbtcA[1] cbtcA[2] cbtcA[3] cbtcA[4]"),
           "VSITE2": ("virtual_sites2", 1, "a"), "VSITE3": ("virtual_sites3", 1, "a b"), "VSITE3OUT": ("virtual_sites3", 4, "a b c"), "LJ14": ("pairs", 1, "c6A c12A")}


def gmx(*args, stdin=None, cwd=None):
    exe = os.environ.get("GMX", "gmx")
    p = subprocess.run([exe, "-quiet", *map(str, args)], input=stdin, capture_output=True, text=True, cwd=cwd, env={**os.environ, "OMP_NUM_THREADS": "2", "GMX_MAXBACKUP": "-1"})
    if p.returncode:
        sys.exit(f"gmx {args[0]} failed:\n" + "\n".join(s for s in p.stderr.splitlines()[-25:] if "seed" not in s.lower()))
    return p.stdout


class Kind:
    """One kind of molecule: beads [type, mass, charge, virtual], terms (section, beads, function and parameters), excluded pairs."""

    def __init__(self, name):
        self.name, self.beads, self.terms, self.excluded = name, [], [], set()


class Box:
    """A complete system: LJ table, kinds of molecules, their order, positions, velocities, box."""

    def __init__(self):
        self.c6 = self.c12 = self.x = self.v = self.h = None
        self.kinds, self.run, self.made, self.map = [], [], {}, None

    @property
    def n(self):
        return len(self.x)

    def starts(self):
        """(kind, index of the first bead) of every molecule."""
        at = 0
        for k, count in self.run:
            size = len(self.kinds[k].beads)
            for _ in range(count):
                yield k, at
                at += size

    def solvent(self):
        """The most frequent kind with one uncharged bead."""
        n = collections.Counter()
        for k, count in self.run:
            if len(self.kinds[k].beads) == 1 and not self.kinds[k].beads[0][2]:
                n[k] += count
        return n.most_common(1)[0][0]


def read(path):
    """A run input as a Box, with neutral names."""
    b, kind, functions, names = Box(), None, {}, []
    p = subprocess.Popen([os.environ.get("GMX", "gmx"), "-quiet", "dump", "-s", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    lj = []
    for line in p.stdout:
        text = line.strip()
        if re.match(r"x \(\d+x3\):", text):
            break
        if text.startswith(", cbtcA["):                                          # the second half of a long line
            functions[int(i)][1].update({k: float(v) for k, v in re.findall(r"([\w\[\]]+)\s*=\s*([-+\d.eE]+)", text)})
        elif text.startswith("functype["):
            i, name, rest = re.match(r"functype\[(\d+)\]=(\w+),?(.*)", text).groups()
            value = {k: float(v) for k, v in re.findall(r"([\w\[\]]+)\s*=\s*([-+\d.eE]+)", rest)}
            functions[int(i)] = (name, value)
            if name == "LJ_SR":
                lj.append((value["c6"], value["c12"]))
        elif text.startswith("moltype  ") or re.match(r'moltype\s+= \d+ "', text):
            b.run.append([int(re.search(r"= (\d+)", text).group(1)), 0])
        elif text.startswith("#molecules"):
            b.run[-1][1] = int(text.split("=")[1])
        elif re.match(r"moltype \(\d+\):", text):
            kind = Kind("")
            b.kinds.append(kind)
        elif kind is not None and text.startswith("atom[") and "ptype=" in text:
            g = lambda k: float(re.search(rf" {k}=\s*([-+\d.eE]+)", text).group(1))
            kind.beads.append([int(re.search(r"\{type=\s*(\d+)", text).group(1)), g("m"), g("q"), "VSite" in text])
        elif kind is not None and text.startswith("excls["):
            i = int(re.match(r"excls\[(\d+)\]", text).group(1))
            kind.excluded |= {(min(i, j), max(i, j)) for j in map(int, text.split("={")[1].strip("},").replace(",", " ").split()) if j != i}
            kind.open_list = i if not text.endswith("}") else None
        elif kind is not None and getattr(kind, "open_list", None) is not None:      # a long list goes on in the next line
            i = kind.open_list
            kind.excluded |= {(min(i, j), max(i, j)) for j in map(int, text.strip("}").replace(",", " ").split()) if j != i}
            kind.open_list = None if text.endswith("}") else i
        elif kind is not None:
            m = re.match(r"\d+ type=(\d+) \((\w+)\)\s+([\d ]+)$", text)
            if m:
                name, value = functions[int(m.group(1))]
                section, function, keys = SECTION[name]
                par = [value[k] for k in keys.split()]
                if name == "G96ANGLES":
                    par[0] = math.degrees(math.acos(par[0]))
                kind.terms.append((section, tuple(map(int, m.group(3).split())), f"{function} " + " ".join(f"{q:.9g}" for q in par)))
    p.stdout.close()
    p.wait()
    if not b.kinds:
        sys.exit(f"{path}: not a readable run input")
    t = math.isqrt(len(lj))
    b.c6, b.c12 = (np.array([q[i] for q in lj]).reshape(t, t) for i in (0, 1))
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    solvent = b.solvent()
    for i, k in enumerate(b.kinds):
        q = sum(a[2] for a in k.beads)
        k.name = "SOLV" if i == solvent else ("ION_" if len(k.beads) == 1 and q else "RING_" if any(s == "constraints" for s, _, _ in k.terms) else "CHAIN_") + next(letters)
    with tempfile.TemporaryDirectory() as d:
        gmx("editconf", "-f", path, "-o", f"{d}/c.g96")
        part, rows = None, {"POSITION": [], "VELOCITY": [], "BOX": []}
        with open(f"{d}/c.g96") as f:
            for line in f:
                word = line.strip()
                if word in rows:
                    part = word
                elif word == "END":
                    part = None
                elif part == "BOX":
                    rows[part].append([float(q) for q in line.split()])
                elif part:
                    rows[part].append((float(line[-46:-31]), float(line[-31:-16]), float(line[-16:-1])))
    edge = rows["BOX"][0]
    if len(edge) > 3 and any(edge[3:]):
        sys.exit(f"{path}: only rectangular boxes can be copied")
    b.h = np.diag(np.round(np.array(edge[:3]) / GRID) * GRID)
    b.x = np.round(np.array(rows["POSITION"]) / GRID) * GRID
    b.v = np.array(rows["VELOCITY"]) if rows["VELOCITY"] else np.zeros_like(b.x)
    b.map = np.arange(b.n)
    return b


# what can be made from a box

def lattice(b, m):
    """The same crystal with the integer lower-triangular cell m (rows = new box vectors in units of the old ones)."""
    m = np.array(m)
    out = copy.copy(b)
    shifts = [np.array(s) @ b.h for s in np.ndindex(m[0, 0], m[1, 1], m[2, 2])]
    out.x = np.concatenate([b.x + s for s in shifts])
    out.v = np.tile(b.v, (len(shifts), 1))
    out.map = np.tile(b.map, len(shifts))
    out.run = [r for _ in shifts for r in b.run]
    out.h = m @ b.h
    out.made = {**b.made, "copies": b.made.get("copies", 1) * len(shifts), "cell": m.tolist()}
    return out


def tile(b, nx, ny, nz):
    return lattice(b, np.diag([nx, ny, nz]))


def dodecahedron(b):
    """Two copies on a face-centered lattice, turned by 45 degrees about z: GROMACS's standard cell (d,0,0), (0,d,0), (d/2,d/2,d/sqrt 2) if the box is a cube."""
    out = lattice(b, [[2, 0, 0], [1, 1, 0], [1, 0, 1]])
    a = b.h[0, 0]
    if not np.allclose(np.diag(b.h), a, atol=2 * GRID):
        sys.exit("a rhombic dodecahedron needs a cubic box")
    s = math.sqrt(0.5)
    turn = np.array([[s, -s, 0], [s, s, 0], [0, 0, 1]])
    out.x, out.v = (b2 @ turn for b2 in (out.x, out.v))
    d = math.sqrt(2) * a
    out.h = np.array([[d, 0, 0], [0, d, 0], [d / 2, d / 2, a]])
    out.made["turned"] = turn.tolist()
    return out


def octahedron(b):
    """Four copies on a body-centered lattice."""
    return lattice(b, [[2, 0, 0], [0, 2, 0], [1, 1, 1]])


def retype(b, total, solute_only=False, seed=5):
    """Divides the bead types until there are `total`, every one of them in use. Without solute_only the solvent gets most of them: the hardest case for a table that looks up the types near a brick.
    Each copy gets its own well depth, up to 5 % off: grompp merges types with equal parameters, and only different ones show whether the engine looks up the right one."""
    rng, out = np.random.default_rng(seed), copy.copy(b)
    s, starts = b.solvent(), list(b.starts())
    count = collections.Counter(k for k, _ in starts)
    def used(n):                                           # types of all solutes if each kind of molecule is divided into up to n kinds
        return sum(len(b.kinds[k].beads) * (1 if len(b.kinds[k].beads) == 1 else min(n, c)) for k, c in count.items() if k != s)
    sets, share = 1, total - 1 if solute_only else total // 3
    while used(sets + 1) <= share and used(sets + 1) > used(sets):
        sets += 1
    n_solvent = 1 if solute_only else total - used(sets)
    old, kinds, of = [], [], {}
    for k, kind in enumerate(b.kinds):
        n = n_solvent if k == s else 1 if len(kind.beads) == 1 else min(sets, count[k])
        for i in range(n if count[k] else 0):
            new = copy.deepcopy(kind)
            new.name = f"{kind.name}{i + 1:03d}" if n > 1 else kind.name
            for a in new.beads:
                old.append(a[0])
                a[0] = len(old) - 1
            of.setdefault(k, []).append(len(kinds))
            kinds.append(new)
    turn, molecules = collections.Counter(), []
    for i in rng.permutation(len(starts)):                 # in turns, so that every kind gets a molecule
        k, at = starts[i]
        molecules.append((of[k][turn[k] % len(of[k])], at))
        turn[k] += 1
    molecules.sort()
    order = np.concatenate([np.arange(at, at + len(kinds[k].beads)) for k, at in molecules])
    out.kinds, out.run = kinds, [[k, c] for k, c in sorted(collections.Counter(k for k, _ in molecules).items())]
    out.x, out.v, out.map = b.x[order], b.v[order], b.map[order]
    depth = 1 + 0.05 * rng.uniform(-1, 1, len(old))
    out.c6, out.c12 = (q[np.ix_(old, old)] * np.outer(depth, depth) for q in (b.c6, b.c12))
    out.made = {**b.made, "types": len(old)}
    return out


def neutral(b):
    """All single beads become solvent: a pure fluid."""
    out, s = copy.copy(b), b.solvent()
    if any(len(b.kinds[k].beads) > 1 for k, _ in b.run):
        sys.exit("not a fluid of single beads")
    out.kinds, out.run = [b.kinds[s]], [[0, b.n]]
    return out


# files

MDP = {"integrator": "md", "dt": 0.02, "nsteps": 1000000, "continuation": "yes", "cutoff-scheme": "Verlet", "nstlist": 20, "verlet-buffer-tolerance": 0.005, "coulombtype": "reaction-field", "rcoulomb": 1.1,
       "epsilon-r": 15, "epsilon-rf": 0, "vdw-modifier": "Potential-shift", "rvdw": 1.1, "tcoupl": "V-rescale", "tc-grps": "System", "tau-t": 1.0, "ref-t": 300, "pcoupl": "C-rescale", "pcoupltype": "isotropic",
       "tau-p": 12, "compressibility": 3e-4, "ref-p": 1.0, "nstcomm": 100, "comm-mode": "Linear", "comm-grps": "System", "lincs-order": 8, "lincs-iter": 2, "lincs-warnangle": 90, "nstxout": 0, "nstvout": 0, "nstfout": 0,
       "nstlog": 50000, "nstenergy": 50000, "nstcalcenergy": 100, "nstxout-compressed": 50000, "ld-seed": 4711}
PME = {"coulombtype": "PME", "fourierspacing": 0.2}
SEMI = {"pcoupltype": "semiisotropic", "compressibility": "3e-4 3e-4", "ref-p": "1.0 1.0"}
STEEP = {"integrator": "steep", "nsteps": 300, "emtol": 50, "emstep": 0.01, "tcoupl": "no", "pcoupl": "no", "continuation": "no", "nstcomm": 0, "comm-mode": "None"}


def index(parts):
    """Index file from {name: beads}."""
    return "".join(f"[ {name} ]\n" + "\n".join(" ".join(map(str, r)) for r in np.array_split(np.asarray(beads) + 1, max(1, len(beads) // 15))) + "\n" for name, beads in parts.items())


def groups(b, n_t, n_com):
    """Index file with the whole molecules divided among coupling groups."""
    parts, change = {}, {}
    ends = np.array([at for _, at in b.starts()] + [b.n])
    for n, letter, option in ((n_t, "T", "tc-grps"), (n_com, "C", "comm-grps")):
        cut = ends[np.linspace(0, len(ends) - 1, n + 1).astype(int)]
        for i in range(n):
            parts[f"{letter}{i + 1}"] = np.arange(cut[i], cut[i + 1])
        change[option] = " ".join(f"{letter}{i + 1}" for i in range(n))
    return index(parts), {**change, "tau-t": " ".join(["1.0"] * n_t), "ref-t": " ".join(["300"] * n_t)}


def write(b, stem, mdp, pairs=True):
    """NAME.top, NAME.g96 and NAME.mdp. Without `pairs` grompp combines the parameters of the types itself."""
    t = len(b.c6)
    with open(f"{stem}.top", "w") as f:
        f.write("[ defaults ]\n1 1 no 1.0 1.0\n[ atomtypes ]\n")
        f.writelines(f"T{i:03d} 72.0 0.0 A {b.c6[i, i]:.9e} {b.c12[i, i]:.9e}\n" for i in range(t))
        f.write("[ nonbond_params ]\n" if pairs else "")
        f.writelines(f"T{i:03d} T{j:03d} 1 {b.c6[i, j]:.9e} {b.c12[i, j]:.9e}\n" for i in range(t) for j in range(i, t) if pairs)
        for k in b.kinds:
            f.write(f"[ moleculetype ]\n{k.name} 0\n[ atoms ]\n")
            f.writelines(f"{i + 1} T{a[0]:03d} 1 {k.name[:5]} B{i + 1} {i + 1} {a[2]:.9g} {a[1]:.9g}\n" for i, a in enumerate(k.beads))
            sections = collections.defaultdict(list)
            for section, beads, text in k.terms:
                sections[section].append(" ".join(str(q + 1) for q in beads) + f" {text}\n")
            for section, lines in sections.items():
                f.write(f"[ {section} ]\n")
                f.writelines(lines)
            if k.excluded:
                f.write("[ exclusions ]\n")
                f.writelines(f"{i + 1} {j + 1}\n" for i, j in sorted(k.excluded))
        f.write("[ system ]\nCG-V79 test box\n[ molecules ]\n")
        f.writelines(f"{b.kinds[k].name} {c}\n" for k, c in b.run)
    name = np.concatenate([np.tile(np.arange(1, len(b.kinds[k].beads) + 1), c) for k, c in b.run])
    with open(f"{stem}.g96", "w") as f:
        for part, q in (("POSITION", b.x), ("VELOCITY", b.v)):
            f.write(("TITLE\nCG-V79 test box\nEND\n" if part == "POSITION" else "") + part + "\n")
            f.writelines(f"{1:5d} {'MOL':<5s} {'B' + str(i):<5s}{j % 10000000:7d}{p[0]:15.9f}{p[1]:15.9f}{p[2]:15.9f}\n" for j, (i, p) in enumerate(zip(name, q), 1))
            f.write("END\n")
        h = b.h
        f.write("BOX\n" + "".join(f"{q:15.9f}" for q in (h[0, 0], h[1, 1], h[2, 2], h[0, 1], h[0, 2], h[1, 0], h[1, 2], h[2, 0], h[2, 1])) + "\nEND\n")
    pathlib.Path(f"{stem}.mdp").write_text("".join(f"{k} = {v}\n" for k, v in mdp.items()))


def grompp(stem, *more, warnings=2):
    gmx("grompp", "-f", f"{stem}.mdp", "-c", f"{stem}.g96", "-p", f"{stem}.top", "-o", f"{stem}.tpr", "-po", f"{stem}.out.mdp", "-maxwarn", warnings, *more)
    pathlib.Path(f"{stem}.out.mdp").unlink()
