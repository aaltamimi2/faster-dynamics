#!/usr/bin/env python3
"""Small synthetic bead systems that hold every kind of interaction, in boxes of any shape. No file from anywhere is needed.

    GMX_D=.../gmx_d [GMX=.../gmx] python3 -B systems.py OUT [NAME ...]      writes OUT/NAME/{conf.gro,ref.gro,topol.top,grompp.mdp,index.ndx} and the run inputs:
                                                                            run.tpr (GMX, for the engine) and double.tpr (GMX_D, double precision, for the comparison)
    from=FOLDER                                                             starts from the settled positions of an earlier build, after a change of parameters
    copy=FOLDER/NAME:4x4x3                                                  OUT/NAME_4x4x3: that system side by side with itself, for any number of beads; only run.tpr

Molecules: BEAD_1 one bead; ION_1, ION_2 one charge; CHAIN_A nearly every bonded term and both kinds of pairs; CHAIN_B the
rare kinds of bonds; SITES_1 every kind of virtual site, also sites built from sites;
RING_1 rigid ring of constraints with a site; ROD_1 chain of constraints; NET_1 network of springs; SLAB_1 plate of beads. Positions start on a lattice; relax() lets them settle."""
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import forces as fo, step, tpr  # noqa: E402
from beadjudge.bonded import near, rows, volume  # noqa: E402

KT = 8.314462618e-3 * 300.0


def rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def c6_c12(s, e):
    return 4 * e * s ** 6, 4 * e * s ** 12


class Molecule:
    """name, beads as (type, charge, mass), template coordinates, and the lines of each section of the topology (atoms counted from 1)."""

    def __init__(self, name, beads, x, nrexcl=1):
        beads = [(t, round(float(q), 9), m) for t, q, m in beads]                                # sums of charges end in 2e-16, which grompp takes for a charge
        self.name, self.beads, self.x, self.nrexcl, self.sections = name, beads, np.asarray(x, float), nrexcl, {}

    def add(self, section, *fields):
        self.sections.setdefault(section, []).append(" ".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in fields))

    def text(self, comb=2):
        out = [f"[ moleculetype ]\n{self.name} {self.nrexcl}\n[ atoms ]"]
        out += [f"{k + 1} {t} 1 {self.name} B{k + 1} {k + 1} {q:.6g} {m:.6g}" for k, (t, q, m) in enumerate(self.beads)]
        for s, lines in self.sections.items():
            if s == "pairs" and comb == 1:                                                       # sigma and epsilon everywhere here, but this rule wants C6 and C12
                lines = [" ".join([*w[:-2], *(f"{v:.9g}" for v in c6_c12(float(w[-2]), float(w[-1])))]) for w in map(str.split, lines)]
            out.append(f"[ {s} ]\n" + "\n".join(lines))
        return "\n".join(out) + "\n"


def chain_shape(n, bond, angle, torsions):
    """Coordinates from bond length, angle (degrees) and one torsion for each step."""
    x = [np.zeros(3), np.array([bond, 0, 0])]
    t = math.radians(angle)
    x.append(x[1] + bond * np.array([-math.cos(t), math.sin(t), 0]))
    for k in range(3, n):
        b, c = x[-2] - x[-3], x[-1] - x[-2]
        c = c / np.linalg.norm(c)
        m = np.cross(b, c)
        m /= np.linalg.norm(m)
        p = math.radians(torsions[(k - 3) % len(torsions)])
        x.append(x[-1] + bond * (-math.cos(t) * c + math.sin(t) * (math.cos(p) * np.cross(m, c) + math.sin(p) * m)))
    return np.array(x[:n])


def chain_a(types, charged=True, terms="all", n=16, nrexcl=1, torsions=(1, 2, 3, 4, 5, 9, 11, 11)):
    """Every bonded term at once. The angles are stiff: a torsion around a straight angle has no direction, and its force no limit. The restricted torsion rests far from 0 and
    180 degrees: its walls there are narrower than one step. terms: "all", or a set of directive:function such as {"angles:10"}. torsions: their functions along the chain; the engine
    refuses 10."""
    use = lambda s, f: terms == "all" or f"{s}:{f}" in terms                                      # noqa: E731
    x = chain_shape(n, 0.42, 118.0, [175.0, -62.0, 171.0, 58.0, -168.0])
    q = np.zeros(n)
    if charged:
        q[[0, 3, 6, 7, 9]] = 1.0, -1.0, 0.7, -1.0, 0.3                                          # the listed pairs 0-3, 6-9 and 0-7 take these, 3-6 has its own
    m = Molecule("CHAIN_A", [(types[k % len(types)], q[k], (72.0, 54.0, 36.0)[k % 3]) for k in range(n)], x, nrexcl)
    for k in range(n - 1):
        f = [1, 2, 6][k % 3] if terms == "all" else 1
        m.add("bonds", k + 1, k + 2, f, 0.42 + 0.01 * (k % 4), {1: 5000.0, 2: 9000.0, 6: 3000.0}[f] + 100.0 * k)
        if f == 6:                                                                               # a spring without a chemical bond: exclude by hand
            m.add("exclusions", k + 1, k + 2)
    a = [f for f in (1, 2, 5, 10) if use("angles", f)]
    for k in range(n - 2 if a else 0):
        f = a[k % len(a)]
        m.add("angles", k + 1, k + 2, k + 3, f, *{1: (112.0 + k, 220.0), 2: (118.0 - k, 520.0), 5: (110.0 + k, 200.0, 0.69 + 0.003 * k, 900.0), 10: (117.0 + 2 * k, 50.0 + k)}[f])
    d = [f for f in torsions if use("dihedrals", f)]
    for k in range(n - 3 if d else 0):
        f, at = d[k % len(d)], (k + 1, k + 2, k + 3, k + 4)
        if f == 9:
            for j, mult in enumerate((1, 2, 3, 5)):
                m.add("dihedrals", *at, 9, 37.0 * j + 5.0, 2.5 - 0.6 * j, mult)
        else:
            m.add("dihedrals", *at, f, *{1: (20.0 * k, 3.0, k % 6 + 1), 2: (160.0 - 4.0 * k, 25.0), 3: (2.1, -1.3, 0.8, 1.7, -0.6, 0.4), 4: (180.0, 4.0, 2), 5: (3.0, -1.5, 2.0, 0.7), 10: (100.0, 40.0),
                                         11: (1.0, 3.0, -2.0, 1.5, 0.9, -0.4)}[f])
    p = [f for f in (1, 2) if use("pairs", f)]
    for k in range(n - 3 if p else 0):
        f = p[k % len(p)]
        m.add("pairs", k + 1, k + 4, f, *((0.72 + 0.006 * k, 1.6 + 0.1 * k) if f == 1 else (0.5, 0.4, -0.3, 0.70, 2.0)))
    if p:
        m.add("pairs", 1, 1 + min(7, n - 1), 1, 0.40, 1.9)                                       # farther apart than any cutoff; more than half a box is an error in GROMACS
    return m


def chain_b(types):
    """Springs of finite length on top of harmonic bonds, and restraint potentials that are too short, at rest, too long and far too long."""
    n = 6
    m = Molecule("CHAIN_B", [(types[k % len(types)], 0.0, 72.0) for k in range(n)], chain_shape(n, 0.42, 118.0, [175.0, -62.0, 171.0]))
    for k in range(n - 1):
        m.add("bonds", k + 1, k + 2, 1, 0.45, 5000.0)
        m.add("bonds", k + 1, k + 2, 7, 0.62 + 0.01 * k, 220.0 + 20.0 * k)
    for i, j, *p in ((1, 3, 0.80, 0.90, 1.0, 300.0), (2, 4, 0.30, 0.60, 0.9, 350.0), (3, 5, 0.20, 0.50, 0.62, 400.0), (4, 6, 0.50, 0.72, 0.8, 500.0), (1, 4, 0.9, 1.0, 1.1, 250.0), (3, 6, 0.3, 0.6, 0.8, 200.0)):
        m.add("bonds", i, j, 10, *p)
    for k in range(n - 2):
        m.add("angles", k + 1, k + 2, k + 3, 1, 118.0, 150.0)
    return m


def sites_1(types, charged=True, kinds="all"):
    """Five beads held by springs and one site of every kind; some are built from other sites."""
    use = lambda s: kinds == "all" or s in kinds                                                 # noqa: E731
    base = np.array([[0, 0, 0], [0.43, 0, 0], [0.12, 0.41, 0.05], [0.15, 0.12, 0.42], [0.50, 0.38, 0.33]])
    beads, x, rest = [(types[k % len(types)], 0.0, 72.0) for k in range(5)], list(base), []

    def site(section, func, atoms, p, where):
        beads.append((types[len(beads) % len(types)], 0.0, 0.0))
        x.append(where)
        rest.append((section, [len(beads), *atoms, func, *p] if section != "virtual_sitesn" else [len(beads), func, *atoms]))
        return len(beads)
    r = lambda i, j: base[j - 1] - base[i - 1]                                                   # noqa: E731
    unit = lambda v: v / np.linalg.norm(v)                                                       # noqa: E731
    first = {}
    if use("2"):
        first["2"] = site("virtual_sites2", 1, (1, 2), (0.37,), base[0] + 0.37 * r(1, 2))
    if use("2fd"):
        site("virtual_sites2", 2, (2, 5), (0.31,), base[1] + 0.31 * unit(r(2, 5)))
    if use("3"):
        site("virtual_sites3", 1, (1, 2, 3), (0.31, 0.44), base[0] + 0.31 * r(1, 2) + 0.44 * r(1, 3))
    if use("3fd"):
        site("virtual_sites3", 2, (3, 1, 4), (0.45, 0.33), base[2] + 0.33 * unit(r(3, 1) + 0.45 * r(1, 4)))
    if use("3fad"):
        e, jk = unit(r(5, 2)), r(2, 4)
        t = math.radians(118.0)
        site("virtual_sites3", 3, (5, 2, 4), (118.0, 0.36), base[4] + 0.36 * math.cos(t) * e + 0.36 * math.sin(t) * unit(jk - (e @ jk) * e))
    if use("3out"):
        site("virtual_sites3", 4, (4, 2, 3), (0.25, 0.31, -1.4), base[3] + 0.25 * r(4, 2) + 0.31 * r(4, 3) - 1.4 * np.cross(r(4, 2), r(4, 3)))
    if use("4fdn"):
        v = np.cross(0.8 * r(1, 3) - r(1, 2), 1.1 * r(1, 4) - r(1, 2))
        site("virtual_sites4", 2, (1, 2, 3, 4), (0.8, 1.1, -0.24), base[0] - 0.24 * unit(v))
    if use("n"):
        site("virtual_sitesn", 1, (1, 2, 3, 4, 5), (), base.mean(0) + 0.0)
        site("virtual_sitesn", 2, (2, 3, 5), (), base[[1, 2, 4]].mean(0))
        site("virtual_sitesn", 3, (1, 0.2, 3, 0.5, 4, 0.9), (), (0.2 * base[0] + 0.5 * base[2] + 0.9 * base[3]) / 1.6)
    if use("3") and use("2"):                                                                    # sites made of sites, three levels: only of lower types, says grompp, and type N never
        s = first["2"]
        q = site("virtual_sites3", 1, (s, 3, 4), (0.25, 0.35), x[s - 1] + 0.25 * (base[2] - x[s - 1]) + 0.35 * (base[3] - x[s - 1]))
        if use("3out"):
            a, b = base[4] - x[q - 1], base[1] - x[q - 1]
            site("virtual_sites3", 4, (q, 5, 2), (0.3, 0.2, -0.7), x[q - 1] + 0.3 * a + 0.2 * b - 0.7 * np.cross(a, b))
    if charged:                                                                                  # charges on sites: their mesh forces must be spread, too
        q = np.zeros(len(beads))
        q[5:] = [(0.6, -0.8, 0.5, -0.3)[k % 4] for k in range(len(beads) - 5)]
        q[0] = -q.sum()
        beads = [(t, float(c), m) for (t, _, m), c in zip(beads, q)]
    m = Molecule("SITES_1", beads, x)
    for i in range(5):
        for j in range(i + 1, 5):
            m.add("bonds", i + 1, j + 1, 1, float(np.linalg.norm(base[i] - base[j])) + 0.003, 6000.0)
    for s, f in rest:
        m.add(s, *f)
    for k in range(6, len(beads) + 1):                                                           # sites sit inside the frame: nothing in the molecule sees them
        m.add("exclusions", k, *(j for j in range(1, len(beads) + 1) if j != k))
    return m


def ring_1(types, side=0.36, charged=False):
    """Three constraints in a triangle, one bead hinged to it by a constraint and an improper, a site in the middle: the shape of a rigid small ring."""
    h = side * math.sqrt(3) / 2
    x = np.array([[0, 0, 0], [side, 0, 0], [side / 2, h, 0], [side / 2, -h, 0.02], [side / 2, h / 3, 0]])
    x[3] = x[0] + (x[3] - x[0]) / np.linalg.norm(x[3] - x[0]) * side
    q = (0.5, -0.5, 0.4, -0.4, 0.0) if charged else (0.0,) * 5
    m = Molecule("RING_1", [(types[k % len(types)], q[k], 45.0 if k < 4 else 0.0) for k in range(5)], x)
    for i, j in ((1, 2), (1, 3), (2, 3), (1, 4)):
        m.add("constraints", i, j, 1, side)
    m.add("bonds", 2, 4, 1, float(np.linalg.norm(x[1] - x[3])), 7000.0)
    m.add("dihedrals", 1, 2, 3, 4, 2, 0.0, 80.0)
    m.add("virtual_sitesn", 5, 1, 1, 2, 3)
    m.add("exclusions", 5, 1, 2, 3, 4)
    m.add("exclusions", 3, 4)
    return m


def rod_1(types, n=7, bond=0.34):
    """A chain of constraints: LINCS has to pass on corrections over the whole length."""
    m = Molecule("ROD_1", [(types[k % len(types)], 0.0, (72.0, 40.0)[k % 2]) for k in range(n)], chain_shape(n, bond, 140.0, [170.0, -170.0]))
    for k in range(n - 1):
        m.add("constraints", k + 1, k + 2, 1 + k % 2, bond)
        if k % 2:                                                                                # function 2 makes no exclusion
            m.add("exclusions", k + 1, k + 2)
    for k in range(n - 2):
        m.add("angles", k + 1, k + 2, k + 3, 10, 135.0, 60.0)
    return m


def net_1(types, shape=(8, 8, 5), step=0.5, k_spring=700.0, charged=False):
    """Beads on a grid, bonds along the first direction, springs to all other neighbours up to 1.3 steps and a second shell: one molecule of any size."""
    a, b, c = shape
    x = np.array([[i, j, k] for i in range(a) for j in range(b) for k in range(c)], float) * step
    n = len(x)
    m = Molecule("NET_1", [(types[k % len(types)], ((k % 7 == 3) - (k % 7 == 5)) * 1.0 if charged else 0.0, 72.0) for k in range(n)], x)
    at = lambda i, j, k: (i * b + j) * c + k + 1                                                 # noqa: E731
    for i in range(a):
        for j in range(b):
            for k in range(c):
                for d, f in (((1, 0, 0), 1), ((0, 1, 0), 1), ((0, 0, 1), 1), ((1, 1, 0), 6), ((0, 1, 1), 6), ((2, 0, 1), 6)):
                    p = (i + d[0], j + d[1], k + d[2])
                    if p[0] < a and p[1] < b and p[2] < c:
                        m.add("bonds", at(i, j, k), at(*p), f, step * math.sqrt(sum(v * v for v in d)), 4000.0 if f == 1 else k_spring)
    return m


def slab_1(types, shape=(6, 6), step=0.47, k=1000.0, flat=None):
    """A flat plate of loose beads; position restraints hold it, or flat ones, or nothing (freeze groups)."""
    x = np.array([[i, j, 0.12 * ((i + j) % 2)] for i in range(shape[0]) for j in range(shape[1])], float) * step
    m = Molecule("SLAB_1", [(types[q % len(types)], 0.0, 72.0) for q in range(len(x))], x)
    for q in range(len(x)):
        if flat is not None:
            m.add("position_restraints", q + 1, 2, flat[q % len(flat)], (0.02, 0.25, -0.35)[q % 3], 500.0 + 10.0 * q)
        elif k:
            m.add("position_restraints", q + 1, 1, k, 0.5 * k + 7.0 * q, 2.0 * k * (q % 3 > 0))
    return m


def one(name, kind, charge=0.0, mass=72.0):
    return Molecule(name, [(kind, charge, mass)], np.zeros((1, 3)))


BOXES = {"cube": np.eye(3), "dodecahedron": np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, math.sqrt(0.5)]]), "octahedron": np.array([[1, 0, 0], [1 / 3, math.sqrt(8) / 3, 0], [-1 / 3, math.sqrt(2) / 3, math.sqrt(6) / 3]]),
         "prism": np.array([[1, 0, 0], [0.5, math.sqrt(0.75), 0], [0, 0, 1]]), "skew": np.array([[1, 0, 0], [-0.31, 0.93, 0], [0.27, -0.38, 0.96]])}


class System:
    """types: list of (sigma, epsilon, mass). parts: (molecule, how many). fill: name of the bead that fills the rest. mdp: settings on top of BASE."""
    BASE = {"integrator": "md", "dt": 0.02, "nsteps": 0, "cutoff-scheme": "Verlet", "nstlist": 20, "verlet-buffer-tolerance": 0.005, "rvdw": 1.1, "rcoulomb": 1.1, "vdw-modifier": "Potential-shift",
            "coulombtype": "Reaction-Field", "epsilon-r": 15, "epsilon-rf": 0, "nstxout": 1, "nstvout": 1, "nstfout": 1, "nstenergy": 1, "nstcalcenergy": 1, "nstlog": 0, "tcoupl": "v-rescale", "tc-grps": "System",
            "tau-t": 1.0, "ref-t": 300, "nsttcouple": 10, "pcoupl": "no", "gen-vel": "yes", "gen-temp": 300, "gen-seed": 1379, "ld-seed": 2468, "constraint-algorithm": "lincs", "lincs-order": 8, "lincs-iter": 2, "table-extension": 2}

    def __init__(self, name, box, parts, types, fill="T0", mdp=None, seed=7, density=8.2, matrix="mixed", groups=None, gen_pairs="no", fudge=(0.6, 0.75), ions=0, comb=2, charges=(), plumed=None, start=None, where=None, keep_types=False, late=None, fold=None, swell=1.0, expect=None, shape=None, refs=None, env="", boxv=None, between=None):
        self.name, self.parts, self.types, self.mdp, self.matrix, self.gen_pairs, self.fudge, self.comb = name, list(parts), types, {**self.BASE, **(mdp or {})}, matrix, gen_pairs, fudge, comb
        self.rng, self.H, self.groups = np.random.default_rng(seed), np.asarray(box, float), dict(groups or {})
        self.hollow, self.keep_types = where is not None, keep_types                             # keep_types: grompp leaves equal bead types apart (-norenum)
        texts = {}
        if any(texts.setdefault(m.name, m.text(comb)) != m.text(comb) for m, _ in self.parts):
            raise ValueError(f"{name}: two different molecules have the same name")
        self.late, self.fold, self.swell = late or {}, fold, swell                               # settings that come after the system has settled; molecule to fold up for grompp; factor by which the settled box is blown up
        self.shape = shape                                                                       # function (spans, x, v) that changes positions and velocities of the settled system
        self.env = env                                                                           # switches for the engine, in all runs of this system: "GMX5X_SEARCH=10"
        self.between = between                                                                   # function (spans, x, box) that gives the lines of [ intermolecular_interactions ]: section -> [(atoms and parameters), ...]
        self.boxv = boxv                                                                         # nm/ps, how fast the edges are changing in the input, as after grompp -t -e
        self.refs = refs                                                                         # function (spans, x, box) that gives the references of the restraints, if they aren't the start
        self.expect = expect                                                                     # "loud": may stop with a word about it, but nothing it writes may be wrong (suite.py)
        self.plumed, self.start = plumed, start or {}                                            # function of the spans that gives the script; files that PLUMED finds at the start
        self.H = np.diag(self.H) if self.H.ndim == 1 else self.H
        self._place(fill, density, ions, list(charges), where or (lambda f: np.ones(len(f), bool)))

    def _place(self, fill, density, ions, charges, where):
        """Molecules first, then beads on a lattice wherever there is room. where: function of positions as fractions of the box, true where matter is; the rest stays empty."""
        H, rng = self.H, self.rng
        L = H if np.abs(H - np.diag(np.diag(H))).max() else np.diag(H)
        big = np.zeros((0, 3))
        for m, k in self.parts:                                                                  # each molecule wherever it fits, the parts in the order given
            for copy in range(k):
                for _ in range(20000):
                    turn = rotation(rng) if len(m.x) < 200 and not m.name.startswith(("SLAB_", "LOOP_")) else np.eye(3)      # LOOP: goes through the whole box
                    middle = rng.random(3) if len(big) or not where(np.full((1, 3), 0.5))[0] else np.full(3, 0.5)
                    if not where(middle[None])[0]:
                        continue
                    y = (m.x - m.x.mean(0)) @ turn.T + middle @ H
                    if not len(big) or min((near(y[a : a + 64, None] - big[None], L) ** 2).sum(2).min() for a in range(0, len(y), 64)) > 0.42 ** 2:
                        break
                else:
                    raise SystemExit(f"{self.name}: no room for {m.name} number {copy + 1} of {k}")
                big = np.concatenate([big, y])
        size = np.linalg.norm(H, axis=1)
        s = (np.prod(size) / (density * volume(H))) ** (1 / 3)
        n = np.maximum(1, np.rint(size / s)).astype(int)
        f = (np.array(np.unravel_index(np.arange(n.prod()), n)).T + 0.5) / n
        f = f[where(f)]
        free = f @ H + rng.normal(scale=0.01, size=(len(f), 3))
        if len(big):
            keep = np.ones(len(free), bool)
            for a in range(0, len(free), 500):
                d = near(free[a : a + 500, None] - big[None], L)
                keep[a : a + 500] = (d ** 2).sum(2).min(1) > 0.43 ** 2
            free = free[keep]
        fills = [fill] if isinstance(fill, str) else list(fill)
        free = free[rng.permutation(len(free))] if fills else free[:0]                           # fill=[]: the molecules alone, in an empty box
        if ions:
            charges = [(one("ION_1", fills[0], 1.0), ions[0]), (one("ION_2", fills[-1], -1.0), ions[1])]
        self.parts += charges                                                                    # single beads: they sit where the lattice is free
        left, kinds = len(free) - sum(k for _, k in charges), max(1, len(fills))
        share = [left // kinds + (k < left % kinds) for k in range(kinds)]
        self.parts += [(one(f"BEAD_{k + 1}" if kinds < 1000 else f"B{k}", t, 0.0, self.types[int(t[1:])][2]), share[k]) for k, t in enumerate(fills) if share[k]]
        self.x = np.concatenate([big, free])
        self.beads = np.concatenate([np.tile(np.array([q for _, q, _ in m.beads]), k) for m, k in self.parts])
        if len(self.beads) != len(self.x):
            raise SystemExit(f"{self.name}: {len(self.beads)} beads, {len(self.x)} positions")

    def topology(self):
        out, n = [f"[ defaults ]\n1 {self.comb} {self.gen_pairs} {self.fudge[0]} {self.fudge[1]}\n[ atomtypes ]"], len(self.types)
        lj = lambda s, e: c6_c12(s, e) if self.comb == 1 else (s, e)                              # noqa: E731
        out += [f"T{k} {m:.6g} 0.0 A {lj(s, e)[0]:.9g} {lj(s, e)[1]:.9g}" for k, (s, e, m) in enumerate(self.types)]
        if self.matrix == "free":                                                                # every pair of types has numbers of its own: no mixing rule gives them
            r = np.random.default_rng(99)
            out.append("[ nonbond_params ]")
            for i in range(n):
                a, b = r.uniform(0.40, 0.49, n - i), r.uniform(1.5, 5.2, n - i)
                out += [f"T{i} T{j} 1 {lj(a[j - i], b[j - i])[0]:.9g} {lj(a[j - i], b[j - i])[1]:.9g}" for j in range(i, n)]
        seen = set()
        for m, _ in self.parts:
            if m.name not in seen:
                seen.add(m.name)
                out.append(m.text(self.comb))
        out.append(f"[ system ]\n{self.name}\n[ molecules ]\n" + "\n".join(f"{m.name} {k}" for m, k in self.parts))
        if self.between:
            out.append("[ intermolecular_interactions ]")
            for section, lines in self.between(self.spans(), self.x, self.H).items():
                out.append(f"[ {section} ]\n" + "\n".join(" ".join(f"{v:.9g}" if isinstance(v, float) else str(v) for v in w) for w in lines))
        return "\n".join(out) + "\n"

    def spans(self):
        """Bead ranges of each part: name -> (first, last + 1, size of a molecule)."""
        at, out = 0, {}
        for m, k in self.parts:
            out[m.name] = (at, at + k * len(m.beads), len(m.beads))
            at += k * len(m.beads)
        return out

    def write(self, d):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / "topol.top").write_text(self.topology())
        self.names = [m.name for m, k in self.parts for _ in range(k) for _ in m.beads]
        write_gro(d / "conf.gro", self.x, self.H, self.names)
        shutil.copyfile(d / "conf.gro", d / "ref.gro")
        if self.keep_types:
            (d / "keep_types").touch()
        if self.expect:
            (d / "expect").write_text(self.expect + "\n")
        if self.env:
            (d / "env").write_text(self.env + "\n")
        (d / "grompp.mdp").write_text("".join(f"{k} = {' '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}\n" for k, v in self.mdp.items()))
        sp = self.spans()
        groups = {"System": np.arange(len(self.x)), **{k: np.arange(a, b) for k, (a, b, _) in sp.items()}, **{k: v(sp) if callable(v) else np.asarray(v) for k, v in self.groups.items()}}
        (d / "index.ndx").write_text("".join(f"[ {k} ]\n" + "\n".join(" ".join(map(str, v[i : i + 15] + 1)) for i in range(0, len(v), 15)) + "\n" for k, v in groups.items()))
        if self.plumed:
            (d / "plumed.dat").write_text(self.plumed(sp))
            shutil.copyfile(Path(__file__).resolve().parent / "data/model.ptc", d / "model.ptc")
            (d / "plumed_start").mkdir(exist_ok=True)
            for k, text in self.start.items():
                (d / "plumed_start" / k).write_text(text)
        return d


def write_gro(path, x, H, names, v=None):
    b = [H[0, 0], H[1, 1], H[2, 2], H[0, 1], H[0, 2], H[1, 0], H[1, 2], H[2, 0], H[2, 1]]
    with open(path, "w") as fh:
        fh.write(f"synthetic\n{len(x)}\n")
        for k, p in enumerate(x):
            fh.write(f"{(k + 1) % 100000:5d}{names[k][:5]:<5s}{'B':>5s}{(k + 1) % 100000:5d}" + "".join(f"{q:14.9f}" for q in p) + ("" if v is None else "".join(f"{q:14.10f}" for q in v[k])) + "\n")
        fh.write(" ".join(f"{q:.9f}" for q in (b if any(b[3:]) else b[:3])) + "\n")


def read_gro(lines, first=20):
    """Positions of a file that write_gro has written, or velocities (first = 62)."""
    return np.array([[float(w[first + 14 * k : first + 14 + 14 * k]) for k in range(3)] for w in lines[2 : 2 + int(lines[1])]])


def grompp(d, out, double, maxwarn=0, extra=()):
    """Run input by GROMACS. Returns what grompp said."""
    gmx = os.environ["GMX_D" if double else "GMX"]
    top = Path(gmx).resolve().parents[1] / "share/gromacs"
    env = {**os.environ, "GMX_MAXBACKUP": "-1", "OMP_NUM_THREADS": "1", **({"GMXDATA": str(top), "GMXLIB": str(top / "top")} if top.exists() else {})}
    r = subprocess.run([gmx, "-quiet", "grompp", "-f", "grompp.mdp", "-c", "conf.gro", "-r", "ref.gro", "-p", "topol.top", "-n", "index.ndx", "-o", str(Path(out).resolve()), "-po", "mdout.mdp",
                        "-maxwarn", str(maxwarn), *(["-norenum"] if (Path(d) / "keep_types").exists() else []), *extra], cwd=d, env=env, capture_output=True, text=True, timeout=600)
    if r.returncode:
        raise SystemExit(f"{d}: grompp: {r.stderr[-1800:]}")
    return r.stderr


class Stay:
    """Keeps the centres of pulled groups where they were while a system settles; grompp refuses groups farther apart than 0.49 of the box."""

    def __init__(self, S, x, L):
        self.m, self.groups = S["mass"], []
        for g in S["tpr"].ir.pull.groups if S["tpr"].ir.pull is not None else ():
            if 0 < len(g.atoms) < 200 and self.m[g.atoms].sum() > 0:
                self.groups.append((g.atoms, self.centre(g.atoms, x, L, x[g.atoms[0]]) @ np.linalg.inv(rows(L))))

    def centre(self, ix, x, L, ref):
        w = self.m[ix] / self.m[ix].sum()
        return ref + (w[:, None] * near(x[ix] - ref, L)).sum(0)

    def forces(self, s, x, L, F):
        V = 0.0
        for ix, at in self.groups:
            at = at @ rows(L)
            d = near(self.centre(ix, x, L, at) - at, L)
            F[ix] -= 1000.0 * (self.m[ix] / self.m[ix].sum())[:, None] * d
            V += 500.0 * float((d * d).sum())
        return "pull", V, np.zeros((3, 3))


def relax(d, names, seconds=60.0, seed=3, hollow=False, fixed=False):
    """Lets the beads of d/conf.gro settle: downhill first, then dynamics at constant volume, then with Berendsen's coupling (not if hollow: a box with empty space would shrink; fixed: nor if beads heavier than 1e6 stay where they are), in the
    judge's own step. Rewrites conf.gro, with velocities; ref.gro, the references of the restraints, keeps the old positions, stretched with the box. Returns a line of text."""
    grompp(d, d / "relax.tpr", True, 20)
    lines = (d / "ref.gro").read_text().split("\n")
    ref = np.array([[float(w[20 + 14 * k : 34 + 14 * k]) for k in range(3)] for w in lines[2 : 2 + len(names)]])
    S = fo.prepare(tpr.flatten(tpr.read(d / "relax.tpr")))
    r, rng, x0, H0 = S["tpr"].ir, np.random.default_rng(seed), S["x"].astype(float), np.array(rows(S["box"]), float)
    r.etc, r.nsttcouple, r.tau_t = 1, 1, np.full(len(r.nrdf), 0.1)
    r.ref_t = np.where(np.asarray(r.ref_t) > 0, r.ref_t, 300.0)                          # an input without a thermostat has none
    if r.epc == 0:
        r.epct, r.compress, r.ref_p = 0, 3e-4 * np.eye(3), np.eye(3)
    r.epc, r.nstpcouple, r.tau_p, r.comm_mode, r.nstcomm = 1, 5, 1.0, 0 if not r.freeze.any() else 2, 10
    q = step.Stepper(S, fo.run_params(S["tpr"], float, "input"), extras=[Stay(S, x0, S["box"])])
    if fixed:
        q.free = q.free & (q.m < 1e6)[:, None]
        q.frozen, hollow = True, True
    x, L, h = S["sites"].place(q.prepare(x0, np.zeros_like(x0), S["box"], converged=True)[0], S["box"]), np.array(S["box"], float), 0.01
    f = q.forces(0, x, L)
    for _ in range(400):
        F = (f["near"] + f["mesh"]) * q.free * q.has[:, None]
        y = S["sites"].place(q.constrain(x, x + h * F / np.linalg.norm(F, axis=1).max(), L)[0], L)
        g = q.forces(0, y, L)
        if sum(g["E"].values()) < sum(f["E"].values()):
            x, f, h = y, g, min(1.2 * h, 0.05)
        else:
            h *= 0.3
        if h < 1e-6:
            break
    v = rng.normal(size=x.shape) * np.sqrt(np.where(q.has, fo.BOLTZ * 300.0 / np.maximum(q.m, 1e-30), 0.0))[:, None]
    x, v = q.prepare(x, v * q.free, L, converged=True)
    ek, s, t0, dt = None, 0, time.time(), q.dt
    for part, q.dt, n in ((0, 0.1 * dt, 200), (1, 0.4 * dt, 500), (2, dt, 1500)):
        ek, q.epc = None, "berendsen" if part == 2 and not hollow else "no"
        for _ in range(n):
            o = q.advance(s, x, v, L, ek, energies=False)
            x, v, L, ek, s = o["x"], o["v"], o["L"], o["ek"], s + 1
            q.heard = np.clip(o["p"], -50.0, 50.0) if "p" in o else q.heard                  # at most 0.05 % per coupling: LINCS can't pull a long chain back from more, its virial would blow up the box
            if part == 2 and time.time() - t0 > seconds:
                break
    H = np.array(rows(L), float)
    write_gro(d / "ref.gro", ref @ np.linalg.inv(H0) @ H, H, names)
    (d / "relax.tpr").unlink()
    q.heard, q.epc = None, "no"
    for _ in range(10):                                                                  # a frame right after a change of the box has stretched constraints
        o = q.advance(s, x, v, L, ek, energies=False)
        x, v, ek, s = o["x"], o["v"], o["ek"], s + 1
    write_gro(d / "conf.gro", x, H, names, v)
    o = q.advance(s, x, v, L, ek)
    return f"{S['n']} beads, {s} steps in {time.time() - t0:.0f} s, T {2 * o['ekin'] / (r.nrdf.sum() * fo.BOLTZ):.1f} K, p {np.trace(o['p']) / 3:.1f} bar, density {S['n'] / volume(L):.2f}, box {np.round(H[np.tril_indices(3)], 2)}"


def build(name, out, old=None, seconds=60.0):
    """Everything for one system of the catalogue. old: a folder with settled positions of the same system."""
    from catalog import CATALOG
    a, d = CATALOG[name](), Path(out) / name
    a.write(d)
    settled = old is not None and (Path(old) / name / "double.tpr").exists()
    for k in ("conf.gro", "ref.gro") if settled else ():
        text = (Path(old) / name / k).read_text()
        if len(text.split("\n", 2)[2].split("\n")) != len(a.names) + 2:
            raise SystemExit(f"{name}: {old} has another number of beads")
        (d / k).write_text(text)
    text = relax(d, a.names, 8.0 if settled else seconds, hollow=a.hollow, fixed=a.shape is not None)
    a.mdp.update({**a.late, "gen-vel": "no"})
    (d / "grompp.mdp").write_text("".join(f"{k} = {' '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}\n" for k, v in a.mdp.items()))
    if a.swell != 1:                                                                         # an airy start: the molecules as they are, but farther apart
        w = (d / "conf.gro").read_text().split("\n")
        x, v = read_gro(w), read_gro(w, 62)
        for first, last, m in a.spans().values():
            for k in range(first, last, m):
                x[k : k + m] += (a.swell - 1) * x[k : k + m].mean(0)
        H = a.swell * np.diag([float(k) for k in w[len(x) + 2].split()[:3]])
        write_gro(d / "conf.gro", x, H, a.names, v)
        write_gro(d / "ref.gro", x, H, a.names)
    if a.shape:
        w = (d / "conf.gro").read_text().split("\n")
        x, v = read_gro(w), read_gro(w, 62)
        a.shape(a.spans(), x, v)
        write_gro(d / "conf.gro", x, np.diag([float(k) for k in w[len(x) + 2].split()[:3]]), a.names, v)
    true = (d / "conf.gro").read_text().split("\n")
    if a.refs:
        x = read_gro(true)
        H = np.diag([float(k) for k in true[len(x) + 2].split()[:3]])
        write_gro(d / "ref.gro", a.refs(a.spans(), x, H), H, a.names)
    if a.fold:                                                                               # grompp takes no mesh if excluded charges are farther apart than the cutoff, a run does
        first, last, m = a.spans()[a.fold]
        x = read_gro(true)
        y = x.copy()
        for k in range(first, last, m):
            y[k : k + m] = x[k] + 0.15 * (x[k : k + m] - x[k])
        write_gro(d / "conf.gro", y, np.diag([float(w) for w in true[len(x) + 2].split()[:3]]), a.names)
    for out, double in (("double.tpr", True), *((("run.tpr", False),) if os.environ.get("GMX") else ())):
        grompp(d, d / out, double, 20)
        if a.fold:                                                                           # so it gets these molecules folded up, and the run input their true positions
            tpr.edit(d / out, d / out, x=x, v=read_gro(true, 62))
        if a.boxv:
            tpr.edit(d / out, d / out, {"boxv": np.diag(a.boxv)})
    (d / "conf.gro").write_text("\n".join(true))
    return f"{name}: {text}"


def copies(source, out, n):
    """A settled system repeated n[0] x n[1] x n[2] times. Its molecules are whole in conf.gro, so copies only need shifts."""
    source, d = Path(source), Path(out) / f"{Path(source).name}_{'x'.join(map(str, n))}"
    d.mkdir(parents=True, exist_ok=True)
    k = np.array([(a, b, c) for a in range(n[0]) for b in range(n[1]) for c in range(n[2])], float)
    for name in ("conf.gro", "ref.gro"):
        lines = (source / name).read_text().split("\n")
        m = int(lines[1])
        x = np.array([[float(w[20 + 14 * j : 34 + 14 * j]) for j in range(3)] for w in lines[2 : 2 + m]])
        b = [float(w) for w in lines[2 + m].split()] + [0.0] * 6
        H = np.array([[b[0], 0, 0], [b[5], b[1], 0], [b[7], b[8], b[2]]])
        with open(d / name, "w") as fh:
            fh.write(f"copies\n{m * len(k)}\n")
            for s in k @ H:
                fh.write("".join(f"{w[:20]}{p[0]:14.9f}{p[1]:14.9f}{p[2]:14.9f}{w[62:]}\n" for w, p in zip(lines[2 : 2 + m], x + s)))
            H = H * np.array(n)[:, None]
            fh.write(" ".join(f"{q:.9f}" for q in ([H[0, 0], H[1, 1], H[2, 2], 0, 0, H[1, 0], 0, H[2, 0], H[2, 1]] if np.abs(np.tril(H, -1)).max() else np.diag(H))) + "\n")
    head, molecules = (source / "topol.top").read_text().split("[ molecules ]\n")
    (d / "topol.top").write_text(head + "[ molecules ]\n" + molecules * len(k))
    with open(d / "index.ndx", "w") as fh:
        for part in (source / "index.ndx").read_text().split("[ ")[1:]:
            title, numbers = part.split(" ]\n")
            i = (np.array(numbers.split(), int) + m * np.arange(len(k))[:, None]).ravel()
            fh.write(f"[ {title} ]\n" + "\n".join(" ".join(map(str, i[j : j + 15])) for j in range(0, len(i), 15)) + "\n")
    if "pull = yes" in (source / "grompp.mdp").read_text() or (source / "plumed.dat").exists():
        raise SystemExit(f"{source}: pulling and PLUMED name single molecules, no copies")
    for k in ("grompp.mdp", "keep_types"):
        if (source / k).exists():
            shutil.copyfile(source / k, d / k)
    grompp(d, d / "run.tpr", False, 20)
    return f"{d.name}: {m * len(k)} beads"


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        raise SystemExit(__doc__)
    from catalog import CATALOG as ALL
    more = [k[5:].rsplit(":", 1) for k in sys.argv[2:] if k.startswith("copy=")]
    for k, n in more:
        print(copies(k, sys.argv[1], [int(q) for q in n.split("x")]), flush=True)
    if more:
        sys.exit(0)
    old = next((k[5:] for k in sys.argv[2:] if k.startswith("from=")), None)
    for k in [k for k in sys.argv[2:] if not k.startswith("from=")] or ALL:
        print(build(k, sys.argv[1], old), flush=True)
