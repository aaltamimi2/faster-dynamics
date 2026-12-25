#!/usr/bin/env python3
"""Test boxes for CG-V79: invented molecules in the style of Martini 3, for whole workflows, drift, parity and timing.

    archetypes.py list
    archetypes.py build OUT [NAME ...]      start structure, topology, grompp and energy minimization on the CPU (2 threads, no dynamics)

Environment: MARTINI_ITP = the public parameter file martini_v3.0.0.itp, FLUID = a run input with an equilibrated box of solvent, GMX = gmx.

Every box starts as a piece of the equilibrated solvent. Flexible molecules take the places of solvent beads next to each other, so they start without
contacts and at the right density. Rigid ones and layers are set in, and the solvent makes room. The result is the same on every run.
"""
import itertools
import json
import math
import os
import pathlib
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from boxes import GRID, MDP, PME, SEMI, Box, Kind, gmx, grompp, read, write  # noqa: E402

LENGTH = {"RR": 0.47, "RS": 0.42, "RT": 0.38, "SS": 0.38, "ST": 0.34, "TT": 0.31}
CBT = "11 1.0 2.0 1.5 -1.0 0.5 0.3"


def size(bead):
    return bead[0] if bead[0] in "ST" and len(bead) > 1 and bead[1].isalpha() else "R"


class Parameters:
    """Masses and LJ parameters from the public file, which lists sigma and epsilon for every pair of types."""

    def __init__(self, path):
        self.path, self.mass = path, {}
        for line in open(path):
            word = line.split(";")[0].split()
            if word[:1] == ["["]:
                part = word[1]
            elif word and part == "atomtypes":
                self.mass[word[0]] = float(word[1])
            elif word and part == "nonbond_params":
                break

    def table(self, types):
        at, c = {t: i for i, t in enumerate(types)}, np.zeros((2, len(types), len(types)))
        for line in open(self.path):
            word = line.split()
            if len(word) > 4 and word[0] in at and word[1] in at and word[2] == "1":
                i, j, s6, e = at[word[0]], at[word[1]], float(word[3]) ** 6, float(word[4])
                c[0, i, j] = c[0, j, i] = 4 * e * s6
                c[1, i, j] = c[1, j, i] = 4 * e * s6 * s6
        if (c[1] == 0).any():
            sys.exit("a pair of types has no parameters")
        return c


class Cell:
    """A periodic cell of any shape. The rows of h are its vectors."""

    def __init__(self, h):
        self.h = np.round(np.array(h, float) / GRID) * GRID
        self.inv = np.linalg.inv(self.h)
        self.width = 1 / np.linalg.norm(self.inv, axis=0)

    def fraction(self, x):
        f = x @ self.inv
        return f - np.floor(f)

    def images(self, x, rim):
        """The points inside the cell with their images up to rim outside, and the number of the point behind each."""
        f, r, out, of = self.fraction(x), rim / self.width, [], []
        for s in itertools.product((-1, 0, 1), repeat=3):
            ok = ((f + s > -r) & (f + s < 1 + r)).all(1)
            out.append(f[ok] + s)
            of.append(np.flatnonzero(ok))
        return np.concatenate(out) @ self.h, np.concatenate(of)


class Neighbors:
    """Finds the points near a place, over the periodic images."""

    def __init__(self, cell, x):
        self.cell = cell
        self.x, self.of = cell.images(x, 1.0)
        self.tree = cKDTree(self.x)

    def __call__(self, p, r):
        q = self.cell.fraction(p) @ self.cell.h
        i = self.tree.query_ball_point(q, r)
        return self.of[i], self.x[i] + (p - q)


class Crowd:
    """The solute beads that are already placed: does a new one come too close?"""

    def __init__(self, cell, reach=0.6):
        self.cell, self.at = cell, {}
        self.n = np.maximum(1, (cell.width / reach).astype(int))
        self.around = [np.array(s) for s in itertools.product((-1, 0, 1), repeat=3)]

    def add(self, x):
        for f in self.cell.fraction(x):
            self.at.setdefault(tuple((f * self.n).astype(int) % self.n), []).append(f)

    def clash(self, x, gap):
        for f in self.cell.fraction(x):
            c = (f * self.n).astype(int)
            close = [q for s in self.around for q in self.at.get(tuple((c + s) % self.n), ())]
            if close:
                d = np.array(close) - f
                d = (d - np.round(d)) @ self.cell.h
                if (d * d).sum(1).min() < gap * gap:
                    return True
        return False


def solvent(cell):
    """Solvent for a cell, cut out of an equilibrated box. Where two beads meet across the cut, one goes."""
    x0, edge = FLUID
    corner = np.array(list(itertools.product((0, 1), repeat=3))) @ cell.h
    copies = itertools.product(*(range(math.floor(corner[:, d].min() / edge[d]), math.ceil(corner[:, d].max() / edge[d])) for d in range(3)))
    x = np.concatenate([x0 + np.array(s) * edge for s in copies])
    f = x @ cell.inv
    x = x[((f >= 0) & (f < 1)).all(1)]
    y, of = cell.images(x, 0.5)
    gone = set()
    for i, j in of[cKDTree(y).query_pairs(0.43, output_type="ndarray")]:
        if i not in gone and j not in gone and i != j:
            gone.add(int(i))
    return np.delete(x, sorted(gone), 0)


def turn(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Builder:
    """A box in the making."""

    def __init__(self, h, seed):
        self.cell, self.rng = Cell(h), np.random.default_rng(seed)
        self.water = solvent(self.cell)
        self.free = np.ones(len(self.water), bool)
        self.near, self.crowd, self.parts = Neighbors(self.cell, self.water), Crowd(self.cell), []

    def put(self, kind, x, gap=0.43):
        """A molecule at these places. Solvent closer than gap goes."""
        for p in x:
            self.free[self.near(p, gap)[0]] = False
        self.crowd.add(x)
        for k, places in self.parts:
            if k is kind:
                places.append(x)
                return
        self.parts.append([kind, [x]])

    def scatter(self, kind, count, shape, gap=0.42, inside=None):
        """Rigid copies of a shape at random places in random directions, away from everything that is placed."""
        for _ in range(count):
            for _ in range(20000):
                x = shape @ turn(self.rng) + self.rng.random(3) @ self.cell.h
                if (inside is None or inside(x)) and not self.crowd.clash(x, gap):
                    break
            else:
                sys.exit(f"no room for {kind.name}")
            self.put(kind, x)

    def path(self, parent, inside=None):
        """Places for a flexible molecule: each bead takes that of a free solvent bead next to its parent."""
        low, high = math.cos(math.radians(150)), math.cos(math.radians(80))
        open_ = self.free if inside is None else self.free & inside
        start = np.flatnonzero(open_)
        for _ in range(3000):
            who = [int(self.rng.choice(start))]
            x = [self.water[who[0]]]
            for p in parent[1:]:
                i, y = self.near(x[p], 0.62)
                step = y - x[p]
                d = np.linalg.norm(step, axis=1)
                ok = open_[i] & ~np.isin(i, who) & (d > 0.3)
                if parent[p] >= 0:
                    back = x[parent[p]] - x[p]
                    c = step @ back / np.maximum(d, 1e-9) / np.linalg.norm(back)
                    ok &= (c > low) & (c < high)
                if not ok.any():
                    break
                k = int(self.rng.choice(np.flatnonzero(ok)))
                who.append(int(i[k]))
                x.append(y[k])
            else:
                self.free[who] = False
                return np.array(x)
        sys.exit("no room for another chain")

    def thread(self, kind, count, inside=None):
        for _ in range(count):
            self.put(kind, self.path(kind.parent, inside), gap=0)

    def ions(self, plus=0, minus=0):
        """Salt in place of solvent beads, on top of what makes the box neutral."""
        q = round(sum(sum(a[2] for a in kind.beads) * len(places) for kind, places in self.parts))
        for kind, n in ((molecule("ION_P", "TQ5+"), plus + max(0, -q)), (molecule("ION_M", "TQ5-"), minus + max(0, q))):
            for i in self.rng.choice(np.flatnonzero(self.free), n, replace=False):
                self.free[i] = False
                self.put(kind, self.water[i][None], gap=0)

    def finish(self, keep_solvent=True):
        b = Box()
        parts = self.parts + ([[molecule("SOLV", "W"), [p[None] for p in self.water[self.free]]]] if keep_solvent else [])
        types = sorted({a[0] for kind, _ in parts for a in kind.beads})
        b.c6, b.c12 = FORCE.table(types)
        for kind, _ in parts:
            for a in kind.beads:
                a[0] = types.index(a[0]) if isinstance(a[0], str) else a[0]
        b.kinds, b.run = [k for k, _ in parts], [[i, len(places)] for i, (_, places) in enumerate(parts)]
        b.x = np.round(np.concatenate([p for _, places in parts for p in places]) / GRID) * GRID
        b.v, b.h, b.map = np.zeros_like(b.x), self.cell.h, np.arange(len(b.x))
        charge = sum(a[2] * count for k, count in b.run for a in b.kinds[k].beads)
        if abs(charge) > 1e-6:
            sys.exit(f"the box has a charge of {charge}")
        return b


# molecules

def molecule(name, beads):
    """beads = "SC1 SQ5+ vTC5": bead types, + or - for a charge of 1 e, v for a virtual site."""
    k = Kind(name)
    for word in beads.split():
        v, bead, q = re.match(r"(v?)([A-Z]\w*)([+-]*)$", word).groups()
        k.beads.append([bead, 0.0 if v else FORCE.mass[bead], q.count("+") - q.count("-"), bool(v)])
    return k


def tie(k, i, j, length, force=5000, function=1, section="bonds"):
    k.terms.append((section, (i, j), f"{function} {length:.6f}" + ("" if section == "constraints" else f" {force}")))
    k.excluded.add((min(i, j), max(i, j)))


def flexible(name, beads, parent, angle="10 120 25", torsions=(), pair_angle="2 110 15"):
    """A chain or a tree of beads. parent[i] = the bead that i hangs on."""
    k = molecule(name, beads)
    k.parent = parent
    turnings = itertools.cycle(torsions)
    for i, p in enumerate(parent):
        if p < 0:
            continue
        pair = "".join(sorted(size(k.beads[q][0]) for q in (i, p)))
        tie(k, p, i, LENGTH[pair])
        g = parent[p]
        if g >= 0:
            k.terms.append(("angles", (g, p, i), angle))
            if parent[g] >= 0 and torsions:
                k.terms.append(("dihedrals", (parent[g], g, p, i), next(turnings)))
        for j in range(p + 1, i):
            if parent[j] == p:
                k.terms.append(("angles", (j, p, i), pair_angle))
    return k


def chain(name, pattern, n, **more):
    return flexible(name, " ".join(itertools.islice(itertools.cycle(pattern.split()), n)), [i - 1 for i in range(n)], **more)


def rigid(k, beads, x, how="constraints", force=5000):
    """Fixes the distances between all these beads at those of the shape x."""
    for i, j in itertools.combinations(beads, 2):
        tie(k, i, j, float(np.linalg.norm(x[i] - x[j])), force, 1, how)


def exclude(k, beads):
    k.excluded |= {(min(i, j), max(i, j)) for i, j in itertools.combinations(beads, 2)}


def in_plane(x, site, a, b, c):
    """A virtual site in the plane of three beads: weights that give its place in the shape x."""
    u, w = x[b] - x[a], x[c] - x[a]
    s, t = np.linalg.lstsq(np.stack([u, w], 1), x[site] - x[a], rcond=None)[0]
    x[site] = x[a] + s * u + t * w
    return ("virtual_sites3", (site, a, b, c), f"1 {s:.9f} {t:.9f}")


def out_of_plane(x, site, a, b, c):
    u, w = x[b] - x[a], x[c] - x[a]
    s, t, r = np.linalg.solve(np.stack([u, w, np.cross(u, w)], 1), x[site] - x[a])
    return ("virtual_sites3", (site, a, b, c), f"4 {s:.9f} {t:.9f} {r:.9f}")


def amphiphile(name, head):
    """Two tails of four beads. z = 0 is the middle of a double layer."""
    k = molecule(name, f"{head} SN4a N4a C1 C4h C1 C1 C1 C4h C1 C1")
    x = np.array([[-0.10, 0, 2.70], [-0.15, 0, 2.32], [-0.20, 0, 1.90], [0.17, 0, 1.90]] + [[s, 0, 1.45 - 0.42 * i] for s in (-0.23, 0.23) for i in range(4)])
    for i, j, r, f in ((0, 1, 0.40, 7000), (1, 2, 0.42, 1350), (2, 3, 0.31, 2500), (2, 4, 0.47, 5000), (3, 8, 0.47, 3600), (4, 5, 0.47, 3800), (5, 6, 0.47, 3800), (6, 7, 0.47, 3800), (8, 9, 0.47, 3800), (9, 10, 0.47, 3800), (10, 11, 0.47, 3800)):
        tie(k, i, j, r, f)
    for i, j, l, t, f in ((1, 2, 3, 108, 21.5), (1, 2, 4, 139, 31), (2, 4, 5, 180, 35), (4, 5, 6, 120, 35), (5, 6, 7, 180, 35), (3, 8, 9, 180, 35), (8, 9, 10, 120, 35), (9, 10, 11, 180, 35)):
        k.terms.append(("angles", (i, j, l), f"2 {t} {f}"))
    return k, x


def plate(name):
    """A stiff plate: three heavy beads held by constraints, five virtual sites (one out of the plane) and a short tail."""
    k = molecule(name, "SC3 SC3 SC1 vSP1 vSC4 vSC3 vTC4 vTC2 C2 C2")
    x = np.array([[0.00, 0, 2.00], [0.22, 0, 1.10], [-0.25, 0, 1.15], [0.02, 0, 2.30], [0.20, 0, 1.70], [-0.22, 0, 1.65], [0.0, 0, 1.43], [0.05, 0.25, 1.55], [0.10, 0, 0.68], [0.10, 0, 0.23]])
    rigid(k, (0, 1, 2), x)
    for a in k.beads[:3]:
        a[1] = 130.0
    k.terms += [in_plane(x, s, 0, 1, 2) for s in (3, 4, 5, 6)] + [out_of_plane(x, 7, 0, 1, 2)]
    k.excluded |= {(i, j) for i, j in itertools.combinations(range(8), 2) if np.linalg.norm(x[i] - x[j]) < 1.0}      # the others are beyond the cutoff
    exclude(k, (1, 2, 6, 8))
    tie(k, 1, 8, 0.44, 5000)
    tie(k, 8, 9, 0.47, 3800)
    k.terms += [("angles", (0, 1, 8), "1 160 100"), ("angles", (2, 1, 8), "1 100 100"), ("angles", (1, 8, 9), "2 170 25")]
    return k, x


# the boxes. Each returns (box, changes to the settings, what it stands for)

def mix_1():
    """Sixty kinds of small molecules, over 70 bead types, some charged."""
    b = Builder(np.diag([16.0, 16.0, 16.0]), 101)
    pool = [s + t for t in "P1 P2 P3 P4 P5 P6 N1 N2 N3 N4 N5 N6 C1 C2 C3 C4 C5 C6 X1 X2 X3 X4".split() for s in ("", "S", "T")]
    b.rng.shuffle(pool)
    pool = itertools.cycle(pool)
    for i in range(60):
        n = 1 + i % 5
        beads = [next(pool) for _ in range(n)]
        if i % 10 == 3:
            beads[0] = ("Q1+", "SQ2-", "TQ3+", "Q4-", "SQ1+", "Q5-")[i // 10]
        parent = [-1] + [int(b.rng.integers(max(0, j - 2), j)) for j in range(1, n)]
        b.thread(flexible(f"MOL_{i + 1:02d}", " ".join(beads), parent, angle="2 130 25"), 25)
    b.ions()
    return b.finish(), {}, "mixture of 60 small molecules"


def poly_1():
    """Long chains with restricted bending and four kinds of dihedrals."""
    b = Builder(np.diag([15.0, 15.0, 15.0]), 102)
    b.thread(chain("CHAIN_A", "SP1 SN4a SP2 SN6", 120, torsions=("9 180 1.5 1", "3 1.0 0.8 -1.4 -0.4 0 0", "5 1.0 0.8 -0.5 0.2", CBT)), 50)
    return b.finish(), {}, "50 chains of 120 beads in solvent"


def branch_1():
    """Trees of four generations with charged ends, Urey-Bradley angles and improper dihedrals."""
    parent, last = [-1], [0]
    for _ in range(4):
        new = []
        for p in last:
            for _ in range(3 if p == 0 else 2):
                parent.append(p)
                parent.append(len(parent) - 1)
                new.append(len(parent) - 1)
        last = new
    beads = ["SN3a"] + ["SN2" if i % 2 else "SP2" for i in range(1, len(parent))]
    for i in last:
        beads[i] = "SQ4+"
    b = Builder(np.diag([15.0, 15.0, 15.0]), 103)
    b.thread(flexible("TREE_A", " ".join(beads), parent, angle="5 115 120 0.66 400", torsions=("4 0 1.0 2", "1 60 1.0 3"), pair_angle="1 115 40"), 36)
    b.ions(100, 100)
    return b.finish(), PME, "36 charged trees with counterions"


def cluster(b, n):
    """The n solvent beads around the center of the cell, in the order of a path through them."""
    centre = b.cell.h.sum(0) / 2
    d = np.linalg.norm(b.water - centre, axis=1)
    who = np.argsort(d)[:n]
    b.free[who] = False
    x = b.water[who]
    left, path = np.ones(n, bool), [0]
    left[0] = False
    for _ in range(n - 1):
        r = np.linalg.norm(x - x[path[-1]], axis=1)
        r[~left] = np.inf
        path.append(int(r.argmin()))
        left[path[-1]] = False
    x = x[path]
    return x, np.linalg.norm(x - centre, axis=1), centre


def net_1():
    """A folded chain of 1500 beads in a rhombic dodecahedron, held by elastic bonds. Most of them join a native pair, so that no excluded pair can leave the cutoff, which PME doesn't allow."""
    d = 16.0
    b = Builder([[d, 0, 0], [0, d, 0], [d / 2, d / 2, d / math.sqrt(2)]], 104)
    n = 1500
    x, r, _ = cluster(b, n)
    outside, rng = r > np.sort(r)[int(0.62 * n)], b.rng
    beads = [str(rng.choice(["P2", "P5", "SP4", "N6", "SP1"] if o else ["C2", "SC4", "C5", "SC2", "SN2"])) for o in outside]
    for i in rng.permutation(np.flatnonzero(outside))[:120]:
        beads[i] = str(rng.choice(["Q5-", "SQ4+", "Q5-", "SQ3+"]))
    k = molecule("NET_A", " ".join(beads))
    close = np.array(sorted(cKDTree(x).query_pairs(0.9)))
    length = np.linalg.norm(x[close[:, 0]] - x[close[:, 1]], axis=1)
    along = (close[:, 1] - close[:, 0] == 1) & (length < 0.7)
    native = (length > 0.48) & (length < 0.72) & (close[:, 1] - close[:, 0] > 3) & (rng.random(len(close)) < 0.6)
    chosen = along | native | (rng.random(len(close)) < 0.1)
    for (i, j), s, a in zip(close[chosen], length[chosen], along[chosen]):
        tie(k, int(i), int(j), s, 5000 if a and s < 0.6 else 1000, 1 if a else 6)
        if not a:
            k.excluded.discard((int(i), int(j)))                      # function 6 = an elastic bond that leaves the other forces on
    for m in np.flatnonzero(native):
        i, j, s6 = int(close[m, 0]), int(close[m, 1]), length[m] ** 6 / 2      # minimum of 6 kJ/mol at the present distance
        q = [k.beads[a][2] for a in (i, j)]
        k.terms.append(("pairs", (i, j), f"2 1.0 {q[0]} {q[1]} {24 * s6:.9e} {24 * s6 * s6:.9e}" if q[0] and q[1] else f"1 {24 * s6:.9e} {24 * s6 * s6:.9e}"))
        k.excluded.add((i, j))
    b.put(k, x)
    b.ions(150, 150)
    return b.finish(), PME, "one folded elastic network of 1500 beads"


def ring_1():
    """Six kinds of small stiff molecules with constraints and all kinds of virtual sites."""
    b, s3 = Builder(np.diag([14.0, 14.0, 14.0]), 105), math.sqrt(3)
    kinds = []
    tri = 0.29 * np.array([[0, 0, 0], [1, 0, 0], [0.5, s3 / 2, 0]])
    k = molecule("RING_A", "TC5 TC5 TC5")
    rigid(k, range(3), tri)
    kinds.append((k, tri, 300))
    x = np.concatenate([tri, 0.29 * np.array([[1.5, s3 / 2, 0]])])     # two triangles with a common edge
    k = molecule("RING_B", "TC5 TC5e TC5e TN2a")
    for i, j in ((0, 1), (0, 2), (1, 2), (1, 3), (2, 3)):
        tie(k, i, j, 0.29, section="constraints")
    exclude(k, range(4))
    k.terms.append(("dihedrals", (0, 1, 2, 3), "2 180 100"))
    kinds.append((k, x, 200))
    x = np.zeros((7, 3))
    x[:3] = [0.30, 0, 0], [-0.15, 0.15 * s3, 0], [-0.15, -0.15 * s3, 0]
    k = molecule("RING_C", "SC5 SC5 SC5 vTC3 vTN1 vTP1 vTC4")
    rigid(k, range(3), x)
    x[3], x[4], x[6] = x[:3].mean(0), x[0] - 0.32 * unit((x[1] + x[2]) / 2 - x[0]), 0.2 * x[0] + 0.4 * x[1] + 0.4 * x[2]
    k.terms += [("virtual_sitesn", (3,), "1 1 2 3"), ("virtual_sites3", (4, 0, 1, 2), "2 0.5 -0.32"), fad(x, 5, 1, 0, 2), ("virtual_sitesn", (6,), "3 1 0.2 2 0.4 3 0.4")]
    exclude(k, range(7))
    kinds.append((k, x, 200))
    x = np.array([[0, 0, 0], [0.55, 0, 0], [0.275, 0, 0], [0.90, 0, 0]])
    k = molecule("ROD_A", "SC4 SC4 vTC4 vTN3")
    tie(k, 0, 1, 0.55, section="constraints")
    k.terms += [("virtual_sites2", (2, 0, 1), "1 0.5"), ("virtual_sites2", (3, 0, 1), "2 0.90")]
    exclude(k, range(4))
    kinds.append((k, x, 200))
    t = 0.36 / math.sqrt(8)
    x = t * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [0, 0, 0]], float)
    k = molecule("TETRA_A", "SN5 SC2 SC2 SC2 vTP2")
    rigid(k, range(4), x, how="bonds")
    k.terms.append(("virtual_sites4", (4, 0, 1, 2, 3), "2 1.0 1.0 -0.30"))
    x[4] = x[0] - 0.30 * unit(np.cross(1.0 * (x[2] - x[0]) - (x[1] - x[0]), 1.0 * (x[3] - x[0]) - (x[1] - x[0])))
    exclude(k, range(5))
    kinds.append((k, x, 200))
    x = np.concatenate([tri, tri * [-1, 1, 1] - [0.34, 0, 0], [[0.62, 0, 0], [1.05, 0.1, 0]]])
    k = molecule("RING_D", "TC5 TC5 TC5 TN1 TC5 TC5 SC2 SC2")
    rigid(k, range(3), x)
    rigid(k, range(3, 6), x)
    tie(k, 0, 3, 0.34)
    tie(k, 1, 6, 0.34)
    tie(k, 6, 7, 0.40)
    # Function 10 where impropers depend on the angle: with function 1 it takes only 13 kT to make it straight, and there the impropers throw the beads apart.
    k.terms += [("angles", (2, 0, 3), "10 120 60"), ("angles", (0, 3, 5), "10 120 60"), ("dihedrals", (2, 0, 3, 5), "1 0 2.0 2"), ("angles", (2, 1, 6), "1 130 40"),
                ("angles", (1, 6, 7), "10 140 25"), ("dihedrals", (1, 0, 2, 3), "2 180 50"), ("dihedrals", (4, 3, 5, 0), "2 180 50")]
    exclude(k, (0, 1, 2, 3))
    exclude(k, (0, 3, 4, 5))
    exclude(k, (0, 1, 2, 6))
    kinds.append((k, x, 200))
    for k, x, count in kinds:
        b.scatter(k, count, x - x.mean(0))
    return b.finish(), {}, "six kinds of stiff rings and rods with virtual sites"


def unit(v):
    return v / np.linalg.norm(v)


def fad(x, site, a, b, c, angle=130.0, d=0.30):
    """Virtual site at a fixed angle and distance from bead a, in the plane of a, b, c."""
    u = unit(x[b] - x[a])
    w = x[c] - x[b]
    p = unit(w - (w @ u) * u)
    t = math.radians(angle)
    x[site] = x[a] + d * math.cos(t) * u + d * math.sin(t) * p
    return ("virtual_sites3", (site, a, b, c), f"3 {angle} {d}")


def nano_1():
    """A solid particle of 945 beads with 100 grafted chains and a flat-bottomed restraint on a central bead."""
    b = Builder(np.diag([15.5, 15.5, 15.5]), 106)
    n, grafts, m = 945, 100, 6
    x, r, centre = cluster(b, n)
    way = fibonacci(grafts)
    taken, roots = set(), []
    for w in way:                                                      # the outermost free bead in each direction
        order = np.argsort(-((x - centre) @ w))
        roots.append(next(int(i) for i in order if int(i) not in taken))
        taken.add(roots[-1])
    k = molecule("NANO_A", " ".join(["C5" if q < 2.4 else "SC5" for q in r] + ["C1", "C1", "C2", "SN4a", "SP2", "P4"] * grafts))
    for i, j in sorted(cKDTree(x).query_pairs(0.75)):
        tie(k, i, j, float(np.linalg.norm(x[i] - x[j])), 1000)
    tails = []
    for g, (w, root) in enumerate(zip(way, roots)):
        for q in range(m):
            here = n + g * m + q
            tails.append(x[root] + w * 0.45 * (q + 1))
            tie(k, root if q == 0 else here - 1, here, 0.45, 2500)
            if q > 1:
                k.terms.append(("angles", (here - 2, here - 1, here), "2 150 20"))
    k.terms.append(("position_restraints", (int(np.argmin(r)),), "2 1 0.5 500"))
    b.put(k, np.concatenate([x, np.array(tails)]))
    return b.finish(), {"refcoord-scaling": "com"}, "solid particle with grafted chains"


def fibonacci(n):
    z = 1 - (2 * np.arange(n) + 1) / n
    a = np.arange(n) * math.pi * (3 - math.sqrt(5))
    return np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)


def ion_1():
    """A liquid of ions only, with 17600 charged beads."""
    b = Builder(np.diag([18.4, 18.4, 18.4]), 107)
    b.free[:] = False
    cation = chain("CAT_A", "SQ2+ SC4 SC2 SC2", 4, angle="2 150 25")
    line = lambda n: np.array([[0.36 * i, 0.12 * (i % 2), 0] for i in range(n)])
    b.scatter(cation, 8800, line(4) - line(4).mean(0), 0.36)
    b.scatter(molecule("AN_A", "SQ1-"), 5800, np.zeros((1, 3)), 0.36)
    b.scatter(chain("AN_B", "SQ3- SX2", 2), 3000, line(2) - line(2).mean(0), 0.36)
    return b.finish(keep_solvent=False), PME, "ionic liquid"


def pely_1():
    """Chains with opposite charges and salt, in a long box."""
    b = Builder(np.diag([15.0, 15.0, 21.0]), 108)
    b.thread(chain("PELY_N", "SP2 SQ4-", 40), 50)
    b.thread(chain("PELY_P", "SN5 SQ3+", 40), 50)
    b.ions(400, 400)
    return b.finish(), PME, "chains of opposite charge with salt"


def gel_1():
    """A swollen network: chains with random crosslinks, one molecule of about 4000 beads, in a truncated octahedron."""
    d = 18.0
    b = Builder(d * np.array([[1, 0, 0], [1 / 3, math.sqrt(8) / 3, 0], [-1 / 3, math.sqrt(2) / 3, math.sqrt(6) / 3]]), 109)
    centre = b.cell.h.sum(0) / 2
    inside = np.linalg.norm(b.water - centre, axis=1) < 6.2
    m, chains, straight = 40, 96, []
    while len(straight) < chains:
        x = b.path([i - 1 for i in range(m)], inside)
        if np.linalg.norm(x - centre, axis=1).max() < 6.5:            # all in the same image
            straight.append(x)
    x = np.concatenate(straight)
    k = chain("GEL_A", "SN4a SP1 SN2 SP2", m)
    whole = molecule("GEL_A", " ".join(a[0] for _ in range(chains) for a in k.beads))
    for c in range(chains):
        whole.terms += [(s, tuple(q + c * m for q in beads), text) for s, beads, text in k.terms]
        whole.excluded |= {(i + c * m, j + c * m) for i, j in k.excluded}
    close = np.array(sorted(cKDTree(x).query_pairs(0.95)))
    close = close[close[:, 0] // m != close[:, 1] // m]
    close = close[np.argsort(np.linalg.norm(x[close[:, 0]] - x[close[:, 1]], axis=1) + 0.3 * b.rng.random(len(close)))]
    group, linked, links = list(range(chains)), set(), 0
    for i, j in close.tolist():
        g, h = group[i // m], group[j // m]
        if i in linked or j in linked or (g == h and links > 260):
            continue
        tie(whole, i, j, 0.45, 2500)
        linked |= {i, j}
        links += 1
        group = [g if q == h else q for q in group]
    if len(set(group)) > 1:
        sys.exit("the network has loose parts")
    b.put(whole, x, gap=0)
    return b.finish(), {}, "crosslinked network of 3840 beads"


def on_sheet(b, kind, shape, places, up, z):
    for p in places:
        a = b.rng.normal(0, 0.25)
        c, s = math.cos(a), math.sin(a)
        x = shape @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        b.put(kind, x * [1, 1 if up else -1, 1 if up else -1] + [p[0], p[1], z])


def slab_1():
    """A double layer of three kinds of molecules in a hexagonal cell, with counterions."""
    n, a, height = 20, 0.86, 11.0
    b = Builder([[n * a, 0, 0], [n * a / 2, n * a * math.sqrt(3) / 2, 0], [0, 0, height]], 110)
    middle = height / 2
    b.free &= np.abs(b.water[:, 2] - middle) > 2.0
    kinds = amphiphile("AMPH_A", "Q1+ Q5-"), amphiphile("AMPH_B", "P4 Q5-"), plate("PLATE_A")
    sites = np.array([[(i + 0.5) * a + (j + 0.5) * a / 2, (j + 0.5) * a * math.sqrt(3) / 2] for i in range(n) for j in range(n)])
    for (kind, shape), share in zip(kinds, (slice(0, 270), slice(270, 310), slice(310, 400))):
        for up in (True, False):
            order = np.random.default_rng(int(up)).permutation(len(sites))
            on_sheet(b, kind, shape, sites[order[share]], up, middle)
    b.ions(60, 60)
    return b.finish(), {**PME, **SEMI}, "layered slab in a hexagonal cell"


def ves_1():
    """A closed shell of 1420 molecules, 16 nm wide, with solvent inside and outside."""
    b = Builder(np.diag([20.5, 20.5, 20.5]), 111)
    centre, radius = b.cell.h.sum(0) / 2, 6.0
    b.free &= np.abs(np.linalg.norm(b.water - centre, axis=1) - radius) > 2.3
    kind, shape = amphiphile("AMPH_A", "Q1+ Q5-")
    for count, side in ((880, 1), (540, -1)):
        for w in fibonacci(count):
            u = unit(np.cross(w, b.rng.normal(size=3)))
            frame = np.stack([u, np.cross(w * side, u), w * side])
            b.put(kind, shape @ frame + centre + radius * w)
    return b.finish(), {}, "closed shell of two layers"


def film_1():
    """A restrained substrate, one long chain and amphiphiles that settle on both faces. Also the box for runs with PLUMED."""
    s, nx, ny = 0.5, 32, 36
    ly = ny * s * math.sqrt(3) / 2
    b = Builder(np.diag([nx * s, ly, 14.0]), 112)
    bead = molecule("SUB_A", "C2")
    bead.terms.append(("position_restraints", (0,), "1 1000 1000 1000"))
    height = s * math.sqrt(2 / 3)
    b.free &= np.abs(b.water[:, 2] - (6.0 + height)) > height + 0.42
    for layer in range(3):
        for j in range(ny):
            for i in range(nx):
                x = np.array([[(i + 0.5 * (j % 2)) * s, j * s * math.sqrt(3) / 2 + layer % 2 * s / math.sqrt(3), 6.0 + layer * height]])
                b.put(bead, x)
    clear = lambda x: (np.abs(x[:, 2] % 14.0 - 6.4) > 1.4).all()
    b.thread(chain("CHAIN_F", "SN4a SC3 SP1 SC2", 120), 1, np.abs(b.water[:, 2] - 9.5) < 1.9)       # just above the upper face
    line = lambda n: np.array([[0.40 * i, 0.1 * (i % 2), 0] for i in range(n)])
    for name, beads, count in (("SURF_A", "P5 C1 C1 C1", 220), ("SURF_B", "Q1+ C1 C1 C1 C1", 60), ("SURF_C", "SQ5- C1 C1 C1", 60)):
        n = len(beads.split())
        b.scatter(chain(name, beads, n, angle="2 160 30"), count, line(n) - line(n).mean(0), inside=clear)
    b.ions(80, 80)
    return b.finish(), {**PME, **SEMI, "refcoord-scaling": "all", "comm-mode": "None"}, "restrained substrate with a chain and amphiphiles"


def term_1():
    """Interactions that are rarely used: G96, FENE and restraint bonds, dihedral restraints, SETTLE, sites on one bead, sites built from sites, beads with 6 e."""
    b = Builder(np.diag([11.0, 11.0, 11.0]), 113)
    line = lambda name, beads: flexible(name, beads, [i - 1 for i in range(len(beads.split()))])
    g = line("G96_A", "SC2 SP1 SC2 SP1 SC2 SP1")
    g.terms = [("bonds", (i, i + 1), "2 0.42 14000") for i in range(5)] + [("angles", (i, i + 1, i + 2), "2 105 300") for i in range(4)]          # stiff, because a dihedral over a straight angle kicks its beads
    g.terms += [("dihedral_restraints", (0, 1, 2, 3), "1 70 20 40"), ("dihedral_restraints", (2, 3, 4, 5), "1 -70 20 40")]
    f = line("FENE_A", " ".join(["SC2"] * 8))
    f.terms, f.excluded = [("bonds", (i, i + 1), "7 0.80 300") for i in range(7)], set()               # neighbours repel each other by their Lennard-Jones potential
    r = chain("LINK_A", "SN4a SC2", 9, angle="10 120 25")
    r.terms += [("bonds", (i, i + 4), "10 0.5 1.1 1.5 800") for i in (0, 4)]
    for kind in (g, f, r):
        b.thread(kind, 40)
    x = 0.32 * np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0], [0, 0, 0], [0.75, math.sqrt(3) / 4, 0], [0.375, math.sqrt(3) / 8, 0]])
    s = molecule("SITE_A", "SC5 SC5 SC5 vTN1 vTC3 vTP1")
    rigid(s, range(3), x)
    s.terms += [("virtual_sites1", (3, 0), "1"), ("virtual_sites2", (4, 1, 2), "1 0.5"), ("virtual_sitesn", (5,), "1 5 1")]        # the last one hangs on the one before it
    exclude(s, range(6))
    t = molecule("TRI_A", "TC5 TC5 TC5")
    t.terms.append(("settles", (0,), "1 0.32 0.32"))
    exclude(t, range(3))
    for kind, shape, count in ((s, x, 60), (t, x[:3], 60), (molecule("CORE_A", "Q1++++++"), np.zeros((1, 3)), 8)):
        b.scatter(kind, count, shape - shape.mean(0))
    b.ions(10, 10)
    return b.finish(), {}, "rare kinds of bonds, restraints and sites"


def tiny_1(angle="10 140 25"):
    """The smallest kind of box in use, about 5.4 nm once it has its density: one aggregate of 16 charged rings with tails. Lists reach almost half the box, and the solvent is shared out unevenly."""
    b, tri = Builder(np.diag([6.0, 6.0, 6.0]), 114), 0.29 * np.array([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0]])
    x = np.concatenate([tri, tri * [-1, 1, 1] - [0.34, 0, 0], [[0.62, 0, 0], [1.05, 0.1, 0], [1.50, 0, 0], [1.95, 0.1, 0]]])
    k = molecule("HEAD_A", "TC5 TC5 TQ1+ TC5 TC5 TQ1+ SC2 C1 C1 C1")
    rigid(k, range(3), x)
    rigid(k, range(3, 6), x)
    for i, j, r, f in ((0, 3, 0.34, 5000), (1, 6, 0.34, 5000), (6, 7, 0.44, 5000), (7, 8, 0.47, 3800), (8, 9, 0.47, 3800)):
        tie(k, i, j, r, f)
    k.terms += [("angles", (2, 0, 3), "1 120 60"), ("angles", (0, 3, 5), "1 120 60"), ("dihedrals", (2, 0, 3, 5), "1 0 2.0 2"), ("angles", (2, 1, 6), "1 130 40"), ("angles", (1, 6, 7), angle),
                ("angles", (6, 7, 8), "2 180 25"), ("angles", (7, 8, 9), "2 180 25")]
    exclude(k, (0, 1, 2, 3))
    exclude(k, (0, 3, 4, 5))
    exclude(k, (0, 1, 2, 6))
    b.scatter(k, 16, x - x.mean(0))
    b.ions()
    return b.finish(), PME, "one aggregate of charged rings in a very small box"


def tiny_2():
    """The same box with a harmonic angle, so that V78 takes it, too: the engine may choose another loop for such an input."""
    return tiny_1("1 140 25")


BOXES = {f.__name__.upper(): f for f in (mix_1, poly_1, branch_1, net_1, ring_1, nano_1, ion_1, pely_1, gel_1, slab_1, ves_1, film_1, term_1, tiny_1, tiny_2)}
# equilibration with stock GROMACS: velocities, then density, then longer steps
SMALL = {"nstlog": 10000, "nstenergy": 1000, "nstxout-compressed": 0}
STAGES = {"nvt": {**SMALL, "dt": 0.002, "nsteps": 10000, "continuation": "no", "gen-vel": "yes", "gen-temp": 300, "gen-seed": 4711, "tau-t": 0.5, "pcoupl": "no"},
          "press": {**SMALL, "dt": 0.005, "nsteps": 40000, "tau-p": 4}, "relax": {**SMALL, "dt": 0.01, "nsteps": 50000},
          "run": {"nsteps": 500000, "nstlog": 50000, "nstenergy": 1000, "nstxout-compressed": 100000}}
EM = {"integrator": "steep", "nsteps": 1500, "emtol": 200, "emstep": 0.02, "tcoupl": "no", "pcoupl": "no", "continuation": "no", "nstcomm": 0, "comm-mode": "None"}


def settings(changes, more):
    mdp = {**MDP, **changes, **more}
    for gone, keys in (("tcoupl", ("tc-grps", "tau-t", "ref-t")), ("pcoupl", ("pcoupltype", "tau-p", "compressibility", "ref-p"))):
        if mdp[gone] == "no":
            for k in keys:
                mdp.pop(k, None)
    return mdp


def stage_files(folder, changes):
    for stage, more in STAGES.items():
        (folder / f"{stage}.mdp").write_text("".join(f"{k} = {v}\n" for k, v in settings(changes, more).items()))


def build(out, name):
    folder = pathlib.Path(out) / name
    folder.mkdir(parents=True, exist_ok=True)
    b, changes, text = BOXES[name]()
    stem = folder / "start"
    write(b, stem, settings(changes, EM))
    grompp(stem, *(("-r", f"{stem}.g96") if "refcoord-scaling" in changes else ()))
    gmx("mdrun", "-s", f"{stem}.tpr", "-deffnm", folder / "em", "-c", folder / "em.g96", "-ntmpi", 1, "-ntomp", 2, "-nb", "cpu", "-pin", "off")
    stage_files(folder, changes)
    log = (folder / "em.log").read_text()
    force, energy = re.search(r"Maximum force\s+=\s+(\S+)", log).group(1), re.search(r"Potential Energy\s+=\s+(\S+)", log).group(1)
    json.dump({"name": name, "text": text, "beads": b.n, "types": len(b.c6), "changes": changes, "run": b.run, "kinds": [{"name": k.name, "beads": k.beads, "terms": k.terms, "excluded": sorted(k.excluded)} for k in b.kinds]},
              open(folder / "box.json", "w"))
    print(f"{name:9s}{b.n:7d} beads {len(b.c6):3d} types {len(b.kinds):3d} kinds  largest {max(len(k.beads) for k in b.kinds):5d}  max force {float(force):8.0f}  energy per bead {float(energy) / b.n:7.2f}  {text}", flush=True)


def main():
    if sys.argv[1:2] == ["list"]:
        for name, f in BOXES.items():
            print(f"{name:9s} {f.__doc__}")
        return
    global FORCE, FLUID
    FORCE = Parameters(os.environ["MARTINI_ITP"])
    source = read(os.environ["FLUID"])                                   # its few solutes simply become solvent beads
    FLUID = source.x, np.diag(source.h)
    for name in sys.argv[3:] or BOXES:
        build(sys.argv[2], name)


if __name__ == "__main__":
    main()
