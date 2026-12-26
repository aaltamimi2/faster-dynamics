#!/usr/bin/env python3
"""CG-V79, KIRA's parts in the universal loop against stock GROMACS: random networks with every bonded term, [ pairs ], restraints, virtual sites, constraints and pulling.

  kira_v79_stock_parity.py PROGRAM OUT [CASE ...]

PROGRAM, OUT, GMX_D and GMX_NEW as in orion_v79_stock_parity.py, which does the comparison; PROGRAM has to be built with -DREAL_TERMS -DREAL_UPDATE.
REUSE=1   stock's results are in OUT from an earlier run, only PROGRAM runs (for planted errors)
REUSE=2   ours are there, too, made on another computer from the same md.tpr (us.trr, us.edr, and the program's words in ours.txt): only the comparison
Each case runs twice, the second time with threads in random order (on the CPU; a card has its own order): both have to give the same bits.
Start structures come from stock: a run of 0 steps puts constraints and sites right, the run that is compared starts from its .trr with continuation = yes.
"""
import itertools, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import orion_v79_stock_parity as o

BONDS, ANGLES, DIHEDRALS = (1, 2, 6, 7, 10), (1, 2, 5, 10), (1, 9, 3, 5, 4, 2, 11)
SEMI, STILL = o.SEMI, {"pcoupl": "no"}
SECOND = {"nsteps": "4", **{k: "2" for k in ("nstxout", "nstvout", "nstfout", "nstcalcenergy", "nstenergy", "nstlog")}}  # steps 1 and 3 have a virial, but no energies and no output. In coupled-energies they have energies, too: sites ride in the update then, bonded terms don't
TERMS, SITES = {"terms", "pairs"}, {"sites", "bonds"}
HALVES = {"tc-grps": "WARM COOL", "tau-t": "0.5 0.2", "ref-t": "300 300", "comm-grps": "WARM COOL"}  # random halves, so constraints and sites connect beads of both
PUSHED = {"lincs-order": "8", "lincs-iter": "2", "pcoupl": "Berendsen", "tau-p": "0.5", "nstpcouple": "1", "nsttcouple": "1"}
PULL = {"pull": "yes", "pull-ngroups": "7", "pull-cylinder-r": "1.2", "pull-nstxout": "0", "pull-nstfout": "0"}
COORDS = [  # type, geometry, groups, vector, dimensions, start, rate, force constant
    ("umbrella", "distance", "1 2", None, "Y Y Y", 1.1, 0.01, 800), ("constant-force", "direction", "3 4", "1 2 -1", None, 0, 0, 90), ("flat-bottom", "distance", "2 5", None, "N Y Y", 0.4, 0, 500),
    ("umbrella", "cylinder", "7 6", "0 0 1", None, 0.6, -0.01, 900), ("umbrella", "angle", "1 2 3 4", None, None, 70, 0.1, 60), ("umbrella", "dihedral", "1 2 3 4 5 6", None, None, 40, 0, 45),
    ("umbrella", "angle-axis", "1 6", "0.3 1 0", None, 55, 0, 70), ("flat-bottom-high", "direction", "4 6", "0 1 1", None, 1.5, 0, 700), ("umbrella", "distance", "0 3", None, "Y N Y", 0.3, 0, 400),
    ("umbrella", "distance", "7 5", None, "N N Y", 0.4, 0, 350)]  # the layer of the cylinder as a whole, too
PERIODIC = ("umbrella", "direction-periodic", "2 6", "1 0 0", None, 0.8, 0.02, 600)
FEW = [*COORDS[:3], *COORDS[7:9]]  # forces that can ride in the update: no angle, no cylinder, and no bead in two of the groups. Steps 1 and 3 have no output, see SECOND
ORIGIN = np.array([0.3, 0.4, 0.2])  # of the absolute reference
MOVED = np.array([3.0, 2.875, 2.5])  # "moved": the molecule isn't around the corner of the box, so images that are taken around a wrong place show in the centres
# The molecule is a ball around a corner of the box, so it crosses every face but doesn't reach its own images; stock refuses that. Hence larger boxes than ORION's.
BOXES = {"cube": ((5.5, 5.5, 5.5), (0, 0, 0)), "brick": ((5.375, 5.75, 6.0), (0, 0, 0)), "skewed": ((6.25, 6.5, 5.75), (0.3125, -0.375, 0.25)),
         "octahedron": ((6.875, 6.484375, 5.609375), (1 / 3, -1 / 3, 0.5)), "dodecahedron": ((7.125, 7.125, 5.03125), (0, 0.5, 0.5))}
CASES = {  # name: (box, charged, features, changes of the settings, stock)
    "terms": ("cube", True, TERMS, {}), "terms-skewed": ("skewed", True, TERMS, SEMI), "terms-octahedron": ("octahedron", True, TERMS, {"pcoupl": "Berendsen"}),
    "posres-no": ("cube", True, {"restraints"}, {"refcoord-scaling": "no", "comm-mode": "none"}), "posres-com": ("skewed", True, {"restraints"}, {"refcoord-scaling": "com", "comm-mode": "none", **SEMI}),
    "posres-all": ("dodecahedron", True, {"restraints"}, {"refcoord-scaling": "all", "comm-mode": "none", "pcoupl": "Berendsen"}),
    "sites": ("cube", True, SITES, STILL), "sites-skewed": ("skewed", True, SITES, STILL), "sites-box": ("brick", True, SITES, {"pcoupl": "Berendsen", "tau-p": "0.5"}, o.NEW),
    "rings": ("cube", True, {"rings", "bonds"}, {}), "rings-2-1": ("brick", True, {"rings"}, {"lincs-order": "2", **STILL}), "rings-8-2": ("skewed", True, {"rings", "bonds"}, {"lincs-order": "8", "lincs-iter": "2", **SEMI, **HALVES}),
    "rings-12-4": ("octahedron", True, {"rings", "bonds"}, {"lincs-order": "12", "lincs-iter": "4", "pcoupl": "Berendsen"}),
    "rings-rahman": ("skewed", True, {"rings", "sites"}, {**o.RAHMAN, "pcoupltype": "semiisotropic", "compressibility": "3e-3 2e-3", "ref-p": "100 50", **HALVES, "ref-t": "300 310"}, o.NEW),
    "network": ("cube", True, {"network"}, HALVES), "network-2-1": ("cube", True, {"network"}, {"lincs-order": "2", **STILL}),
    "network-8-2": ("octahedron", True, {"network"}, {"lincs-order": "8", "lincs-iter": "2", "pcoupl": "Berendsen"}),
    "frozen-rings": ("cube", True, {"rings", "bonds", "frozen"}, {"freezegrps": "HELD_1 HELD_2 HELD_3", "freezedim": "Y Y Y N Y N Y N Y", "comm-mode": "none", **STILL}),
    "frozen-network": ("cube", True, {"network", "frozen"}, {"freezegrps": "HELD_1 HELD_2 HELD_3", "freezedim": "Y Y Y N Y N Y N Y", "comm-mode": "none", **STILL}),
    "pull": ("cube", True, {"pull", "bonds"}, {}), "pull-skewed": ("skewed", True, {"pull", "bonds", "moved"}, {"pull-pbc-ref-prev-step-com": "yes", **SEMI}), "pull-periodic": ("cube", False, {"pull", "bonds", "periodic"}, STILL),
    "pull-few": ("cube", True, {"pull", "bonds", "few", "periodic"}, {**STILL, **SECOND}),
    "pull-few-skewed": ("skewed", True, TERMS | SITES | {"rings", "pull", "few", "moved"}, {"lincs-order": "8", "lincs-iter": "2", "pull-pbc-ref-prev-step-com": "yes", **SEMI, "pcoupl": "Berendsen", "nstpcouple": "1", "nsttcouple": "1", **SECOND}, o.NEW),
    "pull-site": ("cube", True, SITES | {"pull", "few", "site"}, {**STILL, **SECOND}, o.NEW),
    "pull-few-tethers": ("skewed", True, TERMS | SITES | {"rings", "pull", "few", "moved", "tethers"}, {"refcoord-scaling": "com", "lincs-order": "8", "lincs-iter": "2", "pull-pbc-ref-prev-step-com": "yes", **SEMI, "pcoupl": "Berendsen", "nstpcouple": "1", "nsttcouple": "1", **SECOND}, o.NEW),
    "everything": ("skewed", True, TERMS | SITES | {"restraints", "rings", "pull"}, {"refcoord-scaling": "com", "lincs-order": "6", "lincs-iter": "2", **SEMI, "pcoupl": "Berendsen"}, o.NEW),
    "coupled": ("skewed", True, TERMS | SITES | {"rings", "pieces"}, {"lincs-order": "8", "lincs-iter": "2", "pcoupl": "Berendsen", "tau-p": "0.5", "nstpcouple": "1", "nsttcouple": "1", **SECOND}, o.NEW),
    "coupled-energies": ("skewed", True, TERMS | SITES | {"rings", "pieces"}, {"lincs-order": "8", "lincs-iter": "2", "pcoupl": "Berendsen", "tau-p": "0.5", "nstpcouple": "1", "nsttcouple": "1", **SECOND, "nstcalcenergy": "1"}, o.NEW),
    "molecules": ("skewed", True, TERMS | SITES | {"rings", "pieces"}, {"lincs-order": "8", "lincs-iter": "2", "pcoupl": "Berendsen", "tau-p": "0.5"}, o.NEW),
    # restraints of positions that ride in the update, so with steps without output: by themselves, with everything else, in fractions of the box, and only those of one of two centres
    "tethers": ("brick", True, {"tethers"}, {"refcoord-scaling": "no", "comm-mode": "none", **PUSHED, "tau-p": "20", **SECOND}),
    "tethers-com": ("skewed", True, TERMS | SITES | {"rings", "pieces", "tethers"}, {"refcoord-scaling": "com", "comm-mode": "none", **PUSHED, **SECOND}, o.NEW),
    "tethers-all": ("dodecahedron", True, TERMS | {"pieces", "tethers"}, {"refcoord-scaling": "all", "comm-mode": "none", **PUSHED, **SECOND}),
    "tethers-two": ("skewed", True, SITES | {"rings", "tethers", "strays"}, {"refcoord-scaling": "com", **HALVES, **PUSHED, **SECOND}, o.NEW),
}
# Terms and sites are computed in FP32 and forces are rounded to 2^-11 kJ/(mol nm). The first frame of systems with sites or constraints starts from positions that are
# no multiples of 1/128 nm, so they are rounded to floats there, too.
FIRST = 2e-5
# Constraint forces are m dx / dt^2, and dx is a difference of positions that are rounded to floats: up to 4.8e-7 nm, 0.1 kJ/(mol nm) for 72 g/mol and 0.02 ps. So more
# is allowed for the pressure of systems with constraints. The steps that follow start from positions and velocities that differ by that much.
HELD = {"x": 4e-6, "v": 1e-4, "f": 5e-4, "p": 0.5, "E": 5e-6}
# An inverted flat bottom keeps its bead away from an axis. Next to that, the rounding of a place turns the force by more than elsewhere.
TURNED = {"f": 4e-4}
# Stock's virial of a restraint counts its force at its place in the box, some nm from the origin. So with 1,000 of them the rounding of places, 5e-7 nm, is worth 0.03 bar.
FAR = {**TURNED, "p": 0.05}
PATCH = {"network": 200, "network-2-1": 128, "network-8-2": 400, "frozen-network": 128}  # constraints in a patch, so that these small networks are cut like large ones


def energies(path):
    """As orion_v79_stock_parity.read_xvg(), with the names of the new stock: 2021.7 has one name for both impropers, and a column of zeros for bonds that never change"""
    new = {"Restricted Angles": ["Restr. Angles"], "Improper Dih.": ["Improper Dih.", "Per. Imp. Dih."], "Flat-bottom posres": ["Flat-b. P-R."]}
    names, rows = [], []
    for line in pathlib.Path(path).read_text().splitlines():
        m = re.match(r'@ s\d+ legend "(.*)"', line)
        if m:
            again = [n for n in new.get(m.group(1), [m.group(1)]) if n not in names]
            names.append(again[0] if again else m.group(1))
        elif line and line[0] not in "#@":
            rows.append([float(v) for v in line.split()])
    return [{**{k: v for k, v in zip(names, r[1:]) if k != "Connect Bonds" or v}, "t": r[0]} for r in rows]


def massless(out):
    """The virtual sites of the molecule"""
    atoms = (out / "topol.top").read_text().split("[ atoms ]")[1].split("[")[0].split("\n")
    return [n for n, line in enumerate(l for l in atoms if l.strip()) if float(line.split()[-1]) == 0.0]


def nearest(d, box):
    for k in (2, 1, 0):
        d = d - np.rint(d[..., k:k + 1] / box[k, k]) * box[k]
    return d


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Network:
    """One large molecule with random terms between beads that are close to each other, and single beads around it. "pieces": terms only inside of small pieces of the ball"""

    def __init__(self, shape, charged, want, seed):
        self.rng = rng = np.random.default_rng(seed)
        (a, b, c), (xy, xz, yz) = BOXES[shape]
        self.box = np.array([[a, 0, 0], [xy * a, b, 0], [xz * a, yz * b, c]])
        n = np.maximum(1, np.rint(np.array([a, b, c]) / 0.5)).astype(int)
        s = (np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) + 0.5) / n
        x = np.rint((s @ self.box + rng.uniform(-0.025, 0.025, s.shape)) * 128) / 128
        height = 1.0 / np.linalg.norm(np.linalg.inv(self.box), axis=0)
        inside = np.linalg.norm(nearest(x, self.box), axis=1) < min(2.2, (height.min() - 0.9) / 2)
        self.x, self.rest = x[inside], x[~inside]
        self.size = size = len(self.x)  # beads of the molecule
        self.mass = rng.choice([72.0, 54.0, 45.0, 36.0], size)
        self.type = rng.choice(list("ABCD"), size)
        self.q = np.where(rng.random(size) < 0.25, rng.choice([-1.0, 1.0, 0.5, -0.5], size), 0.0) if charged else np.zeros(size)
        self.piece = np.zeros(size, int)
        if "pieces" in want:
            middle = self.x[rng.permutation(size)[:size // 14]]
            self.piece = np.linalg.norm(nearest(self.x[:, None] - middle[None], self.box), axis=-1).argmin(1)
        self.stars = "pieces" in want
        self.lines = {}  # section: lines
        self.held, self.exclude, self.links = set(), set(), []
        self.plain = size
        if "sites" in want:
            self.sites()
        self.near()
        if "network" in want:
            self.network()
        if "rings" in want:
            self.rings()
        if "bonds" in want or "terms" in want:
            self.bonds(40)
        if "terms" in want:
            self.angles(40), self.dihedrals(40)
        if "pairs" in want:
            self.pairs(60)
        if "restraints" in want:
            self.restraints(50)
        if "tethers" in want:
            self.tethers("strays" in want)
        self.groups = self.pull_groups() if "pull" in want else {}
        if "frozen" in want:
            still, order = set(), rng.permutation(self.plain)
            for b in order:  # stock's pressure is nonsense if both beads of a constraint are frozen along all axes: it divides by 1e-30. With more of them in a network LINCS doesn't converge
                if len(still) < self.plain // (40 if "network" in want else 6) and not any(b in link and still & set(link) for link in self.links):
                    still.add(int(b))
            others = [b for b in order if b not in still]
            if "network" in want:  # few there, too, and no two of them in a constraint
                near = [set(link) for link in self.links]
                few = []
                for b in others:
                    if len(few) < 2 * (self.plain // 40) and not any(b in link and link & (still | set(few)) for link in near):
                        few.append(b)
                others = few
            part = len(others) // 2 if "network" in want else self.plain // 5
            self.groups.update(HELD_1=np.array(sorted(still)), HELD_2=np.array(others[:part]), HELD_3=np.array(others[part:part * 2]))

    def add(self, section, *words):
        self.lines.setdefault(section, []).append(" ".join(f"{w:.7g}" if isinstance(w, float) else str(w) for w in words))

    def d(self, i, j):
        return nearest(self.x[np.asarray(j)] - self.x[np.asarray(i)], self.box)

    def near(self):
        d = np.linalg.norm(nearest(self.x[:, None] - self.x[None], self.box), axis=-1)
        same = self.piece[:, None] == self.piece
        self.close = [np.flatnonzero((r > 0.3) & (r < 0.64) & s) for r, s in zip(d, same)]
        self.pairs_near = np.argwhere(np.triu((d > 0.35) & (d < 0.8) & same, 1))
        for i, j in np.argwhere(np.triu(d < 0.42, 1)):
            self.exclude.add((i, j))

    def chain(self, n):
        """n beads one after the other, bent by 50 to 150 degrees everywhere"""
        while True:
            c = [int(self.rng.integers(self.size))]
            while len(c) < n and len(self.close[c[-1]]):
                c.append(int(self.rng.choice(self.close[c[-1]])))
            if len(set(c)) < n:
                continue
            e = unit(self.d(c[:-1], c[1:]))
            angles = np.degrees(np.arccos(np.clip(-(e[1:] * e[:-1]).sum(1), -1, 1)))
            if ((angles > 50) & (angles < 150)).all():
                return c

    def bonds(self, count):
        u = self.rng.uniform
        for kind in BONDS:
            for _ in range(count):
                i = int(self.rng.integers(self.size))
                if not len(self.close[i]):
                    continue
                j = int(self.rng.choice(self.close[i]))
                r = float(np.linalg.norm(self.d(i, j)))
                low = r + u(-0.12, 0.08)
                p = {1: (r * u(0.92, 1.08), u(500, 3000)), 2: (r * u(0.92, 1.08), u(2000, 9000)), 6: (r * u(0.92, 1.08), u(500, 2000)), 7: (u(0.8, 1.0), u(50, 400)),
                     10: (low, low + 0.04, low + 0.09, u(300, 1500))}[kind]
                self.add("bonds", i + 1, j + 1, kind, *map(float, p))

    def angles(self, count):
        u = self.rng.uniform
        for kind in ANGLES:
            for _ in range(count):
                i, j, k = self.chain(3)
                r = float(np.linalg.norm(self.d(i, k)))
                p = {1: (u(70, 170), u(20, 200)), 2: (u(70, 170), u(20, 200)), 5: (u(70, 170), u(20, 200), r * u(0.9, 1.1), u(200, 2000)), 10: (u(80, 160), u(5, 60))}[kind]
                self.add("angles", i + 1, j + 1, k + 1, kind, *map(float, p))

    def dihedrals(self, count):
        u = self.rng.uniform
        for kind in DIHEDRALS:
            for _ in range(count):
                c = [b + 1 for b in self.chain(4)]
                if kind == 9:  # several lines on the same beads
                    for m in (1, 2, 5):
                        self.add("dihedrals", *c, kind, float(u(-180, 180)), float(u(-10, 10)), m)
                    continue
                p = {1: (u(-180, 180), u(-20, 20), int(self.rng.integers(1, 7))), 4: (180.0, u(1, 20), 2), 3: tuple(u(-15, 15, 6)), 5: tuple(u(-12, 12, 4)), 2: (u(-170, 170), u(5, 80)), 11: tuple(u(-6, 6, 6))}[kind]
                self.add("dihedrals", *c, kind, *[v if isinstance(v, int) else float(v) for v in p])

    def pairs(self, count):
        u = self.rng.uniform
        for n, (i, j) in enumerate(self.rng.permutation(self.pairs_near)[:2 * count]):
            sigma, eps = float(u(0.3, 0.45)), float(u(0.5, 4))
            if n < count:
                self.add("pairs", i + 1, j + 1, 1, sigma, eps)
            else:
                self.add("pairs", i + 1, j + 1, 2, 0.5, float(u(-1, 1)), float(u(-1, 1)), sigma, eps)
            self.exclude.add((min(i, j), max(i, j)))

    def restraints(self, count):
        u, some = self.rng.uniform, self.rng.permutation(self.plain)
        for i in some[:count]:
            self.add("position_restraints", i + 1, 1, *map(float, u(100, 2000, 3)))
        for n, i in enumerate(some[count:3 * count]):
            self.add("position_restraints", i + 1, 2, n % 8 + 1, float(u(0.05, 0.2) * self.rng.choice([-1, 1])), float(u(200, 2000)))
        for _ in range(count):
            self.add("dihedral_restraints", *[b + 1 for b in self.chain(4)], 1, float(u(-180, 180)), float(u(0, 30)), float(u(5, 60)))

    def tethers(self, strays):
        """Restraints of the positions of five beads in six, some of them along one or two axes only, a fifth of them flat-bottomed. strays: two for the same bead, and of virtual sites, which can't ride"""
        u, some = self.rng.uniform, self.rng.permutation(self.plain)[:5 * self.plain // 6]
        for n, i in enumerate([*some, *(some[:7] if strays else []), *(range(self.plain, self.size, 6) if strays else [])]):
            if n % 5 == 4:
                self.add("position_restraints", i + 1, 2, n // 5 % 8 + 1, float(u(0.05, 0.2) * self.rng.choice([-1, 1])), float(u(200, 2000)))
            else:
                self.add("position_restraints", i + 1, 1, *map(float, u(100, 2000, 3) * [(1, 1, 1), (1, 1, 0), (1, 1, 1), (0, 0, 1)][n % 4]))

    def network(self):
        """One network of nearly all beads: long strands that go through the ball, tied together here and there, with triangles, some of which share an edge"""
        free, links, count = set(range(self.plain)), [], np.zeros(self.plain, int)
        open_ = lambda i: [int(b) for b in self.close[i] if b in free]
        at = 0
        free.discard(at)
        while free:
            way = open_(at)
            if way:
                to = min(way, key=lambda b: (len(open_(b)), b))  # where the fewest ways are left, so that the strands get long
                links.append((at, to))
            else:  # a new strand, tied to an old one
                ends = [(i, b) for i in range(self.plain) if i not in free and count[i] < 4 for b in open_(i)]
                if not ends:
                    break
                links.append(ends[int(self.rng.integers(len(ends)))])
                to = links[-1][1]
            for b in links[-1]:
                count[b] += 1
            free.discard(to)
            at = to
        tied, corners = [set() for _ in range(self.plain)], {}  # corners: the triangles of an edge
        for i, j in links:
            tied[i].add(j), tied[j].add(i)
        for b in self.rng.permutation(self.plain):
            for a, c in itertools.combinations(sorted(tied[b]), 2):
                edges = [tuple(sorted(e)) for e in ((a, b), (b, c), (a, c))]
                other = [t for e in edges for t in corners.get(e, [])]
                if c in tied[a] or np.linalg.norm(self.d(a, c)) > 0.75 or len(other) > 1 or any(len(corners[e]) > 1 for t in other for e in t):
                    continue
                around = {a, b, c}.union(*(tied[i] for i in (a, b, c)))
                if self.lincs_range([(a, c)] + [l for l in links if around & set(l)]) > 0.85:
                    continue
                links.append((a, c)), tied[a].add(c), tied[c].add(a)
                for e in edges:
                    corners.setdefault(e, []).append(edges)
                break
            if len(links) >= self.plain + 140:
                break
        self.constrain(links)

    def lincs_range(self, links):
        """Largest eigenvalue of LINCS's coupling matrix A, without its sign: the expansion 1 + A + A^2 ... only converges below 1"""
        i, j = np.array(links).T
        e, s = unit(self.d(i, j)), 1 / np.sqrt(1 / self.mass[i] + 1 / self.mass[j])
        same = (i[:, None] == i) / self.mass[i] + (j[:, None] == j) / self.mass[j] - (i[:, None] == j) / self.mass[j] - (j[:, None] == i) / self.mass[i]
        return abs(1 - np.linalg.eigvalsh(same * np.outer(s, s) * (e @ e.T))).max()

    def rings(self):
        """Pairs, chains, triangles, and pairs of triangles that share an edge; with "pieces" also stars"""
        free = set(range(self.plain))
        for n, start in enumerate(self.rng.permutation(self.plain)):
            if start not in free or len(self.held) > 0.6 * self.plain:
                continue
            around = [int(b) for b in self.close[start] if b in free and b < self.plain]
            for a, b in itertools.combinations(around, 2):
                if np.linalg.norm(self.d(a, b)) > 0.85:
                    continue
                last = [int(c) for c in self.close[a] if c in free and c not in (start, b) and np.linalg.norm(self.d(b, c)) < 0.64]
                links = [[(start, a)], [(start, a), (start, b)], [(start, a), (start, b), (a, b)], [(start, a), (start, b), (a, b), (a, last[0]), (b, last[0])] if last else []][n % 4]
                if self.stars and n % 5 == 0:  # up to seven constraints of one bead, so that each one is coupled to six others. LINCS doesn't converge if that bead is a light one
                    links = [(start, c) for c in around[:7]]
                    self.mass[start], self.mass[around[:7]] = 72.0, 36.0
                    while self.lincs_range(links) > 0.8:
                        links.pop()
                if links:
                    self.constrain(links)
                    free -= {i for link in links for i in link}
                break

    def constrain(self, links):
        self.links += links
        for i, j in links:
            self.add("constraints", i + 1, j + 1, 1, float(np.linalg.norm(self.d(i, j))))
            self.held |= {i, j}

    def sites(self):
        """Sites of every kind on places of their own, some of them built from other sites. What is closer than 0.42 nm gets an exclusion"""
        rng, u = self.rng, self.rng.uniform
        self.near()
        kinds = ["2", "2fd", "3", "3fd", "3fad", "3out", "4fdn", "n1", "n2", "n3"]
        built = []
        for n, kind in enumerate(kinds * 7):
            while True:
                c = self.chain(2 if kind[0] == "2" else 4 if kind[0] == "4" else 3)
                if kind in ("3", "n1") and built and n % 3 == 0:  # the first parent is a site of a lower kind
                    c[0] = int(built[int(rng.integers(len(built)))])
                    if self.piece[c[0]] != self.piece[c[1]]:
                        continue
                    if np.linalg.norm(self.d(c[0], c[1:]), axis=1).max() > 0.9 or np.linalg.norm(self.d(c[0], c[1:]), axis=1).min() < 0.1:
                        continue
                e = self.d(c[0], c[1:])
                if kind == "2":
                    p, func, place = [u(0.3, 0.7)], 1, None
                    place = p[0] * e[0]
                elif kind == "2fd":
                    p, func = [u(0.15, 0.35)], 2
                    place = p[0] * unit(e[0])
                elif kind == "3":
                    p, func = [u(0.2, 0.5), u(0.2, 0.5)], 1
                    place = p[0] * e[0] + p[1] * e[1]
                elif kind == "3fd":
                    p, func = [u(0.3, 0.7), u(-0.35, 0.35)], 2
                    place = p[1] * unit(e[0] + p[0] * (e[1] - e[0]))
                elif kind == "3fad":
                    p, func = [u(60, 150), u(0.15, 0.35)], 3
                    t, f = np.radians(p[0]), e[1] - e[0]
                    place = p[1] * (np.cos(t) * unit(e[0]) + np.sin(t) * unit(f - e[0] * (e[0] @ f) / (e[0] @ e[0])))
                elif kind == "3out":
                    p, func = [u(-0.3, 0.3), u(-0.3, 0.3), u(-1.2, 1.2)], 4
                    place = p[0] * e[0] + p[1] * e[1] + p[2] * np.cross(e[0], e[1])
                elif kind == "4fdn":
                    p, func = [u(0.5, 1.2), u(0.5, 1.2), u(-0.3, 0.3)], 2
                    place = p[2] * unit(np.cross(p[0] * e[1] - e[0], p[1] * e[2] - e[0]))
                else:
                    c += [int(b) for b in rng.permutation(self.close[c[1]])[:int(rng.integers(0, 4))] if b not in c and b < self.plain]
                    e = self.d(c[0], c)
                    if np.linalg.norm(e, axis=1).max() > 1.3:
                        continue
                    w = {"1": np.ones(len(c)), "2": np.array([self.mass[b] for b in c]), "3": u(0.2, 2.0, len(c))}[kind[1]]
                    p, func, place = w, int(kind[1]), (w[:, None] * e).sum(0) / w.sum()
                x = self.x[c[0]] + place
                gap = np.linalg.norm(nearest(self.rest - x, self.box), axis=1).min()
                apart = np.linalg.norm(nearest(self.x - x, self.box), axis=1)
                if gap > 0.42 and apart.min() > 0.1:
                    break
            if kind[0] == "n" and func == 2 and any(self.mass[b] == 0 for b in c):
                func = 1
            me = len(self.x)
            self.x, self.piece = np.vstack([self.x, x]), np.append(self.piece, self.piece[c[0]])
            self.mass, self.type, self.q = np.append(self.mass, 0.0), np.append(self.type, rng.choice(list("ABCD"))), np.append(self.q, 0.0 if not self.q.any() else rng.choice([-0.5, 0, 0.5]))
            if kind in ("2", "2fd"):
                built.append(me)
            beads = [b + 1 for b in c]
            if kind[0] != "n":
                self.add(f"virtual_sites{kind[0]}", me + 1, *beads, func, *map(float, p))
            elif func == 3:
                self.add("virtual_sitesn", me + 1, 3, *itertools.chain(*zip(beads, map(float, p))))
            else:
                self.add("virtual_sitesn", me + 1, func, *beads)
        self.size = len(self.x)

    def pull_groups(self):
        """Six compact groups and a layer for the cylinder"""
        corner = np.array([[0.7, 0.2, 0.1], [-0.6, 0.4, 0.2], [0.1, -0.8, 0.0], [-0.3, -0.5, 0.5], [0.6, 0.7, -0.4], [0.0, 0.1, 0.9]]) * 1.1
        out, taken = {}, set()
        for g, c in enumerate(corner):
            r = np.linalg.norm(nearest(self.x[:self.plain] - c, self.box), axis=1)
            beads = [int(b) for b in np.argsort(r) if b not in taken][:1 if g == 4 else 14]
            taken |= set(beads)
            out[f"PULL_{g + 1}"] = np.array(sorted(beads))
        z = nearest(self.x[:self.plain], self.box)[:, 2]
        out["LAYER"] = np.flatnonzero(abs(z) < 0.6)
        return out


MIDDLE = {}  # case: {pull group: bead in its middle, counted from 1}


def make_system(out, shape, charged, seed=7):
    want = CASES[out.name][2]
    alone = {"POLY_1": ["[ position_restraints ]", "1 1 900 900 300"]} if "tethers" in want else {}  # single beads
    n = Network(shape, charged, want, seed)
    rng, m = n.rng, n.box
    kinds = rng.permutation(np.arange(len(n.rest)) % 5)  # three of five neutral, the others ions of both signs
    names = {0: "POLY_1", 1: "POLY_1", 2: "POLY_1", 3: "ION_1", 4: "ION_2"}
    singles = [names[k] for k in np.sort(kinds)]
    x = np.concatenate([n.x, n.rest[np.argsort(kinds, kind="stable")]]) + MOVED * ("moved" in want)
    labels = ["NET_1"] * n.size + singles
    if want & {"site", "loose"}:  # the group of one bead is a virtual site, or a bead beside the molecule, far enough from its partner that the flat bottom pulls it
        where, b = np.arange(n.plain, n.size) if "site" in want else np.arange(n.size, len(x)), n.groups["PULL_2"]
        d = nearest(x[where] - x[b[0]] - nearest(x[b] - x[b[0]], m).mean(0), m)
        n.groups["PULL_5"] = where[[np.argmin(abs(np.hypot(d[:, 1], d[:, 2]) - 0.8) + 10 * (np.linalg.norm(d, axis=1) > 1.6))]]

    def gro(name, place):
        lines = ["network", f"{len(x)}"] + [f"{i % 99999 + 1:5d}{k[:5]:5s}{'B':>5s}{i % 99999 + 1:5d}" + "".join(f"{v:12.7f}" for v in p) for i, (k, p) in enumerate(zip(labels, place))]
        lines.append(" ".join(f"{v:.7f}" for v in (m[0, 0], m[1, 1], m[2, 2], 0, 0, m[1, 0], 0, m[2, 0], m[2, 1])))
        (out / name).write_text("\n".join(lines) + "\n")

    gro("start.gro", x), gro("reference.gro", x + rng.uniform(-0.12, 0.12, x.shape))
    top = ["[ defaults ]", "1 2 no 1.0 0.8", "[ atomtypes ]"] + [f"{t} 72.0 0.0 A 0.0 0.0" for t in "ABCDU"] + ["[ nonbond_params ]"]
    level = {"AA": 4.65, "AB": 3.2, "AC": 4.9, "AD": 4.4, "BB": 3.9, "BC": 2.7, "BD": 2.1, "CC": 3.6, "CD": 4.1, "DD": 3.0}
    top += [f"{k[0]} {k[1]} 1 {0.47 if k != 'CD' else 0.43} {e}" for k, e in level.items()]
    top += ["[ moleculetype ]", "NET_1 1", "[ atoms ]"] + [f"{i + 1} {t} 1 NET B {i + 1} {q} {w}" for i, (t, q, w) in enumerate(zip(n.type, n.q, n.mass))]
    for i, j in sorted(n.exclude):
        n.add("exclusions", i + 1, j + 1)
    order = ["bonds", "pairs", "angles", "dihedrals", "constraints", "virtual_sites2", "virtual_sites3", "virtual_sites4", "virtual_sitesn", "position_restraints", "dihedral_restraints", "exclusions"]
    for section in order:
        if section in n.lines:
            top += [f"[ {section} ]"] + n.lines[section]
    charge = 1.0 if charged else 0.0
    for name, t, q, mass in (("POLY_1", "B", 0.0, 54.0), ("ION_1", "C", charge, 54.0), ("ION_2", "D", -charge, 36.0)):
        top += ["[ moleculetype ]", f"{name} 1", "[ atoms ]", f"1 {t} 1 {name[:5]} B 1 {q} {mass}", *alone.get(name, [])]
    top += ["[ system ]", "network", "[ molecules ]", "NET_1 1"] + [f"{k} {singles.count(k)}" for k in ("POLY_1", "ION_1", "ION_2")]
    (out / "topol.top").write_text("\n".join(top) + "\n")
    MIDDLE[out.name] = {7 if k == "LAYER" else int(k[-1]): int(b[np.argmin(np.linalg.norm(nearest(x[b] - x[b[0]] - nearest(x[b] - x[b[0]], m).mean(0), m), axis=1))]) + 1 for k, b in n.groups.items() if k[:5] in ("PULL_", "LAYER")}
    groups = {"System": np.arange(len(x)), **{k: np.array([i for i, l in enumerate(labels) if l == k]) for k in ("NET_1", "POLY_1", "ION_1", "ION_2")}, **n.groups}
    warm = rng.random(len(x)) < 0.5
    groups.update(WARM=np.flatnonzero(warm), COOL=np.flatnonzero(~warm))
    (out / "index.ndx").write_text("".join(f"[ {k} ]\n" + "\n".join(str(i + 1) for i in v) + "\n" for k, v in groups.items()))


def grompp(out, change, ok=True, stock=o.GMX):
    want = CASES[out.name][2]
    settings = {**o.MDP, **change}
    if "pull" in want:
        coords = FEW if "few" in want else COORDS
        if "periodic" in want:
            coords = [*(FEW if "few" in want else COORDS[:3]), PERIODIC]
        if stock == o.NEW:  # finds the sums of a cylinder only if no other coordinate comes before it: make_cyl_refgrps() counts its buffer in two ways
            coords = sorted(coords, key=lambda c: c[1] != "cylinder")
        settings.update({f"pull-group{g}-pbcatom": b for g, b in MIDDLE[out.name].items()})
        settings.update(PULL, **{"pull-ncoords": len(coords)}, **{f"pull-group{g + 1}-name": f"PULL_{g + 1}" for g in range(6)}, **{"pull-group7-name": "LAYER"})
        for n, (kind, geometry, groups, vec, dim, init, rate, k) in enumerate(coords, 1):
            one = {"type": kind, "geometry": geometry, "groups": groups, "init": init, "rate": rate, "k": k, "vec": vec, "dim": dim}
            if groups[0] == "0":
                one["origin"] = "{} {} {}".format(*(ORIGIN + MOVED * ("moved" in want)))
            settings.update({f"pull-coord{n}-{w}": v for w, v in one.items() if v is not None})

    def one(name, extra, *more):
        (out / f"{name}.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**settings, **extra}.items()))
        return o.run(out, f"grompp_{name}", stock, "-quiet", "-nobackup", "grompp", "-f", f"{name}.mdp", "-c", "start.gro", "-r", "reference.gro", "-p", "topol.top", "-n", "index.ndx",
                     "-o", f"{name}.tpr", "-po", "out.mdp", "-maxwarn", "9", *more, ok=ok)

    if not want & {"sites", "rings", "network"}:
        return one("md", {})
    one("first", {"nsteps": 0, "pcoupl": "no"})
    o.run(out, "first", stock, "-quiet", "-nobackup", "mdrun", "-s", "first.tpr", "-deffnm", "first", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu")
    return one("md", {"continuation": "yes", "gen-vel": "no"}, "-t", "first.trr", "-time", "0")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    names, failed = sys.argv[3:] or list(CASES), 0
    o.make_system, o.grompp = make_system, grompp
    if os.environ.get("REUSE"):
        run = o.run
        o.make_system, o.grompp = lambda *a: None, lambda *a, **k: 0
        there = ("stock", "energy_st") if os.environ["REUSE"] == "1" else ("stock", "energy_st", "ours")
        o.run = lambda out, name, *cmd, **k: 0 if name in there else run(out, name, *cmd, **k)
    plain, read_trr, now = {"LIMIT": dict(o.LIMIT), "MIXED": dict(o.MIXED)}, o.read_trr, {}

    def frames(path):  # 2021.7 writes (x - x of the step before) / dt as the velocity of a site, so only the new stock can judge ours
        out = read_trr(path)
        if now["stock"] == o.GMX:
            for f in out:
                f["v"][massless(path.parent)] = 0.0
        return out

    print(f"{'case':16s} " + " ".join(f"{t:>9s}" for t in ("x (nm)", "v (nm/ps)", "f0 / rms", "f / rms", "E / Epot", "p (bar)", "box (nm)")))
    for name in names:
        shape, charged, want, change, *stock = CASES[name]
        o.CASES[name] = (shape, charged, change, *stock)
        for table in ("LIMIT", "MIXED"):
            limit = getattr(o, table)
            limit.update(plain[table])
            limit["f0"] = limit["f"] if want & {"rings", "network", "sites"} else FIRST
            if want & {"rings", "network"}:
                limit.update({k: max(v, limit[k]) for k, v in HELD.items()})
            if want & {"restraints", "tethers"}:
                limit.update({k: max(v, limit[k]) for k, v in (FAR if "tethers" in want else TURNED).items()})
        o.ENV["GMX5X_CONSTRAINT_PATCH"] = str(PATCH.get(name, 512))
        o.ENV.setdefault("GMX5X_TERMS", "ride")  # there are too few terms here to do so by themselves
        o.ENV.pop("CUDA_ON_CPU_SCATTER", None)
        try:
            now["stock"] = (*stock, o.GMX)[0]
            o.read_xvg, o.read_trr = energies, frames
            worst, bad = o.case(program, root, name)
            path = re.search(r"GMX5X_PATH .*", (root / name / "ours.txt").read_text()).group(0)
            patches = int(re.search(r"and (\d+) patches", path).group(1))
            if ("network" in want) != (patches > 1):
                bad.append(f"{patches} patches of constraints, this case is meant for another way")
            o.ENV["CUDA_ON_CPU_SCATTER"] = "5"
            o.run(root / name, "ours", program, "-s", "md.tpr", "-deffnm", "again")
            for e in ("trr", "edr"):
                if (root / name / f"us.{e}").read_bytes() != (root / name / f"again.{e}").read_bytes():
                    bad.append(f"a second run gives other bits in the .{e}")
        except Exception as e:  # noqa: BLE001: a case that can't run is a failed case
            worst, bad = {}, [str(e)]
        print(f"{name:16s} " + " ".join(f"{worst[k]:9.1e}" if k in worst else " " * 9 for k in o.LIMIT) + f"  {'FAIL' if bad else 'PASS'}", flush=True)
        failed += bool(bad)
        if worst:
            print("     ", path.split("mesh=")[-1])
        for line in bad[:8]:
            print("     ", line)
    print(f"{'FAIL' if failed else 'PASS'}: {len(names) - failed} of {len(names)}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
