"""The test systems: every kind of interaction, ensemble and box that the universal loop takes, each in a box of about 3,500 beads."""
import numpy as np

from beadjudge.bonded import near, rows
from systems import BOXES, Molecule, System, chain_a, chain_b, net_1, one, ring_1, rod_1, sites_1, slab_1

MASS = (72.0, 54.0, 36.0)


def types(n):
    """n bead types with sigma 0.41 to 0.47 nm and epsilon 2.0 to 4.8 kJ/mol."""
    return [(0.41 + 0.01 * (k % 7), 2.0 + 0.35 * (k % 9), MASS[k % 3]) for k in range(n)]


def t(*k):
    return [f"T{i}" for i in k]


T12 = t(*range(12))
MESH = {"coulombtype": "PME", "rcoulomb": 1.1, "epsilon-r": 15, "ewald-rtol": 1e-5, "pme-order": 4, "fourierspacing": 0.2}
ISO = {"pcoupltype": "isotropic", "tau-p": 4.0, "compressibility": 3e-4, "ref-p": 1.0, "nstpcouple": 10}
SEMI = {"pcoupltype": "semiisotropic", "tau-p": 4.0, "compressibility": "3e-4 2e-4", "ref-p": "1.0 3.0", "nstpcouple": 10}
TENSION = {"pcoupltype": "surface-tension", "tau-p": 4.0, "compressibility": "3e-4 2e-4", "ref-p": "300.0 1.0", "nstpcouple": 10}
ANISO = {"pcoupltype": "anisotropic", "tau-p": 4.0, "compressibility": "3e-4 2e-4 1e-4 0 0 0", "ref-p": "1.0 3.0 -2.0 0 0 0", "nstpcouple": 10}
SHEAR = {**ANISO, "compressibility": "3e-4 2e-4 1e-4 5e-5 4e-5 3e-5", "ref-p": "1.0 3.0 -2.0 5.0 -4.0 2.0"}
TWO = {"tc-grps": "CHAIN_A Rest", "tau-t": "1.0 0.7", "ref-t": "300 300"}


def rest(*names):
    """Beads of all other molecules."""
    return lambda sp: np.concatenate([np.arange(a, b) for k, (a, b, _) in sp.items() if k not in names])


def of(*names):
    return lambda sp: np.concatenate([np.arange(*sp[k][:2]) for k in names])


def renamed(m, name):
    m.name = name
    return m


def hub(kinds, charge=0.0):
    """64 beads of a small network with a site in the centre of all of them: the largest number of parents."""
    m = net_1(kinds, (4, 4, 4), 0.47)
    m.name = "NANO_1"
    m.beads.append((kinds[0], charge, 0.0))
    m.x = np.r_[m.x, m.x.mean(0)[None]]
    m.add("virtual_sitesn", 65, 2, *range(1, 65))
    m.add("exclusions", 65, *(1 + np.flatnonzero(np.linalg.norm(m.x[:64] - m.x[64], axis=1) < 0.9)))      # those within the cutoff: grompp wants it so
    return m


def twisted(kinds):
    """A chain with torsion restraints, with and without a flat part."""
    m = chain_a(kinds, terms={"angles:2", "dihedrals:9", "pairs:1"}, n=10)
    m.name = "POLY_1"
    for k in range(7):
        m.add("dihedral_restraints", k + 1, k + 2, k + 3, k + 4, 1, (170.0, -60.0, 95.0)[k % 3], (0.0, 20.0)[k % 2], 40.0 + 5 * k)
    return m


def star(kinds, arms=6):
    """One bead with many constraints."""
    d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)[:arms] * 0.41
    m = Molecule("STAR_1", [(kinds[k % len(kinds)], 0.0, MASS[k % 3]) for k in range(arms + 1)], np.r_[np.zeros((1, 3)), d])
    for k in range(arms):
        m.add("constraints", 1, k + 2, 1, 0.41)
        for j in range(k + 1, arms):
            m.add("bonds", k + 2, j + 2, 6, float(np.linalg.norm(d[k] - d[j])), 900.0)
    return m


def contacts(kinds, n=14):
    """A chain where every bead carries sites of its own at the same place, with both directives that do it: how contacts between two parts of a chain are written."""
    m = chain_a(kinds, terms={"angles:2", "dihedrals:9"}, n=n, nrexcl=3)
    m.name = "CHAIN_C"
    m.add("bonds", 1, 9, 5)                                                                   # a connection without a force
    for k in range(n):
        for j in range(1 + k % 2):
            m.beads.append((kinds[(3 * k + j) % len(kinds)], (0.0, 0.5, -0.5, 0.0)[(k + j) % 4], 0.0))
            m.x = np.r_[m.x, m.x[k][None]]
            s = len(m.beads)
            m.add("virtual_sites1" if j else "virtual_sitesn", s, *((k + 1, 1) if j else (1, k + 1)))
    first = n + 1                                                                              # sites of near neighbours along the chain don't see each other, nor the beads
    of = [k for k in range(n) for _ in range(1 + k % 2)]
    for a, k in enumerate(of):
        m.add("exclusions", first + a, *(i + 1 for i in range(n) if abs(i - k) < 5), *(first + b for b, i in enumerate(of) if b != a and abs(i - k) < 5))
    return m


def twin(kinds):
    """Two dumbbells side by side: constraints that share no bead. In the middle sites of type N whose first parent is a site itself, of type 2 or of type N: grompp says that this isn't allowed,
    but it checks only the other parents (vsite.cpp, checkVsiteHierarchy)."""
    a, w = 0.41, np.array([0.7, 0.6, 0.3])
    x = [np.zeros(3), np.array([a, 0, 0]), np.array([0.03, 0.46, 0.0]), np.array([0.03 + a * np.cos(0.35), 0.46, a * np.sin(0.35)])]
    x.append(x[0] + 0.45 * (x[1] - x[0]))
    x.append((x[4] + x[2] + x[3]) / 3)
    x.append((w[0] * x[2] + w[1] * x[4] + w[2] * x[1]) / w.sum())
    x.append((x[5] + x[0]) / 2)
    q = (-0.6, 0.0, 0.0, 0.0, 0.5, -0.6, 0.3, 0.4)
    m = Molecule("TWIN_1", [(kinds[k % len(kinds)], q[k], MASS[k % 3] if k < 4 else 0.0) for k in range(8)], np.array(x))
    for i, j in ((1, 2), (3, 4)):
        m.add("constraints", i, j, 1, a)
    for i, j in ((1, 3), (2, 4), (1, 4), (2, 3)):
        m.add("bonds", i, j, 1, float(np.linalg.norm(x[i - 1] - x[j - 1])) + 0.003, 3000.0)
    m.add("virtual_sites2", 5, 1, 2, 1, 0.45)
    m.add("virtual_sitesn", 6, 1, 5, 3, 4)
    m.add("virtual_sitesn", 7, 3, 5, w[1], 3, w[0], 2, w[2])
    m.add("virtual_sitesn", 8, 1, 6, 1)
    for k in range(1, 8):
        m.add("exclusions", k, *range(k + 1, 9))
    return m


def lump(kinds, shape=(8, 8, 8)):
    """A block of springs whose beads don't see each other at all: 511 exclusions each."""
    m = net_1(kinds, shape, 0.47, charged=True)
    m.name = "NANO_2"
    m.sections.pop("exclusions", None)
    for k in range(1, len(m.x)):
        m.add("exclusions", k, *range(k + 1, len(m.x) + 1))
    return m


def cable(kinds, shape=(10, 10, 3), step=0.45):
    """One chain of constraints folded into a block, held by springs across the folds: LINCS has to work over the borders of all parts into which a program may cut it."""
    a, b, c = shape
    path = [(i if (j + k * b) % 2 == 0 else a - 1 - i, j if k % 2 == 0 else b - 1 - j, k) for k in range(c) for j in range(b) for i in range(a)]
    at, n = {p: k for k, p in enumerate(path)}, len(path)
    m = Molecule("CABLE_1", [(kinds[k % len(kinds)], 0.0, (72.0, 54.0)[k % 2]) for k in range(n)], np.array(path, float) * step)
    for k in range(n - 1):
        m.add("constraints", k + 1, k + 2, 1, step)
    for p, k in at.items():
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)):
            j = at.get((p[0] + d[0], p[1] + d[1], p[2] + d[2]))
            if j is not None and abs(j - k) > 1:
                m.add("bonds", k + 1, j + 1, 6, step * float(np.linalg.norm(d)), 800.0)
    return m


def triangle(kinds, side=0.36):
    """A rigid triangle by [ settles ]."""
    m = Molecule("TRI_1", [(kinds[0], 0.6, 45.0), (kinds[1 % len(kinds)], -0.3, 36.0), (kinds[1 % len(kinds)], -0.3, 36.0)],
                 [[0, 0, 0], [side, 0, 0], [side - 0.32 ** 2 / (2 * side), 0.32 * np.sqrt(1 - (0.16 / side) ** 2), 0]])
    m.add("settles", 1, 1, side, 0.32)
    m.add("exclusions", 1, 2, 3)
    m.add("exclusions", 2, 3)
    return m


CATALOG = {}


def system(f):
    CATALOG[f.__name__] = f
    return f


def base(name, mdp=None, box=(7.0, 7.4, 7.8), charged=True, **more):
    parts = [(chain_a(T12, charged), 6), (sites_1(T12, charged), 5), (ring_1(T12, charged=charged), 6), (rod_1(T12), 5)]
    return System(name, np.array(box, float), parts, types(12), fill=["T0", "T3"], ions=(20, 20) if charged else 0, mdp={**TWO, **(mdp or {})},
                  groups={"Rest": rest("CHAIN_A"), **more.pop("groups", {})}, **more)


# ---- pair forces
@system
def chains():
    """All bonded terms, sites, constraints; reaction field."""
    return base("chains")


@system
def neutral():
    """The same without any charge."""
    return base("neutral", charged=False)


@system
def types512():
    """512 types, a matrix without mixing rule; types above 32 and 256 in constraints, sites and groups."""
    parts = [(ring_1(t(480, 33, 511, 64, 300), charged=True), 8), (rod_1(t(33, 65, 257, 400)), 6), (sites_1(t(100, 510, 255, 256, 31, 32)), 5), (chain_a(t(200, 33, 500, 1, 128)), 4)]
    return System("types512", np.array([7.8, 7.8, 7.4]), parts, types(512), fill=t(*range(512)), matrix="free", ions=(15, 15),
                  mdp={"tc-grps": "CHAIN_A RING_1 Rest", "tau-t": "1 1 1", "ref-t": "300 300 300", "pcoupl": "C-rescale", **SEMI}, groups={"Rest": rest("CHAIN_A", "RING_1")})


@system
def types1100():
    """More types than ten bits can number."""
    parts = [(ring_1(t(1099, 33, 1024, 64, 300), charged=True), 8), (rod_1(t(33, 1025, 257, 1090)), 6), (sites_1(t(100, 1023, 512, 256, 31, 1098)), 5), (chain_a(t(1000, 33, 500, 1, 1026)), 4)]
    return System("types1100", np.array([7.8, 7.8, 7.4]), parts, types(1100), fill=t(*range(1100)), matrix="free", ions=(15, 15), mdp={"tc-grps": "CHAIN_A RING_1 Rest", "tau-t": "1 1 1", "ref-t": "300 300 300"},
                  groups={"Rest": rest("CHAIN_A", "RING_1")})


@system
def springs():
    """Bonds of functions 7 (never longer than b) and 10 (flat, parabola, straight line)."""
    return System("springs", np.array([7.0, 7.4, 7.8]), [(chain_b(T12), 40)], types(12), fill=["T0", "T3"], ions=(20, 20), mdp={"pcoupl": "C-rescale", **ISO})


@system
def types34():
    """34 types, but nearly all beads are of one of them: few types near any one bead."""
    other = chain_a(t(*range(17, 33)), n=16)
    other.name = "CHAIN_C"
    return System("types34", np.array([7.0, 7.4, 7.8]), [(chain_a(t(*range(1, 17)), n=16), 3), (other, 3), (ring_1(t(33, 3, 34)), 5)], types(35), fill="T4", matrix="free", ions=(20, 20))


@system
def types64():
    """64 types with 16 kinds of parameters: 136 different entries in a table of 4,096."""
    few = [(0.41 + 0.02 * (k % 4), 2.0 + 0.7 * (k // 4 % 4), MASS[k % 3]) for k in range(64)]
    return System("types64", np.array([7.0, 7.4, 7.8]), [(chain_a(t(40, 63, 5, 33)), 5), (ring_1(t(50, 36, 7)), 6)], few, fill=t(*range(64)), ions=(20, 20), keep_types=True, mdp={"pcoupl": "C-rescale", **ISO})


@system
def cables():
    """300 constraints in one chain."""
    return System("cables", np.array([7.4, 7.4, 7.6]), [(cable(T12), 1), (chain_a(T12), 2)], types(12), fill=["T0", "T3"], ions=(10, 10), mdp={"lincs-order": 12, "lincs-iter": 4, "pcoupl": "C-rescale", **ISO})


@system
def long_cable():
    """2,079 constraints in one chain of 2,080 beads: whatever the program takes as the largest part, it has to cut this one."""
    return System("long_cable", np.array([8.8, 7.4, 7.2]), [(cable(T12, (16, 13, 10)), 1)], types(12), fill="T4", mdp={"lincs-order": 12, "lincs-iter": 4, "pcoupl": "C-rescale", **ISO})


@system
def slab():
    """Matter in the middle of a long box, 60 % of it empty: a hole longer than half of the box."""
    return System("slab", np.array([6.4, 6.6, 21.0]), [(chain_a(T12), 3), (sites_1(T12), 3), (ring_1(T12, charged=True), 4)], types(12), fill=["T0", "T3"], ions=(20, 20), mdp=MESH,
                  where=lambda f: np.abs(f[:, 2] - 0.5) < 0.2)


@system
def column():
    """Seven times as long as wide, as for a molecule that is pulled along z."""
    return base("column", {**MESH, "pcoupl": "C-rescale", **SEMI}, box=(4.2, 4.4, 30.0))


@system
def beam():
    """Long along x: other bricks than in a box that is long along z."""
    return base("beam", {"pcoupl": "Parrinello-Rahman", **SEMI}, box=(30.0, 4.4, 4.2))


@system
def sheet():
    """Flat, just high enough for the pair lists."""
    return base("sheet", {**MESH, "pcoupl": "C-rescale", **SEMI}, box=(12.0, 12.4, 3.6))


def alone(name, parts, mdp=None, box=(6.0, 6.2, 6.4), **more):
    """Nothing but these molecules in an empty box."""
    return System(name, np.array(box), parts, types(12), fill=[], mdp={"nstcomm": 10, **(mdp or {})}, **more)


@system
def lone_chain():
    """One molecule in vacuum, 16 beads."""
    return alone("lone_chain", [(chain_a(T12), 1)])


@system
def lone_ions():
    """Two charges, nothing else. Three degrees of freedom: the thermostat adds up single random numbers instead of drawing their sum."""
    return alone("lone_ions", [(one("ION_1", "T0", 1.0), 1), (one("ION_2", "T3", -1.0), 1)], MESH)


@system
def lone_bead():
    """One charge with the background that makes the box neutral: no force at all, but a pressure."""
    return alone("lone_bead", [(one("ION_1", "T0", 1.0), 1)], {**MESH, "comm-mode": "None", "nstcomm": 0}, shape=lambda sp, x, v: v.__setitem__(0, (0.21, -0.13, 0.17)))


def few(name, ways, **more):
    """Temperature groups of one bead each, which may move along so many axes."""
    names = {1: ("One", "Y N Y"), 2: ("Two", "Y N N"), 3: ("Three", "")}
    held, groups = [names[k] for k in ways if k < 3], {names[k][0]: (lambda sp, i=i: np.array([sp["BEAD_1"][0] + i])) for i, k in enumerate(ways)}
    groups["Rest"] = lambda sp: np.setdiff1d(np.arange(sp["CHAIN_A"][1], max(b for _, b, _ in sp.values())), sp["BEAD_1"][0] + np.arange(len(ways)))
    stay = {"freezegrps": " ".join(n for n, _ in held), "freezedim": " ".join(d for _, d in held)} if held else {}
    mdp = {"tc-grps": f"CHAIN_A {' '.join(names[k][0] for k in ways)} Rest", "tau-t": " ".join(["1.0"] + ["0.7"] * len(ways) + ["1.0"]), "ref-t": " ".join(["300"] * (len(ways) + 2)), "nsttcouple": 5, **stay}
    return base(name, {**mdp, **more.pop("mdp", {})}, groups=groups, **more)


@system
def few_ways():
    """Groups with two and three degrees of freedom: the thermostat adds up one or two squared random numbers."""
    return few("few_ways", (2, 3), mdp={"comm-mode": "None", "nstcomm": 0})


@system
def one_way():
    """A group with one degree of freedom: GROMACS stops at its first coupling, because it asks for a gamma distribution of order zero."""
    return few("one_way", (1,), mdp={"comm-mode": "None", "nstcomm": 0}, expect="loud")


@system
def ten_beads():
    """One bead of ten has a thermostat of its own: 2.7 degrees of freedom. GROMACS stops here as well; whoever rounds them to a whole number keeps the bead 11 % too hot."""
    return alone("ten_beads", [(one("BEAD_A", "T0"), 1), (one("BEAD_B", "T3"), 9)], {"tc-grps": "BEAD_A BEAD_B", "tau-t": "0.5 1.0", "ref-t": "300 300", "nsttcouple": 5}, box=(4.0, 4.2, 4.4), expect="loud")


@system
def not_whole():
    """A group of one bead that shares in the common motion that is taken away: 2.997 degrees of freedom. GROMACS stops, below three it wants whole numbers."""
    return few("not_whole", (3,), expect="loud")


@system
def drop():
    """A drop around the corner of a box that is empty otherwise: every molecule of it is close to an edge."""
    return System("drop", np.array([12.4, 12.6, 12.8]), [(chain_a(T12), 3), (ring_1(T12, charged=True), 4), (rod_1(T12), 3)], types(12), fill=["T0", "T3"], ions=(20, 20),
                  where=lambda f: ((f - np.rint(f)) ** 2).sum(1) < 0.28 ** 2)


@system
def dense():
    """Beads of 0.34 nm, 22 of them in each nm3: 200 partners for each within the list radius, 240 at the most. Real beads of this size don't get closer. In a normal box they are 75."""
    return System("dense", np.array([5.9, 6.0, 6.1]), [], [(0.34, 3.5, 36.0)] + types(2), fill="T0", density=22.0, mdp={"pcoupl": "C-rescale", **ISO})


def grain(name, per, expect=None, **mdp):
    """A grain of 3 nm in an ordinary fluid: 22 places in each nm3, held by weak springs, and at every place a bead with per - 1 sites that see the other places, too. So a bead in its middle has per times 215
    partners, one outside 80. The aggregate of rings in VERA's TERM_1 has 290, and there V79 lost pairs without a word: the number of partners that two beads share was kept in 8 bits (25 December 2026)."""
    a = 0.5665
    g = np.array([(i, j, k) for i in range(-6, 7) for j in range(-6, 7) for k in range(-6, 7) if (i + j + k) % 2 == 0], float) * a / 2
    g = g[np.linalg.norm(g, axis=1) < 1.5]
    n = len(g)
    m = Molecule("GRAIN_1", [("T0", 0.0, 36.0)] * n + [("T0", 0.0, 0.0)] * (n * (per - 1)), np.tile(g, (per, 1)))
    d = np.linalg.norm(g[:, None] - g[None], axis=2)
    for i, j in np.argwhere(np.triu(d < 1.05 * a / np.sqrt(2), 1)):
        m.add("bonds", i + 1, j + 1, 6, float(d[i, j]), 300.0)
    for k in range(1, per):
        for i in range(n):
            m.add("virtual_sitesn", k * n + i + 1, 1, i + 1)
    for i in range(n):
        for k in range(per - 1):
            m.add("exclusions", *(q * n + i + 1 for q in range(k, per)))
    return System(name, np.array([7.0, 7.1, 7.2]), [(m, 1)], [(0.34, 3.5 / per ** 2, 36.0)] + types(2), fill=["T1", "T2"], mdp=mdp, expect=expect)


@system
def grain_2():
    return grain("grain_2", 2, pcoupl="C-rescale", **ISO)


@system
def grain_3():
    return grain("grain_3", 3, "loud")                                                      # more than the lists of V79 can hold


@system
def grain_4():
    return grain("grain_4", 4, "loud")


@system
def torsion10():
    """Restricted torsions, which the engine refuses so far."""
    return System("torsion10", np.array([7.0, 7.4, 7.8]), [(chain_a(T12, torsions=(1, 10, 9)), 6)], types(12), fill=["T0", "T3"], ions=(20, 20))


@system
def switch64():
    """64 types, force-switch, dispersion correction of energy and pressure, a finite dielectric."""
    return System("switch64", np.array([7.2, 7.2, 7.6]), [(chain_a(t(40, 63, 5, 33)), 5), (ring_1(t(50, 36, 7)), 6)], types(64), fill=t(*range(64)), matrix="free", ions=(20, 20),
                  mdp={"vdw-modifier": "Force-switch", "rvdw-switch": 0.9, "DispCorr": "EnerPres", "epsilon-rf": 60, "pcoupl": "C-rescale", **ISO})


@system
def switch_lump():
    """Force-switch and a block of 125 beads that don't see each other, many of them between rvdw-switch and the cutoff. GROMACS leaves the switched part of the force on them."""
    return System("switch_lump", np.array([6.4, 6.8, 7.0]), [(lump(T12, (5, 5, 5)), 1), (sites_1(T12), 4)], types(12), fill=["T0", "T3"], ions=(20, 20),
                  mdp={"vdw-modifier": "Force-switch", "rvdw-switch": 0.8, "pcoupl": "C-rescale", **ISO})


@system
def plain():
    """No modifier, dispersion correction of the energy, another cutoff."""
    return base("plain", {"vdw-modifier": "None", "coulomb-modifier": "None", "DispCorr": "Ener", "rvdw": 1.2, "rcoulomb": 1.2})


@system
def odd_cutoff():
    """A cutoff between two points of the table (0.002 nm apart) from which stock takes it for the dispersion correction: 1.122 nm there."""
    return base("odd_cutoff", {"rvdw": 1.1201, "rcoulomb": 1.1201, "DispCorr": "EnerPres", "pcoupl": "C-rescale", **ISO})


@system
def long_charges():
    """rvdw 1.0 without modifier, rcoulomb 1.6 with a mesh."""
    return base("long_charges", {**MESH, "vdw-modifier": "None", "coulomb-modifier": "None", "rvdw": 1.0, "rcoulomb": 1.6, "fourierspacing": 0.28})


# ---- charges
@system
def sites_mesh():
    """Ewald sum with charged sites of every kind, one with 64 parents; surface tension free membrane coupling."""
    return System("sites_mesh", np.array([7.2, 7.2, 7.6]), [(hub(T12, 2.0), 1), (sites_1(T12), 12), (chain_a(T12), 3)], types(12), fill=["T1", "T5"], ions=(20, 22),
                  mdp={**MESH, "pcoupl": "C-rescale", **SEMI})


@system
def nested():
    """Constraints that share no bead, so that nothing couples them, and charged sites of type N built from sites of type 2 and of type N."""
    return System("nested", np.array([7.0, 7.2, 7.4]), [(twin(T12), 40)], types(12), fill=["T1", "T5"], ions=(20, 20), mdp={**MESH, "pcoupl": "C-rescale", **SEMI})


@system
def net_charge():
    """Sixty charges too many: enough for the correction to show in the pressure."""
    return System("net_charge", np.array([7.0, 7.4, 7.8]), [(chain_a(T12), 5), (sites_1(T12), 3)], types(12), fill="T2", ions=(80, 20), mdp={**MESH, "DispCorr": "EnerPres", "pcoupl": "C-rescale", **ISO})


@system
def all_waves():
    """The Ewald sum without a mesh (coulombtype = Ewald), and constraints of which none makes an exclusion (function 2)."""
    rod = rod_1(T12, 9)
    for k, line in enumerate(rod.sections["constraints"]):
        i, j, f, d = line.split()
        rod.sections["constraints"][k] = f"{i} {j} 2 {d}"
        if f == "1":
            rod.add("exclusions", int(i), int(j))
    return System("all_waves", np.array([6.0, 6.2, 6.4]), [(rod, 12)], types(12), fill="T4", ions=(41, 40), mdp={**MESH, "coulombtype": "Ewald", "epsilon-r": 8, "pcoupl": "C-rescale", **ISO})


@system
def salts():
    """Six charges on one bead, charges on the types of the uncharged beads; a mesh of order 6 with a sharper split and a low dielectric constant."""
    ions = [(renamed(one("I", f"T{k}", q), f"ION_{j + 1}"), n) for j, (k, q, n) in enumerate(((0, 6.0, 12), (3, -1.0, 90), (0, 1.0, 40), (5, -2.0, 11)))]
    return System("salts", np.array([7.0, 7.4, 7.8]), [(chain_a(T12), 3)], types(12), fill=["T0", "T3"], charges=ions,
                  mdp={**MESH, "pme-order": 6, "ewald-rtol": 1e-6, "epsilon-r": 8, "fourierspacing": 0.16, "pcoupl": "C-rescale", **ISO})


@system
def exclusions():
    """Sites on single beads, 511 exclusions for each bead of a block, connections without a force, three bonds of exclusions along a chain."""
    return System("exclusions", np.array([8.0, 8.2, 8.4]), [(lump(T12), 1), (contacts(T12), 8)], types(12), fill=["T0", "T3"], ions=(20, 20), mdp={"pcoupl": "Berendsen", **SEMI})


@system
def far_excluded():
    """A charged block of 3.3 nm whose beads don't see each other, and a mesh. GROMACS takes excluded charges off the mesh only within the cutoff: farther apart they do see each other."""
    return System("far_excluded", np.array([7.0, 7.2, 7.4]), [(lump(T12), 1)], types(12), fill=["T0", "T3"], ions=(20, 20), mdp={"pcoupl": "C-rescale", **ISO}, late=MESH, fold="NANO_2")


@system
def triangles():
    """[ settles ]; the engine has only LINCS for them. A mesh of odd order."""
    return System("triangles", np.array([7.0, 7.4, 7.8]), [(chain_a(T12), 2), (triangle(t(4, 1)), 120)], types(12), fill=["T0", "T3"], mdp={**MESH, "pme-order": 5, "lincs-iter": 3, "pcoupl": "C-rescale", **ISO})


# ---- what V79 runs since version 79.2
def links(sp, x, H):
    """Bonds, angles and dihedrals that no molecule holds, among beads of different molecules that lie next to each other at the start. They exclude nothing, so all pairs keep their other forces."""
    from scipy.spatial import cKDTree
    L, free = np.diag(H), np.concatenate([np.arange(a, b) for k, (a, b, _) in sp.items() if k.startswith(("BEAD_", "ION_"))])
    tree, out, used = cKDTree(np.mod(x[free], L), boxsize=L), {}, set()

    def row(n, k):
        """n beads one after the other, each about 0.5 nm from the one before, none of them used already."""
        r = [free[(37 * k) % len(free)]]
        while len(r) < n:
            r.append(next(free[j] for j in tree.query(np.mod(x[r[-1]], L), 40)[1] if free[j] not in used and free[j] not in r))
        used.update(r)
        return [int(i) + 1 for i in r]
    chain, size = sp["CHAIN_A"][0], sp["CHAIN_A"][2]
    out["bonds"] = [(*row(2, k), 6, 0.55 + 0.02 * k, 400.0 + 50.0 * k) for k in range(12)]
    out["bonds"] += [(chain + 1 + size * k, chain + 1 + size * (k + 1), 10, 0.5, 2.5, 3.0, 40.0) for k in range(4)]      # molecule to molecule, flat up to 2.5 nm
    out["angles"] = [(*row(3, 100 + k), (1, 2, 10)[k % 3], 110.0 + k, 60.0) for k in range(9)]
    out["dihedrals"] = [(*row(4, 200 + k), 1, 30.0 * k, 4.0, 1 + k % 3) for k in range(6)] + [(*row(4, 300 + k), 2, 10.0 * k, 50.0) for k in range(4)]
    return out


@system
def between():
    """[ intermolecular_interactions ], with a mesh and all barostats' virial."""
    return base("between", {**MESH, "pcoupl": "C-rescale", **ISO}, between=links)


def loop(kinds, edge, axis, name, n=16, wave=0.12):
    """A chain that goes once through the whole box and is bonded to its own image: bonds, angles and dihedrals reach over the edge."""
    step, u = edge / n, np.eye(3)[axis]
    x = np.outer((np.arange(n) + 0.5) * step, u) + wave * np.outer(np.arange(n) % 2 - 0.5, np.eye(3)[(axis + 1) % 3]) + 0.5 * wave * np.outer(np.arange(n) // 2 % 2 - 0.5, np.eye(3)[(axis + 2) % 3])
    m = Molecule(name, [(kinds[k % len(kinds)], (0.0, 0.5, 0.0, -0.5)[k % 4], MASS[k % 3]) for k in range(n)], x)
    at = lambda *k: [1 + j % n for j in k]                                                      # noqa: E731
    for k in range(n):
        m.add("bonds", *at(k, k + 1), (1, 6)[k % 5 == 4], step * 1.02, 3000.0)
        if k % 5 == 4:                                                                           # function 6 makes no exclusion
            m.add("exclusions", *at(k, k + 1))
        m.add("angles", *at(k, k + 1, k + 2), (2, 10, 1)[k % 3], 150.0, 40.0)
        m.add("dihedrals", *at(k, k + 1, k + 2, k + 3), 1, 25.0 * k, 1.5, 1 + k % 3)
    return m


@system
def endless():
    """periodic-molecules = yes: chains without an end, along all three axes, beside ordinary molecules."""
    box = np.array([7.0, 7.4, 7.8])
    parts = [*((loop(T12[k:], box[k], k, f"LOOP_{k + 1}"), 2) for k in range(3)), (chain_a(T12), 4), (sites_1(T12), 3), (rod_1(T12), 4)]
    return System("endless", box, parts, types(12), fill=["T0", "T3"], ions=(20, 20), mdp={**TWO, **MESH, "periodic-molecules": "yes", "pcoupl": "C-rescale", **SEMI}, groups={"Rest": rest("CHAIN_A")})


def fresh(spans, x, v):
    """A start as from a file with three decimals and with new velocities: GROMACS has something to do before the first step."""
    x[:] = np.round(x, 3)
    v += 0.05 * np.random.default_rng(8).normal(size=v.shape)


@system
def shaken():
    """constraint-algorithm = SHAKE: the engine solves the constraints with LINCS, of at least order 8 and with at least 3 iterations. Only the start of the run is SHAKE's work, with the usual shake-tol (1e-4)."""
    return System("shaken", np.array([7.0, 7.4, 7.8]), [(rod_1(T12, 5), 40), (ring_1(T12), 30), (star(T12, 4), 10)], types(12), fill=["T0", "T3"], mdp={"constraint-algorithm": "shake", "lincs-order": 4, "lincs-iter": 1}, shape=fresh)


@system
def teams():
    """energygrps: the same forces and sums as without them; the energies between the groups aren't written."""
    return base("teams", {"energygrps": "CHAIN_A Rest"})


def ring_2(kinds, side=0.3):
    """A rigid triangle with a tail, and two half charges on one of its edges."""
    h = side * np.sqrt(3) / 2
    m = Molecule("RING_2", [(kinds[0], -0.5, 45.0), (kinds[1], -0.5, 45.0), (kinds[2], 0.0, 54.0), (kinds[3], 0.0, 72.0)], [[0, 0, 0], [side, 0, 0], [side / 2, h, 0], [side / 2, h + 0.36, 0.05]])
    for i, j in ((1, 2), (1, 3), (2, 3)):
        m.add("constraints", i, j, 1, side)
    m.add("bonds", 3, 4, 1, 0.36, 5000.0)
    m.add("angles", 1, 3, 4, 2, 145.0, 60.0)
    m.add("angles", 2, 3, 4, 2, 145.0, 60.0)
    return m


@system
def held_charges():
    """1,820 charges, most of them in pairs on a constraint: excluded pairs, constraints and lists of charges together. V77 and V78 had their stops without a cause in such boxes."""
    return System("held_charges", np.array([8.2, 8.4, 8.6]), [(ring_1(T12, charged=True), 300), (ring_2(T12), 200)], types(12), fill=["T0", "T3"], ions=(210, 10), mdp={**MESH, "pcoupl": "C-rescale", **SEMI})


def waves(name, box, salt, mdp, rings=(20, 40), **more):
    """Between a few hundred charges, which all go to the direct Ewald sum, and thousands, which go to a mesh, the engine chooses by the card: from V79.1's third state on, the direct sum up to about 900 charges with
    48 SMs and up to 1,900 with 108 (SOLIS). Here are charges alone, in pairs on a constraint, on rigid rings and on virtual sites. The barostat asks for a virial in every tenth step."""
    return System(name, np.array(box), [(ring_1(T12, charged=True), rings[0]), (ring_2(T12), rings[1]), (sites_1(T12), 4), (chain_a(T12), 4)], types(12), fill=["T0", "T3"], ions=salt, mdp={**MESH, **mdp}, **more)


@system
def waves_640():
    """The direct sum on every card."""
    return waves("waves_640", [7.6, 7.2, 8.0], (240, 180), {"pcoupl": "C-rescale", **SEMI})


@system
def waves_1300():
    """The same in a tilted box with Parrinello-Rahman and another split; a mesh with 48 SMs, the direct sum with 76 and more."""
    return waves("waves_1300", BOXES["skew"] * 8.4, (440, 400), {"pcoupl": "Parrinello-Rahman", **SEMI, "ewald-rtol": 1e-6}, rings=(60, 80))


@system
def waves_2100():
    """A mesh with 48 and 76 SMs, for the largest cards near the border. Surplus charge, and a low dielectric constant."""
    return waves("waves_2100", [9.0, 9.4, 9.2], (800, 700), {"pcoupl": "C-rescale", **ISO, "epsilon-r": 8, "DispCorr": "EnerPres"}, rings=(80, 120))


@system
def small_box():
    """Edges of less than three cutoffs."""
    return System("small_box", np.array([2.9, 3.0, 3.1]), [(ring_1(T12), 3), (rod_1(T12, 5), 2)], types(12), fill=["T0", "T3"], ions=(6, 6), mdp={"pcoupl": "C-rescale", **ISO})


@system
def small_mesh():
    """The same with a mesh and sites."""
    return System("small_mesh", np.array([3.1, 2.9, 3.0]), [(sites_1(T12), 2), (ring_1(T12, charged=True), 3)], types(12), fill=["T0", "T3"], ions=(6, 6), mdp={**MESH, "pcoupl": "Parrinello-Rahman", **SEMI})


@system
def intervals():
    """Intervals that don't fit each other."""
    return base("intervals", {"nstlist": 7, "nsttcouple": 3, "nstcomm": 6, "pcoupl": "C-rescale", **SEMI, "nstpcouple": 4})


@system
def far_ahead():
    """A run that passes step 2,147,483,648, more than 32 bits can count: after 43 microseconds at 20 fs, a day or two for a small system. The intervals fit into 2^32, so an error there changes nothing but random numbers.
    Its compressed frames hold a part of the beads only, ten times as exactly as usual."""
    return base("far_ahead", {**MESH, "pcoupl": "C-rescale", **SEMI, "nsttcouple": 4, "nstpcouple": 8, "compressed-x-grps": "RING_1 ION_1", "compressed-x-precision": 10000}, late={"init-step": 2 ** 31 - 1})


def every(name, mdp):
    """Coupling in every step. V79.1 draws the random numbers of 256 couplings at a time, so the 330 steps of these runs need two sets of them, and a run without output takes 300 steps in graphs over that border."""
    return System(name, np.array([2.9, 3.0, 3.1]), [(ring_1(T12), 3), (rod_1(T12, 5), 2)], types(12), fill=["T0", "T3"], ions=(6, 6), groups={"Rest": rest("RING_1")},
                  mdp={"tc-grps": "RING_1 Rest", "tau-t": "1.0 0.6", "ref-t": "300 300", "nsttcouple": 1, "nstcomm": 1, **mdp})


@system
def every_bath():
    """Two thermostats in every step. Without a barostat all bits have to stay the same, with and without output."""
    return every("every_bath", {})


@system
def every_step():
    """Two thermostats and C-rescale in every step."""
    return every("every_step", {"pcoupl": "C-rescale", **ISO, "nstpcouple": 1})


def gather(name, box, beads, ball, flow, mdp, kinds, fill, **more):
    """Beads that crowd together during the run. Besides their thermal motion those in a ball around the middle of the box fly inwards, with flow nm/ps for each nm of distance; outside of it that fades away within
    1.5 nm. So everything comes closer evenly, and slower than the beads move anyway, as the lists allow for. (A restraint that pulled them into a layer made them four times faster than that, and lists of 50 steps
    missed pairs by the thousand.) Lists made for the start are full some time later: the engine has to go back, plan anew and do the same steps again, with and without output in between. Aggregates that grow do
    the same in production, and V78 stops there. beads: (name, type, charge, number)."""
    H = np.array(box)

    def inwards(spans, x, v):
        d = x - H / 2
        d -= H * np.rint(d / H)                                    # a bead may be in any image of the box
        far = np.linalg.norm(d, axis=1)
        v -= flow * d * (np.minimum(1, ball / far) * np.clip(1 - (far - ball) / 1.5, 0, 1))[:, None]
    return System(name, H, [], kinds, fill=fill, charges=[(renamed(one("I", kind, q, kinds[int(kind[1:])][2]), title), n) for title, kind, q, n in beads], shape=inwards, mdp={"tau-t": 5.0, **mdp},
                  where=lambda f: np.ones(len(f), bool), **more)


@system
def gather_beads():
    """A thin gas of beads of 0.3 nm that becomes a dense liquid."""
    return gather("gather_beads", [8.0, 8.1, 8.2], [("BEAD_3", "T0", 0.0, 1800)], 3.2, 0.27, {"dt": 0.01}, [(0.27, 1.5, 36.0)] + types(2), "T0", density=8.0)


@system
def gather_tug():
    """The same with pulling, whose files hold means over seven and nine steps: a step that the engine does again when a list is full mustn't count twice there, nor stand there twice."""
    s = {"start": "yes"}
    coords = [("umbrella", "distance", "1 2", {**s, "init": 0.06, "k": 300}), ("umbrella", "direction", "3 4", {**s, "vec": "0 0.6 0.8", "init": -0.04, "rate": 0.003, "k": 250}), ("constant-force", "distance", "1 5", {**s, "k": 20}),
              ("flat-bottom-high", "distance", "2 4", {**s, "init": 0.05, "k": 200})]
    a = gather("gather_tug", [8.0, 8.1, 8.2], [("BEAD_3", "T0", 0.0, 1800)], 3.2, 0.27, {"dt": 0.01, **pulling([f"H{k}" for k in range(1, 6)], coords, pull_nstxout=7, pull_nstfout=9, pull_xout_average="yes",
               pull_fout_average="yes")}, [(0.27, 1.5, 36.0)] + types(2), "T0", density=8.0)
    first, last, _ = a.spans()["BEAD_3"]
    far = np.linalg.norm(near(a.x[first:last] - np.diag(rows(a.H)) / 2, a.H), axis=1)
    for k, i in enumerate(np.argsort(far)[[0, 3, 6, 9, 12]], 1):                          # near the middle, where everything goes
        a.groups[f"H{k}"] = lambda sp, i=int(i): np.array([sp["BEAD_3"][0] + i])
    return a


def ions(name, **more):
    """The lists of the charges would live for 50 steps; so long nothing may crowd together faster than 0.1 nm/ps, and twice as many partners would take 500 steps. So they are made anew every 10 steps here."""
    return gather(name, [10.0, 10.1, 10.8], [("ION_1", "T0", 0.5, 1600), ("ION_2", "T1", -0.5, 1600)], 3.2, 0.14, {**MESH}, [(0.30, 1.0, 45.0), (0.31, 1.1, 50.0)] + types(2), ["T0", "T1"], density=3.1, env="GMX5X_SEARCH=10", **more)


@system
def gather_waves():
    """A thin gas of 3,200 small ions with a mesh, whose own lists reach farther than those of the beads."""
    return ions("gather_waves")


@system
def gather_bias():
    """The same with metadynamics. The steps that the engine does again when a list is full have been seen by PLUMED already: no hill, no line and no average may come twice, and the bias of these steps stays the one
    that it was."""
    text = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
near: COORDINATION GROUPA={some} GROUPB={others} R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.4 NL_STRIDE=7
same: COORDINATION GROUPA={third} R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.4 NL_STRIDE=10
m: METAD ARG=near PACE=4 HEIGHT=0.5 SIGMA=2 TEMP=300 BIASFACTOR=8 FILE=HILLS
r: RESTRAINT ARG=same AT=100 KAPPA=0.02
sum: AVERAGE ARG=near STRIDE=1
PRINT STRIDE=1 ARG=near,same,m.bias,r.bias,sum FILE=COLVAR FMT=%18.10f
"""
    some = lambda name, a, b: lambda sp: f"{sp[name][0] + a + 1}-{sp[name][0] + b}"                                       # noqa: E731
    return ions("gather_bias", plumed=script(text, some=some("ION_1", 0, 150), others=some("ION_2", 0, 300), third=some("ION_1", 500, 700)))


SQUEEZE = {"tau-p": 1.0, "ref-p": 500.0}


@system
def squeeze():
    """A box that is too large at first loses 1 to 2 % of each edge at every coupling: lists, bricks and the mesh made for one box don't fit the next one."""
    return base("squeeze", {**MESH, "pcoupl": "C-rescale", **ISO}, late=SQUEEZE, swell=1.06)


@system
def stretch():
    """A box that grows by 2 % at every coupling."""
    return base("stretch", {**MESH, "pcoupl": "Berendsen", **ISO}, late={"tau-p": 1.0, "ref-p": -1200.0})


@system
def no_coupling():
    """Neither thermostat nor barostat."""
    return base("no_coupling", {"tcoupl": "no"})


def charges_only(name, box, n):
    kinds = [(renamed(one("I", f"T{k}", q), f"ION_{k + 1}"), n) for k, q in enumerate((1.0, -1.0, 0.5, -0.5))]
    return System(name, np.array(box), [], types(12), fill="T4", ions=0, charges=kinds, mdp={**MESH, "fourierspacing": 0.22, "epsilon-r": 15})


@system
def melt():
    """Nothing but charges: 17,600 of them."""
    return charges_only("melt", [12.8, 13.0, 13.2], 4400)


@system
def melt_2():
    """The same with 3,200 charges in a small box."""
    return charges_only("melt_2", [7.3, 7.4, 7.45], 800)


# ---- boxes
def tilted(name, shape, edge, mdp, **more):
    return System(name, BOXES[shape] * edge, [(chain_a(T12), 5), (sites_1(T12), 4), (ring_1(T12, charged=True), 5), (rod_1(T12), 4)], types(12), fill=["T0", "T3"], ions=(20, 20), mdp=mdp, **more)


@system
def dodecahedron():
    return tilted("dodecahedron", "dodecahedron", 8.2, {"pcoupl": "C-rescale", **ISO})


@system
def octahedron():
    return tilted("octahedron", "octahedron", 8.0, {**MESH, "DispCorr": "EnerPres", "pcoupl": "Parrinello-Rahman", **ISO})


@system
def prism():
    return tilted("prism", "prism", 7.8, {**MESH, "pcoupl": "C-rescale", **SEMI})


@system
def skew():
    return tilted("skew", "skew", 7.8, {"pcoupl": "Parrinello-Rahman", **SEMI})


# ---- constraints, networks
@system
def rods():
    """Long chains of constraints, rings, one bead with six of them."""
    return System("rods", np.array([7.0, 7.4, 7.8]), [(rod_1(T12, 12), 24), (ring_1(T12), 30), (star(T12), 10)], types(12), fill=["T0", "T3"], mdp={"lincs-order": 4, "lincs-iter": 1})


@system
def network():
    """One molecule of 5,184 beads."""
    return System("network", np.array([10.6, 10.6, 10.0]), [(net_1(T12, (18, 18, 16), charged=True), 1)], types(12), fill=["T0", "T3"], ions=(10, 10), mdp={"pcoupl": "Berendsen", **ISO})


# ---- ensembles
@system
def groups():
    """Eight temperature groups, one of them free; four groups for the motion of the centre of mass, and beads that belong to none."""
    parts = [(chain_a(T12), 6), (sites_1(T12), 5), (ring_1(T12), 8), (rod_1(T12), 6), (slab_1(T12, (6, 6), k=0), 1)]
    return System("groups", np.array([7.0, 7.4, 7.8]), parts, types(12), fill=["T0", "T3", "T5"], ions=(20, 20),
                  mdp={"tc-grps": "CHAIN_A SITES_1 RING_1 ROD_1 SLAB_1 BEAD_1 BEAD_2 Rest", "tau-t": "1.0 0.5 0.8 1.2 1.0 2.0 -1 0.6", "ref-t": "300 310 290 300 305 300 300 295",
                       "comm-grps": "CHAIN_A SLAB_1 BEAD_1 Rings", "nstcomm": 5, "nsttcouple": 5},
                  groups={"Rest": rest("CHAIN_A", "SITES_1", "RING_1", "ROD_1", "SLAB_1", "BEAD_1", "BEAD_2"), "Rings": of("RING_1", "ROD_1")})


@system
def berendsen_t():
    """Berendsen's thermostat with two groups, no centre of mass correction."""
    return base("berendsen_t", {"tcoupl": "berendsen", "nsttcouple": 5, "comm-mode": "None"})


@system
def pr_iso():
    return base("pr_iso", {"pcoupl": "Parrinello-Rahman", **ISO})


@system
def pr_semi():
    return base("pr_semi", {**MESH, "pcoupl": "Parrinello-Rahman", **SEMI})


@system
def pr_aniso():
    return base("pr_aniso", {"pcoupl": "Parrinello-Rahman", **ANISO})


@system
def pr_moving():
    """A run that goes on from another one by grompp -t and -e: its box is moving already, and how fast stands in the run input."""
    return base("pr_moving", {"pcoupl": "Parrinello-Rahman", **ANISO}, late={"continuation": "yes"}, boxv=(4e-3, -5e-3, 3e-3))


@system
def pr_always():
    """Thermostat, barostat and the correction of the common motion act in every step, so each of them follows right on the others."""
    return base("pr_always", {"pcoupl": "Parrinello-Rahman", **SEMI, "nstpcouple": 1, "nsttcouple": 1, "nstcomm": 1})


@system
def ber_semi():
    return base("ber_semi", {"pcoupl": "Berendsen", **SEMI})


@system
def ber_aniso():
    return base("ber_aniso", {"pcoupl": "Berendsen", **ANISO})


@system
def tension_cr():
    """C-rescale with a surface tension."""
    return base("tension_cr", {"pcoupl": "C-rescale", **TENSION})


@system
def tension_ber():
    return base("tension_ber", {"pcoupl": "Berendsen", **TENSION, "compressibility": "3e-4 0", "tau-p": 2.0})


@system
def tension_pr():
    """Stock divides the tension by the edge in the plane; the box here is higher than wide, so that it shows."""
    return base("tension_pr", {"pcoupl": "Parrinello-Rahman", **TENSION}, box=(6.6, 7.0, 9.0))


# ---- restraints
def held(name, scaling, mdp, groups=None):
    parts = [(slab_1(T12, (7, 7)), 2), (renamed(slab_1(T12, (4, 4), 0.6, flat=range(1, 9)), "SLAB_2"), 3), (twisted(T12), 6), (ring_1(T12, charged=True), 4)]
    return System(name, np.array([7.0, 7.4, 7.8]), parts, types(12), fill=["T0", "T3"], ions=(20, 20), mdp={"refcoord-scaling": scaling, **mdp}, groups=groups)


@system
def held_no():
    """Position restraints, flat ones of every shape, torsion restraints; references fixed."""
    return held("held_no", "no", {})


@system
def held_all():
    return held("held_all", "all", {"pcoupl": "Parrinello-Rahman", **SEMI})


@system
def held_com():
    return held("held_com", "com", {"pcoupl": "C-rescale", **ISO, "comm-grps": "SLAB_1 Rest"}, {"Rest": rest("SLAB_1")})


@system
def frozen():
    """A plate that can't move and one that may slide in its plane only."""
    parts = [(renamed(slab_1(T12, (7, 7), k=0), "SLAB_1"), 1), (renamed(slab_1(T12, (7, 7), k=0), "SLAB_2"), 1), (chain_a(T12), 5), (ring_1(T12), 6), (rod_1(T12), 5)]
    return System("frozen", np.array([7.0, 7.4, 7.8]), parts, types(12), fill=["T0", "T3"], ions=(20, 20),
                  mdp={"freezegrps": "SLAB_1 SLAB_2 RING_1", "freezedim": "Y Y Y N N Y Y N N", "comm-mode": "None", "nstcomm": 0})


# ---- pulling
def mol(name, k=0, beads=None):
    """One molecule, or some beads of it."""
    return lambda sp: (sp[name][0] + k * sp[name][2] + np.arange(sp[name][2]))[beads if beads is not None else slice(None)]


def pulling(names, coords, **more):
    """The settings for groups and coordinates. coords: (type, geometry, groups, settings)."""
    out = {"pull": "yes", "pull-ngroups": len(names), "pull-ncoords": len(coords), "pull-nstxout": 1, "pull-nstfout": 1, **{k.replace("_", "-"): v for k, v in more.items()}}
    for i, n in enumerate(names, 1):
        n = n if isinstance(n, dict) else {"name": n}
        out.update({f"pull-group{i}-{k}": v for k, v in n.items()})
    for i, (kind, geometry, groups, c) in enumerate(coords, 1):
        out.update({f"pull-coord{i}-type": kind, f"pull-coord{i}-geometry": geometry, f"pull-coord{i}-groups": groups, **{f"pull-coord{i}-{k}": v for k, v in c.items()}})
    return out


PULLED = {"P1": mol("CHAIN_A", 0), "P2": mol("CHAIN_A", 1, slice(0, 12)), "P3": mol("RING_1", 0), "P4": mol("CHAIN_A", 3), "P5": mol("ROD_1", 2), "P6": mol("SITES_1", 2, [11]), "P7": mol("RING_1", 4, [0])}


def compact(a, pairs, points):
    """The groups of PULLED again, from those molecules that make the longest distance between pulled groups as short as possible: grompp refuses more than 0.49 of the box."""
    kind = {"P1": ("CHAIN_A", None), "P2": ("CHAIN_A", slice(0, 12)), "P3": ("RING_1", None), "P4": ("CHAIN_A", None), "P5": ("ROD_1", None), "P6": ("SITES_1", [11]), "P7": ("RING_1", [0])}
    sp, L = a.spans(), a.H
    c = [np.array([a.x[mol(n, k, b)(sp)].mean(0) for k in range((sp[n][1] - sp[n][0]) // sp[n][2])]) for n, b in kind.values()]
    pick = np.array(list(np.ndindex(*map(len, c))))
    pick = pick[(pick[:, 0] != pick[:, 1]) & (pick[:, 0] != pick[:, 3]) & (pick[:, 1] != pick[:, 3]) & (pick[:, 2] != pick[:, 6])]
    far = np.zeros(len(pick))
    for g, h in pairs:
        far = np.maximum(far, np.linalg.norm(near(c[g - 1][:, None] - c[h - 1][None], L), axis=2)[pick[:, g - 1], pick[:, h - 1]])
    for g, p in points:
        far = np.maximum(far, np.linalg.norm(near(c[g - 1] - np.array(p), L), axis=1)[pick[:, g - 1]])
    return {name: mol(n, int(k), b) for (name, (n, b)), k in zip(kind.items(), pick[far.argmin()])}


@system
def pull_all():
    """Every geometry but cylinder and direction-relative, every potential, groups with weights and of one bead (also a site), a fixed point; a tilted box and a mesh."""
    names = [f"P{k}" for k in range(1, 8)]
    names[1] = {"name": "P2", "weights": " ".join(f"{0.5 + 0.1 * (k % 9):.1f}" for k in range(12))}
    s = {"start": "yes"}
    coords = [("umbrella", "distance", "1 2", {**s, "dim": "Y Y N", "init": 0.05, "rate": 0.002, "k": 300}),
              ("constant-force", "distance", "3 4", {**s, "dim": "Y Y Y", "k": 25}),
              ("umbrella", "direction", "1 3", {**s, "vec": "1 0.3 -0.2", "init": -0.04, "k": 400}),
              ("umbrella", "direction-periodic", "2 4", {**s, "vec": "0 0 1", "init": 0.06, "rate": -0.003, "k": 250}),
              ("flat-bottom", "distance", "2 5", {**s, "dim": "N Y Y", "rate": -0.4, "k": 350}),
              ("flat-bottom-high", "distance", "3 5", {**s, "init": 0.08, "k": 330}), ("flat-bottom-high", "direction", "3 5", {**s, "vec": "1 0 0", "init": -0.08, "k": 330}),
              ("flat-bottom", "distance", "1 5", {**s, "init": 0.08, "k": 330}),
              ("umbrella", "angle", "1 2 3 4", {**s, "init": 5, "k": 200}),
              ("umbrella", "dihedral", "4 3 3 1 1 2", {**s, "init": 7, "k": 150}),
              ("constant-force", "dihedral", "4 2 2 1 1 6", {**s, "k": 9}),
              ("umbrella", "angle-axis", "2 5", {**s, "vec": "0.2 1 0.4", "init": 6, "rate": 0.5, "k": 220}),
              ("umbrella", "distance", "0 6", {**s, "origin": "3.1 2.9 3.3", "init": 0.1, "k": 280}),
              ("umbrella", "direction", "0 7", {**s, "origin": "1.0 2.0 3.0", "vec": "0 1 1", "init": 0.03, "k": 260}),
              ("constant-force", "angle", "3 6 6 7", {**s, "k": 14})]
    a = tilted("pull_all", "skew", 7.8, {**MESH, **pulling(names, coords)})
    a.groups.update(compact(a, [(1, 2), (3, 4), (1, 3), (2, 4), (2, 5), (3, 5), (1, 5), (2, 3), (1, 6), (3, 6), (6, 7)], [(6, (3.1, 2.9, 3.3)), (7, (1.0, 2.0, 3.0))]))
    return a


@system
def pull_prints():
    """The files of the pulling with everything they can hold: references, the parts of each vector and the centres of the groups; means over the steps since the last line; lines that come together
    neither with each other nor with a restart; a dihedral whose reference moves over 180 degrees."""
    s = {"start": "yes"}
    coords = [("umbrella", "distance", "1 2", {**s, "dim": "Y N Y", "init": 0.05, "rate": 0.002, "k": 300}), ("constant-force", "direction", "1 3", {**s, "vec": "1 0.3 -0.2", "k": 25}),
              ("umbrella", "direction-periodic", "2 4", {**s, "vec": "0 0 1", "init": 0.06, "rate": -0.003, "k": 250}), ("umbrella", "angle", "1 2 3 4", {**s, "init": 5, "k": 200}),
              ("umbrella", "dihedral", "4 3 3 1 1 2", {"init": 179.5, "rate": 2, "k": 8}), ("umbrella", "angle-axis", "2 5", {**s, "vec": "0.2 1 0.4", "init": 6, "rate": 0.5, "k": 220}),
              ("umbrella", "distance", "0 6", {**s, "origin": "3.1 2.9 3.3", "init": 0.1, "k": 280}), ("flat-bottom-high", "distance", "3 5", {**s, "init": 0.05, "k": 330})]
    a = tilted("pull_prints", "skew", 7.8, pulling(list(PULLED), coords, pull_nstxout=8, pull_nstfout=6, pull_print_com="yes", pull_print_ref_value="yes", pull_print_components="yes",
                                                  pull_xout_average="yes", pull_fout_average="yes"))
    a.groups.update(compact(a, [(1, 2), (1, 3), (2, 4), (2, 3), (3, 4), (2, 5), (3, 5)], [(6, (3.1, 2.9, 3.3))]))
    return a


TUGS = {"T1": ("CHAIN_A", slice(4, 12)), "T2": ("SITES_1", [2]), "T3": ("SITES_1", [4]), "T4": ("RING_1", slice(0, 4)), "T5": ("SITES_1", [0]), "T6": ("ROD_1", [3]), "T7": ("CHAIN_A", [0]), "T8": ("SITES_1", [1]),
        "T9": ("RING_1", slice(0, 4)), "T10": ("ROD_1", [0]), "T11": ("RING_1", [3]), "T12": ("BEAD_1", None)}
TUG_SITES = {**TUGS, "T2": ("SITES_1", [8]), "T3": ("SITES_1", [9]), "T4": ("RING_1", None), "T5": ("SITES_1", [16]), "T6": ("SITES_1", [11]), "T7": ("SITES_1", [14]), "T8": ("SITES_1", [10]), "T9": ("RING_1", None),
             "T10": ("SITES_1", [6]), "T11": ("RING_1", [4])}
PARTNERS = {"T2": "T1", "T3": "T1", "T4": "T1", "T5": "T4", "T7": "T4", "T8": "T1", "T9": "T2", "T10": "T9", "T11": "T3", "T12": "T11"}


def tugging(fifth, weights="1 2 0.5 1"):
    """Eight coordinates without angles and cylinders. fifth: the geometry of the last but two, since GROMACS wants a fixed box for direction-periodic."""
    s = {"start": "yes"}
    names = [f"T{k}" for k in range(1, 13)]
    names[8] = {"name": "T9", "weights": weights}
    return pulling(names, [("umbrella", "distance", "1 2", {**s, "init": 0.06, "k": 400}), ("umbrella", "direction", "1 3", {**s, "vec": "1 0.3 -0.2", "init": -0.05, "k": 350}),
                           ("constant-force", "distance", "4 5", {**s, "k": 30}), ("umbrella", "distance", "0 6", {**s, "origin": "3.1 2.9 3.3", "init": 0.08, "k": 300}),
                           ("flat-bottom-high", "distance", "4 7", {**s, "init": 0.08, "k": 330}), ("umbrella", fifth, "1 8", {**s, "vec": "0 0 1", "init": 0.05, "rate": 0.002, "k": 260}),
                           ("umbrella", "distance", "9 10", {**s, "dim": "Y N Y", "init": 0.05, "k": 380}), ("constant-force", "direction", "11 12", {**s, "vec": "0.2 1 0.4", "k": 25})])


def tied(a, tugs):
    """The groups of tugging(), each from the molecule that is nearest to its partner: grompp refuses distances of more than 0.49 of the box. No bead in two groups."""
    sp, at, taken = a.spans(), {}, set()
    for g, (name, pick) in tugs.items():
        size = (sp[name][1] - sp[name][0]) // sp[name][2]
        where = at[PARTNERS[g]] if g in PARTNERS else np.array([3.1, 2.9, 3.3])
        far = {k: np.linalg.norm(near(a.x[mol(name, k, pick)(sp)].mean(0) - where, a.H)) for k in range(size) if (name, k) not in taken or name == "SITES_1"}
        k = min(far, key=far.get)
        at[g], a.groups[g] = a.x[mol(name, k, pick)(sp)].mean(0), mol(name, k, pick)
        taken.add((name, k))
    return a


@system
def tug():
    """Pulling as V79.1 takes it into the launch that moves the beads: at most eight coordinates, no angles, no cylinders, no virtual sites, no bead in two groups. The ordinary window (umbrella) has only one.
    The lines in its files are means over three and four steps."""
    means = {"pull-nstxout": 3, "pull-nstfout": 4, "pull-xout-average": "yes", "pull-fout-average": "yes"}
    return tied(base("tug", {"pcoupl": "C-rescale", **ISO, **tugging("direction"), **means}), TUGS)


CENTRES = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
s: CENTER ATOMS={four} WEIGHTS=1,2,3,1.5
q: CENTER ATOMS={frame}
m: COM ATOMS={ring}
v: CENTER ATOMS={lone}
c1: COM ATOMS={one}
d: DISTANCE ATOMS=c1,s
e: DISTANCE ATOMS=m,q
f: DISTANCE ATOMS=v,c1
g: GYRATION TYPE=RADIUS ATOMS={frame}
a: ANGLE ATOMS=s,c1,q
r: RESTRAINT ARG=d,e,f,g AT=0.5,0.5,0.5,0.4 KAPPA=40,60,50,400
h: METAD ARG=a PACE=2 HEIGHT=1.0 SIGMA=0.2 FILE=HILLS
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""


@system
def tug_bias():
    """The same with PLUMED: centres and a gyration tensor, and no sums over contacts beside them. Then V79.1 takes these forces into the launch that moves the beads, too. Some beads get both, and forces of sites."""
    return tied(biased("tug_bias", CENTRES, tugging("direction-periodic"), four=beads("SITES_1", 0, [0, 1, 3, 4]), frame=beads("SITES_1", 1, slice(0, 5)), lone=beads("RING_1", 1, [3])), TUGS)


@system
def tug_sites():
    """The same with virtual sites of every kind in the groups of the pulling and of PLUMED. A site has no mass and isn't moved by itself: the force on it has to reach the beads that it is made of, so it mustn't come
    later than the step that hands these forces on. Two groups have a site in them that counts nothing, because their centre goes by mass."""
    return tied(biased("tug_sites", CENTRES, {"pcoupl": "C-rescale", **SEMI, **tugging("direction", "1 2 0.5 1 3")}, four=beads("SITES_1", 0, [6, 9, 11, 16]), frame=beads("SITES_1", 1), lone=beads("RING_1", 1, [4])),
                TUG_SITES)


@system
def pull_turns():
    """Two dihedrals whose references turn by 94 degrees forward and by 62 degrees backward in each step, so that they are many turns away from the molecules soon. The force has to follow from the angle between
    the two directions alone. GROMACS takes back one turn at most (STOCK_FACTS.md, 27), and so did V79.0: beyond 720 degrees their forces have the wrong size and sign. V79.1 takes back all turns."""
    a = tilted("pull_turns", "skew", 7.8, pulling(list(PULLED), [("umbrella", "dihedral", "4 3 3 1 1 2", {"init": 175, "rate": 4700, "k": 60}), ("umbrella", "dihedral", "2 4 4 3 3 5", {"init": -60, "rate": -3100, "k": 50})],
                                                  pull_print_ref_value="yes"))
    a.groups.update(compact(a, [(3, 4), (1, 3), (1, 2), (2, 4), (3, 5)], []))
    return a


@system
def pull_relative():
    """Pulling along the line between two other groups. GROMACS adds a force to those two that nobody ever set (force23 of calculateVectorForces, 2021.7 and the 2026 line): whatever
    another coordinate left there. So no comparison here; the judge takes the slope of the energy (Pull.check)."""
    a = tilted("pull_relative", "skew", 7.8, pulling(list(PULLED), [("umbrella", "direction-relative", "5 6 3 1", {"start": "yes", "init": 0.05, "k": 310}),
                                                                    ("constant-force", "direction-relative", "6 3 5 1", {"start": "yes", "dim": "Y Y N", "k": 25})]))
    a.groups.update(PULLED)
    return a


@system
def pull_plate():
    """Two molecules pulled against the part of a plate below them, one more against the whole plate; centres seen from those one step earlier; membrane coupling."""
    parts = [(slab_1(T12, (14, 14), 0.5, k=150.0), 1), (chain_a(T12), 4), (ring_1(T12, charged=True), 5)]
    names = [{"name": "SLAB_1", "pbcatom": 106}, {"name": "P2", "pbcatom": 220}, {"name": "P3", "pbcatom": 252}, {"name": "P4", "pbcatom": 263}]
    s = {"start": "yes"}
    coords = [("umbrella", "cylinder", "1 2", {**s, "vec": "0 0 1", "init": 0.08, "rate": 0.001, "k": 500}), ("constant-force", "cylinder", "1 3", {**s, "vec": "0 0 1", "k": 30}),
              ("umbrella", "direction", "1 4", {**s, "vec": "0 0 1", "init": -0.05, "k": 400})]
    return System("pull_plate", np.array([7.0, 7.0, 7.8]), parts, types(12), fill=["T0", "T3"], ions=(20, 20),
                  mdp={"pcoupl": "C-rescale", **SEMI, **pulling(names, coords, pull_cylinder_r=1.6, pull_pbc_ref_prev_step_com="yes")},
                  groups={"P2": mol("CHAIN_A", 1), "P3": mol("CHAIN_A", 3), "P4": mol("RING_1", 0)})


@system
def umbrella():
    """A window of umbrella sampling as people run it every day: one molecule held at its height above a plate, reference at rest, mesh, membrane coupling, a line of the pulling now and then. The other systems with
    pulling don't last: they have to stop when a distance passes 0.49 of the box. This one gets a SIGTERM, too: with -deffnm alone, as in our job files, GROMACS refuses to append to the files of the pulling, so
    until 26 December 2026 such a run ended with an error when the launcher started it again, and no test had ever done that."""
    parts = [(slab_1(T12, (14, 14), 0.5, k=150.0), 1), (chain_a(T12), 4), (ring_1(T12, charged=True), 5)]
    a = System("umbrella", np.array([7.0, 7.0, 9.6]), parts, types(12), fill=["T0", "T3"], ions=(20, 20),
               mdp={**MESH, "pcoupl": "C-rescale", **SEMI, **pulling([{"name": "SLAB_1", "pbcatom": 106}, "HELD"], [("umbrella", "distance", "1 2", {"dim": "N N Y", "start": "yes", "k": 1000})],
                                                                     pull_nstxout=10, pull_nstfout=10, pull_pbc_ref_prev_step_com="yes")})
    sp, plate = a.spans(), a.x[a.spans()["SLAB_1"][0] :][:196].mean(0)
    far = [abs(near(a.x[mol("CHAIN_A", k)(sp)].mean(0) - plate, a.H)[2]) for k in range(4)]
    a.groups["HELD"] = mol("CHAIN_A", int(np.argmin(np.abs(np.array(far) - 2.2))))                  # neither in the plate nor near half of the box
    return a


@system
def pull_origin():
    """An angle and a dihedral that begin at a fixed point. GROMACS (low_get_pull_coord_dr, 2021.7 and the 2026 line) lets the other two distances begin there as well, so no comparison;
    the judge takes the slope of the energy. And a cylinder along -z: the radial forces of make_cyl_refgrps have the wrong sign in one term for every axis but +x, +y and +z. It has to
    come first, for the same function of the 2026 line stops at any other order."""
    parts = [(slab_1(T12, (14, 14), 0.5, k=150.0), 1), (chain_a(T12), 4), (ring_1(T12, charged=True), 5)]
    names = [{"name": "SLAB_1", "pbcatom": 106}, {"name": "P2", "pbcatom": 220}, {"name": "P3", "pbcatom": 268}, {"name": "P4", "pbcatom": 278}]      # none farther from the next than 0.49 of the box
    s, o = {"start": "yes"}, {"start": "no", "origin": "3.1 0.6 0.6"}                   # with start = yes grompp measures the angle in the same way and writes a wrong value into the input
    coords = [("umbrella", "cylinder", "1 2", {**s, "vec": "0 0 -1", "init": 0.5, "rate": 0.001, "k": 400}), ("umbrella", "direction", "1 4", {**s, "vec": "0 0 1", "init": -0.05, "k": 400}),
              ("umbrella", "angle", "0 2 3 4", {**o, "init": 115, "k": 210}), ("constant-force", "dihedral", "0 2 2 3 3 4", {**o, "k": 11})]
    return System("pull_origin", np.array([7.0, 7.0, 7.8]), parts, types(12), fill=["T0", "T3"], ions=(20, 20), mdp=pulling(names, coords, pull_cylinder_r=1.6, pull_pbc_ref_prev_step_com="yes"),
                  groups={"P2": mol("CHAIN_A", 1), "P3": mol("RING_1", 1), "P4": mol("RING_1", 3)})


# ---- PLUMED
def beads(name, k=0, pick=None):
    """Numbers of the beads of one molecule as PLUMED counts them."""
    def f(sp):
        i = mol(name, k, pick)(sp) + 1
        return f"{i[0]}-{i[-1]}" if len(i) > 1 and (np.diff(i) == 1).all() else ",".join(map(str, i))
    return f


def script(text, **who):
    """A PLUMED script; {name} stands for the beads of who[name]."""
    return lambda sp: text.format(**{k: v(sp) for k, v in who.items()})


WHO = {"one": beads("CHAIN_A", 0), "two": beads("CHAIN_A", 1), "ring": beads("RING_1", 0), "rod": beads("ROD_1", 0), "sites": beads("SITES_1", 0, [11, 13, 16]), "tail": beads("CHAIN_A", 0, slice(0, 6)),
       "head": beads("CHAIN_A", 0, slice(8, 16)), "atom": beads("CHAIN_A", 1, [3]), "solvent": beads("SITES_1", 1)}

METAD_2D = """RESTART
UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
all: GROUP NDX_FILE=../index.ndx NDX_GROUP=CHAIN_A
WHOLEMOLECULES ENTITY0={one} ENTITY1={two}
tail: COM ATOMS={tail}
head: COM ATOMS={head}
c1: COM ATOMS={one}
c2: COM ATOMS={two}
rg: GYRATION TYPE=RADIUS ATOMS={one}
asph: GYRATION TYPE=ASPHERICITY ATOMS={one}
acyl: GYRATION TYPE=ACYLINDRICITY ATOMS={two}
wall: UPPER_WALLS ARG=rg AT=0.9 KAPPA=1000 EXP=2
d: DISTANCE ATOMS=tail,head NOPBC
z: DISTANCE ATOMS=c1,c2 COMPONENTS
zz: COMBINE ARG=z.z PERIODIC=-3.9,3.9
az: MATHEVAL ARG=z.z FUNC=abs(x) PERIODIC=NO
cn: COORDINATION GROUPA={one} GROUPB={two},{solvent} R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.6 NL_STRIDE=5
ncn: MATHEVAL ARG=cn FUNC=x/30 PERIODIC=NO
m: METAD ARG=az,ncn PACE=2 HEIGHT=1.0 SIGMA=1.0,0.1 GRID_MIN=0,-1 GRID_MAX=8,8 GRID_BIN=80,180 CALC_RCT RCT_USTRIDE=2 FILE=HILLS_METAD
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
DUMPMASSCHARGE FILE=mcfile ONLY_MASSES
ENDPLUMED
"""

WALKERS = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={one}
c1: COM ATOMS={one}
s: CENTER ATOMS={sites} WEIGHTS=1,2,3
z: DISTANCE ATOMS=c1,s COMPONENTS
az: CUSTOM ARG=z.z FUNC=abs(x) PERIODIC=NO
low: CUSTOM ARG=z.x,z.y FUNC=min(abs(x),abs(y)) PERIODIC=NO
up: CUSTOM ARG=z.z FUNC=step(x) PERIODIC=NO
zd: ZDISTANCES GROUPA={rod} GROUPB=c1 LOWEST HIGHEST LOWMEM
cn: COORDINATION GROUPA={tail} GROUPB={head},{two} SWITCH={{RATIONAL R_0=0.6 NN=6 MM=12 D_MAX=1.6 NOSTRETCH}}
vol: VOLUME
cell: CELL
w1: UPPER_WALLS ARG=az,low AT=0.9,0.3 KAPPA=400,300 EXP=2,2
w2: LOWER_WALLS ARG=az,zd.lowest AT=2.8,1.0 KAPPA=300,20 EXP=2,2
r1: RESTRAINT ARG=vol,cell.cz AT=380.0,7.4 KAPPA=0.4,120
m: METAD ARG=az PACE=2 HEIGHT=1.2 SIGMA=0.15 BIASFACTOR=70 TEMP=300 GRID_MIN=0 GRID_MAX=6 GRID_BIN=600 CALC_RCT RCT_USTRIDE=2 FILE=HILLS WALKERS_N=4 WALKERS_ID=0 WALKERS_DIR=. WALKERS_RSTRIDE=4
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""

LEARNED = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={one} ENTITY1={two}
c1: COM ATOMS={one}
c2: COM ATOMS={two}
rg: GYRATION ATOMS={one}
d1: DISTANCE ATOMS=c1,c2 COMPONENTS
d2: DISTANCE ATOMS=c1,{atom}
cn: COORDINATION GROUPA={one} GROUPB={two} R_0=0.6 NN=6 MM=12
cv: PYTORCH_MODEL FILE=../model.ptc ARG=rg,d2,cn,d1.x,d1.y,d1.z
up: UPPER_WALLS ARG=cv.node-0 AT=-0.3 KAPPA=200 EXP=2
lo: LOWER_WALLS ARG=cv.node-0,cv.node-1 AT=0.3,0.4 KAPPA=200,150 EXP=2,2
m: METAD ARG=cv.node-0,cv.node-1 PACE=2 HEIGHT=1.2 SIGMA=0.05,0.05 BIASFACTOR=200 FILE=HILLS
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""

OPES = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={one} ENTITY1={two}
c1: COM ATOMS={one}
c2: COM ATOMS={two}
d: DISTANCE ATOMS=c1,c2
rg: GYRATION ATOMS={two}
o: OPES_METAD ARG=d,rg PACE=2 BARRIER=40 SIGMA=0.1,0.05 TEMP=300 FILE=KERNELS STATE_WFILE=STATE STATE_WSTRIDE=4 STORE_STATES
t: OPES_METAD_EXPLORE ARG=rg PACE=3 BARRIER=20 SIGMA=0.05 TEMP=300 FILE=KERNELS_2
w: UPPER_WALLS ARG=d AT=2.0 KAPPA=100
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""

PRINTS = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES STRIDE=4 ENTITY0={one}
c1: COM ATOMS={one}
c2: COM ATOMS={two}
d: DISTANCE ATOMS=c1,c2
now: TIME
PRINT STRIDE=4 ARG=d FILE=COLVAR FMT=%14.8f
PRINT STRIDE=3 ARG=now FILE=TIMES FMT=%14.8f
"""

STOPS = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
c1: COM ATOMS={one}
c2: COM ATOMS={two}
d: DISTANCE ATOMS=c1,c2
r: RESTRAINT ARG=d AT=1.5 KAPPA=300
now: TIME
PRINT STRIDE=1 ARG=d,r.bias FILE=COLVAR FMT=%14.8f
COMMITTOR ARG=now STRIDE=1 BASIN_LL1=0.199 BASIN_UL1=1000 FILE=END
"""

ENERGY = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
e: ENERGY
c1: COM ATOMS={one}
c2: COM ATOMS={two}
d: DISTANCE ATOMS=c1,c2
r: RESTRAINT ARG=e AT={level} KAPPA=0.0001
m: METAD ARG=e,d PACE=2 HEIGHT=1.2 SIGMA=100,0.1 BIASFACTOR=20 TEMP=300 FILE=HILLS
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""


def hills(fields, centres, sigma, height, biasf):
    """A HILLS file as METAD writes it."""
    out = "#! FIELDS time " + " ".join(fields) + " " + " ".join("sigma_" + f for f in fields) + " height biasf\n#! SET multivariate false\n#! SET kerneltype stretched-gaussian\n"
    for k, c in enumerate(centres):
        out += f"{0.5 * (k + 1):22.16g} " + " ".join(f"{v:22.16g}" for v in (*c, *sigma, height, biasf)) + "\n"
    return out


def biased(name, text, mdp, start=None, late=None, swell=1.0, **more):
    return base(name, mdp, plumed=script(text, **WHO, **more), start=start, late=late, swell=swell)


@system
def bias_stiff():
    """The first number is a radius of gyration of a ring of constraints: it hardly changes, and what changes in it is mostly rounding (cv_9: 6e-8 nm on a V100)."""
    return biased("bias_stiff", """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={one}
c1: COM ATOMS={one}
stiff: GYRATION TYPE=GTPC_2 ATOMS={ring}
d: DISTANCE ATOMS=c1,{atom}
r: RESTRAINT ARG=d AT=1.0 KAPPA=200
PRINT STRIDE=1 ARG=stiff,d,r.bias FILE=COLVAR FMT=%14.9f
""", {})


@system
def bias_metad():
    """Metadynamics of two variables like the lab's script: grid, reweighting factor, walls, neighbour list, whole molecules; cubic pressure coupling."""
    old = [(1.2 + 1.1 * np.sin(0.7 * k) + 0.03 * k, 0.05 + 0.2 * np.cos(0.31 * k)) for k in range(60)]
    return biased("bias_metad", METAD_2D, {"pcoupl": "C-rescale", **ISO}, start={"HILLS_METAD": hills(("az", "ncn"), old, (1.0, 0.1), 1.0, -1)})


CONTACTS = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
a: GROUP NDX_FILE=../index.ndx NDX_GROUP=Molecules
b: GROUP NDX_FILE=../index.ndx NDX_GROUP=Fluid_1
c: GROUP NDX_FILE=../index.ndx NDX_GROUP=Fluid_2
one: COORDINATION GROUPA=a GROUPB=b R_0=0.55 NN=6 MM=12 NLIST NL_CUTOFF=1.35 NL_STRIDE=4
two: COORDINATION GROUPA=c R_0=0.5 D_0=0.1 NN=8 MM=16 NLIST NL_CUTOFF=1.2 NL_STRIDE=3
three: COORDINATION GROUPA=b GROUPB=c PAIR R_0=0.7 NLIST NL_CUTOFF=2.6 NL_STRIDE=5
four: COORDINATION GROUPA=c GROUPB=a R_0=0.6 NLIST NL_CUTOFF=0.9 NL_STRIDE=2 NOPBC
pull: RESTRAINT ARG=one,two AT=0,0 KAPPA=0.02,0.02 SLOPE=1,-0.5
m: METAD ARG=three,four PACE=2 HEIGHT=1.0 SIGMA=0.3,2 FILE=HILLS
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%14.8f
"""


CARD = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
a: GROUP NDX_FILE=../index.ndx NDX_GROUP=Molecules
b: GROUP NDX_FILE=../index.ndx NDX_GROUP=Fluid_1
sorted: GROUP NDX_FILE=../index.ndx NDX_GROUP=Sorted_1
c: GROUP NDX_FILE=../index.ndx NDX_GROUP=Fluid_2
o: GROUP NDX_FILE=../index.ndx NDX_GROUP=Overlap
shared: GROUP NDX_FILE=../index.ndx NDX_GROUP=Shared
g: CENTER ATOMS=b
m: COM ATOMS=a
w: CENTER ATOMS={one} WEIGHTS={weights}
h: COM ATOMS={head}
t: COM ATOMS={tail}
u: COM ATOMS={rod}
wide: GYRATION TYPE=RADIUS ATOMS=c
long: GYRATION TYPE=RADIUS ATOMS={two}
flat: GYRATION TYPE=ASPHERICITY ATOMS={one} MASS_WEIGHTED
far: DISTANCE ATOMS=m,g COMPONENTS
d: DISTANCE ATOMS=w,u COMPONENTS
k: ANGLE ATOMS=h,w,t
one: COORDINATION GROUPA=a GROUPB=b R_0=0.55 NN=6 MM=12 NLIST NL_CUTOFF=0.9 NL_STRIDE=4
two: COORDINATION GROUPA=c SWITCH={{RATIONAL R_0=0.5 D_0=0.1 NN=8 MM=16 D_MAX=1.2}}
both: COORDINATION GROUPA=b GROUPB=o R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.0 NL_STRIDE=3
pull: RESTRAINT ARG=one,two,long AT=0,0,0.5 KAPPA=0.02,0.02,300 SLOPE=1,-0.5,0
wall: UPPER_WALLS ARG=flat AT=0 KAPPA=200
meta: METAD ARG=d.z,both PACE=2 HEIGHT=1.0 SIGMA=0.3,2 FILE=HILLS
PRINT STRIDE=1 ARG=wide,long,flat,far.x,far.y,far.z,d.x,d.y,d.z,k,one,two,both,pull.bias,wall.bias,meta.bias FILE=COLVAR FMT=%18.10f
"""


@system
def bias_card():
    """Only what the engine may calculate on its card for PLUMED (from V79.1 on; contract, section 9): centres, gyration tensors and sums over contacts of large groups in a box that changes its size. The beads
    of two groups are spread over the whole box and stand in the script in any order: PLUMED makes them whole in this order, so it decides where their centre lies. Two groups of contacts share beads."""
    def some(name, n, skip=0, seed=5):
        return lambda sp: np.random.default_rng(seed).permutation(np.arange(*sp[name][:2]))[skip : skip + n]
    a = base("bias_card", {"pcoupl": "C-rescale", **SEMI}, plumed=script(CARD, **WHO, weights=lambda sp: ",".join(f"{1 + 0.13 * (7 * k % 11):.2f}" for k in range(16))))
    a.groups.update({"Molecules": lambda sp: np.concatenate([np.arange(*sp[k][:2]) for k in ("CHAIN_A", "SITES_1", "RING_1", "ROD_1")]), "Fluid_1": some("BEAD_1", 400), "Fluid_2": some("BEAD_2", 300),
                     "Sorted_1": lambda sp: np.sort(some("BEAD_1", 400)(sp)), "Overlap": some("BEAD_1", 300, 250), "Shared": some("BEAD_1", 150, 250)})
    return a


UNITS = """UNITS LENGTH=A ENERGY=kcal/mol TIME=fs
a: COM ATOMS={one}
b: COM ATOMS={two}
c: COM ATOMS={rod}
g: GYRATION TYPE=RADIUS ATOMS={one}
d: DISTANCE ATOMS=a,b COMPONENTS
e: DISTANCE ATOMS=b,c
t: TORSION ATOMS={bend}
n: COORDINATION GROUPA={one} GROUPB={two},{solvent} R_0=6.0 NN=6 MM=12 NLIST NL_CUTOFF=16 NL_STRIDE=5
r: RESTRAINT ARG=g,n AT=5,0 KAPPA=0.5,0.01
w: UPPER_WALLS ARG=e AT=2 KAPPA=0.05
m: METAD ARG=d.z,t PACE=2 HEIGHT=0.2 SIGMA=2.5,0.35 GRID_MIN=-60,-pi GRID_MAX=60,pi FILE=HILLS
PRINT STRIDE=1 ARG=* FILE=COLVAR FMT=%18.10f
"""


@system
def bias_units():
    """Other units: PLUMED turns the positions and the box that it gets into Angstrom in single precision, so all its numbers change in the eighth digit."""
    return biased("bias_units", UNITS, {"pcoupl": "Parrinello-Rahman", **ISO}, bend=beads("CHAIN_A", 1, [1, 4, 8, 12]))


@system
def bias_contacts():
    """Numbers of contacts from PLUMED's lists of neighbours, in every way that it can make them: two groups, one group, pairs, without periodic images; large groups in a tilted box that changes its size, lists
    that are made again every few steps. The image has a faster way to make them (25 December 2026); the judge asks PLUMED as it was."""
    a = tilted("bias_contacts", "skew", 7.8, {"pcoupl": "C-rescale", **ISO}, plumed=script(CONTACTS))
    a.groups.update({"Molecules": lambda sp: np.concatenate([np.arange(*sp[k][:2]) for k in ("CHAIN_A", "SITES_1", "RING_1", "ROD_1")]),
                     "Fluid_1": lambda sp: np.arange(*sp["BEAD_1"][:2])[:900], "Fluid_2": lambda sp: np.arange(*sp["BEAD_2"][:2])[:900]})
    return a


@system
def bias_walkers():
    """Well-tempered metadynamics for four walkers that share a folder, three of them with some hills already; walls, sites under a bias, restraints on the volume and an edge; membrane
    coupling."""
    others = {f"HILLS.{k}": hills(("az",), [(0.7 + 0.4 * i + 0.13 * k,) for i in range(5)], (0.15,), 1.2 - 0.1 * k, 70) for k in (1, 2, 3)}
    return biased("bias_walkers", WALKERS, {**MESH, "pcoupl": "C-rescale", **SEMI}, start=others)


@system
def bias_learned():
    """A learned variable (TorchScript), walls and metadynamics on it; Parrinello-Rahman."""
    return biased("bias_learned", LEARNED, {"pcoupl": "Parrinello-Rahman", **SEMI})


@system
def bias_opes():
    """OPES in two flavours."""
    return biased("bias_opes", OPES, {"pcoupl": "C-rescale", **ISO})


@system
def bias_squeeze():
    """The box of squeeze under OPES: steps that have to be done again because a list was full are no new steps for PLUMED."""
    return biased("bias_squeeze", OPES, {"pcoupl": "C-rescale", **ISO}, late=SQUEEZE, swell=1.06)


SQUEEZED = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={one} ENTITY1={two}
c1: COM ATOMS={one}
c2: COM ATOMS={two}
d: DISTANCE ATOMS=c1,c2
r: RESTRAINT ARG=d AT=2.0 KAPPA=100
"""


@system
def squeeze_energy():
    """The box of squeeze with a bias on the potential energy in every step. V79.2 RC1 gave a step up after its launch when the box had left the range of its plans, kept the plans and made the step again: what the
    first try had added to the energies was still there, so PLUMED got twice the energy (found by SOLIS on 27 December 2026; in bias_squeeze and cv_56 the forces counted twice). Only runs without output on the way show it."""
    return biased("squeeze_energy", SQUEEZED + "e: ENERGY\nq: RESTRAINT ARG=e AT={level} KAPPA=0.000001\nPRINT STRIDE=1 ARG=d,e,r.bias,q.bias FILE=COLVAR FMT=%14.8f\n", {"pcoupl": "C-rescale", **ISO}, late=SQUEEZE, swell=1.06,
                  level=lambda sp: "-31000")


@system
def squeeze_tens():
    """The same box with a bias in every tenth step, the steps of the barostat: there the virial of a step that is given up counted twice, and the box went wrong."""
    return biased("squeeze_tens", SQUEEZED.replace("ENTITY1={two}", "ENTITY1={two} STRIDE=10").replace("KAPPA=100", "KAPPA=100 STRIDE=10") + "PRINT STRIDE=10 ARG=d,r.bias FILE=COLVAR FMT=%14.8f\n",
                  {"pcoupl": "C-rescale", **ISO}, late=SQUEEZE, swell=1.06)


@system
def leap_card():
    """Each edge grows by 4 to 5 % at every coupling, and the waves of a direct sum are made for 3 %. PLUMED's centres and its gyration tensor come from the card, in front of the pair forces: the loop sees the new box while the
    forces of the step are still being calculated with waves that don't fit. Then they raise a flag in a step that is given up anyway (the limit that ORION named for V79.2 RC2)."""
    return biased("leap_card", SQUEEZED + "rg: GYRATION ATOMS={two}\ns: RESTRAINT ARG=rg AT=0.5 KAPPA=300\nPRINT STRIDE=1 ARG=d,rg,r.bias,s.bias FILE=COLVAR FMT=%14.8f\n", {**MESH, "pcoupl": "Berendsen", **ISO},
                  late={"tau-p": 1.0, "ref-p": -2250.0})


@system
def bias_nothing():
    """A script that only prints, every fourth step; the time on others, for which PLUMED needs no bead."""
    return biased("bias_nothing", PRINTS, {})


@system
def bias_stop():
    """PLUMED asks for the end after 0.2 ps, in step 10. GROMACS ignores that, its patched versions and V79 end the run there."""
    return biased("bias_stop", STOPS, {})


@system
def bias_energy():
    """A bias on the potential energy: all forces and the virial are scaled. GROMACS' own interface can't do that, only its patched versions."""
    return biased("bias_energy", ENERGY, {"pcoupl": "C-rescale", **ISO}, level=lambda sp: "-31000")


# ---------------------------------------------------------------------------------------------------------------- dihedrals over straight angles
AXIS = (1.0e-4, 2.0e-4, 3.0e-4, 3.35e-4, 3.6e-4, 4.0e-4, 4.5e-4, 4.8e-4, 5.0e-4, 6.0e-4, 1.0e-3, 3.0e-3)      # nm: stock has limits at 3.45e-4 and 4.88e-4
TURNS = ([("dihedrals", 1, 35.0, 0.6, 2)], [("dihedrals", 9, 10.0, 0.45, 1), ("dihedrals", 9, 80.0, 0.25, 3)], [("dihedrals", 2, 60.0, 0.35)], [("dihedrals", 3, 0.25, 0.4, -0.2, 0.15, 0.0, 0.0)],
         [("dihedrals", 4, 180.0, 1.0, 1)], [("dihedrals", 5, 0.6, -0.15, 0.1, 0.02)], [("dihedral_restraints", 1, 90.0, 5.0, 0.35)])      # weak, so that no force passes 8,192, where sums on the engine's grid end to be exact


def on_axis(k, bent):
    """One kind of dihedral over straight angles. bent: five beads, the ends in line with their neighbours, the middle with an angle of 120 degrees. Else four beads in one line. A million times
    heavier than others, so that they stay where they are."""
    b, c = 0.40, np.array([0.5, np.sqrt(0.75), 0.0])
    x = b * np.array([[-2, 0, 0], [-1, 0, 0], [0, 0, 0], c, 2 * c]) if bent else b * np.arange(4)[:, None] * [1.0, 0.0, 0.0]
    m = Molecule(f"{'POLY' if bent else 'ROD'}_{k + 1}", [(T12[j], 0.0, 7.2e7) for j in range(len(x))], x, 3)
    for j in range(len(x) - 1):
        m.add("bonds", j + 1, j + 2, 1, b, 1250.0)
    for j in range(len(x) - 3):
        for section, *how in TURNS[k]:
            m.add(section, j + 1, j + 2, j + 3, j + 4, *how)
    return m


def ends_on_axes(spans, x, v):
    """Puts the ends of these molecules beside the axis through the next two beads: every copy has distances and angles of its own."""
    for name, (first, last, n) in spans.items():
        for copy, k in enumerate(range(first, last, n) if name[:4] in ("POLY", "ROD_") else ()):
            y, a = x[k : k + n], np.radians(17.0 + 37.0 * copy)
            v[k : k + n] = 0.0
            for end, mid, far, turn, d in ((0, 1, 2, a, AXIS[copy % 12]), (n - 1, n - 2, n - 3, -0.4 * a, AXIS[(copy + 5) % 12])):
                e = (y[mid] - y[far]) / np.linalg.norm(y[mid] - y[far])
                u = y[n - 2] - y[1] if n == 5 else np.eye(3)[np.abs(e).argmin()]
                u = u - (u @ e) * e
                u /= np.linalg.norm(u)
                y[end] = y[mid] + np.sqrt(0.16 - d * d) * e + d * (np.cos(turn) * u + np.sin(turn) * np.cross(e, u))


@system
def straight():
    """Dihedrals of every kind with one or both ends so close to the axis that stock limits the force, in two ways (beadjudge/bonded.py, SOFT). In real molecules this happens once in millions of steps.
    Which way depends on the step: some have energies (every fourth), some only a virial (every fifth, for the barostat), the others neither."""
    return System("straight", np.array([7.0, 7.2, 7.4]), [(on_axis(k, bent), 12) for bent in (True, False) for k in range(len(TURNS))], types(12), fill=["T0", "T3"], density=8.7, shape=ends_on_axes,
                  mdp={"pcoupl": "C-rescale", "tau-p": 5.0, "compressibility": 3e-4, "ref-p": 1.0, "nstpcouple": 5, "nstenergy": 4, "nstcalcenergy": 4})
