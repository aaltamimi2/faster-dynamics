"""Reader for GROMACS run input files (.tpr) of tpx version 119 to 140 (GROMACS 2020 to 2026), single or double precision.

Written from the file format in GROMACS's tpxio.cpp. It shares no code with the engine's loader, so a topology that both read the same
way was read right. Anything this reader doesn't know stops it: a silent gap would make the judge blind.

read(path) -> Tpr      raw contents: input parameters `ir`, molecule types, blocks, groups, positions, velocities, box
flatten(tpr) -> dict   one entry per atom and per interaction of the whole system, in FP64
"""
import struct
from types import SimpleNamespace

import numpy as np


class TprError(Exception):
    pass


# Interaction types in file order, with the tpx version that added the type (0: always there), and their parameters: r = real, i = int.
# "-" marks types that carry no parameters in the versions read here. Terms in brackets are there twice from version 134 on (state B).
_TYPES = [
    ("BONDS", 0, "rrrr"), ("G96BONDS", 0, "rrrr"), ("MORSE", 0, "rrrrrr"), ("CUBICBONDS", 0, "rrr"), ("CONNBONDS", 0, "-"), ("HARMONIC", 0, "rrrr"),
    ("FENEBONDS", 0, "rr"), ("TABBONDS", 0, "rir"), ("TABBONDSNC", 0, "rir"), ("RESTRBONDS", 70, "rrrrrrrr"), ("ANGLES", 0, "rrrr"), ("G96ANGLES", 0, "rrrr"),
    ("RESTRANGLES", 98, "(rr)"), ("LINEAR_ANGLES", 76, "rrrr"), ("CROSS_BOND_BONDS", 0, "rrr"), ("CROSS_BOND_ANGLES", 0, "rrrr"), ("UREY_BRADLEY", 0, "rrrrrrrr"),
    ("QANGLES", 0, "rrrrrr"), ("TABANGLES", 0, "rir"), ("PDIHS", 0, "rrrri"), ("RBDIHS", 0, "rrrrrrrrrrrr"), ("RESTRDIHS", 98, "(rr)"), ("CBTDIHS", 98, "(rrrrrr)"),
    ("FOURDIHS", 0, "rrrrrrrrrrrr"), ("IDIHS", 0, "rrrr"), ("PIDIHS", 0, "rrrri"), ("TABDIHS", 0, "rir"), ("CMAP", 65, "ii"), ("GB12", 60, "-"), ("GB13", 61, "-"),
    ("GB14", 61, "-"), ("GBPOL", 72, "-"), ("NPSOLVATION", 72, "-"), ("LJ14", 0, "rrrr"), ("COUL14", 0, "-"), ("LJC14_Q", 0, "rrrrr"), ("LJC_PAIRS_NB", 0, "rrrr"),
    ("LJ", 0, "rr"), ("BHAM", 0, "rrr"), ("LJ_LR", 0, "-"), ("BHAM_LR", 0, "-"), ("DISPCORR", 0, "-"), ("COUL_SR", 0, "-"), ("COUL_LR", 0, "-"), ("RF_EXCL", 0, "-"),
    ("COUL_RECIP", 0, "-"), ("LJ_RECIP", 93, "-"), ("DPD", 0, "-"), ("POLARIZATION", 0, None), ("WATER_POL", 0, "rrrrrr"), ("THOLE_POL", 0, None), ("ANHARM_POL", 76, "rrr"),
    ("POSRES", 0, "rrrrrrrrrrrr"), ("FBPOSRES", 90, "irrrrr"), ("DISRES", 0, "iirrrr"), ("DISRESVIOL", 0, "-"), ("ORIRES", 0, "iiirrr"), ("ORIRESDEV", 0, "-"),
    ("ANGRES", 0, "rrrri"), ("ANGRESZ", 0, "rrrri"), ("DIHRES", 0, "rrrrrr"), ("DIHRESVIOL", 0, "-"), ("CONSTR", 0, "rr"), ("CONSTRNC", 0, "rr"), ("SETTLE", 0, "rr"),
    ("VSITE1", 121, "-"), ("VSITE2", 0, "r"), ("VSITE2FD", 118, "r"), ("VSITE3", 0, "rr"), ("VSITE3FD", 0, "rr"), ("VSITE3FAD", 0, "rr"), ("VSITE3OUT", 0, "rrr"),
    ("VSITE4FD", 0, "rrr"), ("VSITE4FDN", 0, "rrr"), ("VSITEN", 0, "ir"), ("COM_PULL", 0, "-"), ("DENSITYFITTING", 117, "-"), ("EQM", 0, "-"), ("ENNPOT", 137, "-"),
    ("EPOT", 0, "-"), ("EKIN", 0, "-"), ("ETOT", 0, "-"), ("ECONSERVED", 0, "-"), ("TEMP", 0, "-"), ("VTEMP", 69, "-"), ("PDISPCORR", 66, "-"), ("PRES", 0, "-"),
    ("DVDL_CONSTR", 0, "-"), ("DVREMAIN", 0, "-"), ("DKDL", 0, "-"), ("DVDL_COUL", 79, "-"), ("DVDL_VDW", 79, "-"), ("DVDL_BONDED", 79, "-"), ("DVDL_RESTRAINT", 79, "-"),
    ("DVDL_TEMP", 79, "-"),
]
# number of atoms per interaction
NATOMS = {"BONDS": 2, "G96BONDS": 2, "MORSE": 2, "CUBICBONDS": 2, "FENEBONDS": 2, "RESTRBONDS": 2, "HARMONIC": 2, "ANGLES": 3, "G96ANGLES": 3, "RESTRANGLES": 3, "LINEAR_ANGLES": 3,
          "UREY_BRADLEY": 3, "QANGLES": 3, "PDIHS": 4, "RBDIHS": 4, "RESTRDIHS": 4, "CBTDIHS": 4, "FOURDIHS": 4, "IDIHS": 4, "PIDIHS": 4, "CMAP": 5, "LJ14": 2, "LJC14_Q": 2, "LJC_PAIRS_NB": 2,
          "CONSTR": 2, "CONSTRNC": 2, "SETTLE": 3, "POSRES": 1, "FBPOSRES": 1, "DIHRES": 4, "ANGRES": 4, "ANGRESZ": 2, "DISRES": 2, "ORIRES": 2, "CONNBONDS": 2,
          "VSITE1": 2, "VSITE2": 3, "VSITE2FD": 3, "VSITE3": 4, "VSITE3FD": 4, "VSITE3FAD": 4, "VSITE3OUT": 4, "VSITE4FD": 5, "VSITE4FDN": 5, "VSITEN": 2}
SITES = ("VSITE1", "VSITE2", "VSITE2FD", "VSITE3", "VSITE3FD", "VSITE3FAD", "VSITE3OUT", "VSITE4FD", "VSITE4FDN", "VSITEN")      # in the order in which GROMACS places them
GROUPS = ("tc", "energy", "acc", "freeze", "user1", "user2", "com", "xtc", "orires", "qmmm")


class _Body:
    """The body: big endian, strings with a 64-bit length, booleans of one byte."""

    def __init__(self, data, double):
        self.d, self.at, self.real, self.rsize = data, 0, ">f8" if double else ">f4", 8 if double else 4
        self.where = {}                                            # name -> (place in the body, dtype, number): what edit() can change

    def named(self, name, kind, n=1):
        dtype = {"i": ">i4", "l": ">i8", "r": self.real, "d": ">f8", "b": "u1"}[kind]
        self.where[name] = (self.at, dtype, n)
        v = self.arr(dtype, n)
        return v.astype(np.float64 if kind in "rd" else np.int64) if n > 1 else float(v[0]) if kind in "rd" else bool(v[0]) if kind == "b" else int(v[0])

    def raw(self, n):
        if n < 0 or self.at + n > len(self.d):
            raise TprError(f"the file ends inside a field at byte {self.at} of the body")
        self.at += n
        return self.d[self.at - n:self.at]

    def arr(self, dtype, n):
        t = np.dtype(dtype)
        return np.frombuffer(self.raw(t.itemsize * int(n)), dtype=t)

    def i(self):
        return int(self.arr(">i4", 1)[0])

    def l(self):
        return int(self.arr(">i8", 1)[0])

    def r(self):
        return float(self.arr(self.real, 1)[0])

    def f8(self):
        return float(self.arr(">f8", 1)[0])

    def b(self):
        v = self.raw(1)[0]
        if v > 1:
            raise TprError(f"a yes/no field holds {v} at byte {self.at - 1}: the format is not what this reader expects")
        return bool(v)

    def s(self):
        n = int(self.arr(">u8", 1)[0])
        if n > 1 << 20:
            raise TprError(f"a string of {n} characters at byte {self.at}")
        return bytes(self.raw(n)).decode("latin-1")

    def ints(self, n):
        return self.arr(">i4", n).astype(np.int64)

    def reals(self, n):
        return self.arr(self.real, n).astype(np.float64)

    def vecs(self, n):
        return self.reals(3 * int(n)).reshape(-1, 3)


def _tree(b, path=""):
    def value(name):
        t = chr(b.raw(1)[0])
        if t == "O":
            return _tree(b, name + "/")
        if t in "ifld":
            b.where[name] = (b.at, {"i": ">i4", "l": ">i8", "f": ">f4", "d": ">f8"}[t], 1)
        if t == "A":
            return [value(name + "[]") for _ in range(b.i())]
        read = {"s": b.s, "b": b.b, "c": lambda: chr(b.raw(1)[0]), "u": lambda: b.raw(1)[0], "i": b.i, "l": b.l, "f": lambda: float(b.arr(">f4", 1)[0]), "d": b.f8}.get(t)
        if read is None:
            raise TprError(f"unknown value of kind {t!r} in the parameter tree")
        return read()
    out = {}
    for _ in range(b.i()):
        k = b.s()
        out[k] = value(path + k)
    return out


def _params(b, name, ver):
    form = next(f for n, _, f in _TYPES if n == name)
    if form is None:
        raise TprError(f"interaction type {name} is not supported")
    if form == "-" and name not in ("CONNBONDS", "VSITE1"):         # a connection without a force only makes exclusions; a site on one bead sits on it
        raise TprError(f"interaction type {name} should have no parameters of its own")
    if form[:1] == "(":
        form = form[1:-1] * (2 if ver >= 134 else 1)
    return [b.r() if c == "r" else b.i() for c in form.strip("-")]


def _ilists(b, names):
    out = {}
    for n in names:
        k = b.i()
        if k:
            out[n] = b.ints(k)
    return out


def _moltype(b, sym, names, ver):
    m = SimpleNamespace(name=sym[b.i()])
    nr, nres = b.i(), b.i()
    b.where[f"atoms of {m.name}"] = (b.at, None, nr)
    d = np.dtype([("m", b.real), ("q", b.real), ("mB", b.real), ("qB", b.real), ("type", ">u2"), ("typeB", ">u2"), ("ptype", ">i4"), ("resind", ">i4"), ("Z", ">i4")])
    a = b.arr(d, nr)
    m.nr, m.mass, m.charge, m.type = nr, a["m"].astype(float), a["q"].astype(float), a["type"].astype(np.int64)
    m.ptype, m.resind, m.Z = a["ptype"].astype(int), a["resind"].astype(int), a["Z"].astype(int)
    m.b_state = bool((a["m"] != a["mB"]).any() or (a["q"] != a["qB"]).any() or (a["type"] != a["typeB"]).any())      # counts only with free-energy = yes
    m.atomname = [sym[k] for k in b.ints(nr)]
    m.atomtype = [sym[k] for k in b.ints(nr)]
    b.ints(nr)
    m.resname = []
    for _ in range(nres):
        m.resname.append(sym[b.i()])
        b.i(), b.raw(1)
    m.ilist = _ilists(b, names)
    n = b.i()
    b.ints(n + 1)                                                  # charge groups, unused since the Verlet scheme
    nl, ne = b.i(), b.i()
    m.excl_start, m.excl = b.ints(nl + 1), b.ints(ne)
    if nl != nr:
        raise TprError(f"molecule {m.name}: exclusions for {nl} of {nr} atoms")
    return m


PULL_TYPE = ("umbrella", "constraint", "constant-force", "flat-bottom", "flat-bottom-high", "external-potential")
PULL_GEOMETRY = ("distance", "direction", "cylinder", "direction-periodic", "direction-relative", "angle", "dihedral", "angle-axis", "transformation")


def _pull(b, ver):
    p = SimpleNamespace(groups=[], coords=[])
    ng, nc = b.i(), b.i()
    p.cylinder_r, p.constr_tol = b.r(), b.r()
    p.print_com, p.print_ref, p.print_components, p.nstxout, p.nstfout, p.prev_step = b.b(), b.b(), b.b(), b.i(), b.i(), b.b()
    for _ in range(ng):
        g = SimpleNamespace(atoms=b.ints(b.i()))
        g.weights, g.pbcatom = b.reals(b.i()), b.i()
        p.groups.append(g)
    for _ in range(nc):
        c = SimpleNamespace(type=PULL_TYPE[b.i()])
        c.provider = b.s() if c.type == "external-potential" else ""
        c.geometry = PULL_GEOMETRY[b.i()]
        c.group = b.ints(b.i())
        c.dim = b.ints(3)
        c.expression = b.s() if ver >= 124 else ""
        c.origin, c.vec = b.vecs(1)[0], b.vecs(1)[0]
        c.start, c.init, c.rate, c.k, c.kB = b.b(), b.r(), b.r(), b.r(), b.r()
        p.coords.append(c)
    p.xout_average, p.fout_average = b.b(), b.b()
    return p


def _inputrec(b, ver):
    r = SimpleNamespace()
    g = b.named
    r.integrator, r.nsteps, r.init_step = b.i(), g("nsteps", "l"), g("init-step", "l")
    b.i()                                                          # part of the simulation
    r.mts = []
    r.use_mts = ver >= 122 and b.b()
    if r.use_mts:
        r.mts = [(b.i(), b.i()) for _ in range(b.i())]             # (bits of the force groups, factor)
    r.mass_factor = b.r() if ver >= 131 else 1.0
    r.ensemble_t = None                                            # the temperature of the bath for the barostat and PLUMED; None: there is none
    if ver >= 129:
        fixed, t = b.i() == 1, b.r()
        r.ensemble_t = t if fixed else None
    out = {}
    if ver < 139:
        out["nstcalcenergy"] = g("nstcalcenergy", "i")
    r.cutoff_scheme = b.i()
    b.i()
    r.nstlist = g("nstlist", "i")
    b.i()
    b.r()
    r.nstcomm, r.comm_mode = g("nstcomm", "i"), g("comm-mode", "i")
    b.i(), b.i()
    if ver < 139:
        for k in ("nstlog", "nstxout", "nstvout", "nstfout", "nstenergy", "nstxout-compressed"):
            out[k] = g(k, "i")
    r.init_t, r.dt = g("tinit", "d"), g("dt", "d")
    if ver < 139:
        out["x-compression-precision"] = b.r()
    r.verletbuf_tol = g("verlet-buffer-tolerance", "r")
    r.verletbuf_pressure_tol = g("verlet-buffer-pressure-tolerance", "r") if ver >= 133 else -1.0
    r.rlist = g("rlist", "r")
    b.i()
    r.coulombtype, r.coulomb_modifier, r.rcoulomb_switch, r.rcoulomb = g("coulombtype", "i"), g("coulomb-modifier", "i"), b.r(), g("rcoulomb", "r")
    r.vdwtype, r.vdw_modifier, r.rvdw_switch, r.rvdw = b.i(), g("vdw-modifier", "i"), g("rvdw-switch", "r"), g("rvdw", "r")
    r.disp_corr, r.epsilon_r, r.epsilon_rf = g("dispcorr", "i"), g("epsilon-r", "r"), g("epsilon-rf", "r")
    b.r()
    b.r()                                                          # fourierspacing
    r.nk = tuple(int(k) for k in g("fourier-n", "i", 3))
    r.pme_order, r.ewald_rtol, r.ewald_rtol_lj = g("pme-order", "i"), g("ewald-rtol", "r"), b.r()
    r.ewald_geometry, r.epsilon_surface = b.i(), b.r()
    b.i()
    r.continuation = g("continuation", "b")
    r.etc = g("tcoupl", "i")
    b.b()
    r.nsttcouple = g("nsttcouple", "i")
    r.epc, r.epct, r.nstpcouple, r.tau_p = g("pcoupl", "i"), g("pcoupltype", "i"), g("nstpcouple", "i"), g("tau-p", "r")
    r.ref_p, r.compress = g("ref-p", "r", 9).reshape(3, 3), g("compressibility", "r", 9).reshape(3, 3)
    r.refcoord_scaling = g("refcoord-scaling", "i")
    n = b.i() if ver >= 135 else 1                                 # centres of the reference positions: one, or one for each group of comm-grps
    r.posres_com, _ = b.vecs(n), b.vecs(n)
    r.shake_tol = g("shake-tol", "r")
    r.efep = b.i()
    b.i(), b.f8(), b.f8()
    if b.i() > 0:
        raise TprError("free energy perturbation is not supported")
    b.r(), b.i(), b.r(), b.r(), b.b(), b.i(), b.i(), b.i(), b.i(), b.f8(), b.i()
    if ver >= 125:
        b.i(), b.r(), b.r(), b.r()
    b.i()
    if b.b():
        raise TprError("simulated tempering is not supported")
    if b.b():
        raise TprError("expanded ensemble is not supported")
    b.i(), b.i(), b.b(), b.r(), b.r(), b.i(), b.r(), b.r(), b.i()  # distance and orientation restraints
    b.r(), b.r(), b.b(), b.i(), b.r()
    r.constr_alg, r.lincs_order = b.i(), g("lincs-order", "i")
    b.r()
    r.lincs_iter = g("lincs-iter", "i")
    b.r()
    r.ld_seed = g("ld-seed", "l")
    r.deform = b.vecs(3)
    r.cos_accel = b.r()
    b.ints(4), b.reals(4)
    r.extras = []
    r.pull = _pull(b, ver) if b.b() else None
    for what in ("awh", "rotation", "imd"):
        if b.b():
            raise TprError(f"{what} is not supported")
    ngtc = b.i()
    b.i()
    nacc = 0 if 123 <= ver < 126 else b.i()
    nfrz, nener = b.i(), b.i()
    r.ngtc = ngtc
    r.nrdf, r.ref_t, r.tau_t = (np.atleast_1d(np.asarray(g(k, "r", ngtc), float)) for k in ("nrdf", "ref-t", "tau-t"))
    if ver < 129 and r.etc and len(set(r.ref_t.tolist())) == 1:    # older files don't say it
        r.ensemble_t = float(r.ref_t[0])
    r.freeze = b.ints(3 * nfrz).reshape(-1, 3)                     # frozen directions of each freeze group
    if nacc and b.vecs(nacc).any():
        r.extras.append("acceleration")
    if b.ints(nener * nener).any():
        r.extras.append("energy group exclusions")
    ann = b.ints(ngtc)
    pts = b.ints(ngtc)
    for k in pts:
        b.reals(k), b.reals(k)
    if ann.any():
        r.extras.append("annealing")
    r.nwall = b.i()
    r.wall_type, r.wall_r_linpot, r.wall_atomtype, r.wall_density, r.wall_ewald_zfac = b.i(), b.r(), b.ints(2), b.reals(2), b.r()
    if b.i():
        raise TprError("ion swapping is not supported")
    qmmm = b.b()
    b.i(), b.r()
    if qmmm or b.i():
        raise TprError("QM/MM is not supported")
    r.tree = _tree(b)
    r.tree_internal = _tree(b)
    if r.deform.any():
        r.extras.append("deform")
    if r.cos_accel:
        r.extras.append("cos-acceleration")
    for name, m in r.tree.get("applied-forces", {}).items():       # forces from modules of GROMACS. One that this judge doesn't know stops it, too
        if any(k["E0"] for k in m.values()) if name == "electric-field" else m.get("active", True):
            r.extras.append(name)
    if r.use_mts:
        r.extras.append("multiple time steps")
    if ver >= 139:
        o = r.tree.get("output-control", {})
        out = {k: o[k] for k in ("nstcalcenergy", "nstlog", "nstxout", "nstvout", "nstfout", "nstenergy", "nstxout-compressed", "x-compression-precision") if k in o}
    r.out = out
    return r


def _bytes(path):
    """A file, or its contents if they are given."""
    return path if isinstance(path, (bytes, bytearray)) else open(path, "rb").read()


def read(path):
    data = memoryview(_bytes(path))
    path = "this" if isinstance(path, (bytes, bytearray)) else path
    at = 0

    def head(fmt):
        nonlocal at
        v = struct.unpack_from(">" + fmt, data, at)
        at += struct.calcsize(">" + fmt)
        return v[0]

    def text():
        nonlocal at
        head("i")
        n = head("i")
        if not 0 <= n < 4096:
            raise TprError(f"{path} is not a run input file")
        v = bytes(data[at:at + n]).decode("latin-1")
        at += (n + 3) // 4 * 4
        return v

    t = SimpleNamespace(path=str(path), program=text())
    if not t.program.startswith("VERSION"):
        raise TprError(f"{path} is not a run input file")
    size = head("i")
    if size not in (4, 8):
        raise TprError(f"unknown precision {size}")
    t.double, t.version, t.generation = size == 8, head("i"), head("i")
    tag = text()
    if tag != "release":
        raise TprError(f"file tag {tag!r}")
    if not 119 <= t.version <= 140:
        raise TprError(f"tpx version {t.version}: this reader knows 119 to 140")
    t.natoms, ngtc = head("i"), head("i")
    head("i"), head("d" if t.double else "f")
    has = [head("i") for _ in range(6)]                            # input parameters, topology, x, v, f, box
    body = head("q")
    if has != [1, 1, 1, has[3], 0, 1]:
        raise TprError(f"parts present {has}: topology, parameters, positions and box are needed")
    if not 0 <= len(data) - at - body < 4 or any(data[at + body:]):  # filled up with zeros to a multiple of 4 bytes
        raise TprError(f"the body has {len(data) - at} bytes instead of {body}")
    ver, t.body = t.version, body
    b = _Body(data[at:at + body], t.double)
    t.at, t.where = at, b.where
    t.box = b.named("box", "r", 9).reshape(3, 3)
    b.vecs(3)
    t.boxv = b.named("boxv", "r", 9).reshape(3, 3)                 # nm/ps, for Parrinello-Rahman: zero, unless somebody has given grompp an .edr file with -e
    b.reals(ngtc)
    # topology
    sym = [b.s() for _ in range(b.i())]
    t.name = sym[b.i()]
    t.natypes, n = b.i(), b.i()
    names = [k for k, v, _ in _TYPES if v <= ver]
    ftype = [names[k] for k in b.ints(n)]
    t.reppow, t.fudge = b.f8(), b.r()
    t.ftype, t.param = ftype, [_params(b, f, ver) for f in ftype]
    t.moltypes = [_moltype(b, sym, names, ver) for _ in range(b.i())]
    t.blocks = []
    for _ in range(b.i()):
        k, nmol, _natoms = b.i(), b.i(), b.i()
        ra = b.vecs(b.i())
        b.vecs(b.i())
        t.blocks.append(SimpleNamespace(type=k, n=nmol, posres=ra))
    if b.i() != t.natoms or sum(t.moltypes[k.type].nr * k.n for k in t.blocks) != t.natoms:
        raise TprError("the number of atoms in the topology and in the header differ")
    t.between = _ilists(b, names) if b.b() else {}                 # [ intermolecular_interactions ]: numbers of the whole system, and they exclude nothing
    if ver < 128:
        b.ints(b.i())                                              # atomic numbers of the types
    ng, ext = b.i(), b.i()
    t.cmap = b.reals(ng * ext * ext * 4).reshape(ng, ext, ext, 4)  # V, dV/dphi, dV/dpsi, d2V/dphidpsi per degree
    index = {g: b.ints(b.i()) for g in GROUPS}
    gname = [sym[k] for k in b.ints(b.i())]
    t.groupnames = {g: [gname[k] for k in index[g]] for g in GROUPS}
    t.group = {}
    for g in GROUPS:
        k = b.i()
        t.group[g] = b.arr("u1", k).astype(np.int64) if k else np.zeros(t.natoms, np.int64)
    if b.l():
        raise TprError("exclusions between energy groups or molecules are not supported")
    t.x = b.named("x", "r", 3 * t.natoms).reshape(-1, 3)
    t.v = b.named("v", "r", 3 * t.natoms).reshape(-1, 3) if has[3] else np.zeros((t.natoms, 3))
    t.pbc = b.i()
    t.periodic_mols = b.b()
    t.ir = _inputrec(b, ver)
    if t.ir.efep and any(m.b_state for m in t.moltypes):
        raise TprError("free energy perturbation is not supported")
    if b.at != body:
        raise TprError(f"{body - b.at} bytes are left at the end of the file: the format is not what this reader expects")
    return t


# ------------------------------------------------------------------------------------------------------------------- change a file
def heavy_hydrogens(m, factor, lightest):
    """Masses of a molecule type after grompp's mass-repartition-factor: every atom lighter than factor * lightest is raised to it, and its one bonded
    partner gives the difference. Water included."""
    mass, new = m.mass, m.mass.copy()
    bond = [m.ilist[k].reshape(-1, NATOMS[k] + 1)[:, 1:3] for k in ("BONDS", "HARMONIC", "CONSTR") if k in m.ilist]
    if "SETTLE" in m.ilist:
        o = m.ilist["SETTLE"].reshape(-1, 4)[:, 1:]
        bond += [o[:, [0, 1]], o[:, [0, 2]]]
    bond = np.concatenate(bond) if bond else np.zeros((0, 2), int)
    want = factor * lightest
    for a in np.flatnonzero((mass > 0) & (mass < want)):
        near = {int(j if i == a else i) for i, j in bond if a in (i, j)}
        near = {j for j in near if mass[j] >= want}                # rigid water as three constraints: H-H is no chemical bond
        if len(near) != 1:
            raise TprError(f"{m.name}: atom {a} of mass {mass[a]} has {len(near)} heavy partners")
        j = near.pop()
        new[a] = want
        new[j] -= want - mass[a]
        if new[j] < want:
            raise TprError(f"{m.name}: atom {j} would get the mass {new[j]}")
    return new


def edit(path_in, path_out, changes=None, x=None, v=None, box=None, hmr=None):
    """Writes a copy with other settings, or returns its bytes if path_out is None. path_in: a file or its bytes. changes: names as in an .mdp file (see
    _inputrec). hmr: factor for the masses of the hydrogens."""
    t = read(path_in)
    data = bytearray(_bytes(path_in))
    todo = []                                                      # (place in the file, its bytes, the new bytes)

    def put(name, value):
        key = name if name in t.where else "output-control/" + name
        if key not in t.where or t.where[key][1] is None:
            raise TprError(f"{t.path} has no setting {name!r} that can be changed")
        at, dtype, n = t.where[key]
        new = np.broadcast_to(np.asarray(value).reshape(-1) if np.size(value) > 1 else np.asarray(value), n).astype(dtype).tobytes()
        todo.append((t.at + at, len(new), new))
    for k, w in (changes or {}).items():
        put(k, w)
    for k, w in (("x", x), ("v", v)):
        if w is not None:
            put(k, np.asarray(w).reshape(-1))
    if box is not None:
        box = np.asarray(box, float)
        put("box", (np.diag(box) if box.ndim == 1 else box).reshape(-1))
    if hmr is not None:
        lightest = min(m.mass[m.mass > 0].min() for m in t.moltypes)
        size = 32 if not t.double else 48
        for m in t.moltypes:
            at, _, nr = t.where[f"atoms of {m.name}"]
            for a, w in enumerate(heavy_hydrogens(m, hmr, lightest)):
                for off in (0, 16 if t.double else 8):             # mass, mass of the B state
                    new = np.asarray(w).astype(">f8" if t.double else ">f4").tobytes()
                    todo.append((t.at + at + a * size + off, len(new), new))
    for at, size, new in todo:                                     # no field changes its length
        data[at:at + size] = new
    if path_out is None:
        return bytes(data)
    with open(path_out, "wb") as f:
        f.write(data)
    return read(path_out)


# ------------------------------------------------------------------------------------------------------------------- the whole system
KNOWN = {"BONDS", "G96BONDS", "HARMONIC", "FENEBONDS", "RESTRBONDS", "ANGLES", "G96ANGLES", "RESTRANGLES", "UREY_BRADLEY", "PDIHS", "RBDIHS", "RESTRDIHS", "CBTDIHS", "FOURDIHS", "IDIHS", "PIDIHS", "CMAP",
         "LJ14", "LJC14_Q", "CONSTR", "CONSTRNC", "SETTLE", "POSRES", "FBPOSRES", "DIHRES", "CONNBONDS"} | set(SITES) - {"VSITE4FD"}


def _csr(start, idx, off, n_mol, natoms_mol):
    counts = np.tile(np.diff(start), n_mol)
    return counts, (idx[None, :] + (off + natoms_mol * np.arange(n_mol))[:, None]).ravel()


def flatten(t):
    """The whole system in FP64. Interactions of kind K: S[K] = atoms [n, atoms per interaction], S[K + "_p"] = parameters [n, k]."""
    tilted = np.abs(np.tril(t.box, -1)).max() > 0                  # then the box stays a matrix, else three edges
    S = {"n": t.natoms, "box": t.box.astype(float) if tilted else np.diag(t.box).copy(), "x": t.x, "v": t.v, "natypes": t.natypes, "cmap": t.cmap, "fudge": t.fudge, "tpr": t}
    if np.abs(np.triu(t.box, 1)).max() > 0:
        raise TprError("the box vectors don't have the usual form a = (ax 0 0), b = (bx by 0), c = (cx cy cz)")
    if t.reppow != 12.0:
        raise TprError(f"repulsion power {t.reppow}")
    lj = [k for k, f in enumerate(t.ftype) if f == "LJ"]
    if len(lj) != t.natypes ** 2 or lj != list(range(len(lj))):
        raise TprError("the Lennard-Jones table isn't at the start of the parameters")
    tab = np.array([t.param[k] for k in lj]).reshape(t.natypes, t.natypes, 2)
    # stored as 6 C6 and 12 C12 only inside of mdrun; the file has the plain values
    S["c6"], S["c12"] = tab[:, :, 0], tab[:, :, 1]
    per, atoms, molid, names, resn, first_of = {k: [] for k in ("mass", "charge", "type", "ptype")}, {}, [], [], [], []
    ec, ei, off, nm, resid, nres = [], [], 0, 0, [], 0
    reference = {"POSRES": [], "FBPOSRES": []}
    for blk in t.blocks:
        m = t.moltypes[blk.type]
        for k in per:
            per[k].append(np.tile(getattr(m, k), blk.n))
        names += m.atomname * blk.n
        resn += [m.resname[k] for k in m.resind] * blk.n
        resid.append((nres + m.resind[None, :] + len(m.resname) * np.arange(blk.n)[:, None]).ravel())
        nres += len(m.resname) * blk.n
        molid.append(nm + np.repeat(np.arange(blk.n), m.nr))
        shift = off + m.nr * np.arange(blk.n)
        for kind, il in m.ilist.items():
            if kind not in KNOWN:
                raise TprError(f"molecule {m.name} has interactions of type {kind}, which are not supported")
            w = NATOMS[kind] + 1
            il = il.reshape(-1, w)
            if any(t.ftype[p] != kind for p in np.unique(il[:, 0])):
                raise TprError(f"molecule {m.name}: parameters of {kind} have another type")
            at = (il[None, :, 1:] + shift[:, None, None]).reshape(-1, w - 1)
            pa = np.tile(il[:, 0], blk.n)
            a = atoms.setdefault(kind, ([], []))
            a[0].append(at), a[1].append(pa)
            if kind in reference:
                if len(blk.posres) != m.nr * blk.n:
                    raise TprError("reference positions don't cover the restrained molecules")
                reference[kind].append(blk.posres[at[:, 0] - off])
        c, x = _csr(m.excl_start, m.excl, off, blk.n, m.nr)
        ec.append(c), ei.append(x)
        off += m.nr * blk.n
        nm += blk.n
    for kind, il in t.between.items():
        if kind not in KNOWN or kind in reference or kind in SITES or kind.startswith("CONSTR") or kind == "SETTLE":
            raise TprError(f"interactions of type {kind} between molecules are not supported")
        il = il.reshape(-1, NATOMS[kind] + 1)
        if any(t.ftype[p] != kind for p in np.unique(il[:, 0])):
            raise TprError(f"between molecules: parameters of {kind} have another type")
        a = atoms.setdefault(kind, ([], []))
        a[0].append(il[:, 1:]), a[1].append(il[:, 0])
    for k in per:
        S[k] = np.concatenate(per[k])
    S["molid"], S["atomname"], S["resname"], S["resid"] = np.concatenate(molid), names, resn, np.concatenate(resid)
    for kind, (a, p) in atoms.items():
        p = np.concatenate(p)
        S[kind] = np.concatenate(a)
        u, inv = np.unique(p, return_inverse=True)
        S[kind + "_p"] = np.array([t.param[k] for k in u], float)[inv]
    S.pop("CONNBONDS", None)
    if "CONSTRNC" in S:                                            # constraints that make no exclusions: for the motion the same as the others
        both = [q for q in ("CONSTR", "CONSTRNC") if q in S]
        for k in ("", "_p"):
            S["CONSTR" + k] = np.concatenate([S[q + k] for q in both])
    for kind, x in reference.items():
        if x:
            S[kind + "_x"] = np.concatenate(x)
    # exclusions: complete lists, both directions, the atom itself included
    start = np.concatenate([[0], np.cumsum(np.concatenate(ec))])
    idx = np.concatenate(ei)
    i = np.repeat(np.arange(t.natoms), np.diff(start))
    keep = idx > i
    S["excl"] = np.stack([i[keep], idx[keep]], 1)
    if len(np.unique(i[keep] * t.natoms + idx[keep])) != keep.sum() or (idx < i).sum() != keep.sum():
        raise TprError("the exclusions are not symmetric")
    S["tc"], S["com"], S["xtc"], S["freeze"] = t.group["tc"], t.group["com"], t.group["xtc"], t.group["freeze"]
    return S


def summary(t):
    r = t.ir
    lines = [f"{t.name.strip()}: {t.natoms} atoms, {t.program[8:].strip()}, tpx {t.version}, {'double' if t.double else 'single'} precision, box {np.diag(t.box)}"]
    for blk in t.blocks:
        m = t.moltypes[blk.type]
        lines.append(f"  {blk.n:7d} x {m.name:12s} {m.nr:6d} atoms  " + " ".join(f"{k}:{len(v) // (NATOMS.get(k, 1) + 1)}" for k, v in m.ilist.items()))
    lines.append(f"  dt {r.dt} nstlist {r.nstlist} rlist {r.rlist:.4f} rc {r.rcoulomb:.3f}/{r.rvdw:.3f} switch {r.rvdw_switch:.3f} vdw-modifier {r.vdw_modifier} dispcorr {r.disp_corr}"
                 f" mesh {r.nk} order {r.pme_order} rtol {r.ewald_rtol:g} eps_r {r.epsilon_r}")
    lines.append(f"  tcoupl {r.etc} every {r.nsttcouple} tau {r.tau_t} ref {r.ref_t} nrdf {np.round(r.nrdf, 3)} | pcoupl {r.epc} type {r.epct} every {r.nstpcouple} tau {r.tau_p}"
                 f" ref {np.diag(r.ref_p)} compress {np.diag(r.compress)} | com {r.comm_mode} every {r.nstcomm} groups {t.groupnames['com']}")
    lines.append(f"  lincs {r.lincs_order}/{r.lincs_iter} continuation {r.continuation} mts {r.mts} extras {r.extras} cmap grids {t.cmap.shape} output {r.out}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        t = read(p)
        print(summary(t))
        S = flatten(t)
        print("  flat: " + " ".join(f"{k}:{len(S[k])}" for k in sorted(KNOWN | {'excl'}) if k in S) + f"  net charge {S['charge'].sum():.6f} mass {S['mass'].sum():.2f}")
