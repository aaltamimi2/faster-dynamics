"""FP64 energies, forces and virials of an all-atom system read by tpr.py. No engine code, no code of the engine's own reference.

Boxes L are three edges, or for a tilted box a matrix with the vectors a = (ax 0 0), b = (bx by 0), c = (cx cy cz) as rows. Edges, volume and everything
that says "below half an edge" then mean the block ax * by * cz, which fills space like the box itself.
Units nm, ps, kJ/mol, e, g/mol. Virial Xi_ab = -1/2 sum dr_a F_b as 3x3 matrix. Forces come in three parts, as the engine keeps them:
  near    pairs, excluded pairs, 1-4 pairs and all bonded terms        mesh    reciprocal part of the Ewald sum
"""
import ctypes
import fcntl
import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy.special import erf, erfc

# CODATA 2018, as in GROMACS since 2019
E_CHARGE, AVOGADRO, KBOLTZ, EPS0 = 1.602176634e-19, 6.02214076e23, 1.380649e-23, 8.8541878128e-12
AMU = 1.66053906660e-27
BOLTZ = KBOLTZ * AVOGADRO / 1e3                                                     # kJ/mol/K
FC = E_CHARGE * E_CHARGE * AVOGADRO / (4.0 * math.pi * EPS0 * 1e-9 * 1e3)            # kJ/mol nm/e^2
PRESFAC = AMU / (1e5 * 1e-9 * 1e-12 * 1e-12)                                         # bar per kJ/mol/nm^3
HERE = Path(__file__).resolve().parent
SIX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


class PhysicsError(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------------------- C++ library
def _build():
    src = HERE / "kernels.cpp"
    cache = Path(os.environ.get("AA3_BUILD", HERE.parent / "build"))
    so = cache / f"libaa3judge-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"      # two versions of the judge never share a library
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        part = cache / f"libaa3judge.{os.getpid()}.so"
        cxx = os.environ.get("CXX", "g++")
        with open("/tmp/gmx5x_v75_nvcc.lock", "a") as lock:                             # one compiler at a time on the computer all lanes share
            fcntl.flock(lock, fcntl.LOCK_EX)
            subprocess.run([cxx, "-std=c++17", "-O3", "-march=haswell", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-o", str(part), str(src)], check=True)
        os.replace(part, so)
    lib = ctypes.CDLL(str(so))
    lib.aa3_pairs.restype = ctypes.c_int
    lib.aa3_lost.restype = ctypes.c_int64
    for f in ("aa3_excluded", "aa3_spread", "aa3_gather", "aa3_spline_nodes"):
        getattr(lib, f).restype = None
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _build()
    return _lib


def _p(a, t):
    if not a.flags["C_CONTIGUOUS"] or a.dtype != np.dtype(t):
        raise PhysicsError("array with gaps or of another type handed to the C++ part")
    return a.ctypes.data_as(ctypes.POINTER(t))


_d, _i, _l = ctypes.c_double, ctypes.c_int32, ctypes.c_int64
THREADS = int(os.environ.get("AA3_THREADS", "2"))


# ------------------------------------------------------------------------------------------------------------------------- parameters
def ewald_beta(rc, rtol, real=np.float32):
    """Bisection of erfc(beta rc) = rtol as grompp and mdrun do it, in the precision of the program."""
    from math import erfc as erfc64
    one = ctypes.CDLL("libm.so.6").erfcf
    one.restype, one.argtypes = ctypes.c_float, [ctypes.c_float]
    f = (lambda v: real(one(float(v)))) if real is np.float32 else (lambda v: erfc64(float(v)))
    rc, rtol = real(rc), real(rtol)
    beta, n = real(5), 0
    while True:
        n += 1
        beta = beta * real(2)
        if not f(beta * rc) > rtol:
            break
    lo, hi = real(0), beta
    for _ in range(n + 60):
        beta = (lo + hi) / real(2)
        if f(beta * rc) > rtol:
            lo = beta
        else:
            hi = beta
    return float(beta)


def force_switch(p, r1, rc):
    """F = p/r^(p+1) + A t^2 + B t^3, V = 1/r^p - A/3 t^3 - B/4 t^4 - C with t = r - r1: force and energy vanish at rc, and so does dF/dr."""
    d = rc - r1
    A = -p * ((p + 4) * rc - (p + 1) * r1) / (rc ** (p + 2) * d ** 2)
    B = p * ((p + 3) * rc - (p + 1) * r1) / (rc ** (p + 2) * d ** 3)
    return A, B, rc ** -p - A / 3 * d ** 3 - B / 4 * d ** 4


def run_params(t, real=np.float32):
    """Everything the energy function needs from the input parameters. real: the precision in which the program under test finds beta."""
    r = t.ir
    if r.coulombtype not in (3, 12):                               # PME; 12: PME with a user table, never used here
        raise PhysicsError(f"coulombtype {r.coulombtype} is not PME")
    if r.vdwtype != 0:
        raise PhysicsError(f"vdwtype {r.vdwtype} is not a cut-off")
    if abs(r.rcoulomb - r.rvdw) > 1e-9:
        raise PhysicsError("rcoulomb and rvdw differ")
    if r.epsilon_surface != 0 or r.ewald_geometry != 0 or t.pbc != 0:
        raise PhysicsError("only full periodic boundaries and tin foil at infinity")
    if min(r.nk) < 4 * (r.pme_order - 1):
        raise PhysicsError(f"mesh {r.nk}")
    if r.extras:
        raise PhysicsError("not supported: " + ", ".join(r.extras))
    rc = r.rvdw
    P = {"rc": rc, "beta": ewald_beta(rc, r.ewald_rtol, real), "fel": FC / r.epsilon_r, "K": tuple(r.nk), "order": r.pme_order, "disp": r.disp_corr}
    if r.coulomb_modifier not in (1, 2):                           # shift, none
        raise PhysicsError(f"coulomb-modifier {r.coulomb_modifier} is not supported")
    P["coul_shift"] = math.erfc(P["beta"] * rc) / rc if r.coulomb_modifier == 1 else 0.0
    mod = {1: "shift", 2: "none", 5: "switch"}.get(r.vdw_modifier)
    if mod is None:
        raise PhysicsError(f"vdw-modifier {r.vdw_modifier} is not supported")
    P["mod"] = mod
    if mod == "switch":
        P["rsw"] = r.rvdw_switch
        P["d6"], P["d12"] = force_switch(6, r.rvdw_switch, rc), force_switch(12, r.rvdw_switch, rc)
    else:
        P["rsw"] = rc * 10
        c = 1.0 if mod == "shift" else 0.0
        P["d6"], P["d12"] = (0.0, 0.0, c * rc ** -6), (0.0, 0.0, c * rc ** -12)
    return P


def prepare(S):
    """Exclusions in both directions, average C6 of the tail correction. Once per system."""
    n = S["n"]
    e = S["excl"]
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    o = np.lexsort((b, a))
    S["ex_start"] = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))]).astype(np.int64)
    S["ex_j"] = b[o].astype(np.int32)
    S["excl32"] = e.astype(np.int32)
    count = np.bincount(S["type"], minlength=S["natypes"]).astype(object)              # exact integers of any size
    s6 = 0.0
    pairs = 0
    for i in range(S["natypes"]):
        for j in range(i, S["natypes"]):
            m = count[i] * count[j] if i != j else count[i] * (count[i] - 1) // 2
            s6 += float(m) * S["c6"][i, j]
            pairs += int(m)
    s6 -= S["c6"][S["type"][e[:, 0]], S["type"][e[:, 1]]].sum()
    S["c6_mean"] = s6 / (pairs - len(e)) if pairs > len(e) else 0.0
    S["charge_sum"] = float(S["charge"].sum())
    return S


# ------------------------------------------------------------------------------------------------------------------------- geometry
def near(d, L):
    """The image nearest to the origin. In a tilted box: for everything shorter than half the smallest edge of the block."""
    if np.ndim(L) == 1:
        return d - L * np.rint(d / L)
    d = np.array(d)
    for k in (2, 1, 0):
        d -= np.rint(d[..., k : k + 1] / L[k, k]) * L[k]
    return d


def edges(L):
    return L if np.ndim(L) == 1 else np.diag(L)


def rows(L):
    """The three box vectors."""
    return np.diag(L) if np.ndim(L) == 1 else np.asarray(L)


def volume(L):
    return float(np.prod(edges(np.asarray(L, float))))


def _box(L):
    return np.ascontiguousarray(rows(L), dtype=float)


EPS = 2.0 ** -24                                                                      # half a unit in the last place of single precision, relative


class Noise:
    """Squares of the errors that single precision makes in the bonded forces of each atom. Filled only while .on is an array.
    sx: standard deviation of a coordinate that got rounded once (a program does it when it moves an atom by a box length, for the file or for itself)."""
    on, sx = None, 0.0

    @classmethod
    def book(cls, ix, k, size):
        if cls.on is not None:
            cls.on += np.bincount(ix[:, k], weights=np.broadcast_to(size * size, len(ix)), minlength=len(cls.on))


def _add(F, ix, u, f):
    """Forces f[k] on the atoms ix[:, k]; u[k]: position of atom k relative to any common point. Returns the virial."""
    W = np.zeros((3, 3))
    if Noise.on is not None:
        for k in range(ix.shape[1]):
            Noise.book(ix, k, 3 * EPS * np.linalg.norm(f[k], axis=1))
    for k in range(ix.shape[1]):
        for d in range(3):
            F[:, d] += np.bincount(ix[:, k], weights=f[k][:, d], minlength=len(F))
        if u[k] is not None:
            W += u[k].T @ f[k]
    return -0.5 * W


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


# ------------------------------------------------------------------------------------------------------------------------- bonded terms
def bonds(S, x, L, F, key="BONDS"):
    ix, p = S[key], S[key + "_p"]
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r = np.sqrt(_dot(d, d))
    s = r - p[:, 0]
    f = (-p[:, 1] * s / r)[:, None] * d
    for k in (0, 1):                                                                   # r and r0 carry an error of about one unit each, the positions theirs
        Noise.book(ix, k, p[:, 1] * np.hypot(2 * EPS * r, math.sqrt(2.0) * Noise.sx))
    return float(0.5 * (p[:, 1] * s * s).sum()), _add(F, ix, (d, None), (f, -f))


def _angle(x, ix, L):
    """Angle at the middle atom, and its gradient on the outer atoms."""
    a, b = near(x[ix[:, 0]] - x[ix[:, 1]], L), near(x[ix[:, 2]] - x[ix[:, 1]], L)
    ra, rb = np.sqrt(_dot(a, a)), np.sqrt(_dot(b, b))
    ea, eb = a / ra[:, None], b / rb[:, None]
    n = np.cross(ea, eb)
    s, c = np.sqrt(_dot(n, n)), _dot(ea, eb)
    th = np.arctan2(s, c)
    s = np.maximum(s, 1e-300)
    ga = (c[:, None] * ea - eb) / (s * ra)[:, None]                                    # d theta / d a
    gb = (c[:, None] * eb - ea) / (s * rb)[:, None]
    return th, a, b, ga, gb


def angles(S, x, L, F):
    ix, p = S["ANGLES"], S["ANGLES_p"]
    th, a, b, ga, gb = _angle(x, ix, L)
    s = th - np.radians(p[:, 0])
    g = (-p[:, 1] * s)[:, None]
    fa, fb = g * ga, g * gb
    _angle_noise(ix, p[:, 1], th, ga, gb)
    return float(0.5 * (p[:, 1] * s * s).sum()), _add(F, ix, (a, None, b), (fa, -fa - fb, fb))


def _angle_noise(ix, k, th, ga, gb):
    if Noise.on is not None:
        na, nb = np.linalg.norm(ga, axis=1), np.linalg.norm(gb, axis=1)
        # the cosine is good to 2 EPS, the angle to 2 EPS / sin; na and nb are 1 / length of the sides
        e = k * np.hypot(EPS * (2.0 + 2.0 / np.sin(th)), math.sqrt(2.0) * Noise.sx * np.hypot(na, nb))
        for j, n in enumerate((na, np.hypot(na, nb), nb)):
            Noise.book(ix, j, e * n)


def urey_bradley(S, x, L, F):
    ix, p = S["UREY_BRADLEY"], S["UREY_BRADLEY_p"]                                      # theta0, k_theta, r13, k_UB
    th, a, b, ga, gb = _angle(x, ix, L)
    s = th - np.radians(p[:, 0])
    g = (-p[:, 1] * s)[:, None]
    d = a - b
    r = np.sqrt(_dot(d, d))
    t = r - p[:, 2]
    f = (-p[:, 3] * t / r)[:, None] * d
    fa, fb = g * ga + f, g * gb - f
    _angle_noise(ix, p[:, 1], th, ga, gb)
    for k in (0, 2):
        Noise.book(ix, k, p[:, 3] * np.hypot(2 * EPS * r, math.sqrt(2.0) * Noise.sx))
    return float(0.5 * (p[:, 1] * s * s).sum() + 0.5 * (p[:, 3] * t * t).sum()), _add(F, ix, (a, None, b), (fa, -fa - fb, fb))


def _torsion(x, ix, L):
    """phi (IUPAC: trans = 180 degrees) and its gradient on the four atoms; positions relative to atom j."""
    xj = x[ix[:, 1]]
    ui, uk = near(x[ix[:, 0]] - xj, L), near(x[ix[:, 2]] - xj, L)
    ul = uk + near(x[ix[:, 3]] - x[ix[:, 2]], L)
    b1, b2, b3 = -ui, uk, ul - uk                                                      # i->j, j->k, k->l
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    lb = np.sqrt(_dot(b2, b2))
    phi = np.arctan2(lb * _dot(b1, n2), _dot(n1, n2))
    gi = -(lb / _dot(n1, n1))[:, None] * n1
    gl = (lb / _dot(n2, n2))[:, None] * n2
    s, t = _dot(b1, b2) / lb ** 2, _dot(b3, b2) / lb ** 2
    gj = -(1.0 + s)[:, None] * gi + t[:, None] * gl
    gk = -(1.0 + t)[:, None] * gl + s[:, None] * gi
    return phi, (ui, None, uk, ul), (gi, gj, gk, gl)


def _torsion_forces(F, ix, u, g, dV, curve=0.0):
    """dV: dV/dphi. curve: bound of |d2V/dphi2|, the angle itself is good to about 4 pi EPS."""
    if Noise.on is not None:
        size = [np.linalg.norm(a, axis=1) for a in g]
        e = curve * np.hypot(4 * math.pi * EPS, Noise.sx * np.sqrt(sum(a * a for a in size)))
        for k in range(4):
            Noise.book(ix, k, e * size[k])
    return _add(F, ix, u, [-dV[:, None] * v for v in g])


def periodic(S, x, L, F, key):
    ix, p = S[key], S[key + "_p"]
    phi, u, g = _torsion(x, ix, L)
    n = p[:, 4]
    a = n * phi - np.radians(p[:, 0])
    return float((p[:, 1] * (1.0 + np.cos(a))).sum()), _torsion_forces(F, ix, u, g, -p[:, 1] * n * np.sin(a), np.abs(p[:, 1]) * n * n)


def harmonic_impropers(S, x, L, F):
    ix, p = S["IDIHS"], S["IDIHS_p"]
    phi, u, g = _torsion(x, ix, L)
    s = phi - np.radians(p[:, 0])
    s -= 2.0 * math.pi * np.rint(s / (2.0 * math.pi))
    return float(0.5 * (p[:, 1] * s * s).sum()), _torsion_forces(F, ix, u, g, p[:, 1] * s, p[:, 1])


def ryckaert(S, x, L, F, key):
    ix, c = S[key], S[key + "_p"][:, :6]
    phi, u, g = _torsion(x, ix, L)
    psi = phi - math.pi
    y = np.cos(psi)
    v, dv = np.zeros(len(ix)), np.zeros(len(ix))
    for n in range(5, -1, -1):
        dv = dv * y + v
        v = v * y + c[:, n]
    return float(v.sum()), _torsion_forces(F, ix, u, g, -dv * np.sin(psi), np.abs(c[:, 1:]) @ np.array([1.0, 4.0, 9.0, 16.0, 25.0]))


def cmap(S, x, L, F):
    """Bicubic Hermite interpolation of the values and derivatives that grompp has stored on the mesh points."""
    ix, kind, G = S["CMAP"], S["CMAP_p"][:, 0].astype(int), S["cmap"]
    m = G.shape[1]
    h = 360.0 / m
    p1, u1, g1 = _torsion(x, ix[:, :4], L)
    p2, u2, g2 = _torsion(x, ix[:, 1:], L)
    out = []
    for p in (p1, p2):
        s = (np.degrees(p) + 180.0) / h
        k = np.floor(s).astype(int)
        t = s - k
        out.append((k % m, (k + 1) % m, t))
    (i0, i1, t), (j0, j1, w) = out

    def basis(t):                                                                      # value and slope functions at both ends, and derivatives
        return ((1 + 2 * t) * (1 - t) ** 2, t * t * (3 - 2 * t), t * (1 - t) ** 2, t * t * (t - 1)), \
               (6 * t * (t - 1), 6 * t * (1 - t), (1 - t) * (1 - 3 * t), t * (3 * t - 2))
    (a, da), (b, db) = basis(t), basis(w)
    V, V1, V2 = np.zeros(len(ix)), np.zeros(len(ix)), np.zeros(len(ix))
    for r, i in enumerate((i0, i1)):
        for c, j in enumerate((j0, j1)):
            e = G[kind, i, j]
            for (ta, dta, sa) in ((a[r], da[r], 0), (a[r + 2], da[r + 2], 1)):
                for (tb, dtb, sb) in ((b[c], db[c], 0), (b[c + 2], db[c + 2], 1)):
                    q = e[:, sa + 2 * sb] * h ** (sa + sb)
                    V += q * ta * tb
                    V1 += q * dta * tb
                    V2 += q * ta * dtb
    deg = 180.0 / math.pi / h                                                          # d t / d phi
    return float(V.sum()), _torsion_forces(F, ix[:, :4], u1, g1, V1 * deg, 100.0) + _torsion_forces(F, ix[:, 1:], u2, g2, V2 * deg, 100.0)


def pairs14(S, x, L, P, F):
    """Pairs of type 1 with the charges of the atoms, and of type 2 with their own (parameters: factor, both charges, C6, C12)."""
    ix, q = np.zeros((0, 2), int), np.zeros((0, 3))                                    # C6, C12, charge product
    if "LJ14" in S:
        ix, p = S["LJ14"], S["LJ14_p"]
        q = np.c_[p[:, :2], S["fudge"] * S["charge"][ix[:, 0]] * S["charge"][ix[:, 1]]]
    if "LJC14_Q" in S:
        p = S["LJC14_Q_p"]
        ix, q = np.concatenate([ix, S["LJC14_Q"]]), np.concatenate([q, np.c_[p[:, 3:5], p[:, 0] * p[:, 1] * p[:, 2]]])
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r2 = _dot(d, d)
    r, i6 = np.sqrt(r2), r2 ** -3
    lj, co = q[:, 1] * i6 * i6 - q[:, 0] * i6, P["fel"] * q[:, 2] / r
    f = ((12.0 * q[:, 1] * i6 * i6 - 6.0 * q[:, 0] * i6 + co) / r2)[:, None] * d
    return float(lj.sum()), float(co.sum()), _add(F, ix, (d, None), (f, -f))


def restraints(S, x, L, F):
    """References x0 + part * box. The virial says what happens when the box changes: then dx and x0 count, the part that moves along with the box doesn't."""
    r, ix, k, x0, part = S["tpr"].ir, S["POSRES"][:, 0], S["POSRES_p"][:, 3:6], S["POSRES_x"], 0.0
    if r.refcoord_scaling == 1:                                                        # all: the file has fractions of the box
        x0, part = 0.0, S["POSRES_x"]
    elif r.refcoord_scaling == 2:                                                      # com: relative to a centre, which is a fraction of the box
        g = S["com"][ix] if len(r.posres_com) > 1 else np.zeros(len(ix), int)
        if g.max() >= len(r.posres_com):
            raise PhysicsError("a restrained atom belongs to no centre")
        part = r.posres_com[g]
    if np.ndim(L) == 2 and np.ndim(part):
        part = part @ L
    else:
        part = part * edges(L)
    d = near(x[ix] - (x0 + part), L)
    f = -k * d
    Noise.book(S["POSRES"], 0, k.max(1) * math.sqrt(6.0) * Noise.sx)                   # atom and reference both rounded
    for a in range(3):
        F[:, a] += np.bincount(ix, weights=f[:, a], minlength=len(F))
    return float(0.5 * (k * d * d).sum()), np.diag(-0.5 * ((d + x0) * f).sum(0))


def dihedral_restraints(S, x, L, F):
    """Flat within dphi of phi0, a parabola outside."""
    ix, p = S["DIHRES"], S["DIHRES_p"]
    phi, u, g = _torsion(x, ix, L)
    s = phi - np.radians(p[:, 0])
    s -= 2.0 * math.pi * np.rint(s / (2.0 * math.pi))
    s = np.sign(s) * np.maximum(np.abs(s) - np.radians(p[:, 1]), 0.0)
    return float(0.5 * (p[:, 2] * s * s).sum()), _torsion_forces(F, ix, u, g, p[:, 2] * s, p[:, 2])


# ------------------------------------------------------------------------------------------------------------------------- virtual sites
def place_sites(S, x, L):
    if "VSITE3" not in S:
        return x
    x = x.copy()
    s, p = S["VSITE3"], S["VSITE3_p"]
    a, b = near(x[s[:, 2]] - x[s[:, 1]], L), near(x[s[:, 3]] - x[s[:, 1]], L)
    x[s[:, 0]] = x[s[:, 1]] + p[:, :1] * a + p[:, 1:2] * b
    return x


def spread_sites(S, F):
    if "VSITE3" not in S:
        return F
    s, p = S["VSITE3"], S["VSITE3_p"]
    f = F[s[:, 0]]
    F[s[:, 1]] += (1.0 - p[:, :1] - p[:, 1:2]) * f
    F[s[:, 2]] += p[:, :1] * f
    F[s[:, 3]] += p[:, 1:2] * f
    F[s[:, 0]] = 0.0
    return F


# ------------------------------------------------------------------------------------------------------------------------- Ewald sum
def sym(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def _moduli(K, p):
    m = np.zeros(16)
    lib().aa3_spline_nodes(_i(p), _p(m, _d))
    k = np.arange(K)
    s = sum(m[j + 1] * np.exp(2j * math.pi * k * j / K) for j in range(p - 1))
    s = np.abs(s) ** 2
    if p % 2 and K % 2 == 0:                                       # zero there for an odd order; GROMACS (make_dft_mod) takes the mean of the neighbours
        s[K // 2] = 0.5 * (s[K // 2 - 1] + s[K // 2 + 1])
    return s


def mesh(S, x, L, P, F):
    """Smooth particle mesh Ewald in FP64. Returns energy and virial, adds the forces to F."""
    K, p, b, V = P["K"], P["order"], P["beta"], volume(L)
    q = np.ascontiguousarray(S["charge"], float)
    x, L_, K_ = np.ascontiguousarray(x), _box(L), np.asarray(K, np.int32)
    grid = np.zeros(K)
    lib().aa3_spread(_l(S["n"]), _p(x, _d), _p(q, _d), _p(L_, _d), _p(K_, _i), _i(p), _p(grid, _d))
    G = sfft.rfftn(grid, workers=THREADS, overwrite_x=True)
    del grid
    half = [np.fft.fftfreq(K[0], 1.0 / K[0]), np.fft.fftfreq(K[1], 1.0 / K[1]), np.arange(K[2] // 2 + 1.0)]
    tilt = np.linalg.inv(L) if np.ndim(L) == 2 else None                               # wave vector m = tilt @ k
    m2 = [(half[d] / edges(L)[d]) ** 2 for d in range(3)]
    mod = [1.0 / _moduli(K[d], p) for d in range(3)]
    mod[2] = mod[2][: K[2] // 2 + 1]
    twice = np.full(K[2] // 2 + 1, 2.0)
    twice[0] = 1.0
    if K[2] % 2 == 0:
        twice[-1] = 1.0
    E, vir = 0.0, np.zeros((3, 3))
    c = math.pi ** 2 / b ** 2
    for i in range(K[0]):                                                              # plane by plane, to keep the memory small
        if tilt is None:
            m = (half[0][i] / L[0], half[1][:, None] / L[1], half[2][None, :] / L[2])
            s = m2[0][i] + m2[1][:, None] + m2[2][None, :]
        else:
            m = [tilt[d, 0] * half[0][i] + tilt[d, 1] * half[1][:, None] + tilt[d, 2] * half[2][None, :] for d in range(3)]
            s = m[0] ** 2 + m[1] ** 2 + m[2] ** 2
        if i == 0:
            s[0, 0] = 1.0
        B = np.exp(-c * s) / (math.pi * V * s) * mod[0][i] * mod[1][:, None] * mod[2][None, :]
        if i == 0:
            B[0, 0] = 0.0
        e = B * (G[i].real ** 2 + G[i].imag ** 2) * twice[None, :]
        E += e.sum()
        w = e * 2.0 * (1.0 + c * s) / s
        for (a, d) in SIX:
            vir[a, d] += (e.sum() if a == d else 0.0) - (w * m[a] * m[d]).sum()
        G[i] *= B
    E *= 0.5 * P["fel"]
    vir *= 0.5 * P["fel"]
    vir = vir + np.triu(vir, 1).T
    phi = sfft.irfftn(G, s=K, workers=THREADS, overwrite_x=True) * (K[0] * K[1] * K[2] * P["fel"])
    del G
    lib().aa3_gather(_l(S["n"]), _p(x, _d), _p(q, _d), _p(L_, _d), _p(K_, _i), _i(p), _p(phi, _d), _p(F, _d))
    return float(E), -0.5 * vir


def tail(S, P, V):
    """Energy, pressure and virial of the dispersion beyond the cutoff (and of what the modifier takes away inside), for a uniform fluid."""
    if P["disp"] == 0:
        return 0.0, 0.0, np.zeros((3, 3))
    if P["disp"] not in (1, 2):
        raise PhysicsError("only DispCorr = Ener and EnerPres")
    rc, rho, C6, N = P["rc"], S["n"] / V, S["c6_mean"], S["n"]
    A, B, C = P["d6"]
    r1 = P["rsw"] if P["mod"] == "switch" else rc
    gx, gw = np.polynomial.legendre.leggauss(16)
    r, w = 0.5 * (rc - r1) * gx + 0.5 * (rc + r1), 0.5 * (rc - r1) * gw
    t = r - r1
    # difference of the full potential -C6/r^6 and the used one, and its derivative
    I = 4 * math.pi * (-(C * rc ** 3 / 3) - (w * r * r * (A / 3 * t ** 3 + B / 4 * t ** 4)).sum() - 1.0 / (3 * rc ** 3))
    D = 4 * math.pi * (-(w * r ** 3 * (A * t ** 2 + B * t ** 3)).sum() + 2.0 / rc ** 3)
    e = 0.5 * N * C6 * (rho * I + C)                                                   # an atom isn't its own neighbour
    vir = np.eye(3) * (0.5 * N * rho * C6 * D / 6.0) if P["disp"] == 1 else np.zeros((3, 3))
    return e, -2.0 / V * PRESFAC * vir[0, 0], vir


# ------------------------------------------------------------------------------------------------------------------------- everything
def evaluate(S, x, L, P, edge=0.0, with_mesh=True, sites=True, noise=False):
    """Energies and forces at positions x (any image) in the box L. Returns a dict: E (terms), near, mesh, vir (terms), edge, pairs, far, closest.
    noise: adds "noise", the size of the error (all three components) that a careful program in single precision makes in the force on each atom."""
    if "ex_start" not in S:
        prepare(S)
    n = S["n"]
    L = np.array(L, dtype=float)
    x = np.ascontiguousarray(place_sites(S, np.asarray(x, float), L) if sites else x, dtype=float)
    E, W = {}, {}
    Flj, Fc, Fb, Fm = (np.zeros((n, 3)) for _ in range(4))
    par = np.array([P["rc"], P["rsw"], P["beta"], P["coul_shift"], *P["d6"], *P["d12"], P["fel"], edge])
    ed, e, vir, count, closest = np.zeros(n), np.zeros(4), np.zeros(12), np.zeros(2, np.int64), np.zeros(1)
    typ = S["type"].astype(np.int32)
    nz = np.zeros((n, 8)) if noise else None
    H = _box(L)
    rc = lib().aa3_pairs(_i(n), _p(x, _d), _p(H, _d), _p(par, _d), _p(np.ascontiguousarray(S["charge"], float), _d), _p(typ, _i), _i(S["natypes"]), _p(np.ascontiguousarray(S["c6"]), _d),
                         _p(np.ascontiguousarray(S["c12"]), _d), _p(S["ex_start"], _l), _p(S["ex_j"], _i), _i(THREADS), _p(Flj, _d), _p(Fc, _d), _p(ed, _d), _p(e, _d),
                         _p(vir, _d), _p(count, _l), _p(closest, _d), _p(nz, _d) if noise else None)
    if rc:
        raise PhysicsError({1: "a box edge is below twice the cutoff", 2: "a position is not a number"}[rc])
    E["lj"], E["coul"], W["lj"], W["coul"] = e[0], e[1], sym(vir[:6]), sym(vir[6:])
    ex, vx, far = np.zeros(1), np.zeros(6), np.zeros(1)
    lib().aa3_excluded(_l(len(S["excl32"])), _p(S["excl32"], _i), _p(x, _d), _p(H, _d), _d(P["beta"]), _d(P["fel"]), _p(np.ascontiguousarray(S["charge"], float), _d), _p(Fc, _d), _p(ex, _d), _p(vx, _d),
                       _p(far, _d))
    E["excl"], W["excl"] = float(ex[0]), sym(vx)
    sx = float(np.spacing(np.float32(max(L.max() * 0.999, np.abs(x).max())))) / math.sqrt(12.0)
    Noise.on, Noise.sx = np.zeros(n) if noise else None, sx
    V, q2 = volume(L), float((S["charge"] ** 2).sum())
    E["self"] = -P["fel"] * P["beta"] / math.sqrt(math.pi) * q2
    vc = P["fel"] * math.pi / (2.0 * V * V * P["beta"] ** 2) * S["charge_sum"] ** 2
    E["background"], W["background"] = -V * vc, np.eye(3) * vc                          # the virial as stock books it
    for key, name, fun in (("BONDS", "bond", bonds), ("ANGLES", "angle", angles), ("UREY_BRADLEY", "ub", urey_bradley), ("IDIHS", "improper", harmonic_impropers),
                           ("CMAP", "cmap", cmap), ("POSRES", "posres", restraints), ("DIHRES", "dihres", dihedral_restraints)):
        if key in S:
            E[name], W[name] = fun(S, x, L, Fb)
    if "HARMONIC" in S:
        E["harmonic"], W["harmonic"] = bonds(S, x, L, Fb, "HARMONIC")
    for key, name in (("PDIHS", "proper"), ("PIDIHS", "periodic_improper")):
        if key in S:
            E[name], W[name] = periodic(S, x, L, Fb, key)
    for key, name in (("RBDIHS", "rb"), ("FOURDIHS", "fourier")):                      # both in the form of Ryckaert and Bellemans
        if key in S:
            E[name], W[name] = ryckaert(S, x, L, Fb, key)
    if "LJ14" in S or "LJC14_Q" in S:
        E["lj14"], E["coul14"], W["14"] = pairs14(S, x, L, P, Fb)
    bonded_noise, Noise.on = Noise.on, None
    if with_mesh:
        E["mesh"], W["mesh"] = mesh(S, x, L, P, Fm)
    E["tail"], pt, W["tail"] = tail(S, P, V)
    if sites:
        for f in (Flj, Fc, Fb, Fm):
            spread_sites(S, f)
        if "VSITE3" in S:
            s, p = S["VSITE3"], S["VSITE3_p"]
            m = ed[s[:, 0]].copy()
            ed[s[:, 1]] += (1 - p[:, 0] - p[:, 1]) * m
            ed[s[:, 2]] += p[:, 0] * m
            ed[s[:, 3]] += p[:, 1] * m
            ed[s[:, 0]] = 0.0
    out = {}
    if noise:
        # positions get rounded once when a program moves them into its box; every pair force is good to about 2 EPS, the sum of a few hundred of them
        # collects another 6 EPS of its size; the mesh part to 1e-5 of its size
        h2 = (nz[:, :3] ** 2).sum(1) + 2.0 * (nz[:, 3:6] ** 2).sum(1)
        var = sx * sx * (h2 + nz[:, 6]) + (6.0 * EPS) ** 2 * nz[:, 7] + bonded_noise + (1e-5 ** 2) * ((Fm ** 2).sum(1) + (Fm ** 2).sum(1).mean())
        if sites and "VSITE3" in S:
            s, p = S["VSITE3"], S["VSITE3_p"]
            a, b = p[:, 0], p[:, 1]
            for k, w in ((1, 1 - a - b), (2, a), (3, b)):
                var[s[:, k]] += w * w * var[s[:, 0]]
            var[s[:, 0]] = 0.0
        out["noise"] = np.sqrt(var)
    return {**out, "E": E, "vir": W, "near": Flj + Fc + Fb, "lj": Flj, "coul": Fc, "bonded": Fb, "mesh": Fm, "edge": ed, "edgeE": e[2:].copy(), "pairs": int(count[0]),
            "edge_pairs": int(count[1]), "far": float(far[0]), "closest": float(closest[0]), "p_tail": pt, "V": V, "x": x}


def lost_pairs(S, x, L, P, body, err, var, shells, sure=8.0, most=20):
    """Looks for pairs whose force is missing in (or twice in) a set of forces. body: index of the group each atom belongs to, err: (nb, 3) error of the force on
    each group, var: variance of one component of it. shells: rising distances, the last one is the end of the last shell. Shells beyond the cutoff look for
    pairs that should have been cut off (factor +1: all of them are there).
    Returns the mean factor of each shell (-1: all pairs lost), its standard error, the number of pairs, and single pairs that stand out."""
    n, L = S["n"], np.array(L, dtype=float)
    H, shells = _box(L), np.minimum(shells, 0.4999999 * edges(L).min())
    shells, reach = np.array(shells[:-1], float), float(shells[-1])
    par = np.array([P["rc"], P["rsw"], P["beta"], P["coul_shift"], *P["d6"], *P["d12"], P["fel"], 0.0])
    x, err, body = np.ascontiguousarray(x, float), np.ascontiguousarray(err, float), np.ascontiguousarray(body, np.int32)
    w = np.where(var > 0, 1.0 / np.where(var > 0, var, 1.0), 0.0)
    sh, out, found = np.ascontiguousarray(shells), np.zeros((len(shells), 4)), np.zeros((most, 6))
    k = lib().aa3_lost(_i(n), _p(x, _d), _p(H, _d), _d(reach), _p(par, _d), _p(np.ascontiguousarray(S["charge"], float), _d), _p(S["type"].astype(np.int32), _i), _i(S["natypes"]),
                       _p(np.ascontiguousarray(S["c6"]), _d), _p(np.ascontiguousarray(S["c12"]), _d), _p(S["ex_start"], _l), _p(S["ex_j"], _i), _i(THREADS), _p(body, _i),
                       _p(err, _d), _p(w, _d), _i(len(sh)), _p(sh, _d), _p(out, _d), _d(sure), _l(most), _p(found, _d))
    if k < 0:
        raise PhysicsError("box or positions")
    ww = np.where(out[:, 1] > 0, out[:, 1], 1.0)
    return out[:, 0] / ww, np.where(out[:, 1] > 0, 1.0 / np.sqrt(ww), np.inf), out[:, 2].astype(int), int(k), found[: min(int(k), most)]


def gromacs_terms(E):
    """The sums under the names of gmx energy."""
    g = E.get
    out = {"Bond": g("bond"), "Angle": g("angle"), "U-B": g("ub"), "Proper Dih.": g("proper"), "Ryckaert-Bell.": g("rb"), "Fourier Dih.": g("fourier"), "Improper Dih.": g("improper"),
           "Per. Imp. Dih.": g("periodic_improper"), "CMAP Dih.": g("cmap"), "LJ-14": g("lj14"), "Coulomb-14": g("coul14"), "LJ (SR)": g("lj"), "Harmonic Pot.": g("harmonic"),
           "Coulomb (SR)": E["coul"] + E["excl"] + E["self"], "Coul. recip.": E["mesh"] + E["background"] if "mesh" in E else None, "Position Rest.": g("posres"),
           "Dih. Rest.": g("dihres"),
           "Disper. corr.": E["tail"] if E["tail"] else None}
    out = {k: v for k, v in out.items() if v is not None}
    out["Potential"] = sum(out.values())
    return out


def total_virial(r, with_tail=True):
    return sum(w for k, w in r["vir"].items() if with_tail or k != "tail")
