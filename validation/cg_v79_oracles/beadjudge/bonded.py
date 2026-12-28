"""Bonded terms, 1-4 pairs and restraints in FP64, each from its potential: V, the gradient by hand, forces and virial.

Every function has the form fun(S, x, L, F) -> (energy, virial) and adds its forces to F. S is what tpr.flatten() returns.
"""
import math

import numpy as np

EPS = 2.0 ** -24                                                                      # half a unit in the last place of single precision, relative
# The force of a dihedral on an outer atom is 1 / its distance from the axis through the two inner ones. Stock in single precision has two rules for an atom that comes close to it (listed_forces/bonded.cpp).
# In plain steps, with the bonded forces on the CPU, the square of the distance counts as at least SOFT (dih_angle_simd). In steps with energies or a virial, on a GPU in every step, and for impropers and
# restraints always, the whole term has no force if one of the two squares is HARD or less (do_dih_fup).
SOFT, HARD = 2.0 ** -22, 2.0 ** -23                                                   # nm^2: 4.9e-4 and 3.5e-4 nm
SIMD = ("proper", "periodic_improper", "rb", "fourier")                               # the kinds that have a soft limit in stock's plain steps (functions 1 and 9, 4, 3, 5)
EVERY = (*SIMD, "improper", "dihres")                                                  # with function 2 and dihedral restraints: all kinds that have a limit at all
# The sign of phi is that of the triple product of the three bonds (dih_angle). The cross product in it loses all its digits if both outer atoms are close to the axis: a component of it is off by at most
# 2^-24 (|y1 z2| + |z1 y2|), the triple product therefore by 0.6 LOST |a| |b| |c|, and the rounding of the bonds adds as much again. Within LOST |a| |b| |c| a program in single precision may take -phi for phi.
LOST = 2.0 ** -23
NEARLY = 0.005                                                                         # nm: so close to the axis the rounding of a position changes the force on it by 3e-5 and more


class PhysicsError(Exception):
    pass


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


class Noise:
    """Squares of the errors that single precision makes in the bonded forces of each atom. Filled only while .on is an array.
    sx: standard deviation of a coordinate that got rounded once (a program does it when it moves an atom by a box length, for the file or for itself)."""
    on, sx = None, 0.0

    @classmethod
    def book(cls, ix, k, size):
        if cls.on is not None:
            cls.on += np.bincount(ix[:, k], weights=np.broadcast_to(size * size, len(ix)), minlength=len(cls.on))


class Axis:
    """rule: which of the two rules holds now for dihedrals with an outer atom close to the axis. met: how many terms have been calculated for which they differ. While they are arrays: at marks the atoms of
    dihedrals with an end within NEARLY of the axis, and edge collects how much stronger or weaker the force on each atom gets with -phi in the place of phi, where single precision can't tell the two (LOST); turn: the same for the energy and for one
    component of the virial. Its trace can't change: no angle depends on the size of the molecule."""
    rule, met, at, edge, turn = "soft", 0, None, None, [0.0, 0.0]


class Shares:
    """The force of every single term on each atom, as a program with many threads adds it: up is the sum of the positive ones, down of the negative ones, n how many there are. Filled only while they are arrays."""
    up = down = n = None

    @classmethod
    def book(cls, ix, f):
        if cls.n is not None:
            np.add.at(cls.up, ix, np.maximum(f, 0.0))
            np.add.at(cls.down, ix, np.minimum(f, 0.0))
            np.add.at(cls.n, ix, 1)


def _add(F, ix, u, f):
    """Forces f[k] on the atoms ix[:, k]; u[k]: position of atom k relative to any common point. Returns the virial."""
    W = np.zeros((3, 3))
    if Noise.on is not None:
        for k in range(ix.shape[1]):
            Noise.book(ix, k, 3 * EPS * np.linalg.norm(f[k], axis=1))
    for k in range(ix.shape[1]):
        Shares.book(ix[:, k], f[k])
        for d in range(3):
            F[:, d] += np.bincount(ix[:, k], weights=f[k][:, d], minlength=len(F))
        if u[k] is not None:
            W += u[k].T @ f[k]
    return -0.5 * W


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _norm(a):
    return np.sqrt(_dot(a, a))


# ------------------------------------------------------------------------------------------------------------------------- bonds
def bonds(S, x, L, F, key="BONDS"):
    """1/2 k (r - r0)^2; HARMONIC is the same without making exclusions."""
    ix, p = S[key], S[key + "_p"]
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r = _norm(d)
    s = r - p[:, 0]
    f = (-p[:, 1] * s / r)[:, None] * d
    for k in (0, 1):                                                                   # r and r0 carry an error of about one unit each, the positions theirs
        Noise.book(ix, k, p[:, 1] * np.hypot(2 * EPS * r, math.sqrt(2.0) * Noise.sx))
    return float(0.5 * (p[:, 1] * s * s).sum()), _add(F, ix, (d, None), (f, -f))


def fene_bonds(S, x, L, F):
    """-1/2 k b^2 ln(1 - (r / b)^2): never longer than b."""
    ix, p = S["FENEBONDS"], S["FENEBONDS_p"]
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r2, b2 = _dot(d, d), p[:, 0] ** 2
    rest = 1.0 - r2 / b2
    if (rest <= 0).any():
        raise PhysicsError(f"{int((rest <= 0).sum())} FENE bonds are longer than they can be")
    g = p[:, 1] / rest
    f = -g[:, None] * d
    for k in (0, 1):                                                                   # slope of the force along the bond: g (1 + r2 / b2) / rest
        Noise.book(ix, k, g * (1 + r2 / b2) / rest * np.hypot(2 * EPS * np.sqrt(r2), math.sqrt(2.0) * Noise.sx))
    return float((-0.5 * p[:, 1] * b2 * np.log(rest)).sum()), _add(F, ix, (d, None), (f, -f))


def restraint_bonds(S, x, L, F):
    """Zero between low and up1, a parabola below low and from up1 to up2, a straight line beyond up2."""
    ix, p = S["RESTRBONDS"], S["RESTRBONDS_p"]
    low, up1, up2, kb = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r = _norm(d)
    s = np.where(r < low, r - low, np.clip(r - up1, 0.0, up2 - up1))                   # the force is -k s along the line between the two
    V = 0.5 * kb * s * s + kb * (up2 - up1) * np.maximum(r - up2, 0.0)
    f = (-kb * s / r)[:, None] * d
    for k in (0, 1):
        Noise.book(ix, k, np.where((s != 0) & (r <= up2), kb, kb * np.abs(s) / r) * np.hypot(2 * EPS * r, math.sqrt(2.0) * Noise.sx))
    return float(V.sum()), _add(F, ix, (d, None), (f, -f))


def quartic_bonds(S, x, L, F):
    """GROMOS-96: 1/4 k (r^2 - r0^2)^2; the file has r0^2."""
    ix, p = S["G96BONDS"], S["G96BONDS_p"]
    d = near(x[ix[:, 0]] - x[ix[:, 1]], L)
    r2 = _dot(d, d)
    s = r2 - p[:, 0]
    f = (-p[:, 1] * s)[:, None] * d
    for k in (0, 1):
        Noise.book(ix, k, p[:, 1] * 2 * r2 * np.hypot(2 * EPS * np.sqrt(r2), math.sqrt(2.0) * Noise.sx))
    return float(0.25 * (p[:, 1] * s * s).sum()), _add(F, ix, (d, None), (f, -f))


# ------------------------------------------------------------------------------------------------------------------------- angles
def _angle(x, ix, L):
    """Angle at the middle atom, and its gradient on the outer atoms."""
    a, b = near(x[ix[:, 0]] - x[ix[:, 1]], L), near(x[ix[:, 2]] - x[ix[:, 1]], L)
    ra, rb = _norm(a), _norm(b)
    ea, eb = a / ra[:, None], b / rb[:, None]
    n = np.cross(ea, eb)
    s, c = _norm(n), _dot(ea, eb)
    th = np.arctan2(s, c)
    s = np.maximum(s, 1e-300)
    ga = (c[:, None] * ea - eb) / (s * ra)[:, None]                                    # d theta / d a
    gb = (c[:, None] * eb - ea) / (s * rb)[:, None]
    return th, a, b, ga, gb


def _angle_noise(ix, k, th, ga, gb):
    """k: |d2V / d theta2|."""
    if Noise.on is not None:
        na, nb = np.linalg.norm(ga, axis=1), np.linalg.norm(gb, axis=1)
        # the cosine is good to 2 EPS, the angle to 2 EPS / sin; na and nb are 1 / length of the sides
        e = k * np.hypot(EPS * (2.0 + 2.0 / np.sin(th)), math.sqrt(2.0) * Noise.sx * np.hypot(na, nb))
        for j, n in enumerate((na, np.hypot(na, nb), nb)):
            Noise.book(ix, j, e * n)


def _angle_term(S, x, L, F, key, energy):
    """energy(theta, parameters) -> V, dV/dtheta, |d2V/dtheta2|"""
    ix = S[key]
    th, a, b, ga, gb = _angle(x, ix, L)
    v, g, k = energy(th, S[key + "_p"])
    fa, fb = -g[:, None] * ga, -g[:, None] * gb
    _angle_noise(ix, k, th, ga, gb)
    return float(v.sum()), _add(F, ix, (a, None, b), (fa, -fa - fb, fb))


def angles(S, x, L, F):
    """1/2 k (theta - theta0)^2"""
    def energy(th, p):
        s = th - np.radians(p[:, 0])
        return 0.5 * p[:, 1] * s * s, p[:, 1] * s, p[:, 1]
    return _angle_term(S, x, L, F, "ANGLES", energy)


def cosine_angles(S, x, L, F):
    """GROMOS-96, function type 2: 1/2 k (cos theta - cos theta0)^2; the file has cos theta0."""
    def energy(th, p):
        c, s, d = np.cos(th), np.sin(th), np.cos(th) - p[:, 0]
        return 0.5 * p[:, 1] * d * d, -p[:, 1] * d * s, p[:, 1] * np.abs(s * s - c * d)
    return _angle_term(S, x, L, F, "G96ANGLES", energy)


def restricted_angles(S, x, L, F):
    """Function type 10: 1/2 k (cos theta - cos theta0)^2 / sin^2 theta. With c for cos theta: dV/dtheta = -k (c - c0)(1 - c c0) / sin^3 theta."""
    def energy(th, p):
        c0, c, s = np.cos(np.radians(p[:, 0])), np.cos(th), np.sin(th)
        d, w = c - c0, 1.0 - c * c0
        return 0.5 * p[:, 1] * (d / s) ** 2, -p[:, 1] * d * w / s ** 3, p[:, 1] * np.abs((w - c0 * d) / s ** 2 + 3.0 * d * w * c / s ** 4)
    return _angle_term(S, x, L, F, "RESTRANGLES", energy)


def urey_bradley(S, x, L, F):
    ix, p = S["UREY_BRADLEY"], S["UREY_BRADLEY_p"]                                      # theta0, k_theta, r13, k_UB
    th, a, b, ga, gb = _angle(x, ix, L)
    s = th - np.radians(p[:, 0])
    g = (-p[:, 1] * s)[:, None]
    d = a - b
    r = _norm(d)
    t = r - p[:, 2]
    f = (-p[:, 3] * t / r)[:, None] * d
    fa, fb = g * ga + f, g * gb - f
    _angle_noise(ix, p[:, 1], th, ga, gb)
    for k in (0, 2):
        Noise.book(ix, k, p[:, 3] * np.hypot(2 * EPS * r, math.sqrt(2.0) * Noise.sx))
    return float(0.5 * (p[:, 1] * s * s).sum() + 0.5 * (p[:, 3] * t * t).sum()), _add(F, ix, (a, None, b), (fa, -fa - fb, fb))


# ------------------------------------------------------------------------------------------------------------------------- torsions
class Slopes(tuple):
    """The gradient of a torsion on its four atoms, by the rule for atoms close to the axis. close: None, or for the terms where the rules differ (index, 1 / distance of both outer atoms, the size
    of the forces on them, how fast these change with the position, the shares of them that the inner atoms take). lost: None, or the terms whose sign of phi nobody knows in single precision, and how far
    phi and -phi are apart."""
    close = lost = None


def _torsion(x, ix, L, limit=True):
    """phi (IUPAC: trans = 180 degrees) and its gradient on the four atoms; positions relative to atom j. limit: False for the kinds that stock doesn't limit close to the axis."""
    xj = x[ix[:, 1]]
    ui, uk = near(x[ix[:, 0]] - xj, L), near(x[ix[:, 2]] - xj, L)
    ul = uk + near(x[ix[:, 3]] - x[ix[:, 2]], L)
    b1, b2, b3 = -ui, uk, ul - uk                                                      # i->j, j->k, k->l
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    lb = _norm(b2)
    triple = _dot(b1, n2)
    phi = np.arctan2(lb * triple, _dot(n1, n2))
    gi = -(lb / np.maximum(_dot(n1, n1), 1e-300))[:, None] * n1
    gl = (lb / np.maximum(_dot(n2, n2), 1e-300))[:, None] * n2
    s, t = _dot(b1, b2) / lb ** 2, _dot(b3, b2) / lb ** 2
    d2 = np.stack([_dot(n1, n1), _dot(n2, n2)]) / lb ** 2                               # squares of the distances of the outer atoms from the axis
    k = np.flatnonzero(d2.min(0) < SOFT) if limit else ()
    if limit and Axis.at is not None:
        Axis.at[ix[d2.min(0) < NEARLY ** 2].ravel()] = True
    if len(k):
        Axis.met += len(k)
        d2 = d2[:, k]
        part = d2 / np.maximum(d2, SOFT) if Axis.rule == "soft" else np.where(d2.min(0) > HARD, 1.0, 0.0) * np.ones((2, 1))
        gi[k], gl[k] = gi[k] * part[0][:, None], gl[k] * part[1][:, None]
    gj = -(1.0 + s)[:, None] * gi + t[:, None] * gl
    gk = -(1.0 + t)[:, None] * gl + s[:, None] * gi
    g = Slopes((gi, gj, gk, gl))
    w = np.flatnonzero(np.abs(triple) < LOST * _norm(b1) * lb * _norm(b3)) if Axis.edge is not None else ()
    if len(w):
        g.lost = w, 2.0 * np.minimum(np.abs(phi[w]), math.pi - np.abs(phi[w]))
    if len(k):
        d2, far = np.maximum(d2, 1e-300), d2 > HARD                                    # the larger one of the two rules at each distance: the error must not depend on the rule
        g.close = k, 1.0 / np.sqrt(d2), np.where(far, 1.0 / np.sqrt(d2), np.sqrt(d2) / SOFT), np.where(far, 1.0 / d2, 1.0 / SOFT), np.abs(s[k]), np.abs(t[k])
    return phi, (ui, None, uk, ul), g


def _torsion_forces(F, ix, u, g, dV, curve=0.0):
    """dV: dV/dphi. curve: bound of |d2V/dphi2|, the angle itself is good to about 4 pi EPS. The gradient is 1 / distance of the outer atom from the axis: close
    to a straight angle an error of the positions changes its size by that much, too, and the cross product behind it loses digits."""
    if Noise.on is not None:
        size = [np.linalg.norm(a, axis=1) for a in g]
        e = curve * np.hypot(4 * math.pi * EPS, Noise.sx * np.sqrt(sum(a * a for a in size)))
        steep = np.abs(dV) * np.hypot(2.0 * Noise.sx * np.maximum(size[0], size[3]), 4 * EPS)
        error = [np.hypot(e, steep) * a for a in size]
        if g.close:                                                                    # the limit makes the forces smaller, but the angle still has the error that belongs to the true distance
            k, sharp, big, rate, s, t = g.close
            e = np.broadcast_to(curve, len(ix))[k] * np.hypot(4 * math.pi * EPS, 2.0 * Noise.sx * np.hypot(*sharp))
            fi, fl = (np.hypot(e * a, np.abs(dV[k]) * np.hypot(2.0 * Noise.sx * b, 4 * EPS * a)) for a, b in zip(big, rate))
            for a, b in enumerate((fi, np.hypot((1 + s) * fi, t * fl), np.hypot((1 + t) * fl, s * fi), fl)):
                error[a][k] = b
        for k in range(4):
            Noise.book(ix, k, error[k])
    if g.lost and Axis.edge is not None:
        w, gap = g.lost
        c = np.broadcast_to(curve, len(ix))[w]
        Axis.turn[0] += float((np.abs(dV[w]) * gap + 0.5 * c * gap ** 2).sum())
        for k in range(4):
            change = np.linalg.norm(g[k][w], axis=1) * c * gap
            np.add.at(Axis.edge, ix[w, k], change)
            if u[k] is not None:
                Axis.turn[1] += 0.5 * float((change * _norm(u[k][w])).sum())
    return _add(F, ix, u, [-dV[:, None] * v for v in g])


def _around(d):
    """An angle difference between -pi and pi."""
    return d - 2.0 * math.pi * np.rint(d / (2.0 * math.pi))


def periodic(S, x, L, F, key="PDIHS"):
    """k (1 + cos(n phi - phi0)): function types 1, 4 and 9."""
    ix, p = S[key], S[key + "_p"]
    phi, u, g = _torsion(x, ix, L)
    n = p[:, 4]
    a = n * phi - np.radians(p[:, 0])
    return float((p[:, 1] * (1.0 + np.cos(a))).sum()), _torsion_forces(F, ix, u, g, -p[:, 1] * n * np.sin(a), np.abs(p[:, 1]) * n * n)


def harmonic_impropers(S, x, L, F):
    """1/2 k (phi - phi0)^2: function type 2."""
    ix, p = S["IDIHS"], S["IDIHS_p"]
    phi, u, g = _torsion(x, ix, L)
    s = _around(phi - np.radians(p[:, 0]))
    return float(0.5 * (p[:, 1] * s * s).sum()), _torsion_forces(F, ix, u, g, p[:, 1] * s, p[:, 1])


def ryckaert(S, x, L, F, key="RBDIHS"):
    """Sum of C_n cos^n psi, psi = phi - 180 degrees: function type 3, and 5, which grompp brings to the same form."""
    ix, c = S[key], S[key + "_p"][:, :6]
    phi, u, g = _torsion(x, ix, L)
    psi = phi - math.pi
    y = np.cos(psi)
    v, dv = np.zeros(len(ix)), np.zeros(len(ix))
    for n in range(5, -1, -1):
        dv = dv * y + v
        v = v * y + c[:, n]
    return float(v.sum()), _torsion_forces(F, ix, u, g, -dv * np.sin(psi), np.abs(c[:, 1:]) @ np.array([1.0, 4.0, 9.0, 16.0, 25.0]))


def restricted_torsions(S, x, L, F):
    """Function type 10: 1/2 k (cos phi - cos phi0)^2 / sin^2 phi."""
    ix, p = S["RESTRDIHS"], S["RESTRDIHS_p"]
    phi, u, g = _torsion(x, ix, L, limit=False)
    c0, c, s = np.cos(np.radians(p[:, 0])), np.cos(phi), np.sin(phi)
    d, w = c - c0, 1.0 - c * c0
    curve = p[:, 1] * np.abs((w - c0 * d) / s ** 2 + 3.0 * d * w * c / s ** 4)
    return float((0.5 * p[:, 1] * (d / s) ** 2).sum()), _torsion_forces(F, ix, u, g, -p[:, 1] * d * w / s ** 3, curve)


def bending_torsions(S, x, L, F):
    """Function type 11: k sin^3 a sin^3 b (c0 + c1 cos phi + .. + c4 cos^4 phi), a and b the angles at the two middle atoms. The forces go to zero when three atoms get in line."""
    ix, p = S["CBTDIHS"], S["CBTDIHS_p"]
    k, c = p[:, 0], p[:, 1:6]
    phi, u, g = _torsion(x, ix, L, limit=False)
    ta, a1, a3, ga1, ga3 = _angle(x, ix[:, :3], L)
    tb, b1, b3, gb1, gb3 = _angle(x, ix[:, 1:], L)
    y = np.cos(phi)
    v, dv = np.zeros(len(ix)), np.zeros(len(ix))
    for n in range(4, -1, -1):
        dv = dv * y + v
        v = v * y + c[:, n]
    sa, sb = np.sin(ta), np.sin(tb)
    sa3, sb3 = sa ** 3, sb ** 3
    big = np.abs(c) @ np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    W = _torsion_forces(F, ix, u, g, -k * dv * np.sin(phi) * sa3 * sb3, np.abs(k) * (np.abs(c[:, 1:]) @ np.array([1.0, 4.0, 9.0, 16.0])) * sa3 * sb3)
    for at, (r1, r3, g1, g3), t, s, other in ((ix[:, :3], (a1, a3, ga1, ga3), ta, sa, sb3), (ix[:, 1:], (b1, b3, gb1, gb3), tb, sb, sa3)):
        q = (k * v * other * 3.0 * s * s * np.cos(t))[:, None]
        _angle_noise(at, np.abs(k) * big * other * 6.0 * s, t, g1, g3)
        f1, f3 = -q * g1, -q * g3
        W = W + _add(F, at, (r1, None, r3), (f1, -f1 - f3, f3))
    return float((k * v * sa3 * sb3).sum()), W


def cmap(S, x, L, F):
    """Bicubic Hermite interpolation of the values and derivatives that grompp has stored on the mesh points."""
    ix, kind, G = S["CMAP"], S["CMAP_p"][:, 0].astype(int), S["cmap"]
    m = G.shape[1]
    h = 360.0 / m
    p1, u1, g1 = _torsion(x, ix[:, :4], L, limit=False)
    p2, u2, g2 = _torsion(x, ix[:, 1:], L, limit=False)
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


# ------------------------------------------------------------------------------------------------------------------------- pairs
def pairs14(S, x, L, P, F):
    """[ pairs ]: type 1 with the charges of the atoms, type 2 with its own (parameters: factor, both charges, C6, C12). No cutoff, no shift."""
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
    r12, r6, co = q[:, 1] * i6 * i6, q[:, 0] * i6, P["fel"] * q[:, 2] / r
    f = ((12.0 * r12 - 6.0 * r6 + co) / r2)[:, None] * d
    if Noise.on is not None:                                                           # the two halves cancel in the minimum, their errors don't
        e = np.hypot(6 * EPS * (12.0 * np.abs(r12) + 6.0 * np.abs(r6) + np.abs(co)) / r,
                     math.sqrt(2.0) * Noise.sx * np.sqrt((156.0 * r12 - 42.0 * r6 + 2.0 * co) ** 2 + 2.0 * (12.0 * r12 - 6.0 * r6 + co) ** 2) / r2)
        for k in (0, 1):
            Noise.book(ix, k, e)
    return float((r12 - r6).sum()), float(co.sum()), _add(F, ix, (d, None), (f, -f))


# ------------------------------------------------------------------------------------------------------------------------- restraints
def _reference(S, L, ix, x0):
    """References as x0 + part * box: what stays where it is when the box changes, and what moves along with it."""
    r = S["tpr"].ir
    if r.refcoord_scaling == 1:                                                        # all: the file has fractions of the box
        x0, part = 0.0, x0
    elif r.refcoord_scaling == 2:                                                      # com: relative to a centre, which is a fraction of the box
        g = S["com"][ix] if len(r.posres_com) > 1 else np.zeros(len(ix), int)
        if g.max() >= len(r.posres_com):
            raise PhysicsError("a restrained atom belongs to no centre")
        part = r.posres_com[g]
    else:
        return x0, 0.0
    return x0, part @ L if np.ndim(L) == 2 else part * edges(L)


def _tether(S, x, L, F, key, force):
    """force(d) -> energy of each restraint, force on its atom, stiffness. The virial says what happens when the box changes: then d and x0 count, the part that
    moves along with the box doesn't."""
    ix = S[key][:, 0]
    x0, moving = _reference(S, L, ix, S[key + "_x"])
    d = near(x[ix] - (x0 + moving), L)
    v, f, k = force(d)
    Noise.book(S[key], 0, k * math.sqrt(6.0) * Noise.sx)                               # atom and reference both rounded
    Shares.book(ix, f)
    for a in range(3):
        F[:, a] += np.bincount(ix, weights=f[:, a], minlength=len(F))
    return float(v.sum()), np.diag(-0.5 * ((d + x0) * f).sum(0))


def restraints(S, x, L, F):
    k = S["POSRES_p"][:, 3:6]
    return _tether(S, x, L, F, "POSRES", lambda d: (0.5 * (k * d * d).sum(1), -k * d, k.max(1)))


def flat_restraints(S, x, L, F):
    """[ position_restraints ] of type 2: zero up to the distance r, a parabola beyond it; with r < 0 the parabola is inside of |r|.
    geometry 1 sphere, 2 and 8 cylinder along z, 6 along x, 7 along y, 3 to 5 layer normal to x, y, z."""
    p = S["FBPOSRES_p"]
    kind, r0, k = p[:, 0].astype(int), p[:, 4], p[:, 5]
    use = np.array([[0, 0, 0], [1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 0]], float)[kind]

    def force(d):
        e = d * use
        r = _norm(e)
        s = r - np.abs(r0)
        on = np.where(r0 < 0, (s < 0) & (r > 0), s > 0)
        s = np.where(on, s, 0.0)
        return 0.5 * k * s * s, -(k * s / np.where(r > 0, r, 1.0))[:, None] * e, k * on
    return _tether(S, x, L, F, "FBPOSRES", force)


def dihedral_restraints(S, x, L, F):
    """Flat within dphi of phi0, a parabola outside."""
    ix, p = S["DIHRES"], S["DIHRES_p"]
    phi, u, g = _torsion(x, ix, L)
    s = _around(phi - np.radians(p[:, 0]))
    s = np.sign(s) * np.maximum(np.abs(s) - np.radians(p[:, 1]), 0.0)
    return float(0.5 * (p[:, 2] * s * s).sum()), _torsion_forces(F, ix, u, g, p[:, 2] * s, p[:, 2])


def other_rule(S, x, L):
    """For each kind of dihedral: forces and virial by the hard rule for atoms close to the axis, less those by the soft one, and the force that each atom gets from terms whose end is so close to the limit of the
    hard rule that rounding decides: four standard deviations of the distance, on which the rounded places of three atoms act with the weights 1, 2 and 1."""
    global HARD
    out, before, limit = {}, Axis.rule, HARD
    wide = 4.0 * math.sqrt(6.0) * Noise.sx
    for key in ("PDIHS", "PIDIHS", "IDIHS", "RBDIHS", "FOURDIHS", "DIHRES"):
        if key in S:
            name, fun = TERMS[key]
            F, W = np.zeros((4, *x.shape)), []
            for k, (rule, off) in enumerate((("soft", 0.0), ("hard", 0.0), ("hard", -wide), ("hard", wide))):
                Axis.rule, HARD = rule, (math.sqrt(limit) + off) ** 2 if off else limit
                W.append(fun(S, x, L, F[k])[1])
            HARD = limit
            if (F[0] != F[1]).any():
                out[name] = F[1] - F[0], W[1] - W[0], _norm(F[3] - F[2])
    Axis.rule = before
    return out


# key in the run input -> (name of the energy here, function)
TERMS = {
    "BONDS": ("bond", bonds), "G96BONDS": ("g96bond", quartic_bonds), "HARMONIC": ("harmonic", lambda S, x, L, F: bonds(S, x, L, F, "HARMONIC")),
    "FENEBONDS": ("fene", fene_bonds), "RESTRBONDS": ("restraint_bond", restraint_bonds),
    "ANGLES": ("angle", angles), "G96ANGLES": ("g96angle", cosine_angles), "RESTRANGLES": ("restricted_angle", restricted_angles), "UREY_BRADLEY": ("ub", urey_bradley),
    "PDIHS": ("proper", periodic), "PIDIHS": ("periodic_improper", lambda S, x, L, F: periodic(S, x, L, F, "PIDIHS")), "IDIHS": ("improper", harmonic_impropers),
    "RBDIHS": ("rb", ryckaert), "FOURDIHS": ("fourier", lambda S, x, L, F: ryckaert(S, x, L, F, "FOURDIHS")), "RESTRDIHS": ("restricted_torsion", restricted_torsions),
    "CBTDIHS": ("cbt", bending_torsions), "CMAP": ("cmap", cmap), "POSRES": ("posres", restraints), "FBPOSRES": ("fbposres", flat_restraints), "DIHRES": ("dihres", dihedral_restraints),
}
