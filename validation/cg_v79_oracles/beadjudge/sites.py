"""Virtual sites in FP64: positions from the atoms that build them, forces back onto these by the transposed derivative, and what that does to the virial.

With e.g. rij = xj - xi, always relative to the first atom i of a site:
  1          xi                                           2      xi + a rij                          2FD    xi + a rij / |rij|
  3          xi + a rij + b rik                           3FD    xi + b t / |t|,  t = rij + a rjk    3OUT   xi + a rij + b rik + c rij x rik
  3FAD       xi + a rij / |rij| + b p / |p|,  p = the part of rjk normal to rij
  4FDN       xi + c m / |m|,  m = (a rik - rij) x (b ril - rij)                                      N      weighted mean of any number of atoms
Sites can be built from other sites, as long as GROMACS places those earlier: by type in the order of tpr.SITES, within a type in the order of the file.
"""
import numpy as np

from .bonded import _dot, _norm, near
from .tpr import SITES, TprError


def _unit(v):
    n = _norm(v)[:, None]
    return v / n, n



# Every type: place(p, r) -> offset from atom i; back(p, r, f) -> forces on the atoms j, k, l (atom i takes the rest). p: columns of parameters, r: rij, rik, ril.
def _back3fad(p, r, f):
    a, b, rij, rjk = p[0], p[1], r[0], r[1] - r[0]
    e, d = _unit(rij)
    q = rjk - _dot(e, rjk)[:, None] * e
    n, l = _unit(q)
    g = b / l * (f - _dot(n, f)[:, None] * n)
    ge, along = _dot(g, e)[:, None], _dot(e, rjk)[:, None]
    fk = g - ge * e
    h = a * f - ge * rjk - along * g
    fij = (h - _dot(h, e)[:, None] * e) / d
    return [fij - fk, fk]


def _place3fad(p, r):
    e, _ = _unit(r[0])
    rjk = r[1] - r[0]
    return p[0] * e + p[1] * _unit(rjk - _dot(e, rjk)[:, None] * e)[0]


def _back3fd(p, r, f):
    n, l = _unit(r[0] + p[0] * (r[1] - r[0]))
    g = p[1] / l * (f - _dot(n, f)[:, None] * n)
    return [(1.0 - p[0]) * g, p[0] * g]


def _back2fd(p, r, f):
    n, l = _unit(r[0])
    return [p[0] / l * (f - _dot(n, f)[:, None] * n)]


def _back4fdn(p, r, f):
    ja, jb = p[0] * r[1] - r[0], p[1] * r[2] - r[0]
    n, l = _unit(np.cross(ja, jb))
    g = p[2] / l * (f - _dot(n, f)[:, None] * n)
    ga, gb = np.cross(jb, g), np.cross(g, ja)
    return [-(ga + gb), p[0] * ga, p[1] * gb]


KINDS = {
    "VSITE1": (lambda p, r: 0.0, lambda p, r, f: []),
    "VSITE2": (lambda p, r: p[0] * r[0], lambda p, r, f: [p[0] * f]),
    "VSITE2FD": (lambda p, r: p[0] * _unit(r[0])[0], _back2fd),
    "VSITE3": (lambda p, r: p[0] * r[0] + p[1] * r[1], lambda p, r, f: [p[0] * f, p[1] * f]),
    "VSITE3FD": (lambda p, r: p[1] * _unit(r[0] + p[0] * (r[1] - r[0]))[0], _back3fd),
    "VSITE3FAD": (_place3fad, _back3fad),
    "VSITE3OUT": (lambda p, r: p[0] * r[0] + p[1] * r[1] + p[2] * np.cross(r[0], r[1]),
                  lambda p, r, f: [p[0] * f + p[2] * np.cross(r[1], f), p[1] * f + p[2] * np.cross(f, r[0])]),
    "VSITE4FDN": (lambda p, r: p[2] * _unit(np.cross(p[0] * r[1] - r[0], p[1] * r[2] - r[0]))[0], _back4fdn),
}


class Sites:
    """All virtual sites of a system, in rounds: a round holds sites of one type that don't depend on each other."""

    def __init__(self, S):
        n, self.rounds = S["n"], []
        self.is_site = np.zeros(n, bool)
        rank = np.full(n, -1, np.int64)                                                # place in the order of GROMACS
        at = 0
        groups = []
        for kind in SITES:
            if kind not in S:
                continue
            ix, p = S[kind], S[kind + "_p"]
            if kind == "VSITEN":                                                       # one row for each atom of a site, the rows of a site one after the other
                first = np.concatenate([[0], np.flatnonzero(ix[1:, 0] != ix[:-1, 0]) + 1])
                size = np.diff(np.concatenate([first, [len(ix)]]))
                if (p[first, 0] != size).any():                                        # the same site twice in a row, or a wrong count
                    raise TprError("virtual sites of type N: the number of atoms doesn't fit")
                site = ix[first, 0]
                of = np.repeat(np.arange(len(first)), size)
                groups.append((kind, site, ix[:, 1], of, p[:, 1], first))
            else:
                site = ix[:, 0]
                groups.append((kind, site, ix[:, 1:], None, p, None))
            if self.is_site[site].any() or len(np.unique(site)) != len(site):
                raise TprError("a virtual site is built twice")
            self.is_site[site] = True
            rank[site] = at + np.arange(len(site))
            at += len(site)
        self.any = at > 0
        self.nested = False
        for kind, site, atoms, of, p, first in groups:
            k = np.arange(len(site)) if of is None else of
            rows = atoms if atoms.ndim == 2 else atoms[:, None]
            up = self.is_site[rows]
            if up.any():
                self.nested = True
                if (rank[rows] >= rank[site[k]][:, None])[up].any():
                    raise TprError(f"a virtual site of type {kind} is built from a site that GROMACS places later")
            todo = np.arange(len(site))
            while len(todo):                                                           # sites of the same type that depend on each other go into later rounds
                need = np.zeros(n, bool)
                need[site[todo]] = True
                bad = np.zeros(len(site), bool)
                np.logical_or.at(bad, k, need[rows].any(1)) if up.any() else None
                now, todo = todo[~bad[todo]], todo[bad[todo]]
                if not len(now):
                    raise TprError("virtual sites are built from each other in a circle")
                pick = np.zeros(len(site), bool)
                pick[now] = True
                if of is None:
                    self.rounds.append((kind, site[now], atoms[now], p[now]))
                else:
                    m = pick[of]
                    renum = np.cumsum(pick) - 1
                    self.rounds.append((kind, site[now], atoms[m], (renum[of[m]], p[m], atoms[first[now]])))

    def place(self, x, L):
        """Positions with all sites put in place."""
        if not self.any:
            return x
        x = np.array(x, dtype=float)
        for kind, site, at, p in self.rounds:
            if kind == "VSITEN":
                of, w, base = p
                d = near(x[at] - x[base][of], L)
                x[site] = x[base] + np.stack([np.bincount(of, w * d[:, a], len(site)) for a in range(3)], 1)
            else:
                r = [near(x[at[:, k]] - x[at[:, 0]], L) for k in range(1, at.shape[1])]
                x[site] = x[at[:, 0]] + KINDS[kind][0]([p[:, c : c + 1] for c in range(p.shape[1])], r)
        return x

    def speeds(self, x, v, L, h=1e-4):
        """Velocities with those of all sites: the derivative of their places along the velocities of the beads that build them."""
        site = self.is_site[:, None]
        w = np.where(site, 0.0, v)
        return np.where(site, (self.place(x + h * w, L) - self.place(x - h * w, L)) / (2.0 * h), v)

    lost = ()                                                                          # kinds whose forces vanish
    forward = False                                                                    # GROMACS: the sites of one type in the order of the file. What one of type N gets from another one of type N stays there

    def spread(self, F, x, L, virial=False):
        """Moves the forces of the sites to the atoms that build them, in place. x: positions with the sites in place. virial: returns what changes in the virial."""
        W = np.zeros((3, 3))
        order = self.rounds[::-1]
        if self.forward:
            order = [r for kind in dict.fromkeys(r[0] for r in order) for r in self.rounds if r[0] == kind]
        for kind, site, at, p in order:
            f = F[site].copy()
            F[site] = 0.0
            if kind in self.lost:                                                      # only to compare with GROMACS 2021, see step.Stepper
                W -= x[site].T @ f
                continue
            if kind == "VSITEN":
                of, w, base = p
                g = w[:, None] * f[of]
                for a in range(3):
                    F[:, a] += np.bincount(at, g[:, a], len(F))
                if virial:                                                             # zero but for weights that don't add up to one
                    d = near(x[at] - x[base][of], L)
                    W += d.T @ g - near(x[site] - x[base], L).T @ f
                continue
            r = [near(x[at[:, k]] - x[at[:, 0]], L) for k in range(1, at.shape[1])]
            out = KINDS[kind][1]([p[:, c : c + 1] for c in range(p.shape[1])], r, f)
            rest = f - sum(out) if out else f
            for k, g in enumerate([rest] + out):
                for a in range(3):
                    F[:, a] += np.bincount(at[:, k], g[:, a], len(F))
            if virial:
                u = near(x[site] - x[at[:, 0]], L)
                W += sum((r[k].T @ g for k, g in enumerate(out)), np.zeros((3, 3))) - u.T @ f
        if self.forward:                                                               # what is left on a site moves nothing
            F[self.is_site] = 0.0
        return -0.5 * W

    def spread_size(self, s, x, L, grid=0.0):
        """The same for the variances s of independent errors of the forces: a bound from the size of the derivatives.
        grid: the shares are rounded to its multiples, and the first bead gets what the others leave, so that their sum stays exact. The shares of equal weights have all the same error."""
        for kind, site, at, p in reversed(self.rounds):
            v = s[site].copy()
            s[site] = 0.0
            if kind == "VSITEN":
                own = np.bincount(p[0])[p[0]] > 1
                s += np.bincount(at, own * p[1] ** 2 * v[p[0]] + grid ** 2 / 4, len(s)) + np.bincount(p[2], ((np.bincount(p[0]) - 1) * grid) ** 2 / 4, len(s))
                if not own.all():                                                      # a site at the place of its only parent has the parent's rounding error: these add up as they are, not as independent ones
                    s[:] = (np.sqrt(s) + np.bincount(at, ~own * np.abs(p[1]) * np.sqrt(v[p[0]]), len(s))) ** 2
                continue
            s += np.bincount(at.ravel(), np.tile(np.r_[at.shape[1] - 1, np.ones(at.shape[1] - 1)], len(at)) * grid ** 2 / 4, len(s))
            r = [near(x[at[:, k]] - x[at[:, 0]], L) for k in range(1, at.shape[1])]
            size = np.zeros((at.shape[1], len(site)))
            for a in range(3):                                                         # norms of the columns of the transposed derivative
                e = np.zeros((len(site), 3))
                e[:, a] = 1.0
                out = KINDS[kind][1]([p[:, c : c + 1] for c in range(p.shape[1])], r, e)
                rest = e - sum(out) if out else e
                for k, g in enumerate([rest] + out):
                    size[k] += _dot(g, g)
            for k in range(at.shape[1]):
                s += np.bincount(at[:, k], size[k] * v, len(s))
        return s

    def edges(self):
        """Pairs (site, atom) for finding what belongs together."""
        out = [np.zeros((0, 2), int)]
        for kind, site, at, p in self.rounds:
            if kind == "VSITEN":
                out.append(np.c_[site[p[0]], at])
            else:
                out += [np.c_[site, at[:, k]] for k in range(at.shape[1])]
        return np.concatenate(out)
