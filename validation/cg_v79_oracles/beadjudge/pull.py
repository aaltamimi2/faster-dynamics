"""Pulling of centres of mass, from the definition of each coordinate xi: forces are -dV/dxi times its derivatives.

Coordinates: distance, direction, direction-periodic, cylinder, direction-relative, angle, dihedral, angle-axis. Potentials: umbrella, constant force, flat-bottom, flat-bottom-high.
Centres: with weights, around a reference bead or around the centre one step earlier (pull-pbc-ref-prev-step-com); group 0 is a fixed point.
Virial as GROMACS books it: -1/2 sum f_a dr_b over the vectors between the groups, the axis of the force first (everything else has the axis of the position first; it shows only in
the parts beside the diagonal of forces that don't point along dr); nothing for direction-periodic, and only the axial part for cylinder."""
import math

import numpy as np

from .bonded import PhysicsError, near, rows

GEOMETRY = ("distance", "direction", "cylinder", "direction-periodic", "direction-relative", "angle", "dihedral", "angle-axis")
DEGREES = ("angle", "dihedral", "angle-axis")


def _unit(v):
    return v / math.sqrt(float(v @ v))


class Pull:
    def __init__(self, S):
        r = S["tpr"].ir
        self.p, self.dt, self.t0, self.m = r.pull, r.dt, getattr(r, "init_t", 0.0), S["mass"]
        self.w = []
        for k, g in enumerate(self.p.groups):
            if len(g.atoms) > 1 and g.pbcatom < 0:
                raise PhysicsError("pull groups with cosine weights")
            w = self.m[g.atoms] * (g.weights if len(g.weights) else 1.0)
            if len(g.atoms) == 1 and w[0] == 0:                    # a single site without mass is its own centre
                w = np.ones(1)
            if len(g.atoms) and not w.sum() > 0:
                raise PhysicsError(f"pull group {k} has no mass")
            self.w.append(w)
        for c in self.p.coords:
            if c.geometry not in GEOMETRY or c.type not in ("umbrella", "constant-force", "flat-bottom", "flat-bottom-high"):
                raise PhysicsError(f"pull coordinate of type {c.type}, geometry {c.geometry}")
        self.seen = {}                                             # step -> centres, of the last two steps

    def reference(self, c, t):
        v = c.init + c.rate * t
        if c.geometry in DEGREES:
            v = math.radians(v)
        return v

    @staticmethod
    def fold(dev):
        """How far a dihedral is from its reference, less all full turns. GROMACS takes back one at most (make_periodic_2pi), and so did V79.0; from V79.1 on the engine takes back all of them."""
        return (dev + math.pi) % (2 * math.pi) - math.pi

    def centres(self, s, x, L):
        """The centre of each group: the images of its beads next to pbcatom, or with pull-pbc-ref-prev-step-com next to the centre one step before. A run begins with the centre next to
        pbcatom in its place. One that goes on takes it from the checkpoint (suite.remembered). For frames that are farther apart it is the centre in the last one."""
        out, old = [], self.seen[max(k for k in self.seen if k < s)] if any(k < s for k in self.seen) else {}
        for k, (g, w) in enumerate(zip(self.p.groups, self.w)):
            if not len(g.atoms):
                out.append(None)
                continue
            around = lambda ref: ref + (w[:, None] * near(x[g.atoms] - ref, L)).sum(0) / w.sum()      # noqa: B023, E731
            if len(g.atoms) == 1:
                out.append(around(x[g.atoms[0]]))
            elif self.p.prev_step:
                out.append(around(old[k] if k in old else around(x[g.pbcatom])))
            else:
                out.append(around(x[g.pbcatom]))
        return out

    def forces(self, s, x, L, F):
        """Adds the forces to F. Returns "pull", energy, virial. self.values, self.scalars: coordinate and force of each one. self.columns: the numbers of a line of the file pullx, for every
        coordinate its value, its reference, the parts of its vectors and the centres of its groups, as far as the input asks for them; self.what: what each of them is, "nm", "degrees", "turn" (degrees
        that begin again after 360), or (number of the centre, axis). self.reach: see too_long."""
        t, X, V, W, cs = self.t0 + s * self.dt, self.centres(s, x, L), 0.0, np.zeros((3, 3)), self.p.coords
        self.seen = {**{k: v for k, v in self.seen.items() if k == max((j for j in self.seen if j < s), default=None)}, s: {k: v for k, v in enumerate(X) if v is not None}}
        self.values, self.scalars, self.columns, self.what, self.reach, seen = [], [], [], [], [], 0

        def push(group, f):
            if len(self.p.groups[group].atoms):
                w = self.w[group]
                np.add.at(F, self.p.groups[group].atoms, (w / w.sum())[:, None] * f)

        for c in cs:
            ref, g, dim = self.reference(c, t), c.group, c.dim.astype(float)
            at = lambda k: c.origin.astype(float) if X[g[k]] is None else X[g[k]]
            between = lambda a, b: near((at(b) - at(a))[None], L)[0] * dim
            beads = None                                           # forces on single beads (cylinder)
            if c.geometry == "distance":
                d = between(0, 1)
                xi = math.sqrt(float(d @ d))
                vectors, slopes = [d], [d / xi if xi > 0 else np.zeros(3)]
            elif c.geometry in ("direction", "direction-periodic"):
                v = c.vec.astype(float)
                if c.geometry == "direction":
                    d = between(0, 1)
                else:                                              # the image closest to where the reference value wants it
                    d = near((at(1) - at(0) - ref * v)[None], L)[0] * dim + ref * v
                xi, vectors, slopes = float(d @ v), [d], [v]
            elif c.geometry == "cylinder":
                v, R2, ix = c.vec.astype(float), self.p.cylinder_r ** 2, self.p.groups[g[0]].atoms
                a0 = at(1) - ref * v
                dx = near(x[ix] - a0, L)
                a = dx @ v
                rho = dx - a[:, None] * v
                q = (rho ** 2).sum(1) / R2
                inside = q < 1
                m = self.w[g[0]]
                w, dw = np.where(inside, (1 - q) ** 2, 0.0), np.where(inside, -2 * (1 - q) / R2, 0.0)      # weight, its derivative by rho^2
                M = (m * w).sum()
                A = (m * w * a).sum() / M                          # the centre along v, seen from a0
                xi = ref - A
                grad = (m / M)[:, None] * (w[:, None] * v + (a - A)[:, None] * (2 * dw)[:, None] * rho)    # dA / dx of each bead
                d = xi * v
                vectors, slopes, beads = [d], [v], (ix, -grad, grad.sum(0))
            elif c.geometry == "direction-relative":
                d, u = between(0, 1), between(2, 3)
                n = math.sqrt(float(u @ u))
                v = u / n
                xi = float(d @ v)
                vectors, slopes = [d, u], [v, (d - xi * v) / n]
            elif c.geometry in ("angle", "angle-axis"):
                a = between(0, 1)
                b = between(2, 3) if c.geometry == "angle" else c.vec.astype(float)
                na, nb = math.sqrt(float(a @ a)), math.sqrt(float(b @ b))
                cos = float(a @ b) / na / nb
                sin = float(np.linalg.norm(np.cross(a / na, b / nb)))
                xi = math.atan2(sin, cos)
                on = (lambda p, q, np_, nq: (cos * p / np_ - q / nq) / (sin * np_)) if sin > 0 else (lambda p, q, np_, nq: 0 * p)
                vectors, slopes = [a], [on(a, b, na, nb)]
                if c.geometry == "angle":
                    vectors.append(b)
                    slopes.append(on(b, a, nb, na))
            else:                                                  # dihedral
                a, b, e = between(0, 1), between(2, 3), between(4, 5)
                m, n, nb = np.cross(a, b), np.cross(b, e), math.sqrt(float(b @ b))
                xi = math.atan2(nb * float(a @ n), float(m @ n))
                ga, ge = -nb * m / float(m @ m), nb * n / float(n @ n)
                ga, ge = -ga, ge                                   # a runs towards the axis, e away from it
                gb = -(float(a @ b) * ga + float(e @ b) * ge) / nb ** 2
                vectors, slopes = [a, b, e], [ga, gb, ge]
            self.reach.append(too_long(c, vectors, slopes[0], L))
            dev = xi - ref
            if c.geometry == "dihedral":
                dev = self.fold(dev)
            if (c.type == "flat-bottom" and dev < 0) or (c.type == "flat-bottom-high" and dev > 0) or (c.geometry == "distance" and xi == 0):
                dev = 0.0
            if c.type == "constant-force":
                f, e = -c.k, c.k * xi
            else:
                f, e = -c.k * dev, 0.5 * c.k * dev * dev
            V += e
            self.values.append(math.degrees(xi) if c.geometry in DEGREES else xi)
            self.scalars.append(f)
            on = [m for m in range(3) if c.dim[m]]
            line = [(self.values[-1], "turn" if c.geometry == "dihedral" else "degrees" if c.geometry in DEGREES else "nm")]
            if self.p.print_ref:
                line.append((math.degrees(ref) if c.geometry in DEGREES else ref, line[0][1]))
            if self.p.print_components:
                line += [((d * dim)[m], "nm") for d in vectors for m in on]
            if self.p.print_com:                                   # of a cylinder: the centre of what it holds, on the line through the other group; a fixed point counts as a group at 0
                for n, k in enumerate(g):
                    y = X[k] if X[k] is not None else np.zeros(3)
                    line += [((at(1) - vectors[0] if c.geometry == "cylinder" and n == 0 else y)[m], (seen, m)) for m in on]
                    seen += 1
            self.columns += [float(v) for v, _ in line]
            self.what += [w for _, w in line]
            for k, (d, q) in enumerate(zip(vectors, slopes)):
                if c.geometry != "direction-periodic":
                    W -= 0.5 * np.outer(f * q, d) if not (c.geometry == "direction-relative" and k == 1) else 0.0
                if beads is None:
                    push(g[2 * k + 1], f * q)
                    push(g[2 * k], -f * q)
            if beads is not None:
                np.add.at(F, beads[0], f * beads[1])
                push(g[1], f * beads[2])
        return "pull", V, W

    def check(self, S, x, L, h=1e-5):
        """Largest difference between the forces and the slope of the energy, over some beads of every group: a test of the formulas above."""
        F, big = np.zeros_like(x), 0.0
        keep = self.seen
        self.forces(0, x, L, F)
        size = np.abs(F).max()
        for g in self.p.groups:
            for i in g.atoms[:: max(1, len(g.atoms) // 3)][:4]:
                for k in range(3):
                    e = []
                    for sgn in (1, -1):
                        y = x.copy()
                        y[i, k] += sgn * h
                        e.append(self.forces(0, y, L, np.zeros_like(x))[1])
                    big = max(big, abs(-(e[0] - e[1]) / (2 * h) - F[i, k]))
        self.seen = keep
        return big / size


def too_long(c, vectors, along, L):
    """The longest vector between the groups of a coordinate, by the length at which GROMACS ends the run: 0.98 times half the shortest length of the box that counts (max_pull_distance2 and
    low_get_pull_coord_dr in pull.cpp). Above 1 the run can't go on. along: the direction, for geometries that have one; axes on which it has no part don't count."""
    if c.geometry == "direction-periodic":
        return 0.0
    B, on, straight = rows(L), [m for m in range(3) if c.dim[m]], c.geometry in ("direction", "direction-relative", "cylinder")
    if straight:
        box = [B[m, m] ** 2 - sum(B[d, m] ** 2 for d in range(m + 1, 3)) for m in range(3) if along[m] != 0]
        on = [m for m in on if along[m] != 0]
    else:
        box = [B[m, m] ** 2 + sum(B[m, d] ** 2 for d in range(m) if c.dim[d]) for m in on]
    return max(math.sqrt(sum(d[m] ** 2 for m in on)) for d in vectors) / (0.49 * math.sqrt(min(box)))


def attach(S):
    """The pull code of an input as a list of extra forces for step.Stepper."""
    r = S["tpr"].ir
    return [Pull(S)] if getattr(r, "pull", None) is not None else []
