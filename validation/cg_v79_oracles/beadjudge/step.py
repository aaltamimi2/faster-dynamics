"""One leap-frog step of GROMACS in FP64: temperature coupling (V-rescale, Berendsen), constraints (LINCS of any order, SETTLE), pressure coupling (C-rescale, Berendsen,
Parrinello-Rahman; isotropic, semi-isotropic, anisotropic, surface tension; tilted boxes), frozen directions, removal of the centre of mass motion of each group.

Order of a step s (md.cpp): forces at x(t) - thermostat factor from the kinetic energy at t - dt/2 - Parrinello-Rahman: new box velocities from the pressure stored before -
kick, drift - constraints - kinetic energy at t + dt/2 - pressure of time t - centre of mass - box and positions scaled. The kinetic energy that the next thermostat sees is
the one before the last two. A box is a matrix with the box vectors as rows here, x and v are rows, too: scaling by a matrix mu is x @ mu, box @ mu."""
import copy
import math

import numpy as np

from . import noise
from .bonded import PhysicsError, near, rows, volume
from .forces import BOLTZ, PRESFAC, evaluate, gromacs_terms, total_virial

THERMOSTAT = {0: "no", 1: "berendsen", 6: "v-rescale"}
BAROSTAT = {0: "no", 1: "berendsen", 2: "parrinello-rahman", 5: "c-rescale"}
SHAPE = {0: "isotropic", 1: "semi-isotropic", 2: "anisotropic", 3: "surface-tension"}
SHAKE = 1                                                                              # constraint-algorithm


# ------------------------------------------------------------------------------------------------------------------------- constraints
def settle(xo, xu, mO, mH, dOH, dHH):
    """Miyamoto and Kollman 1992. xo: (w, 3, 3) O, H1, H2 before the step, xu: after it without constraints, both as whole molecules."""
    wt = mO + 2.0 * mH
    h = np.sqrt(dOH * dOH - 0.25 * dHH * dHH)
    ra = 2.0 * mH * h / wt
    rb, rc = h - ra, 0.5 * dHH
    com = (mO[:, None] * xu[:, 0] + mH[:, None] * (xu[:, 1] + xu[:, 2])) / wt[:, None]
    a1, b1, c1 = (xu[:, k] - com for k in range(3))
    vb, vc = xo[:, 1] - xo[:, 0], xo[:, 2] - xo[:, 0]
    n0 = np.cross(vb, vc)
    n1 = np.cross(a1, n0)
    n2 = np.cross(n0, n1)
    n0, n1, n2 = (v / np.linalg.norm(v, axis=1)[:, None] for v in (n0, n1, n2))

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)
    xb0, yb0, xc0, yc0 = dot(n1, vb), dot(n2, vb), dot(n1, vc), dot(n2, vc)
    za1, xb1, yb1, zb1, xc1, yc1, zc1 = dot(n0, a1), dot(n1, b1), dot(n2, b1), dot(n0, b1), dot(n1, c1), dot(n2, c1), dot(n0, c1)
    sphi = za1 / ra
    cphi = np.sqrt(1.0 - sphi * sphi)
    spsi = (zb1 - zc1) / (2.0 * rc * cphi)
    cpsi = np.sqrt(1.0 - spsi * spsi)
    ya2, xb2 = ra * cphi, -rc * cpsi
    t1, t2 = -rb * cphi, rc * spsi * sphi
    yb2, yc2 = t1 - t2, t1 + t2
    al = xb2 * (xb0 - xc0) + yb0 * yb2 + yc0 * yc2
    be = xb2 * (yc0 - yb0) + xb0 * yb2 + xc0 * yc2
    ga = xb0 * yb1 - xb1 * yb0 + xc0 * yc1 - xc1 * yc0
    q = al * al + be * be
    st = (al * ga - be * np.sqrt(q - ga * ga)) / q
    ct = np.sqrt(1.0 - st * st)
    a3 = np.stack([-ya2 * st, ya2 * ct, za1], -1)
    b3 = np.stack([xb2 * ct - yb2 * st, xb2 * st + yb2 * ct, zb1], -1)
    c3 = np.stack([-xb2 * ct - yc2 * st, -xb2 * st + yc2 * ct, zc1], -1)
    R = np.stack([n1, n2, n0], 1)
    return np.stack([com + np.einsum("wi,wia->wa", v, R) for v in (a3, b3, c3)], 1)


class Lincs:
    """Hess 1997: expansion of the given order, then the given number of corrections for the rotation. Same order of operations as lincs.cpp."""

    def __init__(self, pairs, d, mass, order, iterations):
        self.i, self.j, self.d, self.order, self.iter = pairs[:, 0], pairs[:, 1], d, order, iterations
        self.im = 1.0 / mass                                                           # a bead that is frozen altogether: 1e-30, as in GROMACS
        self.blc = 1.0 / np.sqrt(self.im[self.i] + self.im[self.j])
        n = len(d)
        b, a, s = np.tile(np.arange(n), 2), np.concatenate([self.i, self.j]), np.concatenate([np.ones(n), -np.ones(n)])
        o = np.argsort(a, kind="stable")
        b, a, s = b[o], a[o], s[o]
        first = np.flatnonzero(np.concatenate([[True], a[1:] != a[:-1]]))
        size = np.diff(np.concatenate([first, [len(a)]]))
        rows, cols, coef, shared = [b[:0]], [b[:0]], [s[:0]], [a[:0]]                 # stays that way if no two constraints share an atom
        for k in range(size.max()):                                                    # every pair of constraints that share an atom
            for m in range(size.max()):
                if k != m:
                    f = first[(size > k) & (size > m)]
                    rows.append(b[f + k])
                    cols.append(b[f + m])
                    coef.append(-s[f + k] * s[f + m] * self.im[a[f + k]])
                    shared.append(a[f])
        self.rows, self.cols, coef = np.concatenate(rows), np.concatenate(cols), np.concatenate(coef)
        self.coef = coef * self.blc[self.rows] * self.blc[self.cols]
        far = lambda q: self.i[q] + self.j[q] - at                                     # the ends that two constraints don't share: held, too, in a triangle
        at, N = np.concatenate(shared), len(mass)
        key = lambda p, q: np.minimum(p, q).astype(np.int64) * N + np.maximum(p, q)
        self.tri = np.isin(key(far(self.rows), far(self.cols)), key(self.i, self.j))
        self.n = n

    def _expand(self, B, rhs):
        sol, cur = rhs.copy(), rhs
        for _ in range(self.order):
            cur = np.bincount(self.rows, weights=B * cur[self.cols], minlength=self.n)
            sol += cur
        if self.tri.any():                                                             # as many terms again, only for the couplings inside of triangles
            t = self.tri
            for _ in range(self.order):
                cur = np.bincount(self.rows[t], weights=B[t] * cur[self.cols[t]], minlength=self.n)
                sol += cur
        return sol

    def __call__(self, x, xu, L, rounded=None):
        """Moves xu in place. Returns the multipliers (kg m^2 units of LINCS), the directions and what rounding the positions after each pass has moved the beads by (rounded: the function that does it), which isn't
        in the multipliers."""
        i, j, d, im, blc, off = self.i, self.j, self.d, self.im, self.blc, 0.0
        r = near(x[i] - x[j], L)
        r /= np.linalg.norm(r, axis=1)[:, None]
        B = self.coef * np.einsum("ij,ij->i", r[self.rows], r[self.cols])

        def move(lam):
            nonlocal off
            for k in range(3):
                xu[:, k] += np.bincount(j, weights=im[j] * lam * r[:, k], minlength=len(xu)) - np.bincount(i, weights=im[i] * lam * r[:, k], minlength=len(xu))
            if rounded:
                y = rounded(xu)
                off = off + (y - xu)
                xu[:] = y
        lam = blc * self._expand(B, blc * (np.einsum("ij,ij->i", r, near(xu[i] - xu[j], L)) - d))
        move(lam)
        for _ in range(self.iter):
            e = near(xu[i] - xu[j], L)
            q = 2.0 * d * d - np.einsum("ij,ij->i", e, e)
            more = blc * self._expand(B, blc * (d - np.sqrt(np.maximum(q, 0.0))))
            move(more)
            lam = lam + more
        return lam, r, off


class Shake:
    """GROMACS's SHAKE (shake.cpp): one constraint after the other, in the order of its beads, is brought to its length as the others stand, until in a whole round the squares of all lengths are within 2 tol of what they
    should be. No engine of this family makes its steps with it, but the start of a run is GROMACS's own work. Called like Lincs."""

    def __init__(self, pairs, d, mass, tol):
        o = np.lexsort((pairs.max(1), pairs.min(1)))
        self.d, self.o, self.i, self.j, self.want, self.im, self.tol = d, o, pairs[o, 0], pairs[o, 1], d[o] ** 2, 1.0 / mass, tol
        last, turn = {}, np.zeros(len(o), int)                                         # constraints that share no bead with an earlier one of their turn can be done at once
        for k, (a, b) in enumerate(zip(self.i.tolist(), self.j.tolist())):
            turn[k] = last[a] = last[b] = max(last.get(a, 0), last.get(b, 0)) + 1
        self.turns = [np.flatnonzero(turn == t) for t in range(1, turn.max() + 1)]
        self.moved = np.zeros(len(mass), int)                                          # how often each bead has been moved, so how often a program has rounded it; whoever wants to know sets it to 0

    def __call__(self, x, xu, L, rounded=None):
        first, g, off = near(x[self.i] - x[self.j], L), np.zeros(len(self.i)), np.zeros_like(xu)
        for _ in range(1000):
            done = True
            for t in self.turns:
                r = near(xu[self.i[t]] - xu[self.j[t]], L)
                miss = self.want[t] - np.einsum("ij,ij->i", r, r)
                k = np.abs(miss) > 2.0 * self.tol * self.want[t]
                if k.any():
                    done, t = False, t[k]
                    h = 0.5 * miss[k] / ((self.im[self.i[t]] + self.im[self.j[t]]) * np.einsum("ij,ij->i", first[t], r[k]))
                    g[t] += h
                    for b, way in ((self.i[t], h), (self.j[t], -h)):
                        y = xu[b] + (way * self.im[b])[:, None] * first[t]
                        xu[b] = rounded(y) if rounded else y
                        off[b] += xu[b] - y
                        self.moved[b] += 1
            if done:
                break
        else:
            raise PhysicsError(f"SHAKE hasn't reached shake-tol = {self.tol:g} after 1,000 rounds")
        n = np.linalg.norm(first, axis=1)
        lam, r = np.empty(len(g)), np.empty_like(first)
        lam[self.o], r[self.o] = -g * n, first / n[:, None]
        return lam, r, off


# ------------------------------------------------------------------------------------------------------------------------- the step
def low(a):
    """What lies above the diagonal moved below it: keeps the box vectors in their usual form."""
    return np.tril(a) + np.triu(a, 1).T


def same_form(H, L):
    """A box in the form of L: three edges or a matrix."""
    return np.diag(H).copy() if np.ndim(L) == 1 else H


class Stepper:
    """extras: objects with .forces(s, x, L, F) -> (name, energy, virial), such as pulling; they may remember what happened before.
    self.soft: a function step -> kinds of dihedrals with the soft limit close to their axis (forces.evaluate), or None."""

    def __init__(self, S, P, order=None, iterations=None, extras=(), real=np.float32, old=False, plumed=None):
        self.S, self.P, self.extras, self.real, self.plumed, r = S, P, list(extras), real, plumed, S["tpr"].ir                 # real: precision of the random numbers of the program under test
        S["sites"].lost = ("VSITE1",) if old else ()                                   # GROMACS 2021 forgets the forces of [ virtual_sites1 ]
        self.old = old                                                                 # GROMACS 2021: sites move with the box instead of being placed again; no Parrinello-Rahman at a run's first step
        self.r, self.dt, self.soft = r, r.dt, None
        self.shares = None                                                             # function step -> what judge.shares says about the program's plan, if it is known
        self.own_mesh = None                                                           # function step -> what judge.own_mesh says about it
        self.rounded = None                                                            # fake.Engine: rounds the positions for which the constraints are solved, and the barostat's factors, as a program in single precision does
        if r.integrator != 0:
            raise PhysicsError("only integrator = md")
        self.etc, self.epc, self.shape = THERMOSTAT.get(r.etc), BAROSTAT.get(r.epc), SHAPE.get(r.epct)
        if self.etc is None or self.epc is None or (self.epc != "no" and self.shape is None):
            raise PhysicsError(f"coupling types {r.etc}, {r.epc}, {r.epct}")
        if self.epc == "c-rescale" and self.shape == "anisotropic":
            raise PhysicsError("C-rescale is isotropic, semi-isotropic or with a surface tension")
        if self.epc == "parrinello-rahman" and self.shape == "surface-tension" and np.ndim(S["box"]) == 2:
            raise PhysicsError("Parrinello-Rahman with a surface tension in a tilted box")
        if self.epc != "no" and np.ndim(S["box"]) == 1 and np.any(np.asarray(r.compress) - np.diag(np.diag(r.compress))):
            raise PhysicsError("a compressibility that tilts a box which starts without any tilt")
        if r.comm_mode not in (0, 2):
            raise PhysicsError(f"comm-mode {r.comm_mode}")
        self.m = S["mass"]
        self.has = self.m > 0                                                          # virtual sites have no mass
        self.free = r.freeze[S["freeze"]] == 0 if r.freeze.any() else np.ones((S["n"], 3), bool)
        self.frozen = not self.free.all()
        im = np.where(self.has, 1.0 / np.where(self.has, self.m, 1.0), 0.0)
        self.im = im[:, None] * self.free if self.frozen else im[:, None]
        heavy = np.where(self.has, self.m, 1.0)
        if self.frozen:
            heavy = np.where(self.free.any(1), heavy, 1e30)
        c, d = (S["CONSTR"], S["CONSTR_p"][:, 0]) if "CONSTR" in S else ((), ())          # flatten() has put both kinds together
        fine = lambda n, k: (max(r.lincs_order, n), max(r.lincs_iter, k))
        self.least = fine(8, 3) if r.constr_alg == SHAKE or "SETTLE" in S else fine(0, 0)  # no engine of this family has SHAKE or SETTLE: it takes LINCS, since version 79.2 as fine as this at least
        self.order, self.iterations = (order, iterations) if order else self.least if r.constr_alg == SHAKE else fine(0, 0)       # V79.1 refuses SHAKE and takes the input's settings for all others
        self.lincs = Lincs(c, d, heavy, self.order, self.iterations) if len(c) else None
        self.shake = Shake(c, d, heavy, r.shake_tol) if len(c) and r.constr_alg == SHAKE else None     # only at the start of a run
        self.held = np.zeros(S["n"], bool)
        if len(c):
            self.held[c] = True
        self.w = None
        if "SETTLE" in S:
            self.w, self.wd = S["SETTLE"], S["SETTLE_p"][:, :2]
            self.held[self.w] = True
        self.ngt = len(r.nrdf)
        self.ngc = len(S["tpr"].groupnames["com"])                                     # beads with a higher number belong to no group: nothing corrects their motion
        self.gm = np.bincount(S["com"], weights=self.m, minlength=self.ngc + 1)[: self.ngc]
        self.beta, self.pref = np.asarray(r.compress, float), np.asarray(r.ref_p, float)
        self.bv, self.pprev, self.ratio = np.array(S["tpr"].boxv, float), np.zeros((3, 3)), None     # Parrinello-Rahman: box velocities as in the input, stored pressure; shape of the box
        self.given = None                                                              # box velocities of the next step, if somebody knows them better than the stored pressure
        self.factor = None                                                              # factors of the thermostat in the next step, if somebody knows them better than the velocities tell
        self.slip = 0.0                                                                 # bar, added to the pressure that the barostat gets: for the question what an error of that size does
        self.heard, self.unheard = None, 0                                             # pressure of this step as the run has written it, for the barostat; how many stored pressures had to be the judge's own

    # ---- which steps do what
    def t_step(self, s):
        return self.etc != "no" and (s + self.r.nsttcouple - 1) % self.r.nsttcouple == 0

    def p_step(self, s):
        """Steps at which the box changes."""
        n = self.r.nstpcouple
        return self.epc != "no" and (s + n - 1 if self.epc == "parrinello-rahman" else s) % n == 0

    def p_stored(self, s):
        """Steps whose pressure is used."""
        return self.epc != "no" and s % self.r.nstpcouple == 0

    def com_step(self, s):
        return self.r.comm_mode == 0 and self.r.nstcomm > 0 and s % self.r.nstcomm == 0

    # ---- parts
    def kinetic(self, v):
        """Tensor of the kinetic energy of each temperature group."""
        out = np.zeros((self.ngt, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                out[:, a, b] = out[:, b, a] = np.bincount(self.S["tc"], weights=0.5 * self.m * v[:, a] * v[:, b], minlength=self.ngt)
        return out

    def lambdas(self, s, ek):
        """Factors of the thermostat from the kinetic energies at t - dt/2, and what it does to the kinetic energy."""
        lam, work = np.ones(self.ngt), 0.0
        if self.t_step(s):
            for g in range(self.ngt):
                k, nf, tau, T = float(np.trace(ek[g])), self.r.nrdf[g], self.r.tau_t[g], self.r.ref_t[g]
                if tau < 0 or nf <= 0 or k <= 0:
                    continue
                ref, dtc = 0.5 * nf * BOLTZ * T, self.r.nsttcouple * self.dt
                if self.etc == "berendsen":
                    lam[g] = min(max(math.sqrt(1.0 + dtc / tau * (ref / k - 1.0)), 0.8), 1.25) if tau > 0 else 1.0
                    work += (lam[g] ** 2 - 1.0) * k
                    continue
                c = math.exp(-dtc / tau) if tau / dtc > 0.1 else 0.0
                if nf < 3.0001 and abs(nf - round(nf)) > 1e-4:
                    raise PhysicsError(f"a temperature group with {nf:.5g} degrees of freedom: below three GROMACS takes only whole numbers of them and stops, so there is no right answer")
                r1, sn = noise.thermostat(nf, s, self.r.ld_seed, self.real)
                new = k + (1 - c) * (ref * (sn + r1 * r1) / nf - k) + 2 * r1 * math.sqrt(k * ref / nf * (1 - c) * c)
                lam[g] = math.sqrt(max(new, 0.0) / k)
                work += new - k
        return lam, work

    def constrain(self, x, xu, L):
        """Returns the constrained positions and the virial of the constraint forces. self.off: what the positions were rounded by on the way."""
        xc, vir, self.off = xu.copy(), np.zeros((3, 3)), 0.0
        f = 1.0 / self.dt ** 2
        if self.lincs is not None:
            lam, r, self.off = self.lincs(x, xc, L, self.rounded)
            vir += 0.5 * f * np.einsum("i,ia,ib->ab", lam * self.lincs.d, r, r)
        if self.w is not None:
            w = self.w
            o = x[w[:, :1]]
            xo = near(x[w] - o, L)
            free = xo + (xu[w] - x[w])                                                 # same image as the old positions
            new = settle(xo, free, self.m[w[:, 0]], self.m[w[:, 1]], self.wd[:, 0], self.wd[:, 1])
            move = new - free
            xc[w] = xu[w] + move
            vir -= 0.5 * f * np.einsum("wk,wka,wkb->ab", self.m[w], xo, move)
        return xc, vir

    def drift(self, v):
        """Velocity of the centre of mass of each group, and what every bead loses with it."""
        g = self.S["com"]
        u = np.stack([np.bincount(g, weights=self.m * v[:, a], minlength=self.ngc + 1)[: self.ngc] for a in range(3)], 1) / self.gm[:, None]
        return u, np.r_[u, np.zeros((1, 3))][np.minimum(g, self.ngc)] * self.has[:, None] * self.free

    def prepare(self, x, v, L, converged=False):
        """Before the first step of a run that is no continuation: positions onto the constraints, then the velocities at t - dt/2 along with them (one step
        back in time from there), then every group's centre of mass at rest. As GROMACS does it: LINCS as often as the input says, or its SHAKE. converged: until nothing changes any more."""
        keep = self.lincs
        if keep is not None and (converged or self.shake):
            self.lincs = self.finer() if converged else self.shake
        try:
            return self._prepare(x, v, L)
        finally:
            self.lincs = keep

    def finer(self):
        out = copy.copy(self.lincs)
        out.order, out.iter = 8, 12
        return out

    def _prepare(self, x, v, L):
        v = v * self.free
        x = self.constrain(x, x, L)[0]                                                 # also along the frozen axes of beads that are free along others
        back = x - self.dt * v
        back = self.rounded(back) if self.rounded else back
        v = (v - (self.constrain(x, back, L)[0] - back - self.off) / self.dt) * self.free
        if self.r.comm_mode == 0:
            v = v - self.drift(v)[1]
        return x, np.where(self.has[:, None], v, 0.0)

    def to_the_end(self, x0, v0, x, v, L):
        """For a run that GROMACS's SHAKE has begun. SHAKE leaves lengths that are off by up to shake-tol, so the first frame (x, v) isn't what comes out of the input (x0, v0) if it is put on the constraints to the end. But all
        that SHAKE moves goes along the constraints of the input, so the frame, put on them to the end as well, has to be the same. Returns the positions of the frame and of the input after that, the velocities of both,
        and by how much the lengths in the frame, and those one step earlier, are off (relative)."""
        keep, u = self.lincs, 0.0
        c, d = self.S["CONSTR"], self.S["CONSTR_p"][:, 0]

        def miss(y):
            r = near(y[c[:, 0]] - y[c[:, 1]], L)
            return np.abs(np.einsum("ij,ij->i", r, r) / d ** 2 - 1.0) / 2.0

        def back(w):
            y = x - self.dt * w
            return (w - (self.constrain(x, y, L)[0] - y) / self.dt) * self.free
        try:
            self.lincs, x = self.finer(), x0 + near(x - x0, L)
            here = [self.constrain(x0, y, L)[0] for y in (x, x0)]
            want = back(v0 * self.free)
            if self.r.comm_mode == 0:                                                  # the drift is taken off after SHAKE
                u = self.drift(want)[1]
            return here, [np.where(self.has[:, None], w - u, 0.0) for w in (back(v + u), want)], miss(x), miss(x - self.dt * (v + u))
        finally:
            self.lincs = keep

    # ---- boxes
    def keep_shape(self, H):
        """With isotropic or semi-isotropic coupling the box keeps its shape: all edges, or those in the plane, in a fixed ratio to the first one."""
        if self.shape in ("anisotropic", "surface-tension") or self.epc == "no":
            return H
        n = 3 if self.shape == "isotropic" else 2
        if self.ratio is None:
            self.ratio = H / H[0, 0]
        H = H.copy()
        H[1:, :n] = self.ratio[1:, :n] * H[0, 0]
        return np.tril(H)

    def mu(self, s, p, V, H):
        """Scaling matrix of C-rescale or Berendsen from the pressure tensor (bar) and the box."""
        r, b = self.r, np.diag(self.beta)
        k, out = b * r.nstpcouple * self.dt / r.tau_p, np.zeros(3)
        pr = np.diag(self.pref)
        now = np.full(3, np.trace(p) / 3) if self.shape == "isotropic" else np.array([0.5 * (p[0, 0] + p[1, 1])] * 2 + [p[2, 2]])
        tension = self.pref[0, 0] if self.shape == "surface-tension" else None          # surface tension times the number of surfaces (bar nm)
        if self.epc == "berendsen":
            if tension is not None:
                step = r.nstpcouple * self.dt / r.tau_p * (pr[2] - now[2]) if b[2] else 0.0
                z = 1.0 - b[2] * step
                return np.diag(np.r_[1.0 + k[:2] * (tension / (z * H[2, 2]) - (now[2] + step - now[0])) / 2, z])
            if self.shape == "anisotropic":
                return low(np.eye(3) - self.beta * r.nstpcouple * self.dt / r.tau_p * (self.pref - p) / 3)
            return np.diag(1.0 - k * (pr - now) / 3)
        if r.ensemble_t is None:
            raise PhysicsError("C-rescale needs an ensemble temperature: the same reference temperature in all groups")
        kt = BOLTZ * r.ensemble_t
        if self.shape == "isotropic":
            g, = noise.barostat(s, r.ld_seed, 1, self.real)
            return np.diag(np.exp(-k * (pr - now) / 3 + np.sqrt(2 * kt * k * PRESFAC / V) * g / 3))
        g, h = noise.barostat(s, r.ld_seed, 2, self.real)
        if tension is not None:
            pr = np.array([pr[2] - tension / H[2, 2]] * 2 + [pr[2]])
        out[:2] = np.exp(-k[:2] * (pr[:2] - now[:2]) / 3 + np.sqrt(4 * kt * k[:2] * PRESFAC / V / 3) / 2 * g)
        out[2] = math.exp(-k[2] * (pr[2] - now[2]) / 3 + math.sqrt(2 * kt * k[2] * PRESFAC / V / 3) * h)
        return np.diag(out)

    def inertia(self, H):
        """Inverse masses of the box vectors."""
        return 4.0 * math.pi ** 2 * self.beta / (3.0 * self.r.tau_p ** 2 * np.diag(H).max())

    def pr_push(self, H, bv, p):
        """New box velocities from the pressure p (bar)."""
        V, w, inv = float(np.prod(np.diag(H))), self.inertia(H), np.linalg.inv(H)
        less = p - self.pref
        if self.shape == "surface-tension":                                            # stock divides the tension by the edge itself, not by the height as the other barostats do
            for d in (0, 1):
                less[d, d] = 0.5 * (p[0, 0] + p[1, 1]) - (p[2, 2] - self.pref[d, d] / H[d, d])
        t = low(inv.T @ less)
        if self.shape == "anisotropic":
            a = t * w * V
        else:
            rel = np.diag(t) / np.diag(H)                                              # relative change that each edge would like to have
            a = w[0, 0] * V * rel.mean() * H if self.shape == "isotropic" else np.r_[w[:2, :2].max() * V * rel[:2].mean() * H[:2], [t[2] * w[2] * V]]
        return self.keep_shape(bv + self.r.nstpcouple * self.dt * np.tril(a)) if np.any(bv) or np.any(a) else np.zeros((3, 3))

    def of_box(self, H, A):
        """inv(H) A, without the sideways parts if nothing pushes the box sideways."""
        m = np.tril(np.linalg.inv(H) @ A)
        return m if np.any(self.beta - np.diag(np.diag(self.beta))) else np.diag(np.diag(m))

    # ---- all of it
    def plain(self, s):
        """Does GROMACS calculate neither energies nor a virial in step s (md.cpp: bCalcEner, bCalcVir)? None: nobody can tell, because PLUMED has asked for the energy. Where a run is interrupted, the last step
        of the first part has them, too; but it is done once more in the second part, and only that one counts here."""
        r, due = self.r, lambda n: n > 0 and s % n == 0
        if any(due(r.out.get(k, 0)) for k in ("nstcalcenergy", "nstenergy", "nstlog")) or (self.epc != "no" and due(r.nstpcouple)) or s in (r.init_step, r.init_step + r.nsteps):
            return False
        return None if self.plumed is not None and self.plumed.scaled else True

    def books(self, s):
        """Which of the three numbers of judge.shares holds for step s: 0 a plain step, 2 one with a virial for the barostat and nothing else, 1 any other, also if nobody can tell."""
        r = self.r
        if self.plain(s):
            return 0
        only = self.epc != "no" and s % r.nstpcouple == 0 and s not in (r.init_step, r.init_step + r.nsteps) and not any(n > 0 and s % n == 0 for n in (r.out.get(k, 0) for k in ("nstcalcenergy", "nstenergy", "nstlog")))
        return 2 if only and not (self.plumed is not None and self.plumed.scaled) else 1

    def forces(self, s, x, L, edge=0.0, noise=False, parts=False):
        fun = [lambda S, y, B, F, e=e: e.forces(s, y, B, F) for e in self.extras]
        more = self.shares(s)[self.books(s)] if noise and self.shares else 0
        r = evaluate(self.S, x, L, self.P, edge=edge, noise=noise, extras=fun, place=not self.old, parts=parts, soft=self.soft and self.soft(s), shares=more)
        r["own_mesh"] = self.own_mesh(s) if noise and self.own_mesh else None
        return r if self.plumed is None else self.plumed.finish(s, x, L, r, lambda: gromacs_terms(r["E"])["Potential"])

    def advance(self, s, x, v, L, ek=None, r=None, energies=True):
        """From x(t), v(t - dt/2), box to the next step. ek: kinetic energies (g, 3, 3) at t - dt/2 as the step before left them; without it they come from v.
        r: result of forces(). Returns a dict with x, v, L, ek of the next step and everything in between. Parrinello-Rahman reads and updates self.bv and self.pprev."""
        L, H, dt = np.asarray(L, float), np.array(rows(L), float), self.dt
        if self.ratio is None:
            self.keep_shape(H)
        r = self.forces(s, x, L) if r is None else r
        ek = self.kinetic(v) if ek is None else ek
        lam, heat = self.lambdas(s, ek)
        if self.factor is not None:                                                    # the thermostat's factors are known from somewhere else
            lam, self.factor = np.asarray(self.factor, float), None
        F = r["near"] + r["mesh"]
        push, move, change, long = 0.0, self.p_step(s), None, self.r.nstpcouple * dt
        if move and self.epc == "parrinello-rahman":
            if not (self.old and s == self.r.init_step):                                # GROMACS 2021 pushes for the first time one coupling later
                self.bv, self.given = self.pr_push(H, self.bv, self.pprev) if self.given is None else self.given, None
            new = self.keep_shape(H + long * self.bv)
            M, change = self.of_box(H, self.bv), self.of_box(H, new)
            change = self.rounded(change) if self.rounded else change
            push = -long * v @ M.T * self.has[:, None] * self.free
        vu = v * lam[self.S["tc"]][:, None] + F * (self.im * dt) + push
        xu = x + vu * dt
        xu = self.rounded(xu) if self.rounded else xu
        xc, cvir = self.constrain(x, xu, L)
        vc = vu + (xc - xu - self.off) / dt
        if self.frozen:
            xc, vc = np.where(self.free, xc, x), vc * self.free
        out = {"free": vu, "lam": lam, "heat": heat, "F": F, "r": r, "work": 0.0, "mu": np.eye(3), "bv": self.bv.copy()}
        ek2 = self.kinetic(vc)
        out["ek"] = ek2
        V = volume(L)
        if self.p_stored(s) or energies:
            kin, fvir = 0.5 * (ek + ek2).sum(0), total_virial(r)
            out.update(kin=kin, cvir=cvir, fvir=fvir, p=2.0 * PRESFAC / V * (kin - cvir - fvir), V=V)
        out["vcm"] = np.zeros((self.ngc, 3))
        if self.com_step(s):
            out["vcm"], less = self.drift(vc)
            vc = vc - less
        if self.old and self.S["sites"].any:
            xc = self.S["sites"].place(xc, L)
        if move and self.epc == "parrinello-rahman":
            xc, H = np.where(self.free, xc @ change, xc), new
            out["mu"] = change
        elif move:
            mu = self.mu(s, (out["p"] if self.heard is None else self.heard) + self.slip * np.eye(3), V, H)
            mu = self.rounded(mu) if self.rounded else mu
            out["work"] = -2.0 * float((np.tril(mu - np.eye(3)) * (out["fvir"] + cvir)).sum())
            xc = np.where(self.free, xc @ mu, xc)
            if self.epc == "c-rescale":
                vc = np.where(self.free, vc @ np.linalg.inv(mu), vc)
            H = self.keep_shape(H @ mu)
            out["mu"] = mu
        if self.epc == "parrinello-rahman" and self.p_stored(s):
            self.pprev = (out["p"] if self.heard is None else self.heard) + self.slip * np.eye(3)
        L = same_form(H, L)
        if self.S["sites"].any and not self.old:                                       # placed again from the new positions before anybody looks at them
            xc = self.S["sites"].place(xc, L)
        out.update(x=xc, v=vc, L=L)
        if energies:
            e = r["E"]
            out["epot"] = sum(e.values())
            out["ekin"] = float(np.trace(out["kin"]))
            out["ekin_groups"] = 0.5 * np.trace(ek + ek2, axis1=1, axis2=2)
            out["box_energy"] = self.box_energy(L, self.bv) if self.epc == "parrinello-rahman" else 0.0
            # conserved energy: potential + kinetic + box_energy - all heat + all work, each up to and with this step
        return out

    def box_energy(self, H, bv):
        """Parrinello-Rahman's own share of the conserved energy."""
        w = self.inertia(np.asarray(rows(H), float))
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(w > 0, 0.5 * bv ** 2 / (w * PRESFAC), 0.0)
        return float(np.tril(k).sum()) + volume(H) * float(np.trace(self.pref)) / (3.0 * PRESFAC)
