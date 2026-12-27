"""One leap-frog step of GROMACS in FP64: v-rescale, SETTLE, LINCS, C-rescale, removal of the centre of mass motion.

Order of a step s (md.cpp): forces at x(t) - thermostat factor from the kinetic energy at t - dt/2 - kick, drift - constraints - kinetic energy at t + dt/2 -
pressure of time t - centre of mass - barostat. The kinetic energy that the next thermostat sees is the one before the last two."""
import math

import numpy as np

from . import noise
from .forces import BOLTZ, PRESFAC, PhysicsError, near, total_virial, evaluate, volume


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
        self.im = 1.0 / mass
        self.blc = 1.0 / np.sqrt(self.im[self.i] + self.im[self.j])
        n = len(d)
        b, a, s = np.tile(np.arange(n), 2), np.concatenate([self.i, self.j]), np.concatenate([np.ones(n), -np.ones(n)])
        o = np.argsort(a, kind="stable")
        b, a, s = b[o], a[o], s[o]
        first = np.flatnonzero(np.concatenate([[True], a[1:] != a[:-1]]))
        size = np.diff(np.concatenate([first, [len(a)]]))
        rows, cols, coef, shared = [], [], [], []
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

    def __call__(self, x, xu, L):
        """Moves xu in place. Returns the multipliers (kg m^2 units of LINCS) and the directions."""
        i, j, d, im, blc = self.i, self.j, self.d, self.im, self.blc
        r = near(x[i] - x[j], L)
        r /= np.linalg.norm(r, axis=1)[:, None]
        B = self.coef * np.einsum("ij,ij->i", r[self.rows], r[self.cols])

        def move(lam):
            for k in range(3):
                xu[:, k] += np.bincount(j, weights=im[j] * lam * r[:, k], minlength=len(xu)) - np.bincount(i, weights=im[i] * lam * r[:, k], minlength=len(xu))
        lam = blc * self._expand(B, blc * (np.einsum("ij,ij->i", r, near(xu[i] - xu[j], L)) - d))
        move(lam)
        for _ in range(self.iter):
            e = near(xu[i] - xu[j], L)
            q = 2.0 * d * d - np.einsum("ij,ij->i", e, e)
            more = blc * self._expand(B, blc * (d - np.sqrt(np.maximum(q, 0.0))))
            move(more)
            lam = lam + more
        return lam, r


def water_and_bonds(S):
    """Splits the constraints: rigid three-site water (SETTLE, or three constraints that make a triangle of a whole molecule) and all others."""
    w, wd = [], []
    if "SETTLE" in S:
        w.append(S["SETTLE"])
        wd.append(S["SETTLE_p"][:, :2])
    c, d = S.get("CONSTR", np.zeros((0, 2), int)), S.get("CONSTR_p", np.zeros((0, 1)))[:, 0]
    if len(c):
        mol = S["molid"][c[:, 0]]
        n = np.bincount(mol, minlength=S["molid"].max() + 1)
        size = np.bincount(S["molid"][S["mass"] > 0], minlength=len(n))
        tri = (n == 3) & (size == 3)
        of = tri[mol]
        if of.any():
            t, td = c[of], d[of]
            if not (S["molid"][t[:, 0]].reshape(-1, 3) == S["molid"][t[:, :1]].reshape(-1, 3)[:, :1]).all():
                raise PhysicsError("constraints of water out of order")
            m = S["mass"]
            at = np.sort(t.reshape(-1, 6), axis=1)[:, ::2]                             # the three atoms, each twice
            heavy = np.argmax(m[at], axis=1)
            k = np.arange(len(at))
            o, h1, h2 = at[k, heavy], at[k, (heavy + 1) % 3], at[k, (heavy + 2) % 3]
            dd = {}
            for a in range(3):
                p = t[a::3]
                oh = (p == o[:, None]).any(1)
                dd[a] = (oh, td[a::3])
            doh = np.array([[v if q else np.nan for q, v in zip(*dd[a])] for a in range(3)])
            dhh = np.array([[np.nan if q else v for q, v in zip(*dd[a])] for a in range(3)])
            if np.nanmax(np.nanmax(doh, 0) - np.nanmin(doh, 0)) > 0 or (np.isnan(dhh).sum(0) != 2).any() or (m[h1] != m[h2]).any():
                raise PhysicsError("a triangle of constraints that isn't a water")
            lo, hi = np.minimum(h1, h2), np.maximum(h1, h2)
            w.append(np.c_[o, lo, hi])
            wd.append(np.c_[np.nanmax(doh, 0), np.nanmax(dhh, 0)])
        c, d = c[~of], d[~of]
    return (np.concatenate(w), np.concatenate(wd)) if w else (np.zeros((0, 3), int), np.zeros((0, 2))), (c, d)


# ------------------------------------------------------------------------------------------------------------------------- the step
class Stepper:
    def __init__(self, S, P, mesh_every=1, order=None, iterations=None):
        self.S, self.P, r = S, P, S["tpr"].ir
        self.r, self.every, self.dt = r, mesh_every, r.dt
        if r.integrator != 0:
            raise PhysicsError("only integrator = md")
        self.m = S["mass"]
        self.has = self.m > 0                                                          # virtual sites have no mass
        self.im = np.where(self.has, 1.0 / np.where(self.has, self.m, 1.0), 0.0)
        (self.w, self.wd), (c, d) = water_and_bonds(S)
        self.order, self.iterations = order or r.lincs_order, iterations or r.lincs_iter
        self.lincs = Lincs(c, d, np.where(self.has, self.m, 1.0), self.order, self.iterations) if len(c) else None
        if r.etc not in (0, 6) or r.epc not in (0, 5):                                 # no, V-rescale; no, C-rescale
            raise PhysicsError(f"coupling types {r.etc}, {r.epc}")
        if r.epc and r.epct not in (0, 1):
            raise PhysicsError("pressure coupling has to be isotropic or semi-isotropic")
        if r.comm_mode not in (0, 2):
            raise PhysicsError(f"comm-mode {r.comm_mode}")
        self.ngt, self.ngc = len(r.nrdf), len(S["tpr"].groupnames["com"])                # atoms with a higher number belong to no group: nothing corrects their motion
        self.gm = np.bincount(S["com"], weights=self.m, minlength=self.ngc + 1)[: self.ngc]
        self.compress, self.pref = np.diag(r.compress), np.diag(r.ref_p)
        self.group = None
        self.single = False                                                            # the barostat's factors in single precision, as GROMACS and most programs keep them

    # ---- which steps do what
    def t_step(self, s):
        return self.r.etc != 0 and (s + self.r.nsttcouple - 1) % self.r.nsttcouple == 0

    def p_step(self, s):
        return self.r.epc != 0 and s % self.r.nstpcouple == 0

    def com_step(self, s):
        return self.r.comm_mode == 0 and self.r.nstcomm > 0 and s % self.r.nstcomm == 0

    def mesh_step(self, s):
        return s % self.every == 0

    # ---- parts
    def drift(self, v):
        """Velocity of the centre of mass of each group, and what every atom loses with it."""
        g = self.S["com"]
        u = np.stack([np.bincount(g, weights=self.m * v[:, a], minlength=self.ngc + 1)[: self.ngc] for a in range(3)], 1) / self.gm[:, None]
        return u, np.r_[u, np.zeros((1, 3))][np.minimum(g, self.ngc)] * self.has[:, None]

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
                c = math.exp(-dtc / tau) if tau / dtc > 0.1 else 0.0
                r1, sn = noise.thermostat(nf, s, self.r.ld_seed)
                new = k + (1 - c) * (ref * (sn + r1 * r1) / nf - k) + 2 * r1 * math.sqrt(k * ref / nf * (1 - c) * c)
                lam[g] = math.sqrt(max(new, 0.0) / k)
                work += new - k
        return lam, work

    def constrain(self, x, xu, L):
        """Returns the constrained positions and the virial of the constraint forces."""
        xc, vir = xu.copy(), np.zeros((3, 3))
        f = 1.0 / self.dt ** 2
        if self.lincs is not None:
            lam, r = self.lincs(x, xc, L)
            vir += 0.5 * f * np.einsum("i,ia,ib->ab", lam * self.lincs.d, r, r)
        if len(self.w):
            w = self.w
            o = x[w[:, :1]]
            xo = near(x[w] - o, L)
            free = xo + (xu[w] - x[w])                                                 # same image as the old positions
            new = settle(xo, free, self.m[w[:, 0]], self.m[w[:, 1]], self.wd[:, 0], self.wd[:, 1])
            move = new - free
            xc[w] = xu[w] + move
            vir -= 0.5 * f * np.einsum("wk,wka,wkb->ab", self.m[w], xo, move)
        return xc, vir

    def prepare(self, x, v, L, converged=False):
        """Before the first step of a run that is no continuation: positions onto the constraints, then the velocities at t - dt/2 along with them (one step
        back in time from there), then every group's centre of mass at rest. converged: LINCS until nothing changes any more, else as often as the input says."""
        if self.lincs is not None and converged:
            keep, self.lincs.order, self.lincs.iter = (self.lincs.order, self.lincs.iter), 8, 12
            out = self.prepare(x, v, L)
            self.lincs.order, self.lincs.iter = keep
            return out
        x = self.constrain(x, x, L)[0]
        back = x - self.dt * v
        v = v - (self.constrain(x, back, L)[0] - back) / self.dt
        if self.r.comm_mode == 0:
            v = v - self.drift(v)[1]
        return x, np.where(self.has[:, None], v, 0.0)

    def mu(self, s, p, V):
        """Scaling factors of the box edges from the pressure tensor (bar)."""
        r = self.r
        k, kt = self.compress * r.nstpcouple * self.dt / r.tau_p, BOLTZ * r.ref_t[0]
        if len(set(r.ref_t[r.nrdf > 0])) > 1:
            raise PhysicsError("C-rescale needs one reference temperature")
        if r.epct == 0:
            g, = noise.barostat(s, r.ld_seed, 1)
            return np.exp(-k * (self.pref - np.trace(p) / 3) / 3 + np.sqrt(2 * kt * k * PRESFAC / V) * g / 3)
        g, h = noise.barostat(s, r.ld_seed, 2)
        pxy = 0.5 * (p[0, 0] + p[1, 1])
        out = np.empty(3)
        out[:2] = np.exp(-k[:2] * (self.pref[:2] - pxy) / 3 + np.sqrt(4 * kt * k[:2] * PRESFAC / V / 3) / 2 * g)
        out[2] = math.exp(-k[2] * (self.pref[2] - p[2, 2]) / 3 + math.sqrt(2 * kt * k[2] * PRESFAC / V / 3) * h)
        return out

    def forces(self, s, x, L, edge=0.0):
        return evaluate(self.S, x, L, self.P, edge=edge, with_mesh=self.mesh_step(s))

    def advance(self, s, x, v, L, ek=None, r=None, energies=True):
        """From x(t), v(t - dt/2), box to the next step. ek: kinetic energies (g, 3, 3) at t - dt/2 as the step before left them; without it they come from v.
        r: result of evaluate(). Returns a dict with x, v, L, ek of the next step and everything in between."""
        L = np.asarray(L, float)
        r = self.forces(s, x, L) if r is None else r
        ek = self.kinetic(v) if ek is None else ek
        lam, heat = self.lambdas(s, ek)
        fast, slow = r["near"], r["mesh"]
        F = fast + self.every * slow if self.mesh_step(s) else fast
        dt = self.dt
        vu = v * lam[self.S["tc"]][:, None] + F * (self.im * dt)[:, None]
        xu = x + vu * dt
        xc, cvir = self.constrain(x, xu, L)
        dv = (xc - xu) / dt
        vc = vu + dv
        out = {"free": vu, "lam": lam, "heat": heat, "F": F, "r": r}
        ek2 = self.kinetic(vc)
        out["ek"] = ek2
        V = volume(L)
        if self.p_step(s) or energies:
            if self.every > 1 and self.mesh_step(s):                                   # stock: constraint forces that belong to the plain forces
                vp = v * lam[self.S["tc"]][:, None] + (fast + slow) * (self.im * dt)[:, None]
                cvir = self.constrain(x, x + vp * dt, L)[1]
            kin = 0.5 * (ek + ek2).sum(0)
            fvir = total_virial(r)
            out.update(kin=kin, cvir=cvir, fvir=fvir, p=2.0 * PRESFAC / V * (kin - cvir - fvir), V=V)
        out["vcm"] = np.zeros((self.ngc, 3))
        if self.com_step(s):
            out["vcm"], less = self.drift(vc)
            vc = vc - less
        out["mu"], out["work"] = np.ones(3), 0.0
        if self.p_step(s):
            mu = self.mu(s, out["p"], V)
            mu = mu.astype(np.float32).astype(float) if self.single else mu
            out["work"] = -2.0 * float(((mu - 1.0) * np.diag(out["fvir"] + cvir)).sum())
            xc, vc, L = xc * mu, vc / mu, L * mu
            out["mu"] = mu
        out.update(x=xc, v=vc, L=L)
        if energies:
            e = r["E"]
            out["epot"] = sum(e.values())
            out["ekin"] = float(np.trace(out["kin"]))
        return out
