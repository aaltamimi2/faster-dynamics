"""What single frames (x, v, f of a .trr) say about a run: constraints, water geometry, virtual sites, momentum, and the temperature of solute and water.

Temperatures: the velocities in the file belong to t - dt/2. For a vibration of (discrete) frequency W they are too hot by the factor (W dt/2) tan(W dt/2) and
the velocities at t, v + dt/2 (f + constraint forces)/m, are too cold; to second order in dt the temperature is (2 T_half + T_full) / 3. Without this, a solute
with constrained hydrogens looks 3.5 K (2 fs) or 10 K (4 fs) hotter than it is (SOLIS, 2026-12-23), in stock as well."""
import numpy as np
import scipy.sparse as sp
from gmxfiles import nearest
import scipy.sparse.linalg as spl

KB = 0.00831446261815324


class System:
    def __init__(self, t):
        """t: tpr.read(...)"""
        import tpr
        S = tpr.flatten(t); self.S, self.t, self.n, self.m = S, t, t.natoms, S["mass"]; self.dt = t.ir.dt
        self.wat = S["SETTLE"] if "SETTLE" in S else np.zeros((0, 3), int); self.doh, self.dhh = (S["SETTLE_p"][0] if len(self.wat) else (0, 0))[:2]
        self.con = np.concatenate([S[k] for k in ("CONSTR", "CONSTRNC") if k in S] or [np.zeros((0, 2), int)]); self.d0 = np.concatenate([S[k + "_p"][:, 0] for k in ("CONSTR", "CONSTRNC") if k in S] or [np.zeros(0)])
        self.site = S.get("VSITE3", np.zeros((0, 4), int)); self.ab = S.get("VSITE3_p", np.zeros((0, 2)))
        self.iswater = np.zeros(self.n, bool); self.iswater[self.wat.ravel()] = True
        if len(self.site): self.iswater[self.site[:, 0]] = True
        self.solute = ~self.iswater; self.real = self.m > 0
        # all constraints: solute bonds, then O-H1, O-H2, H1-H2 of each water
        w = self.wat; self.pairs = np.concatenate([self.con, w[:, [0, 1]], w[:, [0, 2]], w[:, [1, 2]]]) if len(w) else self.con
        nc = len(self.con); nw = 3 * len(w); a = self.solute & self.real; frac = 3 * a.sum() - nc; fw = 3 * (self.iswater & self.real).sum() - nw; lost = 3.0 if t.ir.nstcomm > 0 else 0.0
        tot = frac + fw; self.dof = {"solute": frac * (1 - lost / tot), "water": fw * (1 - lost / tot)}

    def shift(self, d, L):
        return nearest(d, L)

    def frame(self, q):
        """q: frame of gmxfiles.trr. Returns a dict of numbers."""
        x, v, f, L, m = q["x"].astype(float), q["v"], q["f"], q["cell"], self.m; r = {"step": int(q["step"]), "time": q["time"]}
        if np.ndim(L) == 2:                                                           # how far the box vectors b and c have left the tilt of the input, in rounding units of the edges
            a = self.t.box; r["tilt_units"] = float(max(abs(L[i, k] - a[i, k] / a[k, k] * L[k, k]) for i, k in ((1, 0), (2, 0), (2, 1))) / np.spacing(np.float32(np.diag(L).max())))
        if len(self.con):
            d = self.shift(x[self.con[:, 0]] - x[self.con[:, 1]], L); e = np.sqrt((d ** 2).sum(1)) / self.d0 - 1; r["constraint_rms"], r["constraint_max"] = float(np.sqrt(np.mean(e ** 2))), float(np.abs(e).max())
        if len(self.wat):
            o, a, b = (x[self.wat[:, k]] for k in range(3)); s = [self.shift(o - a, L), self.shift(o - b, L), self.shift(a - b, L)]; l = [np.sqrt((k ** 2).sum(1)) for k in s]
            r["water_max"] = float(max(np.abs(l[0] / self.doh - 1).max(), np.abs(l[1] / self.doh - 1).max(), np.abs(l[2] / self.dhh - 1).max()))
        if len(self.site):
            i, j, k, l = self.site.T; want = x[j] + self.ab[:, :1] * self.shift(x[k] - x[j], L) + self.ab[:, 1:] * self.shift(x[l] - x[j], L); r["site_max_nm"] = float(np.abs(self.shift(x[i] - want, L)).max())
        if v is None or f is None: return r
        v, f = v.astype(float), f.astype(float); mm = m[:, None]; ok = self.real; inv = np.where(ok, 1 / np.where(ok, m, 1), 0)[:, None]
        r["com_energy"] = float(0.5 * ((mm * v).sum(0) ** 2).sum() / m.sum()); r["finite"] = bool(np.isfinite(x).all() and np.isfinite(v).all() and np.isfinite(f).all())
        u = v + 0.5 * self.dt * f * inv; P = self.pairs
        if len(P):                                                                    # take out the velocity along the constraints: (B M^-1 B^T) lam = B u
            e = self.shift(x[P[:, 0]] - x[P[:, 1]], L); e /= np.sqrt((e ** 2).sum(1))[:, None]; k = np.arange(len(P)); n3 = 3 * self.n
            rows = np.repeat(k, 6); cols = np.concatenate([3 * P[:, :1] + np.arange(3), 3 * P[:, 1:] + np.arange(3)], 1).ravel(); B = sp.csr_matrix((np.concatenate([e, -e], 1).ravel(), (rows, cols)), shape=(len(P), n3))
            W = sp.diags(np.repeat(inv[:, 0], 3)); A = (B @ W @ B.T).tocsr(); rhs = B @ u.ravel(); lam, info = spl.cg(A, rhs, rtol=1e-8, maxiter=200) if "rtol" in spl.cg.__code__.co_varnames else spl.cg(A, rhs, tol=1e-8, maxiter=200)
            if info: raise ValueError("the constraint equations did not converge")
            u = u - (W @ (B.T @ lam)).reshape(-1, 3)
        for name, sel in (("solute", self.solute & ok), ("water", self.iswater & ok)):
            if sel.any() and self.dof[name] > 3:
                full, half = (float((mm[sel] * w[sel] ** 2).sum() / (KB * self.dof[name])) for w in (u, v)); r["Thalf_" + name], r["Tfull_" + name], r["T_" + name] = half, full, (2 * half + full) / 3
        r["K"] = float(0.5 * (mm * u ** 2).sum()); return r
