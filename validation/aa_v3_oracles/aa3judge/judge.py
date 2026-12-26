"""Judges every step of a run from the files it wrote, against one FP64 step from the run's own state before it.

What is known about step s from the frames s and s + 1: x(s), v(s - 1/2), box(s) -> x(s + 1), v(s + 1/2), box(s + 1), and f(s) if the run wrote forces.
From the change of the velocities follows the force that acted on every rigid body (atoms coupled by constraints), whatever the constraints did. So the plain
production kernels can be judged without asking the program for forces.

Limits. None of them comes from results of the program under test.
  force      z = error / expected rounding error (forces.evaluate(noise=True); for forces from velocities also the rounding of the velocities, and that of the
             constraints: they move the centre of mass of a body by about a unit in the last place of the distances from it, which counts below 2 fs):
             rms(z) <= 3, no body above 10
  terms      factor that is missing in one force term (Lennard-Jones, Coulomb, bonded, mesh): |b| <= 2e-5 + 6 standard errors
  lost pairs mean factor of the pairs in a shell below the cutoff: |c| <= 0.002 + 6 standard errors, over all steps of a run and for each age of the list. With
             ewald-rtol below 1e-5 these pairs are so weak that an inexact Ewald function shows, too: it may be off by 5e-6 of the bare force (EWALD, see weak()),
             and the ages of the list are compared with each other, so that pairs that an old list has lost still have to stay below 0.002
  extra pairs the same for shells beyond the cutoff: no pair may go on acting there
  velocity   atoms in constraints: 5 units in the last place of a position / dt
  position   half a unit for every rounding, more than the velocity explains: moved by a box length in either file, drift, barostat, SETTLE or
             each pass of LINCS over each constraint of the atom; where the barostat acts, 6e-8 of the coordinate for its rounded factor
  thermostat factor good to 1e-6 + 6 standard errors     box: 2 units in the last place + the effect of the pressure limit
  energy     0.002 kT sqrt(Ndf / 2) for every term: 0.2 % of the natural fluctuation of the kinetic energy. Coulomb, potential and total energy: and one unit in
             the last place of the energy inside the waters. They all have the same shape, so its rounding is the same for each and doesn't average out
  pressure   0.02 kT sqrt(2 Ndf) / 3V: 2 % of the natural fluctuation of the kinetic part, and one unit in the last place of the distances inside the
             molecules that constraints hold (the same for each water, goes with 1 / dt^2: 1 bar at 0.5 fs, 0.06 at 2 fs); single components 3 times as much
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import files, forces as fo, tpr
from .step import Stepper, water_and_bonds

ZRMS, ZMAX, TERM, SHELL, LAMBDA = 3.0, 10.0, 2e-5, 2e-3, 1e-6
EWALD = 5e-6                                                                           # GROMACS, simd/tests/simd_math.cpp: "Pme correction relative accuracy only needs to be ~1e-6 accuracy single", tolerance 5e-6
TERMS = ("lj", "coul", "bonded", "mesh")


class JudgeError(Exception):
    pass


def ulp(x):
    return np.spacing(np.abs(np.asarray(x)).astype(np.float32)).astype(float)


def box_ulp(L):
    """What the box may be off by: 2 units in the last place for an edge. The sideways part of a tilted box may be kept as a fixed ratio to the edge along that axis: the error of the edge, and
    three roundings."""
    u = 2 * ulp(L)
    if np.ndim(L) == 2:
        d = np.diag(L)
        u = np.where(np.eye(3) > 0, u, np.abs(L) / d * 2 * ulp(d) + 1.5 * ulp(L))
    return u


class System:
    """Everything about a .tpr that doesn't change during a run."""

    def __init__(self, path, npme=1, real=np.float32, order=None, iterations=None, idle=False):
        self.t = tpr.read(path)
        self.S = fo.prepare(tpr.flatten(self.t))
        self.P = fo.run_params(self.t, real)
        r = self.t.ir
        if order is None and r.dt > 0.003001:                                               # the program raises these two and says so in its log
            order, iterations = max(r.lincs_order, 6), max(r.lincs_iter, 2)
        self.step = Stepper(self.S, self.P, npme, order, iterations)
        if not idle:
            self.drop_idle()
        S, n = self.S, self.S["n"]
        (w, _), (c, _) = water_and_bonds(S)
        e = [c, w[:, [0, 1]], w[:, [0, 2]]]
        if "VSITE3" in S:
            e.append(S["VSITE3"][:, :2])
        e = np.concatenate(e)
        self.nb, self.body = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        size = np.bincount(self.body, minlength=self.nb)
        self.free = (size[self.body] == 1) & self.step.has
        self.weak = None                                                                       # see weak()
        self.ndf = float(r.nrdf.sum())
        self.rounds = np.full(n, 5.0)
        if self.step.lincs is not None:
            c = self.step.lincs
            self.rounds += (1 + c.iter) * np.bincount(np.concatenate([c.i, c.j]), minlength=n)
        first = np.zeros(self.nb, int)
        first[self.body[::-1]] = np.arange(n)[::-1]
        y, m = fo.near(S["x"].astype(float) - S["x"][first[self.body]], S["box"]), self.step.m
        y = y - (self.sum(m[:, None] * y) / np.maximum(self.sum(m), 1e-30)[:, None])[self.body]
        held = ~self.free & self.step.has
        random = ((m[:, None] * y * ulp(np.abs(S["x"])))[held] ** 2).sum() / 6                  # positions before and after the constraints, each rounded once
        self.held_random = 0.5 * math.sqrt(float(random)) / self.step.dt ** 2
        y = np.linalg.norm(y, axis=1)
        self.held = np.where(held, self.rounds * ulp(y) ** 2 / 12, 0.0)                          # variance of one component of what the constraints move
        self.held_vir = 0.5 * float((m * ulp(y) * y)[held].sum()) / self.step.dt ** 2            # one unit in the last place of every y in their virial
        self.T = (float(r.ref_t.max()) if r.etc else 0.0) or 300.0
        wet = np.isin(np.arange(n), w)
        if "VSITE3" in S:
            wet[S["VSITE3"][:, 0]] = True
        i, j = np.repeat(np.arange(n), np.diff(S["ex_start"])), S["ex_j"]
        k = (i < j) & wet[i] & wet[j]
        i, j = i[k], j[k]
        d = np.linalg.norm(fo.near(S["x"][i].astype(float) - S["x"][j], S["box"]), axis=1)
        self.inside = 2.0 ** -23 * float(np.abs(self.P["fel"] * S["charge"][i] * S["charge"][j] * fo.erf(self.P["beta"] * d) / d).sum())

    def sum(self, a):
        """Sums over the atoms of each body."""
        a = np.asarray(a)
        if a.ndim == 1:
            return np.bincount(self.body, weights=a, minlength=self.nb)
        return np.stack([np.bincount(self.body, weights=a[:, d], minlength=self.nb) for d in range(a.shape[1])], 1)

    def limits(self, V):
        kt = fo.BOLTZ * self.T
        return 0.002 * kt * math.sqrt(self.ndf / 2), (0.02 * kt * math.sqrt(2 * self.ndf) + 2 * self.held_vir + 12 * self.held_random) / (3 * V) * fo.PRESFAC

    def drop_idle(self):
        """Some topologies give a water that three constraints hold an angle or Urey-Bradley term as well. At rest it doesn't act on the motion, but the rounded
        positions of a file give it a force on each atom, up to 0.1 kJ/mol/nm where coordinates are above 16 nm. The program leaves such terms out, and so does this."""
        S, (w, d) = self.S, (self.step.w, self.step.wd)
        if not len(w):
            return
        of = np.full(S["n"], -1)
        of[w.ravel()] = np.repeat(np.arange(len(w)), 3)
        for k, U in (("ANGLES", lambda p, t, h: 0.5 * p[:, 1] * (t - np.radians(p[:, 0])) ** 2),
                     ("UREY_BRADLEY", lambda p, t, h: 0.5 * p[:, 1] * (t - np.radians(p[:, 0])) ** 2 + 0.5 * p[:, 3] * (h - p[:, 2]) ** 2)):
            if k in S and len(S[k]):
                m = of[S[k][:, 1]]
                m = np.where((of[S[k]] == m[:, None]).all(1), m, -1)
                angle, h = 2 * np.arcsin(d[m, 1] / (2 * d[m, 0])), d[m, 1]
                keep = (m < 0) | (w[m, 0] != S[k][:, 1]) | (U(S[k + "_p"].astype(float), angle, h) > 1e-5)
                S[k], S[k + "_p"] = S[k][keep], S[k + "_p"][keep]
                if not len(S[k]):
                    del S[k], S[k + "_p"]


def shells(rc):
    """Six shells below the cutoff, six beyond it."""
    d = (0.1, 0.05, 0.02, 0.01, 0.005, 0.002)
    return [rc - a for a in d] + [rc] + [rc + a for a in d[::-1]]


def weak(sys_, x, L):
    """How far an Ewald function in single precision may move the factors of the six shells below the cutoff: EWALD of the bare force q q / r^2, in units of the force that these pairs have.
    That matters only if ewald-rtol is below 1e-5, because it makes the forces near the cutoff so weak: with 1e-6 and a cutoff of 1.2 nm 3e-5 of the bare force are left there. GROMACS itself, off by up
    to 5e-7 of the bare force, was then off by +0.0062(0.0006) of the force in the last 50 pm (five frames of a membrane, 2026 line, single precision, CPU). With 1e-5 and above nothing is allowed for."""
    S, P, n = sys_.S, sys_.P, sys_.S["n"]
    if P["beta"] <= 1.0001 * fo.ewald_beta(P["rc"], 1e-5):                            # 1e-5 in single precision is a little less than 1e-5
        return [0.0] * 6

    def size(S, P):                                                                    # 1 / rms of the forces of each shell
        return fo.lost_pairs(S, x, L, P, np.arange(n), np.zeros((n, 3)), np.ones(n), shells(P["rc"]))[1][:6]
    none = np.zeros_like(S["c6"])
    return [EWALD * float(a / b) if np.isfinite(a) and np.isfinite(b) else 0.0
            for a, b in zip(size(S, P), size({**S, "c6": none, "c12": none}, {**P, "beta": 0.0, "d6": np.zeros(3), "d12": np.zeros(3)}))]


def judge_forces(sys_, x, L, r, err, var, body, F_terms):
    """err: (nb, 3) error of the force on each body, var: expected (sum of the three components). Fits the terms and looks for lost pairs."""
    ok = var > 0
    z = np.sqrt((err[ok] ** 2).sum(1) / var[ok])
    out = {"z_rms": float(np.sqrt((z ** 2).mean())), "z_max": float(z.max()), "z_at": int(np.flatnonzero(ok)[z.argmax()]), "rms": float(np.sqrt((err ** 2).sum(1).mean()))}
    w = np.where(ok, 3.0 / np.where(ok, var, 1.0), 0.0)
    names = [k for k in TERMS if k in F_terms and np.abs(F_terms[k]).max() > 0]
    A = np.array([[(w[:, None] * F_terms[a] * F_terms[b]).sum() for b in names] for a in names])
    y = np.array([(w[:, None] * F_terms[a] * err).sum() for a in names])
    C = np.linalg.inv(A)
    scale = max(1.0, out["z_rms"])
    out["terms"] = {k: (float(b), float(scale * math.sqrt(C[i, i]))) for i, (k, b) in enumerate(zip(names, C @ y))}
    c, se, n, k, found = fo.lost_pairs(sys_.S, x, L, sys_.P, body, err, var / 3.0, shells(sys_.P["rc"]))
    sys_.weak = weak(sys_, x, L) if sys_.weak is None else sys_.weak
    both = [(float(a), float(scale * b), int(m)) for a, b, m in zip(c, se, n)]
    out["shells"], out["beyond"] = both[:6], both[6:]
    out["single"], out["found"] = k, found[:5].tolist()
    return out


def steps(sys_, trr, edr=None, first=None, last=None, every=1, edge_ulps=3.0, on_step=None):
    """Yields a record for each step that can be judged. every > 1: judges only every so many steps (the kinetic energy history then costs one step more)."""
    q, S = sys_.step, sys_.S
    en = {int(r["step"]): r for r in files.read_edr(edr)} if edr else {}
    old, ek, ek_step = None, None, None
    for fr in files.read_trr(trr):
        s = fr["step"]
        if last is not None and s > last + 1:
            break
        if first is not None and s < first - 1:
            continue
        for k in ("x", "v", "f"):
            if fr[k] is not None and not np.isfinite(fr[k]).all():
                raise JudgeError(f"step {s}: {k} in the file is not finite")
        if old is not None and s == old["step"] + 1 and old["x"] is not None and old["v"] is not None and fr["x"] is not None and fr["v"] is not None:
            u = old["step"]
            judged = (first is None or u >= first) and (u - (first or 0)) % every == 0
            if judged or q.t_step(u + 1):
                rec, ek = one(sys_, u, old, fr, ek if ek_step == u else None, en.get(u), edge_ulps, judged)
                ek_step = u + 1
                if judged:
                    if on_step:
                        on_step(rec)
                    yield rec
        old = fr


def one(sys_, s, a, b, ek, energies, edge_ulps, full=True):
    """Judges step s: frame a (time s) and frame b (time s + 1)."""
    q, S, P = sys_.step, sys_.S, sys_.P
    x, v, L, m, dt = a["x"], a["v"], a["box"], q.m, q.dt
    ux = float(ulp(max(0.999 * L.max(), np.abs(x).max(), np.abs(b["x"]).max())))         # atoms may sit outside of the box
    r = fo.evaluate(S, x, L, P, edge=edge_ulps * ux, with_mesh=q.mesh_step(s), noise=True)
    o = q.advance(s, x, v, L, ek, r)
    if not full:
        return None, o["ek"]
    has, rec = q.has, {"step": s, "missing_history": bool(ek is None and q.t_step(s) and s > 0 and (q.p_step(s - 1) or q.com_step(s - 1)))}
    # ---- velocities: net force on every body, then every atom
    dv = np.where(has[:, None], b["v"] - o["v"], 0.0)
    err = sys_.sum(dv * (m / dt)[:, None])
    weight = 1.0 if not q.mesh_step(s) else q.every
    uv = ulp(np.maximum(np.abs(b["v"]), np.abs(v)))
    var = sys_.sum(r["noise"] ** 2 + r["edge"] ** 2 + (m / dt) ** 2 * (4.0 * uv ** 2 / 12.0 + sys_.held[:, None] / dt ** 2).sum(1))
    F = {k: sys_.sum(r[k] * (weight if k == "mesh" else 1.0)) for k in TERMS}
    rec["F_rms"] = float(np.sqrt((sys_.sum(o["F"]) ** 2).sum(1).mean()))
    rec["force"] = judge_forces(sys_, x, L, r, err, var, sys_.body, F)
    com = err / np.maximum(sys_.sum(m), 1e-30)[:, None] * dt                             # what the error of the net force explains
    own = dv - com[sys_.body] * has[:, None]
    held = has & ~sys_.free
    rec["v_held"] = float(np.abs(own[held]).max()) if held.any() else 0.0
    rec["v_held_rms"] = float(np.sqrt((own[held] ** 2).mean())) if held.any() else 0.0
    rec["v_limit"] = 5.0 * ux / dt
    dx = fo.near(b["x"] - o["x"], b["box"])[has]
    more = np.abs(dx) - dt * np.abs(dv[has])
    lim = 0.5 * sys_.rounds[has, None] * ux + (6e-8 * np.abs(b["x"][has]) if q.p_step(s) else 0.0)
    rec["x"], rec["x_share"], rec["x_rms"] = float(more.max()), float((more / lim).max()), float(np.sqrt((dx ** 2).mean()) / ux)
    rec["x_limit"] = 2.5 * ux
    if "VSITE3" in S:                                                                    # the massless site is written, too: it has to sit where the atoms put it
        k = S["VSITE3"][:, 0]
        rec["site"] = float(np.abs(fo.near(b["x"] - fo.place_sites(S, b["x"], b["box"]), b["box"])[k]).max())
    # ---- lengths of the constraints in the new frame
    if len(q.w):
        w = q.w
        d = [np.linalg.norm(fo.near(b["x"][w[:, i]] - b["x"][w[:, j]], b["box"]), axis=1) - np.linalg.norm(fo.near(o["x"][w[:, i]] - o["x"][w[:, j]], o["L"]), axis=1)
             for i, j in ((0, 1), (0, 2), (1, 2))]                                       # against the FP64 step: a barostat stretches the molecules, too
        rec["water"] = float(np.abs(np.array(d)).max())
    if q.lincs is not None:
        c = q.lincs
        d = [np.linalg.norm(fo.near(y[c.i] - y[c.j], M), axis=1) / c.d - 1 for y, M in ((b["x"], b["box"]), (o["x"], o["L"]))]
        rec["bonds"] = (float(np.sqrt((d[0] ** 2).mean())), float(np.sqrt((d[1] ** 2).mean())))
    # ---- thermostat, box
    tc = S["tc"]
    g = [float((m[k, None] * dv[k] * o["v"][k]).sum() / (m[k, None] * o["v"][k] ** 2).sum()) for k in (has & (tc == t) for t in range(q.ngt))]
    se = [float(math.sqrt(((m[k, None] * o["v"][k] * (dv[k] - g[t] * o["v"][k])) ** 2).sum()) / (m[k, None] * o["v"][k] ** 2).sum())
          for t, k in enumerate(has & (tc == t) for t in range(q.ngt))]                  # from the scatter of the atoms: matters for groups of a hundred
    rec["lambda"], rec["lambda_error"], rec["lambda_over"], rec["scaled"] = o["lam"].tolist(), g, max(abs(a) - 6 * b for a, b in zip(g, se)), q.t_step(s)
    tolE, tolP = sys_.limits(fo.volume(L))
    soft = q.compress * q.r.nstpcouple * dt / (3 * q.r.tau_p) * tolP if q.p_step(s) else 0.0
    rec["box"] = ((b["box"] - o["L"]) / ulp(o["L"])).ravel().tolist()
    rec["box_ok"] = bool((np.abs(b["box"] - o["L"]) <= box_ulp(o["L"]) + soft * np.abs(o["L"])).all())
    rec["mu"], rec["vcm"] = o["mu"].tolist(), np.abs(o["vcm"]).max().item()
    rec["pairs"], rec["edge_pairs"], rec["far"], rec["closest"] = r["pairs"], r["edge_pairs"], r["far"], r["closest"]
    # ---- forces in the file
    if a["f"] is not None:
        f = fo.spread_sites(S, a["f"].copy())
        full_f = r["near"] + r["mesh"]
        rec["file_force"] = judge_forces(sys_, x, L, r, f - full_f, r["noise"] ** 2 + r["edge"] ** 2, np.arange(S["n"]), {k: r[k] for k in TERMS})
        rec["file_force"]["relF"] = float(np.sqrt(((f - full_f) ** 2).sum() / (full_f ** 2).sum()))
    if energies is not None:
        rec["energy"] = judge_energies(sys_, o, r, energies, L, tolE, tolP)
    return rec, o["ek"]


def start(sys_, fr):
    """The first frame of a run against the input: the same state, or what has to be made of it if the run is no continuation. Returns (passed, text).
    The constraints may be as good as LINCS with the settings of the run makes them, or better."""
    q, S = sys_.step, sys_.S
    x, v, L, has = S["x"].astype(float), np.where(q.has[:, None], S["v"], 0.0), np.asarray(S["box"], float), q.has
    more = np.zeros(2)
    if not q.r.continuation:
        a, b = q.prepare(x, v, L), q.prepare(x, v, L, converged=True)
        more, (x, v) = [2 * np.abs(c - d).max(1) for c, d in zip(a, b)], b
    if "VSITE3" in S:
        x = fo.place_sites(S, x, L)
    ux = float(ulp(max(0.999 * L.max(), np.abs(fr["x"]).max(), np.abs(S["x"]).max())))
    dx, dv = np.abs(fo.near(fr["x"] - x, L)).max(1), np.abs(fr["v"] - v).max(1)
    held = has & ~sys_.free & (not q.r.continuation)
    lim = np.where(held, 5.0 * ux / q.dt, 4.0 * ulp(np.abs(v).max())) + more[1]
    a, b, c = float((dx / (0.5 * sys_.rounds * ux + more[0])).max()), float((dv / lim).max()), float(np.abs(fr["box"] - L).max())
    ok = a <= 1 and b <= 1 and c <= float(ulp(L.max()))
    return ok, (f"start ({'continuation' if q.r.continuation else 'put on the constraints'}): positions off by {dx.max():.1e} nm ({100 * a:.0f} % of the limit), "
                f"velocities by {dv.max():.1e} nm/ps ({100 * b:.0f} %), box by {c:.1e}; input moved by {np.abs(fo.near(S['x'] - x, L))[has].max():.1e} nm")


NAMES = {"Vir-XX": (0, 0), "Vir-XY": (0, 1), "Vir-XZ": (0, 2), "Vir-YY": (1, 1), "Vir-YZ": (1, 2), "Vir-ZZ": (2, 2)}


def judge_energies(sys_, o, r, e, L, tolE, tolP):
    q, V = sys_.step, fo.volume(L)
    mine = fo.gromacs_terms(r["E"])
    mine["Kinetic En."], mine["Total Energy"] = o["ekin"], mine["Potential"] + o["ekin"]
    mine["Temperature"] = 2 * o["ekin"] / (sys_.ndf * fo.BOLTZ)
    mine["Pressure"] = float(np.trace(o["p"]) / 3)
    mine["Volume"] = V
    xi = o["fvir"] + o["cvir"]
    for k, (a, b) in NAMES.items():
        mine[k], mine["Pres" + k[3:]] = xi[a, b], o["p"][a, b]
    for k, d in zip(("Box-X", "Box-Y", "Box-Z"), L) if np.ndim(L) == 1 else ((f"Box-{'XYZ'[i]}{'XYZ'[j]}", L[i, j]) for i, j in ((0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1))):
        mine[k] = d
    out, bad = {}, []
    for k, y in mine.items():
        if k not in e:
            if k in ("Volume",) or (k == "Per. Imp. Dih." and "Improper Dih." in e) or k == "U-B" or k.startswith("Box-"):
                continue
            bad.append(f"{k} is missing")
            continue
        d = e[k] - y
        tol = {"Temperature": 2 * tolE / (sys_.ndf * fo.BOLTZ), "Pressure": tolP, "Volume": 1e-6 * V}.get(k, tolE)
        if k in ("Coulomb (SR)", "Potential", "Total Energy"):
            tol += sys_.inside
        if k.startswith("Pres-"):
            tol = 3 * tolP
        elif k.startswith("Vir-"):
            tol = 3 * tolP * V / (2 * fo.PRESFAC)
        elif k.startswith("Box-"):
            tol = 2 * float(ulp(y))
        out[k] = (float(d), float(d / tol))
        if not abs(d) <= tol:
            bad.append(f"{k} off by {d:.4g} (limit {tol:.3g})")
    return {"terms": out, "bad": bad, "conserved": e.get("Conserved En."), "epot": mine["Potential"], "ekin": o["ekin"], "heat": o["heat"], "work": o["work"]}


# ------------------------------------------------------------------------------------------------------------------------- verdict of a run
def pool(recs, key, side="shells"):
    """Weighted mean of the shells of lost pairs (or of extra pairs: side "beyond") over some steps."""
    k = len(recs[0][key][side])
    out = []
    for i in range(k):
        c, se = np.array([r[key][side][i][:2] for r in recs]).T
        ok = np.isfinite(se)
        w = 1.0 / se[ok] ** 2
        out.append((float((w * c[ok]).sum() / w.sum()), float(1 / math.sqrt(w.sum()))) if ok.any() else (0.0, math.inf))
    return out


def pool_terms(recs, key):
    out = {}
    for name in TERMS:
        v = np.array([r[key]["terms"][name] for r in recs if name in r[key]["terms"]])
        if len(v):
            w = 1.0 / v[:, 1] ** 2
            out[name] = (float((w * v[:, 0]).sum() / w.sum()), float(1 / math.sqrt(w.sum())))
    return out


def verdict(sys_, recs, cycle=10):
    """List of (check, passed, text)."""
    if not recs:
        raise JudgeError("no step could be judged: the run has to write x and v at consecutive steps")
    out = []

    def add(name, ok, text):
        out.append((name, bool(ok), text))
    for key, what in (("force", "net force on bodies, from the velocities"), ("file_force", "forces in the file")):
        rr = [r for r in recs if key in r]
        if not rr:
            continue
        z, zm = [r[key]["z_rms"] for r in rr], max(rr, key=lambda r: r[key]["z_max"])
        add(what, max(z) <= ZRMS and zm[key]["z_max"] <= ZMAX,
            f"{len(rr)} steps, error / expected rounding: rms {max(z):.2f} (worst step), largest {zm[key]['z_max']:.1f} (step {zm['step']})"
            + (f", relF {max(r[key]['relF'] for r in rr):.1e}" if key == "file_force" else ""))
        t = pool_terms(rr, key)
        add(what + ": terms", all(abs(b) <= TERM + 6 * se for b, se in t.values()), ", ".join(f"{k} {b:+.1e}({se:.0e})" for k, (b, se) in t.items()))
        p, room = pool(rr, key), sys_.weak
        always = p[-1][0] if any(room) else 0.0                                         # the Ewald function is the same in all steps, lost pairs depend on the age of the list
        add(what + ": pairs near the cutoff", all(abs(c) <= SHELL + w + 6 * se for (c, se), w in zip(p, room)), "factor in the last 100/50/20/10/5/2 pm: "
            + " ".join(f"{c:+.4f}({se:.4f})" for c, se in p) + (f"; with ewald-rtol = {sys_.t.ir.ewald_rtol:g} the Ewald function may do " + " ".join(f"{w:.3f}" for w in room) if any(room) else ""))
        p = pool(rr, key, "beyond")
        add(what + ": pairs beyond the cutoff", all(abs(c) <= SHELL + 6 * se for c, se in p), "factor in the first 2/5/10/20/50/100 pm: " + " ".join(f"{c:+.4f}({se:.4f})" for c, se in p))
        ages = {}
        for r in rr:
            ages.setdefault(r["step"] % cycle, []).append(r)
        for side, i, name in (("shells", -1, "last 2 pm"), ("beyond", 0, "first 2 pm beyond")):
            a = {k: pool(v, key, side)[i] for k, v in sorted(ages.items())}
            mean = always if side == "shells" else 0.0
            a = {k: (c - mean, se) for k, (c, se) in a.items()}
            worst = max(a, key=lambda k: abs(a[k][0]) / (SHELL + 6 * a[k][1]))
            add(what + f": {name} by step mod {cycle}", all(abs(c) <= SHELL + 6 * se for c, se in a.values()), f"largest at {worst}: {a[worst][0]:+.4f}({a[worst][1]:.4f})" + (" more than in all steps" if mean else ""))
        n = sum(r[key]["single"] for r in rr)
        add(what + ": single lost pairs", n == 0, f"{n}" + (f", first {[r[key]['found'][0] for r in rr if r[key]['single']][0]}" if n else ""))
    if max(r["v_held"] for r in recs) > 0:
        w = max(recs, key=lambda r: r["v_held"])
        add("velocities of constrained atoms", all(r["v_held"] <= r["v_limit"] for r in recs), f"largest error {w['v_held']:.2e} nm/ps (limit {w['v_limit']:.1e}), rms {max(r['v_held_rms'] for r in recs):.1e}")
    w = max(recs, key=lambda r: r["x_share"])
    add("positions", w["x_share"] <= 1, f"largest error {max(r['x'] for r in recs):.2e} nm more than the velocities explain, "
        f"{100 * w['x_share']:.0f} % of the limit (step {w['step']}); rms {max(r['x_rms'] for r in recs):.2f} units in the last place")
    if "site" in recs[0]:
        add("massless sites", all(r["site"] <= r["x_limit"] for r in recs), f"largest error {max(r['site'] for r in recs):.2e} nm")
    if "water" in recs[0]:
        add("shape of the waters", all(r["water"] <= 2 * r["x_limit"] for r in recs), f"largest error of a distance {max(r['water'] for r in recs):.2e} nm")
    if "bonds" in recs[0]:
        add("constrained bonds", all(r["bonds"][0] <= 1.1 * r["bonds"][1] + 2e-6 * max(1, r["x_limit"] / 5e-7) for r in recs),
            f"rms deviation {max(r['bonds'][0] for r in recs):.1e}, of the same LINCS in FP64 {max(r['bonds'][1] for r in recs):.1e}")
    known = [r for r in recs if not r["missing_history"]]
    lam = [abs(e) for r in known for e in r["lambda_error"]]
    add("thermostat", max(r["lambda_over"] for r in known) <= LAMBDA, f"{sum(r['scaled'] for r in recs)} couplings, error of the factor {max(lam):.1e}")
    add("box", all(r["box_ok"] for r in recs), f"{sum(any(u != 1 for u in r['mu']) for r in recs)} couplings, largest error {max(abs(d) for r in recs for d in r['box']):.1f} units in the last place")
    ee = [r for r in recs if "energy" in r]
    if ee:
        bad = [f"step {r['step']}: {t}" for r in ee for t in r["energy"]["bad"]]
        worst = {}
        for r in ee:
            for k, (d, share) in r["energy"]["terms"].items():
                if abs(share) > abs(worst.get(k, (0, 0, 0))[1]):
                    worst[k] = (d, share, r["step"])
        top = sorted(worst.items(), key=lambda t: -abs(t[1][1]))[:4]
        add("energies and pressure", not bad, f"{len(ee)} records; " + (f"{len(bad)} bad, first: {bad[0]}" if bad else
            "closest to the limit: " + ", ".join(f"{k} {d:+.2g} ({100 * abs(s):.0f} %)" for k, (d, s, _) in top)))
        tolE = max(sys_.limits(1.0)[0], 1e-12)
        off, last = [], None
        for r in ee:                                                                     # the conserved energy books heat and work of the steps in between
            if last is not None and r["step"] == last["step"] + 1:
                a, b = last["energy"], r["energy"]
                # record of step s: heat up to the update of s, work up to the barostat of s
                want = (b["epot"] + b["ekin"]) - (a["epot"] + a["ekin"]) - b["heat"] + b["work"]
                off.append((abs(b["conserved"] - a["conserved"] - want), r["step"]))
            last = r
        if off:
            add("conserved energy", max(off)[0] <= 2 * tolE, f"{len(off)} changes, largest error {max(off)[0]:.3g} kJ/mol (limit {2 * tolE:.2g})")
    return out


def report(sys_, recs, title, cycle=10, only=""):
    """only: the checks whose names begin like this (for runs that are not dynamics)."""
    v = [k for k in verdict(sys_, recs, cycle) if k[0].startswith(only)]
    lines = [f"{title}: {'PASS' if all(ok for _, ok, _ in v) else 'FAIL'}   ({len(recs)} steps, {sys_.S['n']} atoms)"]
    lines += [f"  {'ok  ' if ok else 'FAIL'} {name}: {text}" for name, ok, text in v]
    return all(ok for _, ok, _ in v), "\n".join(lines)


def save(path, recs, passed, text):
    Path(path).write_text(json.dumps({"passed": passed, "report": text.split("\n"), "steps": recs}, default=float))
