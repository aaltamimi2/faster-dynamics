#!/usr/bin/env python3
"""LYRA's FP64 multi-step reference for AA-V2: leap-frog with a split PME kick (Mode 2) and any masses or dt (Mode 3).

Independent of the engine: only aa_fp64_oracle.py (forces, constraints) and a compiled FP64 pair kernel of the same
formulas (aa_fp64_nb.cpp, compared with the oracle in `selftest`). CPU only.

Rules, read from stock (sim_util.cpp combineMtsForces, md.cpp separateVirialConstraining, multipletimestepping.cpp):
  v(n+1/2) = v(n-1/2) + dt/m [F_fast(n) + w(n) F_slow(n)],  w(n) = N if n % N == 0 else 0;  x(n+1) = x(n) + dt v(n+1/2)
  F_slow = PME mesh force only; the exclusion correction and all other terms are fast.  Then SETTLE and LINCS.
  KE(n) = [KE(n-1/2) + KE(n+1/2)] / 2.
  Constraint virial: N = 1 from the update itself; N > 1 from a second, separate pass with the plain force
  F_fast + F_slow, because the constraint force of the real update contains N times the mesh force.
Frame n holds x(n) and v(n-1/2), as a GROMACS .trr does.

Time reversal: start at x(M) with -v(M+1/2) (= -v of frame M+1) and run M steps. Reversed step k sits at forward step
M - k, so M must be a multiple of N for the slow kicks to fall on the same configurations.

Subcommands: follow | make-reverse | reverse | nve | selftest
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aa_fp64_oracle as O  # noqa: E402

VERSION = "aa_fp64_md/1.1"
ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("AA_FP64_BUILD", ROOT / ".work" / "lyra" / "v2" / "build"))
FAST_NB = ("LJ_SR", "Coul_SR", "Coul_Excl")
BONDED = ("Bond", "Angle", "Dih_Prop", "Dih_Imp", "LJ_14", "Coul_14")
FAULTS = ("phase", "weight1", "hold", "every", "late", "excl_slow")


# ---------------------------------------------------------------------------------------------------------------
# Forces
# ---------------------------------------------------------------------------------------------------------------
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        src = Path(__file__).resolve().parent / "aa_fp64_nb.cpp"
        so = BUILD / f"nb64_{O.sha256_file(src)[:16]}.so"
        if not so.is_file():
            BUILD.mkdir(parents=True, exist_ok=True)
            part = so.with_suffix(f".{os.getpid()}.part")
            subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared",
                            "-fPIC", "-o", str(part), str(src)], check=True)
            os.replace(part, so)
        L = ctypes.CDLL(str(so))
        L.nb64_list.restype = ctypes.c_void_p
        L.nb64_list_size.restype = ctypes.c_int64
        L.nb64_list_size.argtypes = [ctypes.c_void_p]
        L.nb64_list_free.argtypes = [ctypes.c_void_p]
        _LIB = L
    return _LIB


def _p(a, t):
    return a.ctypes.data_as(ctypes.POINTER(t))


class Forces:
    """FP64 forces, energies and virials of a rectangular system, split into the fast part and the PME mesh part."""

    def __init__(self, S, H, P, threads=2, buffer=0.08):
        self.S, self.H, self.P, self.threads, self.buffer = S, np.asarray(H, float), P, int(threads), float(buffer)
        if np.abs(self.H - np.diag(np.diag(self.H))).max() > 0:
            raise ValueError("rectangular boxes only")
        self.L = np.ascontiguousarray(np.diag(self.H))
        if P["rc"] + self.buffer >= 0.5 * self.L.min():
            raise ValueError("list radius exceeds half the box")
        n = S["natoms"]
        ex = np.unique(np.sort(S["excl"], axis=1), axis=0) if len(S["excl"]) else np.zeros((0, 2), np.int64)
        self.exs = np.ascontiguousarray(np.searchsorted(ex[:, 0], np.arange(n + 1)), np.int64)
        self.exj = np.ascontiguousarray(ex[:, 1], np.int32) if len(ex) else np.zeros(1, np.int32)
        self.q = np.ascontiguousarray(S["q"], float)
        self.t = np.ascontiguousarray(S["tidx"], np.int32)
        self.c6, self.c12 = (np.ascontiguousarray(S[k], float) for k in ("c6m", "c12m"))
        fs = P["fs"]
        self.par = np.array([P["rc"], P["beta"], P["sh_ewald"], P["fel"], P["rsw"], fs["A6"], fs["B6"], fs["C6"],
                             fs["A12"], fs["B12"], fs["C12"], 0, 0, 0], float)
        self.E_self, self.E_bg, _, _, self.V_bg = O.self_and_background(S["q"], self.H, P["beta"], P["fel"])
        self.list, self.xref, self.nlists = None, None, 0
        self.has_bonded = any(len(S[k]) for k in ("bonds", "angles", "dihs", "pairs"))
        self._mesh_setup()

    def __del__(self):
        if getattr(self, "list", None):
            _lib().nb64_list_free(self.list)

    def _relist(self, x):
        if self.list and 2.0 * np.sqrt(((x - self.xref) ** 2).sum(1).max()) < self.buffer:
            return
        L = _lib()
        if self.list:
            L.nb64_list_free(self.list)
        n = self.S["natoms"]
        self.list = L.nb64_list(ctypes.c_int32(n), _p(x, ctypes.c_double), _p(self.L, ctypes.c_double),
                                ctypes.c_double(self.P["rc"] + self.buffer), _p(self.exs, ctypes.c_int64),
                                _p(self.exj, ctypes.c_int32))
        self.xref, self.nlists = x.copy(), self.nlists + 1
        # equal work per thread: i < j pairs are not spread evenly over i
        k = np.linspace(0.0, 1.0, self.threads + 1)
        self.cuts = np.unique(np.round(n * (1.0 - np.sqrt(1.0 - k))).astype(int))
        self.cuts[0], self.cuts[-1] = 0, n

    def short(self, x):
        """LJ, Coulomb (SR) and the exclusion correction: E, F, V per term and the pair counts."""
        x = np.ascontiguousarray(x, float)
        self._relist(x)
        n, parts = self.S["natoms"], []

        def work(i0, i1, out):
            _lib().nb64_force(ctypes.c_void_p(self.list), ctypes.c_int32(n), ctypes.c_int32(i0), ctypes.c_int32(i1),
                              _p(x, ctypes.c_double), _p(self.L, ctypes.c_double), _p(self.par, ctypes.c_double),
                              _p(self.q, ctypes.c_double), _p(self.t, ctypes.c_int32), ctypes.c_int32(len(self.c6)),
                              _p(self.c6, ctypes.c_double), _p(self.c12, ctypes.c_double),
                              _p(self.exs, ctypes.c_int64), _p(self.exj, ctypes.c_int32),
                              _p(out[0], ctypes.c_double), _p(out[1], ctypes.c_double), _p(out[2], ctypes.c_double),
                              _p(out[3], ctypes.c_int64))

        th = []
        for a, b in zip(self.cuts[:-1], self.cuts[1:]):
            out = (np.zeros((3, n, 3)), np.zeros(3), np.zeros((3, 3, 3)), np.zeros(2, np.int64))
            parts.append(out)
            th.append(threading.Thread(target=work, args=(int(a), int(b), out)))
            th[-1].start()
        for t in th:
            t.join()
        f, e, v, c = (sum(p[k] for p in parts) for k in range(4))
        return ({k: float(e[i]) for i, k in enumerate(FAST_NB)}, {k: f[i] for i, k in enumerate(FAST_NB)},
                {k: v[i] for i, k in enumerate(FAST_NB)}, dict(pairs=int(c[0]), excluded=int(c[1])))

    def _mesh_setup(self):
        """Influence function of the smooth PME sum on the mesh (constant volume: computed once)."""
        K, P = np.asarray(self.P["grid"], np.int64), self.P
        self.K, self.Hinv = K, np.linalg.inv(self.H)
        n = [np.fft.fftfreq(int(k), 1.0 / int(k)) for k in K]
        n[2] = n[2][: K[2] // 2 + 1].copy()
        if K[2] % 2 == 0:
            n[2][-1] = -(K[2] // 2)
        m = [n[a] * self.Hinv[a, a] for a in range(3)]
        m2 = m[0][:, None, None] ** 2 + m[1][None, :, None] ** 2 + m[2][None, None, :] ** 2
        b = [O.bspline_moduli(int(k), P["order"]) for k in K]
        den = m2 * b[0][:, None, None] * b[1][None, :, None] * b[2][None, None, : K[2] // 2 + 1]
        den[0, 0, 0] = 1.0
        self.W = np.exp(-(np.pi ** 2) * m2 / P["beta"] ** 2) / den
        self.W[0, 0, 0] = 0.0
        self.mult = np.full(K[2] // 2 + 1, 2.0)
        self.mult[0] = 1.0
        if K[2] % 2 == 0:
            self.mult[-1] = 1.0
        m2[0, 0, 0] = 1.0
        self.m, self.vfac = m, 1.0 / m2 + np.pi ** 2 / P["beta"] ** 2

    def mesh(self, x, ev=True):
        """Smooth PME mesh sum: energy, force, virial (same formulas as O.spme, real transform)."""
        K, p, q = self.K, self.P["order"], self.q
        s = x @ self.Hinv
        s -= np.floor(s)
        u = s * K
        base = np.floor(u).astype(np.int64)
        th, dth = O.bspline_weights(u - base, p)
        ix = [(base[:, a, None] - np.arange(p)[None, :]) % K[a] for a in range(3)]
        flat = ((ix[0][:, :, None, None] * K[1] + ix[1][:, None, :, None]) * K[2] + ix[2][:, None, None, :])
        txy = th[:, 0, :, None] * th[:, 1, None, :]
        w = (q[:, None, None] * txy)[..., None] * th[:, 2, None, None, :]
        Fq = np.fft.rfftn(np.bincount(flat.ravel(), weights=w.ravel(), minlength=int(K.prod())).reshape(K))
        vol = float(self.L.prod())
        E, V = 0.0, np.zeros((3, 3))
        if ev:
            Em = (self.P["fel"] / (2 * np.pi * vol)) * self.W * (Fq.real ** 2 + Fq.imag ** 2) * self.mult
            E = float(Em.sum())
            G = Em * self.vfac
            m = (self.m[0][:, None, None], self.m[1][None, :, None], self.m[2][None, None, :])
            for a in range(3):
                for b in range(a, 3):
                    # the mixed Nyquist planes cancel in the full sum; numpy's half transform has only one of each pair
                    V[a, b] = V[b, a] = self._sum_half(G, m[a] * m[b], a, b)
            V -= 0.5 * E * np.eye(3)
        phi = np.fft.irfftn(self.W * Fq, s=tuple(int(k) for k in K), axes=(0, 1, 2)) * (self.P["fel"] / (np.pi * vol)) * float(K.prod())
        g = phi.ravel()[flat]
        gz = np.einsum("nijk,nk->nij", g, th[:, 2])
        gdz = np.einsum("nijk,nk->nij", g, dth[:, 2])
        du = np.stack([np.einsum("nij,ni,nj->n", gz, dth[:, 0], th[:, 1]),
                       np.einsum("nij,ni,nj->n", gz, th[:, 0], dth[:, 1]), np.einsum("nij,nij->n", gdz, txy)], -1)
        return E, -q[:, None] * du * (K * np.diag(self.Hinv)), V

    def _sum_half(self, G, mm, a, b):
        t = G * mm
        if a != b:
            for c in (a, b):  # +K/2 and -K/2 are the same mode: its mixed products average to zero
                if self.K[c] % 2 == 0:
                    sl = [slice(None)] * 3
                    sl[c] = self.K[c] // 2
                    t[tuple(sl)] = 0.0
        return float(t.sum())

    def bonded(self, x):
        if not self.has_bonded:
            z = np.zeros((self.S["natoms"], 3))
            return {k: 0.0 for k in BONDED}, {k: z for k in BONDED}, {k: np.zeros((3, 3)) for k in BONDED}
        return O.bonded(self.S, x, self.H, self.P, True)

    def fast(self, x):
        e, f, v, c = self.short(x)
        eb, fb, vb = self.bonded(x)
        e.update({k: eb[k] for k in BONDED})
        f.update({k: fb[k] for k in BONDED})
        v.update({k: vb[k] for k in BONDED})
        return e, f, v, c


# ---------------------------------------------------------------------------------------------------------------
# Constraints and the integrator
# ---------------------------------------------------------------------------------------------------------------
class Constraints:
    """SETTLE (analytic) for water; for the solute LINCS(order, iterations) as stock, or the exact solution."""

    def __init__(self, S, H, lincs=(4, 1), exact=False):
        self.S, self.H, self.Hinv, self.lincs, self.exact = S, H, np.linalg.inv(H), lincs, exact
        o = S["settles"][:, 0] if len(S["settles"]) else np.zeros(0, np.int64)
        self.w = np.stack([o, o + 1, o + 2], 1)
        if len(o):
            self.geo = (float(S["mass"][o[0]]), float(S["mass"][o[0] + 1]), float(S["settle_par"][0, 0]),
                        float(S["settle_par"][0, 1]))
            if np.ptp(S["mass"][self.w], axis=0).max() > 0 or np.ptp(S["settle_par"], axis=0).max() > 0:
                raise ValueError("waters differ in mass or geometry")
        G = O.constraint_groups(S)
        lm = G[3] == 0 if G is not None else np.zeros(0, bool)
        self.cons = tuple(g[lm] for g in G[:3]) if lm.any() else None
        if self.cons is not None:
            self.sol = np.unique(np.concatenate(self.cons[:2]))

    def apply(self, x0, xu):
        """Constrained positions for the free positions xu, constraint directions from x0; LINCS rms deviation."""
        xn, rmsd = xu.copy(), None
        if len(self.w):
            a = x0[self.w]
            whole = a[:, :1] + O.min_image(a - a[:, :1], self.H, self.Hinv)
            free = whole + (xu[self.w] - a)
            xn[self.w] = xu[self.w] + (O.settle_analytic(whole, free, *self.geo) - free)
        if self.cons is not None:
            ci, cj, cd = self.cons
            if self.exact:
                xs = O.shake_exact(x0, xu, self.S["mass"], ci, cj, cd, self.H)[0]
            else:
                xs, _, _, _, rmsd, _ = O.lincs_gmx(x0, xu, self.S["mass"], ci, cj, cd, self.H, *self.lincs)
            xn[self.sol] = xs[self.sol]
        return xn, rmsd


def ekin(m, v):
    return 0.5 * np.einsum("i,ia,ib->ab", m, v, v)


def run(FF, x, v, nsteps, npme=1, lincs=(4, 1), exact=False, nstcomm=0, ev_every=0, step0=0, fault=None, f32=False,
        noise=None, scaled_virial=False):
    """Generator over n = 0..nsteps: dict(step, x, v = v(n-1/2)[, energies, T, P, virials at ev steps]).

    The last frame carries no energies (its update is not done). fault: one of FAULTS (planted errors).
    f32: round x and v to float32 after every step; noise = (rng, rel): add a random force error, to model an engine."""
    S, P, dt = FF.S, FF.P, FF.P["dt"]
    m, N = S["mass"], int(npme)
    C = Constraints(S, FF.H, lincs, exact)
    ndf = O.ndof(S)
    vol = float(FF.L.prod())
    x, v = np.array(x, float), np.array(v, float)
    held, prev, ke_old = None, None, ekin(m, v)
    for n in range(step0, step0 + nsteps + 1):
        fr = dict(step=n, x=x, v=v)
        if n == step0 + nsteps:
            yield fr
            return
        ev = bool(ev_every) and n % ev_every == 0
        slow = n % N == (1 if fault == "phase" and N > 1 else 0)
        e, f, vir, cnt = FF.fast(x)
        Ff = sum(f.values())
        Em = Vm = None
        Fs = np.zeros_like(x)
        if slow or ev:
            Em, Fs, Vm = FF.mesh(x, ev)
        w = float(N) if slow else 0.0
        kick = Ff + w * Fs
        if fault == "weight1":
            kick = Ff + (1.0 if slow else 0.0) * Fs
        elif fault == "every":
            Em, Fs, Vm = FF.mesh(x, ev)
            kick = Ff + N * Fs
        elif fault == "hold":  # the last mesh force is added at every step with weight 1
            held = Fs if slow else held
            kick = Ff + held
        elif fault == "late":  # the mesh force of the previous slow step
            if slow:
                prev, held = (held if held is not None else Fs), Fs
                kick = Ff + w * prev
        elif fault == "excl_slow":
            kick = Ff - f["Coul_Excl"] + w * (Fs + f["Coul_Excl"])
        if noise is not None:
            rng, rel = noise
            kick = kick + rel * np.sqrt((kick ** 2).sum(1).mean() / 3.0) * rng.standard_normal(kick.shape)
        xu = x + dt * (v + dt * kick / m[:, None])
        xn, rmsd = C.apply(x, xu)
        vn = (xn - x) / dt
        ke_new = ekin(m, vn)
        if nstcomm and n % nstcomm == 0:
            vn = vn - (m[:, None] * vn).sum(0) / m.sum()
        if ev:
            if N > 1 and not scaled_virial:
                xv = x + dt * (v + dt * (Ff + Fs) / m[:, None])
                dc = C.apply(x, xv)[0] - xv
            else:
                dc = xn - xu
            vc = O.constraint_virial(S, x, dc, FF.H, dt)
            ek = 0.5 * (ke_old + ke_new)
            vt = sum(vir.values()) + Vm + FF.V_bg + vc
            e.update(PME_Recip=Em, Coul_Self=FF.E_self, Coul_Bg=FF.E_bg)
            Pt = 2.0 / vol * (ek - vt) * O.PRESFAC
            g = O.gmx_energies(e)
            fr.update(E=g, terms=e, F_fast=Ff, F_slow=Fs, vir_c=vc, vir=vt, ekin=ek, T=2 * np.trace(ek) / (ndf * O.BOLTZ),
                      P=Pt, econs=g["Potential"] + float(np.trace(ek)), rmsd=rmsd, counts=cnt)
        yield fr
        x, v, ke_old = xn, vn, ekin(m, vn)
        if f32:
            x, v = x.astype(np.float32).astype(float), v.astype(np.float32).astype(float)


def last(gen):
    out = None
    for out in gen:
        pass
    return out


def dist(a, b, H):
    return np.linalg.norm(O.min_image(np.asarray(a, float) - np.asarray(b, float), H, np.linalg.inv(H)), axis=1)


def round_trip(FF, x, v, M, npme, back=None, **kw):
    """Run M+1 steps, reverse at step M, run M steps back. Returns distances to the start (x) and to v(1/2)."""
    if M % npme:
        raise ValueError("M must be a multiple of npme")
    fr = list(run(FF, x, v, M + 1, npme, **kw))
    end = last(run(FF, fr[M]["x"], -fr[M + 1]["v"], M, npme, **(kw if back is None else back)))
    return dist(end["x"], fr[0]["x"], FF.H), np.linalg.norm(end["v"] + fr[1]["v"], axis=1)


# ---------------------------------------------------------------------------------------------------------------
# Scoring engine runs. Limits fixed 2026-12-23 before any AA-V2 engine data, from
#   (a) archived GPU runs of the M3 and M5 engines followed for 7, 11 and 25 steps (rms x 0.5-1.2e-6 nm, largest
#       6.4e-6; rms v 0.9-1.1e-4 nm/ps) and an engine model in FP64 (float32 state, force noise 1.2e-5), and
#   (b) planted errors (FAULTS) at 2 fs and at 4 fs: rms x >= 1.3e-4 nm or, for the exclusion term on the slow level,
#       largest x 9.8e-5 nm and rms v 5.6e-4; return distance of an irreversible scheme >= 2.9e-4 nm and 3.3e-2 nm/ps.
# ---------------------------------------------------------------------------------------------------------------
MAX_FOLLOW, MAX_RETURN = 25, 20
FOLLOW_LIMITS = dict(x_rms=4e-6, x_max=3e-5, v_rms=3e-4)
RETURN_LIMITS = dict(x_rms=6e-6, v_rms=6e-4)
TRACK_A = {"rcoulomb": "1.2", "rvdw": "1.2", "rvdw-switch": "1.0", "ewald-rtol": "1e-5", "vdw-modifier": "Force-switch",
           "pme-order": "4", "dispcorr": "no"}


LINCS_4FS = (6, 2)  # PI rule for 4 fs


def lincs_of(a, S):
    li = tuple(a.lincs) if a.lincs else LINCS_4FS if a.dt > 0.003 else (4, 1)
    if a.dt > 0.003 and len(S["cons"]) and any(g < w for g, w in zip(li, LINCS_4FS)):
        raise SystemExit(f"4 fs needs LINCS order >= 6 and >= 2 iterations, not {li}")
    return li


def params(grid, dt):
    P = O.run_params(TRACK_A, grid=[int(g) for g in grid], order=4)
    P["dt"] = float(dt)
    return P


def system(top, water_only=False, hmr_factor=1.0):
    S = O.build_system(O.parse_topology(top))
    if water_only:
        S = O.subset_system(S, np.where(np.array(S["moltype"]) == "SOL")[0])
    return O.repartition_masses(S, hmr_factor)


def maxwell_start(S, x, H, T, rng):
    """Velocities of temperature T for the masses of S that fulfil the constraints and carry no net momentum."""
    m = S["mass"]
    C = Constraints(S, H, exact=True)
    v = rng.standard_normal(x.shape) * np.sqrt(O.BOLTZ * T / m)[:, None]
    h = 1e-5
    v = (C.apply(x, x + h * v)[0] - C.apply(x, x)[0]) / h
    return v - (m[:, None] * v).sum(0) / m.sum()


def temperature(S, v):
    return 2.0 * float(np.trace(ekin(S["mass"], v))) / (O.ndof(S) * O.BOLTZ)


def rms(d):
    return float(np.sqrt(np.mean(np.asarray(d) ** 2)))


def fold_waters(x32, H32, n_sol):
    """What the engine does to every water when it builds its lists (float32): hydrogens next to their oxygen, then the
    oxygen into [0, L). Used to test the comparisons below."""
    f, L = np.float32, np.diag(H32).astype(np.float32)
    y, inv = np.array(x32, f), (f(1) / L).astype(f)
    w = y[n_sol:].reshape(-1, 3, 3)
    for k in (1, 2):
        w[:, k] -= np.rint(((w[:, k] - w[:, 0]) * inv).astype(f)).astype(f) * L
    w -= (np.floor((w[:, 0] * inv).astype(f)).astype(f) * L)[:, None, :]
    return y


def same_place(a, b, H):
    """Equal positions up to whole box vectors, within one float32 step (rule of Addendum 1 A1.1)."""
    a, b, L = np.asarray(a, np.float32), np.asarray(b, np.float32), np.diag(np.asarray(H, np.float32))
    d = b.astype(float) - a.astype(float)
    r = np.abs(d - np.rint(d / L.astype(float)) * L.astype(float))
    return bool((r <= np.spacing(np.maximum(np.maximum(np.abs(a), np.abs(b)), L))).all())


def read_spots(folder):
    out = {}
    for p in Path(folder).glob("spot_*.trr"):
        k = p.stem.split("_")[1]
        if k.isdigit():
            fr = O.read_trr(p)[0]
            if "x" not in fr or "v" not in fr:
                raise SystemExit(f"{p.name}: no x or no v")
            out[int(k)] = dict(fr, sha256=O.sha256_file(p))
    return dict(sorted(out.items()))


def judge(rows, limits):
    bad = [f"step {r['step']}: {k} {r[k]:.2e} > {v:.0e}" for r in rows for k, v in limits.items() if not r[k] <= v]
    return ("PASS" if rows and not bad else "FAIL"), bad


def engine_identity(folder, npme, dt, S=None, grid=None, lincs=None):
    """The run summary must name the PME interval and the time step it was run with (fail closed for the new modes)."""
    p = Path(folder) / "run_summary.json"
    if not p.is_file():
        return dict(summary=None), ["no run_summary.json"]
    d = json.loads(p.read_text())
    bad = []
    if (npme > 1 or "npme" in d) and d.get("npme") != npme:
        bad.append(f"run summary npme {d.get('npme')} is not {npme}")
    if d.get("dt") is None or np.float32(d["dt"]) != np.float32(dt):
        bad.append(f"run summary dt {d.get('dt')} is not {dt}")
    if dt > 0.003 and not (d.get("hmr") is True or isinstance(d.get("hmr"), (int, float)) and d["hmr"] > 1):
        bad.append(f"run summary hmr {d.get('hmr')}: 4 fs needs repartitioned masses")
    if grid is not None and d.get("grid") is not None and list(d["grid"]) != list(grid):
        bad.append(f"run summary mesh {d['grid']} is not {list(grid)}")
    if lincs and len(S["cons"]) and d.get("lincs_order") is not None and (d["lincs_order"], d.get("lincs_iter")) != tuple(lincs):
        bad.append(f"run summary LINCS {d['lincs_order']}/{d.get('lincs_iter')} is not {lincs[0]}/{lincs[1]}")
    if S is not None and d.get("mH") is not None:
        o = int(np.asarray(S["settles"])[0, 0])
        if abs(d["mH"] - S["mass"][o + 1]) > 1e-5 or abs(d.get("mO", -1) - S["mass"][o]) > 1e-5:
            bad.append(f"run summary water masses {d.get('mO')}, {d['mH']} are not {S['mass'][o]:.5f}, {S['mass'][o + 1]:.5f}")
    for k in ("overflow_flags", "missed_pairs", "constraint_warnings"):
        if d.get(k) not in (0, 0.0):
            bad.append(f"run summary {k} is {d.get(k)}")
    return dict(npme=d.get("npme"), dt=d.get("dt"), hmr=d.get("hmr"), grid=d.get("grid")), bad


def write_json(path, obj):
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} exists: refusing to overwrite")
    part = Path(str(p) + ".part")
    part.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    os.replace(part, p)


def header(a, kind):
    here = Path(__file__).resolve()
    return dict(tool=VERSION, kind=kind, tool_sha256=O.sha256_file(here),
                kernel_sha256=O.sha256_file(here.parent / "aa_fp64_nb.cpp"),
                oracle_sha256=O.sha256_file(here.parent / "aa_fp64_oracle.py"), argv=sys.argv[1:])


def cmd_follow(a):
    """Integrate in FP64 from the engine's first spot frame and compare x(n), v(n-1/2) at every later one."""
    S = system(a.top, a.water_only, a.hmr_factor)
    li = lincs_of(a, S)
    sp = read_spots(a.spots)
    s0 = a.start if a.start is not None else next(iter(sp), None)
    steps = [s for s in sp if s0 is not None and s0 < s <= s0 + MAX_FOLLOW]
    if s0 not in sp or not steps:
        raise SystemExit("need a start frame and at least one later spot frame within 25 steps")
    H = sp[s0]["box"]
    ident, bad = engine_identity(a.spots, a.npme, a.dt, S, a.grid, li)
    if any(not np.array_equal(sp[s]["box"], H) for s in steps):
        bad.append("the box changes: use a constant-volume run")
    if len(sp[s0]["x"]) != S["natoms"]:
        raise SystemExit("atom counts of topology and frames differ")
    FF = Forces(S, H, params(a.grid, a.dt), threads=a.threads)
    rows, t0 = [], time.time()
    for f in run(FF, sp[s0]["x"], sp[s0]["v"], steps[-1] - s0, a.npme, li, nstcomm=a.nstcomm, step0=s0,
                 fault=a.plant):
        if f["step"] in steps:
            e = sp[f["step"]]
            dx, dv = dist(e["x"], f["x"], H), np.linalg.norm(e["v"] - f["v"], axis=1)
            rows.append(dict(step=f["step"], after=f["step"] - s0, x_rms=rms(dx), x_max=float(dx.max()),
                             atom_max=int(dx.argmax()), v_rms=rms(dv), v_max=float(dv.max())))
    verdict, over = judge(rows, FOLLOW_LIMITS)
    verdict = "BLOCKED" if bad else verdict
    out = dict(header(a, "follow"), mode=dict(npme=a.npme, dt=a.dt, hmr_factor=a.hmr_factor, grid=a.grid, lincs=li),
               engine=ident, start=s0, start_T=temperature(S, sp[s0]["v"]), limits=FOLLOW_LIMITS, rows=rows, over=over,
               blocked=bad, frames={s: sp[s]["sha256"] for s in [s0] + steps}, verdict=verdict,
               seconds=round(time.time() - t0, 1))
    write_json(a.out, out)
    w = rows[-1]
    print(f"{verdict} follow {len(rows)} frames, {w['after']} steps: x rms {max(r['x_rms'] for r in rows):.2e} max "
          f"{max(r['x_max'] for r in rows):.2e} nm, v rms {max(r['v_rms'] for r in rows):.2e} nm/ps", *(bad + over)[:4],
          sep=" | " if bad + over else "")
    return 0 if verdict == "PASS" else 2


def cmd_make_reverse(a):
    sp = read_spots(a.spots)
    s0, M = min(sp), a.at + min(sp)
    if M % a.npme or s0 % a.npme or M not in sp or M + 1 not in sp:
        raise SystemExit(f"need frames {M} and {M + 1}; first frame and M must be multiples of npme")
    if Path(a.out).exists():
        raise SystemExit(f"{a.out} exists: refusing to overwrite")
    O.write_trr(a.out, sp[M]["x"], sp[M]["box"], v=-sp[M + 1]["v"], step=0, t=0.0)
    back = O.read_trr(a.out)[0]
    if not (np.array_equal(back["x"], sp[M]["x"]) and np.array_equal(back["v"], -sp[M + 1]["v"])):
        raise SystemExit("float32 round trip failed")
    print(f"wrote {a.out}: x of frame {M}, minus v of frame {M + 1}; run {a.at} steps with --npme {a.npme}")
    return 0


def cmd_reverse(a):
    """Score a there-and-back run: reversed frame k against forward frame M-k (x) and M-k+1 (-v)."""
    fw, bw, M = read_spots(a.forward), read_spots(a.back), a.at
    if not fw or not bw:
        raise SystemExit("no spot frames")
    s0, b0 = min(fw), min(bw)  # from here on frames are counted from the first one of each run
    fw, bw = {k - s0: f for k, f in fw.items()}, {k - b0: f for k, f in bw.items()}
    ident, bad = {}, []
    for tag, d in (("forward", a.forward), ("back", a.back)):
        ident[tag], b = engine_identity(d, a.npme, a.dt)
        bad += [f"{tag}: {q}" for q in b]
    if M % a.npme or s0 % a.npme or b0 % a.npme or not 2 <= M <= MAX_RETURN:
        bad.append(f"M = {M} (2 to {MAX_RETURN}) and the first steps {s0}, {b0} must be multiples of npme")
    need = [("forward", fw, 0), ("forward", fw, 1), ("forward", fw, M), ("forward", fw, M + 1), ("back", bw, 0),
            ("back", bw, M)]
    miss = [f"{t} frame {k}" for t, d, k in need if k not in d]
    if miss:
        raise SystemExit("missing " + ", ".join(miss))
    if not (np.array_equal(bw[0]["box"], fw[M]["box"]) and same_place(bw[0]["x"], fw[M]["x"], fw[M]["box"])
            and np.array_equal(bw[0]["v"], -fw[M + 1]["v"])):
        bad.append("the reversed run does not start from frame M with -v of frame M+1")
    H, rows = fw[0]["box"], []
    for k in sorted(bw):
        if 0 < k <= M and M - k in fw and M - k + 1 in fw:
            dx = dist(bw[k]["x"], fw[M - k]["x"], H)
            dv = np.linalg.norm(bw[k]["v"] + fw[M - k + 1]["v"], axis=1)
            rows.append(dict(step=k, x_rms=rms(dx), x_max=float(dx.max()), v_rms=rms(dv), v_max=float(dv.max())))
    verdict, over = judge(rows, RETURN_LIMITS)
    verdict = "BLOCKED" if bad else verdict
    out = dict(header(a, "reverse"), mode=dict(npme=a.npme, dt=a.dt), engine=ident, M=M, limits=RETURN_LIMITS, rows=rows,
               over=over, blocked=bad, verdict=verdict)
    write_json(a.out, out)
    r = rows[-1]
    print(f"{verdict} back at the start after {M} + {M} steps: x rms {r['x_rms']:.2e} max {r['x_max']:.2e} nm, v rms "
          f"{r['v_rms']:.2e} nm/ps", *(bad + over)[:4], sep=" | " if bad + over else "")
    return 0 if verdict == "PASS" else 2


def cmd_nve(a):
    """FP64 constant-energy run: drift and rms of the conserved energy at PME steps (a reference for the integrator)."""
    S = system(a.top, a.water_only, a.hmr_factor)
    li = lincs_of(a, S)
    fr = O.read_trr(a.trr)[a.frame]
    FF = Forces(S, fr["box"], params(a.grid, a.dt), threads=a.threads)
    rows = []
    for f in run(FF, fr["x"], fr["v"], a.steps, a.npme, li, ev_every=a.every):
        if "econs" in f:
            rows.append((f["step"] * a.dt, f["econs"], f["T"], np.trace(f["P"]) / 3))
    r = np.array(rows)
    b, c = np.polyfit(r[:, 0], r[:, 1], 1)
    out = dict(header(a, "nve"), mode=dict(npme=a.npme, dt=a.dt, hmr_factor=a.hmr_factor, grid=a.grid, lincs=li),
               ps=float(r[-1, 0]), D=b / S["natoms"], D_error=float(np.std(r[:, 1] - b * r[:, 0] - c) * np.sqrt(12 / len(r))
                                                                     / (r[-1, 0] * S["natoms"])),
               rms=rms(r[:, 1] - b * r[:, 0] - c), T=float(r[:, 2].mean()), P=float(r[:, 3].mean()), series=rows)
    write_json(a.out, out)
    print({k: v for k, v in out.items() if k in ("mode", "ps", "D", "D_error", "rms", "T", "P")})
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------
def cmd_selftest(a):
    res = {}

    def rec(name, ok, **kw):
        res[name] = dict(ok=bool(ok), **kw)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    d = Path(a.inputs)
    T, S, x, H = O.load_inputs(d)
    x = O.settle_project(S, x, H)
    P = params([52, 52, 52], 0.002)
    # M1/M2: the compiled kernel and the half-spectrum mesh sum against the oracle, full system and several meshes
    FF = Forces(S, H, P, threads=a.threads)
    e, f, v, c = FF.fast(x)
    R = O.evaluate(S, x, H, P, True, terms=("nb", "bonded"))
    keys = FAST_NB + BONDED
    fr = rms(np.linalg.norm(sum(R["F"].values()), axis=1))
    dF = max(float(np.abs(f[k] - R["F"][k]).max()) for k in keys) / fr
    dE = max(abs(e[k] - R["E"][k]) for k in keys)
    dV = max(float(np.abs(v[k] - R["V"][k]).max()) for k in keys)
    rec("M1_kernel_vs_oracle", dF < 1e-11 and dE < 1e-6 and dV < 1e-6 and c["pairs"] + c["excluded"]
        == R["counts"]["pairs_lt_rc"], rel_force=dF, dE=dE, dV=dV, pairs=c["pairs"])
    worst = {}
    for K in ([48] * 3, [54] * 3, [60] * 3, [64] * 3, [54, 60, 64], [45, 50, 81]):
        G = Forces(S, H, dict(P, grid=K), threads=1)
        E1, F1, V1 = G.mesh(x)
        E0, F0, V0 = O.spme(x, S["q"], H, K, 4, P["beta"], P["fel"])
        worst["x".join(map(str, K))] = max(abs(E1 - E0), float(np.abs(F1 - F0).max()), float(np.abs(V1 - V0).max()))
    rec("M2_mesh_vs_oracle", max(worst.values()) < 1e-8, largest_difference=worst)
    # small cluster for everything that needs many steps
    Ss, xs, Hs = O._small_system(S, x, H)
    m3 = O.repartition_masses(Ss, 3.0)
    rng = np.random.default_rng(3)
    Pq = dict(P, grid=[32, 32, 32])
    starts = {}
    for tag, Sy, dt in (("2fs", Ss, 0.002), ("4fs", m3, 0.004)):
        starts[tag] = (Sy, dt, maxwell_start(Sy, xs, Hs, 300.0, rng))
    tt = [temperature(starts[k][0], starts[k][2]) for k in starts]
    rec("M3_start_velocities", all(200 < q < 400 for q in tt), T=[round(q, 1) for q in tt],
        note="215 atoms: +-20 K expected")
    # M4: one step equals the oracle's own step-0 routine
    Sy, dt, v0 = starts["2fs"]
    G = Forces(Sy, Hs, Pq, threads=1)
    fr0 = next(iter(run(G, xs, v0, 1, 1, ev_every=1)))
    RR = O.evaluate(Sy, xs, Hs, Pq, True)
    st = O.leapfrog_step0(Sy, xs, v0, Hs, Pq, sum(RR["F"][k] for k in O.TERMS), com_removal=False)["stock_alg"]
    vt = O.grouped_virials(RR["V"])["total_no_constraint"] + st["vir_constraint"]
    rec("M4_step0_vs_oracle", abs(st["T_avg"] - fr0["T"]) < 1e-9 and np.abs(vt - fr0["vir"]).max() < 1e-6, dT=abs(
        st["T_avg"] - fr0["T"]), dVir=float(np.abs(vt - fr0["vir"]).max()))
    # M5: exact reversal for every mode; M6: what each planted error does to the way back and to the path
    ret, seen = {}, {}
    for tag, (Sy, dt, v0) in starts.items():
        G = Forces(Sy, Hs, dict(Pq, dt=dt), threads=1)
        base = list(run(G, xs, v0, 2, 1, exact=True))[-1]
        for N in (1, 2):
            dx, dv = round_trip(G, base["x"], base["v"], 20, N, exact=True)
            ret[f"{tag}_npme{N}"] = float(dx.max())
        good = list(run(G, base["x"], base["v"], 11, 2, exact=True))
        for ft in FAULTS:
            bad = list(run(G, base["x"], base["v"], 11, 2, exact=True, fault=ft))
            away = max(rms(np.linalg.norm(p["v"] - q["v"], axis=1)) for p, q in zip(good, bad))
            end = last(run(G, bad[10]["x"], -bad[11]["v"], 10, 2, exact=True, fault=ft))
            seen[f"{tag}_{ft}"] = (away, rms(dist(end["x"], base["x"], Hs)))
    rec("M5_exact_reversal", max(ret.values()) < 1e-11, largest_distance_nm=ret)
    irr = all(seen[k][1] > 5 * RETURN_LIMITS["x_rms"] for k in seen if k.endswith(("hold", "late")))
    sym = all(seen[k][1] < 1e-9 for k in seen if not k.endswith(("hold", "late")))
    rec("M6_planted_errors", irr and sym and all(q[0] > FOLLOW_LIMITS["v_rms"] for q in seen.values()),
        v_rms_and_return={k: [float(f"{q:.1e}") for q in w] for k, w in seen.items()},
        note="phase, weight1, every, excl_slow are reversible: only `follow` finds them")
    # M7: the unscaled virial pass matters
    Sy, dt, v0 = starts["2fs"]
    G = Forces(Sy, Hs, Pq, threads=1)
    p = [np.trace(next(iter(run(G, xs, v0, 1, n, ev_every=1, scaled_virial=sv)))["vir_c"]) for n, sv in
         ((1, False), (2, False), (2, True))]
    rec("M7_virial_pass", abs(p[0] - p[1]) < 1e-9 * abs(p[0]) and abs(p[2] - p[0]) > 1e-4 * abs(p[0]),
        trace_N1=p[0], trace_N2_separate=p[1], trace_N2_scaled=p[2])
    # M8: the file interface, with an engine modelled in float32; a planted error must fail
    out = Path(a.out)
    out.mkdir(parents=True)
    top = str(next(d.glob("*.top")))
    Sf = system(top)
    v0 = maxwell_start(Sf, x, H, 300.0, rng)

    def fake(name, x0, v0, n, fault=None, npme=2, Sf=Sf, dt=0.002, lincs=(4, 1), hmr=False):
        q = out / name
        q.mkdir()
        Fq = Forces(Sf, H.astype(np.float32).astype(float), dict(P, dt=dt), threads=a.threads)
        for g in run(Fq, x0, v0, n, npme, lincs, f32=True, noise=(rng, 1.2e-5), fault=fault):
            O.write_trr(q / f"spot_{g['step']}.trr", g["x"], H, v=g["v"], step=g["step"], t=g["step"] * dt)
        (q / "run_summary.json").write_text(json.dumps(dict(npme=npme, dt=float(np.float32(dt)), hmr=hmr, overflow_flags=0, grid=[52] * 3,
                                                            lincs_order=lincs[0], lincs_iter=lincs[1],
                                                            mO=float(np.float32(Sf["mass"][-3])), mH=float(np.float32(Sf["mass"][-1])),
                                                            missed_pairs=0, constraint_warnings=0)))
        return q

    base = list(run(Forces(Sf, H, P, threads=a.threads), x, v0, 2, 1, exact=True))[-1]  # on the constraints
    x32, v32 = base["x"].astype(np.float32).astype(float), base["v"].astype(np.float32).astype(float)
    ns = dict(top=top, water_only=False, hmr_factor=1.0, npme=2, dt=0.002, grid=[52] * 3, lincs=None, nstcomm=0,
              start=0, threads=a.threads, plant=None)
    fwd = fake("fwd", x32, v32, 7)
    got = {}
    got["follow_good"] = cmd_follow(argparse.Namespace(spots=fwd, out=out / "follow_good.json", **ns))
    got["follow_wrong_scheme"] = cmd_follow(argparse.Namespace(spots=fwd, out=out / "follow_bad.json",
                                                               **dict(ns, plant="phase")))
    got["follow_wrong_npme"] = cmd_follow(argparse.Namespace(spots=fwd, out=out / "follow_n1.json", **dict(ns, npme=1)))
    cmd_make_reverse(argparse.Namespace(spots=fwd, at=6, npme=2, out=out / "rev.trr"))
    rv = O.read_trr(out / "rev.trr")[0]
    edge = np.floor(rv["x"] / np.diag(H)).any(1).sum()  # atoms outside the box: the engine folds their waters at step 0
    into = fold_waters(rv["x"] , H, int(np.sum(np.array(Sf["moltype"]) != "SOL")))
    back = fake("back", into.astype(float), rv["v"], 6)
    got["reverse_good"] = cmd_reverse(argparse.Namespace(forward=fwd, back=back, at=6, npme=2, dt=0.002,
                                                         out=out / "reverse_good.json"))
    lost = fake("back_lost", O.read_trr(fwd / "spot_5.trr")[0]["x"], rv["v"], 6)  # started from the wrong frame
    got["reverse_wrong_start"] = cmd_reverse(argparse.Namespace(forward=fwd, back=lost, at=6, npme=2, dt=0.002,
                                                                out=out / "reverse_lost.json"))
    hold = fake("back_hold", rv["x"], rv["v"], 6, fault="hold")
    got["reverse_irreversible"] = cmd_reverse(argparse.Namespace(forward=fwd, back=hold, at=6, npme=2, dt=0.002,
                                                                 out=out / "reverse_hold.json"))
    S3 = O.repartition_masses(Sf, 3.0)
    v3 = maxwell_start(S3, x32, H, 300.0, rng).astype(np.float32).astype(float)
    n4 = dict(ns, dt=0.004, hmr_factor=3.0)
    f4 = fake("fwd4", x32, v3, 5, Sf=S3, dt=0.004, lincs=LINCS_4FS, hmr=True)
    got["follow_4fs"] = cmd_follow(argparse.Namespace(spots=f4, out=out / "f4.json", **n4))
    got["follow_4fs_light_masses"] = cmd_follow(argparse.Namespace(spots=f4, out=out / "f4m.json", **dict(n4,
                                                                                                hmr_factor=1.0)))
    f5 = fake("fwd4x", x32, v3, 2, Sf=S3, dt=0.004, lincs=(4, 1), hmr=True)
    got["follow_4fs_one_lincs_iteration"] = cmd_follow(argparse.Namespace(spots=f5, out=out / "f5.json", **n4))
    want = dict(follow_4fs=0, follow_4fs_light_masses=2, follow_4fs_one_lincs_iteration=2, follow_good=0,
                follow_wrong_scheme=2, follow_wrong_npme=2, reverse_good=0, reverse_irreversible=2,
                reverse_wrong_start=2)
    blocked = json.loads((out / "reverse_lost.json").read_text())["verdict"] == "BLOCKED"
    rec("M8_file_interface", got == want and blocked and edge > 0 and not np.array_equal(into, rv["x"]), got=got,
        atoms_outside_the_box=int(edge))
    n = sum(r["ok"] for r in res.values())
    write_json(out / "selftest.json", dict(header(a, "selftest"), n_pass=n, n_fail=len(res) - n, results=res))
    for q in out.glob("*/spot_*.trr"):
        q.unlink()  # 0.5 MB each, reproducible
    print(f"SELFTEST {'PASS' if n == len(res) else 'FAIL'} {n}/{len(res)}")
    return 0 if n == len(res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, sys_=False, mode=False):
        s = sp.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--out", required=True)
        if sys_:
            s.add_argument("--top", required=True)
            s.add_argument("--water-only", action="store_true")
            s.add_argument("--hmr-factor", type=float, default=1.0, help="3 for Mode 3; 1 if --top has the new masses")
            s.add_argument("--threads", type=int, default=2)
        if mode:
            s.add_argument("--npme", type=int, default=1)
            s.add_argument("--dt", type=float, default=0.002)
        return s

    s = add("follow", cmd_follow, True, True)
    s.add_argument("--spots", required=True, help="folder with spot_<step>.trr of one constant-energy run")
    s.add_argument("--start", type=int, default=None)
    s.add_argument("--grid", type=int, nargs=3, default=[52, 52, 52])
    s.add_argument("--lincs", type=int, nargs=2, default=None, help="default 4 1, at 4 fs 6 2")
    s.add_argument("--nstcomm", type=int, default=100)
    s.add_argument("--plant", choices=FAULTS, default=None, help="planted error (control)")
    s = add("make-reverse", cmd_make_reverse, mode=True)
    s.add_argument("--spots", required=True)
    s.add_argument("--at", type=int, required=True, help="M, steps from the first frame: a multiple of npme")
    s = add("reverse", cmd_reverse, mode=True)
    s.add_argument("--forward", required=True)
    s.add_argument("--back", required=True)
    s.add_argument("--at", type=int, required=True)
    s = add("nve", cmd_nve, True, True)
    s.add_argument("--trr", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--steps", type=int, default=100)
    s.add_argument("--every", type=int, default=2)
    s.add_argument("--grid", type=int, nargs=3, default=[52, 52, 52])
    s.add_argument("--lincs", type=int, nargs=2, default=None, help="default 4 1, at 4 fs 6 2")
    s = add("selftest", cmd_selftest)
    s.add_argument("--inputs", required=True, help="folder with the DDAO topology and pre_em.gro")
    s.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
