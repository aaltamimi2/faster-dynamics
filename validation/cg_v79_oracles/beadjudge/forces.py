"""FP64 energies, forces and virials of a bead model read by tpr.py. No engine code, no code of any other reference.

Boxes L are three edges, or for a tilted box a matrix with the vectors a = (ax 0 0), b = (bx by 0), c = (cx cy cz) as rows. Edges, volume and everything
that says "below half an edge" then mean the block ax * by * cz, which fills space like the box itself.
Units nm, ps, kJ/mol, e, g/mol. Virial Xi_ab = -1/2 sum dr_a F_b as 3x3 matrix. Forces come in parts:
  near    pairs, excluded pairs, [ pairs ], all bonded terms, restraints, pulling        mesh    the rest of the Ewald sum
The Ewald sum comes in two ways: as GROMACS does it, with the mesh, spline order and splitting of the input ("input"), or converged ("exact"): then the total
doesn't depend on any splitting, and the split of the energy into Coulomb (SR) and Coul. recip. is that of the input, as stock would report it with a perfect mesh.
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
from scipy.sparse import csr_matrix

from .bonded import EPS, TERMS, Axis, Noise, PhysicsError, edges, near, other_rule, pairs14, rows, volume
from .sites import Sites

GRID = 2.0 ** -11                                                                       # kJ/(mol nm): forces of the engine are multiples of it

# CODATA 2018, as in GROMACS since 2019
E_CHARGE, AVOGADRO, KBOLTZ, EPS0 = 1.602176634e-19, 6.02214076e23, 1.380649e-23, 8.8541878128e-12
AMU = 1.66053906660e-27
BOLTZ = KBOLTZ * AVOGADRO / 1e3                                                     # kJ/mol/K
FC = E_CHARGE * E_CHARGE * AVOGADRO / (4.0 * math.pi * EPS0 * 1e-9 * 1e3)            # kJ/mol nm/e^2
PRESFAC = AMU / (1e5 * 1e-9 * 1e-12 * 1e-12)                                         # bar per kJ/mol/nm^3
HERE = Path(__file__).resolve().parent
SIX = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


# ------------------------------------------------------------------------------------------------------------------------- C++ library
def _build():
    src = HERE / "kernels.cpp"
    cache = Path(os.environ.get("BEAD_BUILD", HERE.parent / "build"))
    so = cache / f"libbeadjudge-{hashlib.sha256(src.read_bytes()).hexdigest()[:12]}.so"     # two versions of the judge never share a library
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        part = cache / f"libbeadjudge.{os.getpid()}.so"
        cxx = os.environ.get("CXX", "g++")
        with open("/tmp/gmx5x_v75_nvcc.lock", "a") as lock:                             # one compiler at a time on the computer all lanes share
            fcntl.flock(lock, fcntl.LOCK_EX)
            subprocess.run(["nice", "-n", "10", cxx, "-std=c++17", "-O3", "-march=haswell", "-ffp-contract=off", "-shared", "-fPIC", "-pthread", "-o", str(part), str(src)], check=True)
        os.replace(part, so)
    lib = ctypes.CDLL(str(so))
    lib.bead_pairs.restype = ctypes.c_int
    lib.bead_lost.restype = lib.bead_aged.restype = ctypes.c_int64
    for f in ("bead_excluded", "bead_spread", "bead_gather", "bead_spline_nodes"):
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
THREADS = int(os.environ.get("BEAD_THREADS", "1"))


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


def run_params(t, real=np.float32, ewald="exact", net=None):
    """Everything the energy function needs from the input parameters. real: the precision in which the program under test finds beta and the cutoff of the tail. net: whose virial the smooth charge behind a net
    charge gets, "stock" (an energy per volume, ewald.cpp) or "physics" (the derivative of its energy); default: BEAD_NET, else stock."""
    r = t.ir
    P = {"rc": r.rvdw, "rq": r.rcoulomb, "ex_reach": r.rcoulomb, "fel": FC / r.epsilon_r if r.epsilon_r else 0.0, "disp": r.disp_corr, "ewald": ewald, "beta": 0.0, "coul_shift": 0.0, "krf": 0.0, "crf": 0.0,
         "charged": any((m.charge != 0).any() for m in t.moltypes), "net": net or os.environ.get("BEAD_NET", "stock")}
    if t.pbc != 0:
        raise PhysicsError("only full periodic boundaries")
    if r.vdwtype != 0:
        raise PhysicsError(f"vdwtype {r.vdwtype} is not a cut-off")
    if r.extras:
        raise PhysicsError("not supported: " + ", ".join(r.extras))
    if r.nwall:
        raise PhysicsError("walls")
    if r.coulombtype in (3, 4, 5):                                 # PME, the plain sum over all waves, and P3M-AD: PME with another influence function
        P["kind"], P["beta"] = "ewald", ewald_beta(P["rq"], r.ewald_rtol, real)
        P["rtol"] = r.ewald_rtol
        if r.epsilon_surface != 0 or r.ewald_geometry != 0:
            raise PhysicsError("only the full Ewald sum with tin foil at infinity")
        if P["rq"] < P["rc"] - 1e-9:
            raise PhysicsError("rcoulomb is below rvdw")
        P["K"], P["order"] = tuple(r.nk), r.pme_order
        if ewald == "input" and r.coulombtype == 4:                # all waves: a mesh so fine and smooth that it can't be told from them
            P["K"], P["order"] = tuple(k + k % 2 for k in (max(44, int(math.ceil(3.32 * P["beta"] * a)) + 1) for a in np.linalg.norm(rows(np.asarray(t.box, float)), axis=1))), 12
        elif ewald == "input" and r.coulombtype == 5:
            raise PhysicsError("P3M-AD with GROMACS's own mesh: this judge only knows the influence function of PME")
        elif ewald == "input" and min(r.nk) < 4 * (r.pme_order - 1):
            raise PhysicsError(f"mesh {r.nk}")
        if r.coulomb_modifier not in (1, 2):                       # shift, none
            raise PhysicsError(f"coulomb-modifier {r.coulomb_modifier}")
        P["coul_shift"] = math.erfc(P["beta"] * P["rq"]) / P["rq"] if r.coulomb_modifier == 1 else 0.0
    elif r.coulombtype in (0, 1, 13):                              # plain cut-off, reaction field, and its old form with epsilon-rf = 0
        P["kind"], q = "field", P["rq"]
        if abs(q - P["rc"]) > 1e-9:
            raise PhysicsError("rcoulomb and rvdw differ without an Ewald sum")
        if r.coulombtype:                                          # dielectric beyond the cutoff; 0 means a conductor
            P["krf"] = (0.5 if r.epsilon_rf == 0 else (r.epsilon_rf - r.epsilon_r) / (2.0 * r.epsilon_rf + r.epsilon_r)) / q ** 3
            P["crf"] = 1.0 / q + P["krf"] * q * q
        else:
            P["crf"] = 1.0 / q if r.coulomb_modifier == 1 else 0.0
    else:
        raise PhysicsError(f"coulombtype {r.coulombtype}")
    P["mod"] = {1: "shift", 2: "none", 3: "potential-switch", 5: "switch"}.get(r.vdw_modifier)
    if P["mod"] is None:
        raise PhysicsError(f"vdw-modifier {r.vdw_modifier}")
    P["rsw"], rc = r.rvdw_switch if "switch" in P["mod"] else 10 * P["rc"], P["rc"]
    if P["mod"] == "switch":
        P["d6"], P["d12"] = force_switch(6, r.rvdw_switch, rc), force_switch(12, r.rvdw_switch, rc)
    else:
        c = 1.0 if P["mod"] == "shift" else 0.0
        P["d6"], P["d12"] = (0.0, 0.0, c * rc ** -6), (0.0, 0.0, c * rc ** -12)
    # with a shifted potential GROMACS takes the cutoff of the tail correction from a table, 500 points per nm in single precision and 2,000 in double, and rounds it up to the next point
    points = real(500.0 if real is np.float32 else 2000.0)
    P["rc_tail"] = float(np.ceil(real(rc) * points) / points) if P["mod"] == "shift" else rc
    return P


def _par(P, edge):
    return np.array([P["rc"], P["rq"], P["rsw"], float(P["kind"] == "field"), P["beta"], P["coul_shift"], P["krf"], P["crf"], *P["d6"], *P["d12"], float(P["mod"] == "potential-switch"), P["fel"], edge])


def prepare(S):
    """Exclusions in both directions, virtual sites, average C6 of the tail correction. Once per system."""
    n = S["n"]
    e = S["excl"]
    a, b = np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]])
    o = np.lexsort((b, a))
    S["ex_start"] = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))]).astype(np.int64)
    S["ex_j"] = b[o].astype(np.int32)
    S["excl32"] = e.astype(np.int32)
    count = np.bincount(S["type"], minlength=S["natypes"]).astype(object)              # exact integers of any size
    s6, pairs, used = 0.0, S["n"] * (S["n"] - 1) // 2, np.flatnonzero(count > 0)
    for i in used:
        for j in used[used >= i]:
            s6 += float(count[i] * count[j] if i != j else count[i] * (count[i] - 1) // 2) * S["c6"][i, j]
    s6 -= S["c6"][S["type"][e[:, 0]], S["type"][e[:, 1]]].sum()
    S["c6_mean"] = s6 / (pairs - len(e)) if pairs > len(e) else 0.0
    S["charge_sum"], S["charged"] = float(S["charge"].sum()), np.flatnonzero(S["charge"])
    S["sites"] = Sites(S)
    terms = np.ones(n) + (S["charge"] != 0)                                             # sums of forces that the engine rounds to its grid (contract: onGrid), for each bead
    for k in (*TERMS, "LJ14", "LJC14_Q"):
        if len(S.get(k, ())):
            terms += np.bincount(np.asarray(S[k]).ravel(), minlength=n)
    S["grid"] = GRID ** 2 / 4 * terms                                                   # three components, each GRID^2 / 12
    return S


# ------------------------------------------------------------------------------------------------------------------------- geometry
def _box(L):
    return np.ascontiguousarray(rows(L), dtype=float)


# ------------------------------------------------------------------------------------------------------------------------- Ewald sum
def sym(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def _moduli(K, p):
    m = np.zeros(16)
    lib().bead_spline_nodes(_i(p), _p(m, _d))
    k = np.arange(K)
    s = sum(m[j + 1] * np.exp(2j * math.pi * k * j / K) for j in range(p - 1))
    s = np.abs(s) ** 2
    if p % 2 and K % 2 == 0:                                                            # zero there for an odd order; GROMACS (make_dft_mod) takes the mean of the neighbours
        s[K // 2] = 0.5 * (s[K // 2 - 1] + s[K // 2 + 1])
    return s


def mesh(S, x, L, P, F):
    """Smooth particle mesh Ewald in FP64. Returns energy and virial, adds the forces to F. S needs only n and charge."""
    K, p, b, V = P["K"], P["order"], P["beta"], volume(L)
    q = np.ascontiguousarray(S["charge"], float)
    x, L_, K_ = np.ascontiguousarray(x), _box(L), np.asarray(K, np.int32)
    grid = np.zeros(K)
    lib().bead_spread(_l(S["n"]), _p(x, _d), _p(q, _d), _p(L_, _d), _p(K_, _i), _i(p), _p(grid, _d))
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
    lib().bead_gather(_l(S["n"]), _p(x, _d), _p(q, _d), _p(L_, _d), _p(K_, _i), _i(p), _p(phi, _d), _p(F, _d))
    return float(E), -0.5 * vir


def _coulomb_only(S):
    """The charged beads as a system of their own, once per system."""
    if "_charges" not in S:
        c = S["charged"]
        num = np.full(S["n"], -1)
        num[c] = np.arange(len(c))
        e = num[S["excl"]] if len(S["excl"]) else np.zeros((0, 2), int)
        T = {"n": len(c), "charge": S["charge"][c].astype(float), "type": np.zeros(len(c), int), "natypes": 1, "c6": np.zeros((1, 1)), "c12": np.zeros((1, 1)), "excl": e[(e >= 0).all(1)]}
        for k in tuple(S):                                         # nothing else acts on them
            if k in ("sites",):
                T[k] = None
        a, b = np.concatenate([T["excl"][:, 0], T["excl"][:, 1]]), np.concatenate([T["excl"][:, 1], T["excl"][:, 0]])
        o = np.lexsort((b, a))
        T["ex_start"], T["ex_j"] = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=len(c)))]).astype(np.int64), b[o].astype(np.int32)
        T["excl32"] = np.ascontiguousarray(T["excl"], np.int32).reshape(-1, 2)
        S["_charges"] = T
    return S["_charges"]


def _excluded(T, x, H, par, reach, F, ed=None):
    """What excluded pairs of charges add. reach: the cutoff of the run input; beyond it GROMACS knows no exclusions if there is a mesh. Returns energy, virial, the largest distance
    and the energy that hangs on pairs just at the cutoff; the forces that hang on them go to ed."""
    e, w, far, ee = np.zeros(1), np.zeros(6), np.zeros(1), np.zeros(1)
    lib().bead_excluded(_l(len(T["excl32"])), _p(T["excl32"], _i), _p(x, _d), _p(H, _d), _p(par, _d), _p(np.ascontiguousarray(T["charge"], float), _d), _d(reach), _p(F, _d), _p(e, _d), _p(w, _d),
                        _p(far, _d), None if ed is None else _p(ed, _d), _p(ee, _d))
    return float(e[0]), sym(w), float(far[0]), float(ee[0])


def _real_space(T, x, L, beta, r, fel, reach, F=None, shift=0.0):
    """Sum of erfc over all pairs of charges closer than r that aren't excluded, and the excluded ones. Returns energies (pairs, excluded) and virial, adds the forces to F."""
    P = {"rc": r, "rq": r, "rsw": 10 * r, "kind": "ewald", "beta": beta, "coul_shift": shift, "krf": 0.0, "crf": 0.0, "d6": (0.0,) * 3, "d12": (0.0,) * 3, "mod": "none", "fel": fel}
    n, par, H = T["n"], _par(P, 0.0), _box(L)
    F = np.zeros((n, 3)) if F is None else F
    none, ed, e, vir, count, closest = np.zeros((n, 3)), np.zeros(n), np.zeros(4), np.zeros(12), np.zeros(2, np.int64), np.zeros(1)
    if lib().bead_pairs(_i(n), _p(x, _d), _p(H, _d), _p(par, _d), _p(T["charge"], _d), _p(T["type"].astype(np.int32), _i), _i(1), _p(T["c6"], _d), _p(T["c12"], _d), _p(T["ex_start"], _l),
                        _p(T["ex_j"], _i), _i(THREADS), _p(none, _d), _p(F, _d), _p(ed, _d), _p(e, _d), _p(vir, _d), _p(count, _l), _p(closest, _d), None):
        raise PhysicsError("real space part of the Ewald sum: box or positions")
    ex, vx, _, _ = _excluded(T, x, H, par, reach, F)
    return e[1], ex, sym(vir[6:]) + vx


def plan_exact(n, L):
    """Splitting, real space cutoff and mesh of a sum that is good to about 1e-12: real space ends where erfc is 2e-13, the mesh resolves the waves down to the same size
    1.6 times finer than needed, splines of order 12."""
    H, V = rows(L), volume(L)
    size, best = np.linalg.norm(H, axis=1), None
    half = 0.4999 * float(edges(np.asarray(L, float)).min())
    for r in (*(q for q in (1.2, 1.5, 1.9, 2.4, 3.0, 3.7, 4.5, 5.5, 7.0) if q < half), min(half, 7.0)):
        beta = 5.2 / r
        K = [sfft.next_fast_len(max(44, int(math.ceil(1.6 * 2 * 5.2 / math.pi * beta * a)) + 1), real=True) for a in size]
        K = [k + k % 2 for k in K]
        cost = 4e-8 * n * n / 2 * 4 / 3 * math.pi * r ** 3 / V + 4e-8 * float(np.prod(K)) + 1e-5 * n
        if best is None or cost < best[0]:
            best = (cost, beta, r, tuple(K))
    return best[1:]


def exact_ewald(S, x, L, P):
    """The converged Ewald sum over all charges. Returns forces on the charged beads, energy, virial (with that of a net charge as physics has it) and Coul. recip. at the input's
    splitting."""
    T, V = _coulomb_only(S), volume(L)
    y, fel, q2, Q = np.ascontiguousarray(x[S["charged"]]), P["fel"], float((T["charge"] ** 2).sum()), S["charge_sum"]
    beta, r, K = plan_exact(T["n"], L)
    F = np.zeros((T["n"], 3))
    a, b, W = _real_space(T, y, L, beta, r, fel, P["ex_reach"], F)
    Fm = np.zeros((T["n"], 3))
    em, wm = mesh(T, y, L, {"K": K, "order": 12, "beta": beta, "fel": fel}, Fm)
    own = lambda t: -fel * t / math.sqrt(math.pi) * q2
    net = lambda t: -fel * math.pi / (2.0 * V * t * t) * Q * Q    # the smooth charge that makes the box neutral
    E = a + b + em + own(beta) + net(beta)
    W = W + wm - 0.5 * net(beta) * np.eye(3)
    return F + Fm, E, W, waves(S, x, L, P, E, P["beta"])


def waves(S, x, L, P, total, t):
    """Coul. recip. of an Ewald sum that is split at t (1/nm). total: the energy of all charges."""
    T, V, fel = _coulomb_only(S), volume(L), P["fel"]
    y = np.ascontiguousarray(x[S["charged"]])
    if 5.3 / t < 0.4999 * float(edges(np.asarray(L, float)).min()):
        a, b, _ = _real_space(T, y, L, t, 5.3 / t, fel, P["ex_reach"])
        return total - a - b + fel * t / math.sqrt(math.pi) * float((T["charge"] ** 2).sum())
    K = [k + k % 2 for k in (max(44, int(math.ceil(1.6 * 2 * 5.2 / math.pi * t * a)) + 1) for a in np.linalg.norm(rows(L), axis=1))]       # a small box: the waves are cheaper
    return mesh(T, y, L, {"K": tuple(K), "order": 12, "beta": t, "fel": fel}, np.zeros((T["n"], 3)))[0] - fel * math.pi / (2.0 * V * t * t) * S["charge_sum"] ** 2


def split_at(S, x, L, P, total, t):
    """Coulomb (SR) and Coul. recip. of a program that splits the sum at t (1/nm), with the cutoff that ewald-rtol gives. Coulomb (SR) is None if this cutoff is beyond half the box."""
    lo, hi = 0.0, 50.0
    for _ in range(80):
        z = 0.5 * (lo + hi)
        lo, hi = (z, hi) if math.erfc(z) > P["rtol"] else (lo, z)
    T, rc, recip = _coulomb_only(S), z / t, waves(S, x, L, P, total, t)
    if rc >= 0.4999 * float(edges(np.asarray(L, float)).min()):
        return rc, None, recip
    a, b, _ = _real_space(T, np.ascontiguousarray(x[S["charged"]]), L, t, rc, P["fel"], P["ex_reach"], shift=math.erfc(t * rc) / rc if P["coul_shift"] else 0.0)
    return rc, a + b - P["fel"] * t / math.sqrt(math.pi) * float((T["charge"] ** 2).sum()), recip


def find_split(S, x, L, P, total, recip):
    """Where a program splits the sum whose Coul. recip. is known: it grows with t."""
    lo, hi = 0.2, 6.0
    f = lambda t: waves(S, x, L, P, total, t) - recip
    if f(lo) > 0 or f(hi) < 0:
        return None
    while hi - lo > 1e-9:
        t = 0.5 * (lo + hi)
        lo, hi = (t, hi) if f(t) < 0 else (lo, t)
    return 0.5 * (lo + hi)


def tail(S, P, V):
    """Energy, pressure and virial of the dispersion beyond the cutoff (and of what the modifier takes away inside), for a uniform fluid."""
    if P["disp"] == 0:
        return 0.0, 0.0, np.zeros((3, 3))
    if P["disp"] not in (1, 2):
        raise PhysicsError("only DispCorr = Ener and EnerPres")
    rc, rho, C6, N = P["rc_tail"], S["n"] / V, S["c6_mean"], S["n"]
    A, B, C = P["d6"]
    if P["mod"] == "shift":
        C = rc ** -6
    r1 = P["rsw"] if "switch" in P["mod"] else rc
    gx, gw = np.polynomial.legendre.leggauss(40)
    r, w = 0.5 * (rc - r1) * gx + 0.5 * (rc + r1), 0.5 * (rc - r1) * gw
    t = r - r1
    # difference of the full potential -C6/r^6 and the used one per C6, and its derivative times r, between r1 and rc
    if P["mod"] == "potential-switch":
        u = t / (rc - r1)
        sw, ds = 1 - 10 * u ** 3 + 15 * u ** 4 - 6 * u ** 5, -30 * u ** 2 * (1 - u) ** 2 / (rc - r1)
        diff, slope = -(1 - sw) * r ** -6.0, 6 * r ** -7.0 * (1 - sw) + ds * r ** -6.0
    else:
        diff, slope = -(A / 3 * t ** 3 + B / 4 * t ** 4), -(A * t ** 2 + B * t ** 3)
    I = 4 * math.pi * (-(C * rc ** 3 / 3) + (w * r * r * diff).sum() - 1.0 / (3 * rc ** 3))
    D = 4 * math.pi * ((w * r ** 3 * slope).sum() + 2.0 / rc ** 3)
    e = 0.5 * N * C6 * (rho * I + C)                                                   # a bead isn't its own neighbour
    vir = np.eye(3) * (0.5 * N * rho * C6 * D / 6.0) if P["disp"] == 1 else np.zeros((3, 3))
    return e, -2.0 / V * PRESFAC * vir[0, 0], vir


# ------------------------------------------------------------------------------------------------------------------------- everything
def evaluate(S, x, L, P, edge=0.0, with_mesh=True, sites=True, noise=False, extras=(), place=True, parts=False, soft=None, shares=0):
    """Energies and forces at positions x (any image) in the box L. Returns a dict: E (terms), near, mesh, vir (terms), edge, pairs, far, closest.
    noise: adds "noise", the size of the error (all three components) that a careful program in single precision makes in the force on each bead.
    edge: how far from the cutoff (nm) rounding decides whether a pair is inside. If it isn't zero, "edge" is what that means for the force on each bead ("cut": without the dihedrals), together with dihedrals whose sign rounding decides
    (bonded.LOST), and "poor" marks these beads and those of dihedrals with an end on their axis. "turned": what those signs mean for the energies, by their names in GROMACS, and for the virial.
    shares: into how many more parts than one, each rounded to the grid, the program divides the force that a charge gets from the others (judge.shares).
    extras: functions (S, x, L, F) -> (name, energy, virial) for forces from elsewhere or with a history, such as pulling. They may push virtual sites, too.
    sites: move the forces of virtual sites to their beads. place: put the sites in place first.
    parts: adds "parts", the forces of every kind of bonded term and extra on its own (after the sites have given theirs away).
    soft: the kinds of dihedrals for which stock's soft rule holds if an outer atom is close to the axis (bonded.SOFT), all others are cut off there. None: all of them, and if there are such terms "hard" is
    added: for each kind what the hard rule changes in the forces, in the virial and in that of the sites, and how much force depends on rounding then. "met": how many such terms there are."""
    if "ex_start" not in S:
        prepare(S)
    n, st = S["n"], S["sites"]
    L = np.array(L, dtype=float)
    x = np.ascontiguousarray(st.place(np.asarray(x, float), L) if sites and place else x, dtype=float)
    E, W = {}, {}
    Flj, Fc, Fb, Fm = (np.zeros((n, 3)) for _ in range(4))
    par = _par(P, edge)
    ed, e, vir, count, closest = np.zeros(n), np.zeros(4), np.zeros(12), np.zeros(2, np.int64), np.zeros(1)
    typ, q = S["type"].astype(np.int32), np.ascontiguousarray(S["charge"], float)
    nz = np.zeros((n, 8)) if noise else None
    H = _box(L)
    rc = lib().bead_pairs(_i(n), _p(x, _d), _p(H, _d), _p(par, _d), _p(q, _d), _p(typ, _i), _i(S["natypes"]), _p(np.ascontiguousarray(S["c6"]), _d), _p(np.ascontiguousarray(S["c12"]), _d),
                          _p(S["ex_start"], _l), _p(S["ex_j"], _i), _i(THREADS), _p(Flj, _d), _p(Fc, _d), _p(ed, _d), _p(e, _d), _p(vir, _d), _p(count, _l), _p(closest, _d),
                          _p(nz, _d) if noise else None)
    if rc:
        raise PhysicsError({1: "a box edge is below twice the cutoff", 2: "a position is not a number"}[rc])
    E["lj"], W["lj"] = e[0], sym(vir[:6])
    V, q2, far = volume(L), float((q ** 2).sum()), 0.0
    if P["charged"]:
        E["coul"], W["coul"] = e[1], sym(vir[6:])
        E["excl"], W["excl"], far, more = _excluded(S, x, H, par, P["ex_reach"], Fc, ed)
        e[3] += more
        E["self"] = -P["fel"] * q2 * (P["beta"] / math.sqrt(math.pi) if P["kind"] == "ewald" else 0.5 * P["crf"])
    sx = float(np.spacing(np.float32(max(L.max() * 0.999, np.abs(x).max())))) / math.sqrt(12.0)
    Noise.on, Noise.sx = np.zeros(n) if noise else None, sx
    Axis.met, Axis.at, Axis.edge = 0, *((np.zeros(n, bool), np.zeros(n)) if edge else (None, None))                 # edge: the caller wants to know what rounding decides
    own, turns, turn_w = {}, {}, 0.0
    total = lambda name: own.setdefault(name, np.zeros((n, 3))) if parts else Fb
    for key, (name, fun) in TERMS.items():
        if key in S:
            Axis.rule, Axis.turn = "soft" if soft is None or name in soft else "hard", [0.0, 0.0]
            E[name], W[name] = fun(S, x, L, total(name))
            if Axis.turn[0]:
                turns[STOCK[name]], turn_w = turns.get(STOCK[name], 0.0) + Axis.turn[0], turn_w + Axis.turn[1]
    if "LJ14" in S or "LJC14_Q" in S:
        E["lj14"], E["coul14"], W["14"] = pairs14(S, x, L, P, total("14"))
    bonded_noise, Noise.on = Noise.on, None
    (at, turned), Axis.at, Axis.edge = (Axis.at, Axis.edge), None, None
    Axis.rule = "soft"
    met, hard = Axis.met, other_rule(S, x, L) if Axis.met and soft is None else None
    for fun in extras:
        name, e_x, w_x = fun(S, x, L, total("pull"))
        E[name], W[name] = E.get(name, 0.0) + e_x, W.get(name, 0.0) + w_x
    for f in own.values():
        Fb += f
    if P["charged"] and P["kind"] == "ewald":
        vc = P["fel"] * math.pi / (2.0 * V * V * P["beta"] ** 2) * S["charge_sum"] ** 2
        vs = vc * (P["beta"] / P.get("beta_in", P["beta"])) ** 2                     # stock's virial is that of the input's splitting, also for a program that splits elsewhere
        E["background"], W["background"] = -V * vc, np.eye(3) * vs * {"stock": 1.0, "physics": 0.5 * V}[P["net"]]
        if with_mesh and P["ewald"] == "input":
            E["mesh"], W["mesh"] = mesh(S, x, L, P, Fm)
        elif with_mesh:
            f, total, w, recip = exact_ewald(S, x, L, P)
            Fm[S["charged"]] = f
            Fm -= Fc
            E["mesh"] = recip - E["background"]
            W["mesh"] = w - W["coul"] - W["excl"] - 0.5 * V * vs * np.eye(3)
            E_split = total - (E["coul"] + E["excl"] + E["self"] + recip)              # what the input's cutoff and shift cut away
        else:
            del E["background"], W["background"]
    E["tail"], pt, W["tail"] = tail(S, P, V)
    cut = ed                                                                         # pairs on the cutoff only
    if edge:
        ed = ed + turned
    if sites and st.any:
        W["sites"] = st.spread(Flj + Fc + Fb + Fm, x, L, virial=True)
        for f in (Flj, Fc, Fb, Fm, *own.values()):
            st.spread(f, x, L)
        ed, cut = (np.sqrt(st.spread_size(k * k, x, L)) for k in (ed, cut))
        at = at | (st.spread_size(1.0 * at, x, L) > 0) if edge else None
    out = {"met": met, "poor": (ed > 0) | at if edge else None, "turned": (turns, turn_w)}
    if hard is not None:
        out["hard"] = {k: (d, w, st.spread(d, x, L, virial=True), np.sqrt(st.spread_size(e * e, x, L))) if sites and st.any else (d, w, 0.0, e) for k, (d, w, e) in hard.items()}
    if noise:
        # positions get rounded once when a program moves them into its box; every pair force is good to about 2 EPS, the sum of a few hundred of them
        # collects another 6 EPS of its size; the mesh part to 1e-5 of its size; and the engine rounds every sum of forces to a grid, so that their order doesn't matter
        h2 = (nz[:, :3] ** 2).sum(1) + 2.0 * (nz[:, 3:6] ** 2).sum(1)
        far2 = (Fm ** 2).sum(1)
        var = S["grid"] + GRID ** 2 / 4 * shares * (q != 0) + sx * sx * (h2 + nz[:, 6]) + (6.0 * EPS) ** 2 * nz[:, 7] + bonded_noise + 1e-5 ** 2 * (far2 + (far2[S["charged"]].mean() if P["charged"] else 0.0) * (q != 0))
        if sites and st.any:
            st.spread_size(var, x, L, GRID)
        out["noise"] = np.sqrt(var)
    if P["charged"] and P["kind"] == "ewald" and with_mesh and P["ewald"] == "exact":
        out["cut_away"], out["charges"] = E_split, total
    if parts:
        out["parts"] = own
    return {**out, "E": E, "vir": W, "near": Flj + Fc + Fb, "lj": Flj, "coul": Fc, "bonded": Fb, "mesh": Fm, "edge": ed, "cut": cut, "edgeE": e[2:].copy(), "pairs": int(count[0]),
            "edge_pairs": int(count[1]), "far": far, "closest": float(closest[0]), "p_tail": pt, "V": V, "x": x}


def lost_pairs(S, x, L, P, body, err, var, shells, sure=8.0, most=20, what="both"):
    """Looks for pairs whose force is missing in (or twice in) a set of forces. body: index of the group each atom belongs to, err: (nb, 3) error of the force on
    each group, var: variance of one component of it. shells: rising distances, the last one is the end of the last shell. Shells beyond the cutoff look for
    pairs that should have been cut off (factor +1: all of them are there). what: "lj" or "coul" if the two have cutoffs of their own.
    Returns the mean factor of each shell (-1: all pairs lost), its standard error, the number of pairs, and single pairs that stand out."""
    n, L = S["n"], np.array(L, dtype=float)
    H, shells = _box(L), np.minimum(shells, 0.4999999 * edges(L).min())
    shells, reach = np.array(shells[:-1], float), float(shells[-1])
    par = _par(P, 0.0)
    q, c6, c12 = S["charge"] * (what != "lj"), S["c6"] * (what != "coul"), S["c12"] * (what != "coul")
    x, err, body = np.ascontiguousarray(x, float), np.ascontiguousarray(err, float), np.ascontiguousarray(body, np.int32)
    w = np.where(var > 0, 1.0 / np.where(var > 0, var, 1.0), 0.0)
    sh, out, found = np.ascontiguousarray(shells), np.zeros((len(shells), 4)), np.zeros((most, 6))
    k = lib().bead_lost(_i(n), _p(x, _d), _p(H, _d), _d(reach), _p(par, _d), _p(np.ascontiguousarray(q, float), _d), _p(S["type"].astype(np.int32), _i), _i(S["natypes"]),
                       _p(np.ascontiguousarray(c6), _d), _p(np.ascontiguousarray(c12), _d), _p(S["ex_start"], _l), _p(S["ex_j"], _i), _i(THREADS), _p(body, _i),
                       _p(err, _d), _p(w, _d), _i(len(sh)), _p(sh, _d), _p(out, _d), _d(sure), _l(most), _p(found, _d))
    if k < 0:
        raise PhysicsError("box or positions")
    ww = np.where(out[:, 1] > 0, out[:, 1], 1.0)
    return out[:, 0] / ww, np.where(out[:, 1] > 0, 1.0 / np.sqrt(ww), np.inf), out[:, 2].astype(int), int(k), found[: min(int(k), most)]


def mesh_error(S, x, L, P, K, beta, rc):
    """What the interpolation on a mesh of its own does to the forces of a program (judge.own_mesh): FP64's Ewald sum with that mesh, splines of order 6, minus the converged one. One vector for each bead."""
    T, c, F, out = _coulomb_only(S), S["charged"], np.zeros((len(S["charged"]), 3)), np.zeros((S["n"], 3))
    y = np.ascontiguousarray(np.asarray(x, float)[c])
    _real_space(T, y, L, beta, rc, P["fel"], P["ex_reach"], F)
    mesh(T, y, L, {"K": K, "order": 6, "beta": beta, "fel": P["fel"]}, F)
    out[c] = F - exact_ewald(S, x, L, P)[0]
    if S["sites"].any:
        S["sites"].spread(out, x, L)
    return out


def aged_pairs(S, x, L, P, then, radius):
    """Pairs within the cutoff that were farther apart than radius at one of the times in then, a list of (positions, box): a pair list of that radius, made then, may lack them.
    Returns one row for each: i, j, distance now, largest distance then, force / distance of Lennard-Jones and Coulomb, their energies."""
    n = S["n"]
    x, old = np.ascontiguousarray(x, float), np.ascontiguousarray([np.asarray(y, float) for y, _ in then], float)
    H, G, q = _box(L), np.ascontiguousarray([_box(b) for _, b in then], float), np.ascontiguousarray(S["charge"], float)
    most = 1000
    while True:
        out = np.zeros((most, 10))
        k = lib().bead_aged(_i(n), _p(x, _d), _p(H, _d), _p(_par(P, 0.0), _d), _p(q, _d), _p(S["type"].astype(np.int32), _i), _i(S["natypes"]), _p(np.ascontiguousarray(S["c6"]), _d),
                            _p(np.ascontiguousarray(S["c12"]), _d), _p(S["ex_start"], _l), _p(S["ex_j"], _i), _i(THREADS), _i(len(then)), _p(old, _d), _p(G, _d), _d(radius), _l(most), _p(out, _d))
        if k < 0:
            raise PhysicsError("box or positions")
        if k <= most:
            return out[:k, :8]
        most = int(k)


def old_pairs(S, x, L, P, lists, then, then_q, search=()):
    """Pairs that a program's lists (judge.Lists) don't have to hold by now, as rows of aged_pairs with the forces and energies that the program lacks without them; and how many of them come from the
    lists for Lennard-Jones, which are first. then, then_q: states at which these lists and those of the charges may have been made; empty if they are new. search: the same for the last search, if the lists
    are cut out of a larger one (lists.outer)."""
    out, own, m = [np.zeros((0, 8))], lists.charges, 0
    if len(then) or len(search):
        k = np.concatenate([aged_pairs(S, x, L, P, *a) for a in ((then, lists.radius), (search, lists.outer)) if len(a[0])])
        k = k[np.unique(k[:, :2], axis=0, return_index=True)[1]] if len(search) else k          # both lists may lack it
        if own or P["kind"] != "field":                            # the charges are in other lists, or there are no lists for them
            k = k[k[:, 2] < P["rc"]]
            k[:, [5, 7]] = 0.0
        out.append(k)
        m = len(k)
    if own and len(then_q):
        c = S["charged"]                                           # an Ewald sum of the program's own: its real space ends where it says
        Q = P if P["kind"] == "field" else {**P, "rq": own[2], "beta": own[3], "coul_shift": 0.0}
        k = aged_pairs(_coulomb_only(S), x[c], L, Q, [(y[c], b) for y, b in then_q], own[0])
        k = k[k[:, 5] != 0]
        k[:, :2] = c[k[:, :2].astype(int)]
        out.append(k)
    return np.concatenate(out), m


def pushes(S, r, L, rows_):
    """What each of these pairs would change in the forces if it were left out: a sparse matrix (3 n, pairs)."""
    n, m = S["n"], len(rows_)
    i, j = rows_[:, 0].astype(int), rows_[:, 1].astype(int)
    f = r.get("scale", 1.0) * (rows_[:, 4] + rows_[:, 5])[:, None] * near(r["x"][j] - r["x"][i], L)
    site = S["sites"].is_site[i] | S["sites"].is_site[j] if S["sites"].any else np.zeros(m, bool)
    k = np.flatnonzero(~site)
    where, col, val = [3 * np.r_[i[k], j[k]][:, None] + np.arange(3)], [np.repeat(np.r_[k, k], 3)], [np.r_[f[k], -f[k]]]
    for k in np.flatnonzero(site):                                                       # goes on to the beads that carry the site
        a = np.zeros((n, 3))
        a[i[k]], a[j[k]] = f[k], -f[k]
        S["sites"].spread(a, r["x"], L)
        b = np.flatnonzero(a.any(1))
        where.append(3 * b[:, None] + np.arange(3)), col.append(np.full(3 * len(b), k)), val.append(a[b])
    return csr_matrix((np.concatenate([v.ravel() for v in val]), (np.concatenate([v.ravel() for v in where]), np.concatenate(col))), shape=(3 * n, m))


def without(S, r, L, rows_):
    """Takes pairs (rows as of aged_pairs) out of r, a result of evaluate(). Returns the change of the forces, without the factor of a bias on the energy."""
    i, j = rows_[:, 0].astype(int), rows_[:, 1].astype(int)
    d, total, vir, more = near(r["x"][j] - r["x"][i], L), np.zeros((S["n"], 3)), np.zeros((3, 3)), r.get("scale", 1.0) - 1.0
    for name, g, v in (("lj", rows_[:, 4], rows_[:, 6]), ("coul", rows_[:, 5], rows_[:, 7])):
        if name in r["E"] and g.any():
            push = np.zeros_like(total)
            np.add.at(push, i, g[:, None] * d)
            np.add.at(push, j, -g[:, None] * d)
            r["E"][name] -= v.sum()
            w = 0.5 * (g[:, None, None] * d[:, :, None] * d[:, None, :]).sum(0)
            r["vir"][name] = r["vir"][name] + w
            vir += w
            if S["sites"].any:
                w = S["sites"].spread(push, r["x"], L, virial=True)
                r["vir"]["sites"] = r["vir"]["sites"] + w
                vir += w
            r[name] = r[name] + push
            total += push
    if more:                                                       # PLUMED scales what it is given, and it was given forces without these pairs
        r["vir"]["plumed"] = r["vir"]["plumed"] + more * vir
        if "parts" in r:
            r["parts"]["plumed"] = r["parts"]["plumed"] + more * total
    r["near"] = r["near"] + (1.0 + more) * total
    return total


def switched_pairs(S, P, x, L):
    """GROMACS' kernels leave the switched part of a Lennard-Jones force on excluded pairs, but not its energy (STOCK_FACTS.md, 24). The pairs that this can happen to, as rows for without()."""
    if P["mod"] != "switch" or not len(S["excl32"]):
        return np.zeros((0, 8))
    i, j = S["excl32"].T
    d = np.linalg.norm(near(x[j] - x[i], L), axis=1)
    k = np.flatnonzero((d > P["rsw"]) & (d < P["rc"]))
    i, j, d, t = i[k], j[k], d[k], d[k] - P["rsw"]
    a, b = S["type"][i], S["type"][j]
    g = (S["c12"][a, b] * (P["d12"][0] + P["d12"][1] * t) - S["c6"][a, b] * (P["d6"][0] + P["d6"][1] * t)) * t * t / d
    return np.c_[i, j, d, d, -g, 0 * g, 0 * g, 0 * g]


def switch_on_excluded(S, P, r, L):
    """Puts that force into r, a result of evaluate(), for all of these pairs."""
    k = switched_pairs(S, P, r["x"], L)
    if len(k):
        without(S, r, L, k)


STOCK = {"bond": "Bond", "g96bond": "G96Bond", "harmonic": "Harmonic Pot.", "fene": "FENE Bonds", "restraint_bond": "Restraint Pot.", "angle": "Angle", "g96angle": "G96Angle", "restricted_angle": "Restr. Angles", "ub": "U-B", "proper": "Proper Dih.",
         "rb": "Ryckaert-Bell.", "restricted_torsion": "Restr. Dih.", "cbt": "CBT Dih.", "fourier": "Fourier Dih.", "improper": "Improper Dih.", "periodic_improper": "Per. Imp. Dih.",
         "cmap": "CMAP Dih.", "lj14": "LJ-14", "coul14": "Coulomb-14", "lj": "LJ (SR)", "posres": "Position Rest.", "fbposres": "Flat-b. P-R.", "dihres": "Dih. Rest.", "pull": "COM Pull En."}


def gromacs_terms(E):
    """The sums under the names of gmx energy."""
    out = {STOCK[k]: v for k, v in E.items() if k in STOCK}
    out["Coulomb (SR)"] = E.get("coul", 0.0) + E.get("excl", 0.0) + E.get("self", 0.0)
    if "mesh" in E:
        out["Coul. recip."] = E["mesh"] + E["background"]
    if E["tail"]:
        out["Disper. corr."] = E["tail"]
    out["Potential"] = sum(out.values())
    return out


def total_virial(r, with_tail=True):
    return sum(w for k, w in r["vir"].items() if with_tail or k != "tail")
