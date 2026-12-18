#!/usr/bin/env python3
"""Independent FP64 Ewald/PME reference oracle for sparse-charge Martini 3 boxes (System C+).

Owner: OPUS. Pure NumPy; no GROMACS code is used or linked. Everything is derived from the
.top/.itp and .gro files: the atom count, the charged subset, the charges and the charged
exclusions (nrexcl over the bond graph plus [exclusions]). The only fixed inputs are the
GROMACS physical-constant definitions and conventions, each cited where it is used.

What it computes (all Coulomb-only, kJ/mol, nm, kJ/mol/nm):
  1. Exact Ewald sum (tin-foil, 3D), converged to ~1e-13, at two independent splittings
     (cross-check): energies, forces on charged atoms, analytic virial tensor.
  2. Stock-GROMACS emulation at the TPR split (beta from float calc_ewaldcoeff_q, rc, shift):
     - Coulomb (SR) exactly as the Verlet/CUDA nbnxm kernel defines it
       (nbnxm_cuda_kernel.cuh: E_el += qi*qj*(inv_r*(int_bit - erf(beta r)) - int_bit*sh_ewald),
        self term -beta/sqrt(pi) * sum q^2 added on the diagonal),
     - Coul. recip. of smooth PME (B-spline order p, the stock grid) in FP64, plus the
       net-charge term that GROMACS adds to Coul. recip. (0 for neutral systems),
     - the stock force/virial error vs the exact sum.
  3. Re-split scan for the sparse direct-Ewald engine: (alpha, rcElec, k-sphere) vs error,
     the recommended setting with box-size margin, and a float32 emulation of the planned
     CUDA arithmetic (u32 fixed-point phases, sincospif, FP32 sums, FP64 energy/virial).
  4. Finite-difference checks of forces (dE/dx) and of the virial tensor (dE/dstrain).

Virial convention (GROMACS): Xi = -1/2 sum_pairs r_ij (x) F_ij = 1/2 dE/d(strain); P = 2/V (Ekin - Xi).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf, erfc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCH = ROOT / "benchmarks" / "sp2_surf762_pme"

# GROMACS units.h (2021+): EPSILON0_SI (CODATA 2018), E_CHARGE, AVOGADRO, NANO, KILO.
EPSILON0_SI = 8.8541878128e-12
E_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
EPSILON0 = (EPSILON0_SI * 1e-9 * 1e3) / (E_CHARGE * E_CHARGE * AVOGADRO)
ONE_4PI_EPS0 = 1.0 / (4.0 * math.pi * EPSILON0)
SQRT_PI = math.sqrt(math.pi)

# Bond functions that generate exclusions in grompp (bonds 1,2,3,4,5,7,8; constraints 1).
BOND_EXCL_FUNCTS = {1, 2, 3, 4, 5, 7, 8}
CONSTR_EXCL_FUNCTS = {1}


# ----------------------------------------------------------------------------------------------
# Input parsing (topology, coordinates, mdp)
# ----------------------------------------------------------------------------------------------
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def preprocess(path: Path, defines: dict, base: Path):
    """Yield active, comment-stripped lines with GROMACS-cpp #include/#define/#ifdef handling."""
    stack: list[bool] = []
    with path.open() as fh:
        for raw in fh:
            line = raw.split(";", 1)[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                tok = line.split()
                d = tok[0]
                if d == "#ifdef":
                    stack.append(tok[1] in defines)
                elif d == "#ifndef":
                    stack.append(tok[1] not in defines)
                elif d == "#else":
                    stack[-1] = not stack[-1]
                elif d == "#endif":
                    stack.pop()
                elif not all(stack):
                    continue
                elif d == "#define":
                    defines[tok[1]] = " ".join(tok[2:])
                elif d == "#undef":
                    defines.pop(tok[1], None)
                elif d == "#include":
                    inc = line.split(None, 1)[1].strip().strip('"<>')
                    for cand in (path.parent / inc, base / inc):
                        if cand.is_file():
                            yield from preprocess(cand, defines, base)
                            break
                    else:
                        raise FileNotFoundError(f"#include {inc} from {path}")
                else:
                    raise ValueError(f"unsupported directive {d} in {path}")
                continue
            if all(stack):
                yield line


def parse_topology(top: Path) -> dict:
    """Return global per-atom charges, names, molecule ids and the charged-pair exclusions."""
    atomtype_q: dict[str, float] = {}
    atomtype_m: dict[str, float] = {}
    mols: dict[str, dict] = {}
    order: list[tuple[str, int]] = []
    section, cur = None, None
    for line in preprocess(top, {}, top.parent):
        if line.startswith("["):
            section = line.strip("[] \t").lower()
            continue
        tok = line.split()
        if section == "atomtypes":
            for k, t in enumerate(tok):  # charge is the token before the particle type
                if t in ("A", "D", "S", "V") and k >= 2:
                    atomtype_q[tok[0]] = float(tok[k - 1])
                    atomtype_m[tok[0]] = float(tok[k - 2])
                    break
        elif section == "moleculetype":
            cur = {"name": tok[0], "nrexcl": int(tok[1]), "atoms": [], "edges": [], "excl": []}
            mols[tok[0]] = cur
        elif cur is None or section is None:
            if section == "molecules":
                order.append((tok[0], int(tok[1])))
            continue
        elif section == "atoms":
            q = float(tok[6]) if len(tok) > 6 else atomtype_q[tok[1]]
            mass = float(tok[7]) if len(tok) > 7 else atomtype_m.get(tok[1], float("nan"))
            cur["atoms"].append((int(tok[0]), tok[1], tok[3], tok[4], q, mass))
        elif section == "bonds":
            if int(tok[2]) in BOND_EXCL_FUNCTS:
                cur["edges"].append((int(tok[0]) - 1, int(tok[1]) - 1))
        elif section == "constraints":
            if int(tok[2]) in CONSTR_EXCL_FUNCTS:
                cur["edges"].append((int(tok[0]) - 1, int(tok[1]) - 1))
        elif section == "settles":
            raise NotImplementedError("settles (atomistic water) not supported by this oracle")
        elif section == "exclusions":
            i = int(tok[0]) - 1
            cur["excl"].extend((i, int(j) - 1) for j in tok[1:])
        elif section == "molecules":
            order.append((tok[0], int(tok[1])))
    q_all, names, resn, molid, excl_pairs, types, masses, molname = [], [], [], [], [], [], [], []
    offset, mcount = 0, 0
    for name, count in order:
        mt = mols[name]
        n = len(mt["atoms"])
        if [a[0] for a in mt["atoms"]] != list(range(1, n + 1)):
            raise ValueError(f"non-sequential atom ids in {name}")
        qloc = np.array([a[4] for a in mt["atoms"]])
        # charged exclusions within the molecule type (graph distance <= nrexcl, plus [exclusions])
        adj = [[] for _ in range(n)]
        for i, j in mt["edges"]:
            adj[i].append(j)
            adj[j].append(i)
        loc = set()
        charged = [i for i in range(n) if qloc[i] != 0.0]
        for i in charged:
            dist = {i: 0}
            frontier = [i]
            for d in range(1, mt["nrexcl"] + 1):
                nxt = []
                for a in frontier:
                    for b in adj[a]:
                        if b not in dist:
                            dist[b] = d
                            nxt.append(b)
                frontier = nxt
            loc.update((min(i, j), max(i, j)) for j in dist if j != i and qloc[j] != 0.0)
        loc.update((min(i, j), max(i, j)) for i, j in mt["excl"] if i != j and qloc[i] != 0.0 and qloc[j] != 0.0)
        for c in range(count):
            q_all.append(qloc)
            names.extend(a[3] for a in mt["atoms"])
            resn.extend(a[2] for a in mt["atoms"])
            types.extend(a[1] for a in mt["atoms"])
            masses.extend(a[5] for a in mt["atoms"])
            molname.extend([name] * n)
            molid.extend([mcount] * n)
            excl_pairs.extend((offset + i, offset + j) for i, j in sorted(loc))
            offset += n
            mcount += 1
    return {"q": np.concatenate(q_all), "names": names, "resnames": resn, "molid": np.array(molid),
            "excl_orig": np.array(excl_pairs, dtype=np.int64).reshape(-1, 2), "moltypes": order,
            "types": types, "masses": np.array(masses, dtype=np.float64), "molname": molname,
            "mol_natoms": {k: len(v["atoms"]) for k, v in mols.items()}}


def read_gro(path: Path):
    """Positions/box exactly as GROMACS stores them (float32 from the text), returned as float64."""
    with path.open() as fh:
        fh.readline()
        n = int(fh.readline())
        lines = [fh.readline() for _ in range(n)]
        boxv = [float(t) for t in fh.readline().split()]
    names = [ln[10:15].strip() for ln in lines]
    x = np.array([[float(ln[20:28]), float(ln[28:36]), float(ln[36:44])] for ln in lines], dtype=np.float32)
    H = np.zeros((3, 3), dtype=np.float32)  # rows = box vectors (GROMACS matrix layout)
    H[0, 0], H[1, 1], H[2, 2] = boxv[0], boxv[1], boxv[2]
    if len(boxv) == 9:
        H[0, 1], H[0, 2], H[1, 0], H[1, 2], H[2, 0], H[2, 1] = boxv[3:9]
    return x.astype(np.float64), H.astype(np.float64), names


def read_mdp(path: Path) -> dict:
    out = {}
    for raw in path.read_text().splitlines():
        line = raw.split(";", 1)[0]
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def calc_ewaldcoeff_q_float(rc: float, rtol: float) -> float:
    """Emulate GROMACS calc_ewaldcoeff_q() in `real` (float32) precision (ewald_utils.cpp)."""
    f = np.float32
    rc32, rtol32, beta = f(rc), f(rtol), f(5.0)
    i = 0
    while True:
        i += 1
        beta = f(beta * f(2.0))
        if not f(erfc(np.float64(f(beta * rc32)))) > rtol32:
            break
    low, high = f(0.0), beta
    for _ in range(i + 60):
        beta = f((low + high) / f(2.0))
        if f(erfc(np.float64(f(beta * rc32)))) > rtol32:
            low = beta
        else:
            high = beta
    return float(beta)


# ----------------------------------------------------------------------------------------------
# Exact Ewald pieces (FP64). x: (M,3) nm, H: rows = box vectors, q: (M,)
# ----------------------------------------------------------------------------------------------
class Sys:
    def __init__(self, x, H, q, excl, ke):
        self.x, self.H, self.q, self.excl, self.ke = x, H, q, excl, ke
        self.Hinv = np.linalg.inv(H)
        self.V = abs(np.linalg.det(H))
        self.M = len(q)
        iu, ju = np.triu_indices(self.M, 1)
        self.iu, self.ju = iu, ju
        ds = (x @ self.Hinv)[ju] - (x @ self.Hinv)[iu]
        ds -= np.round(ds)
        self.dr = ds @ H  # minimum image r_j - r_i (exact for rectangular boxes)
        self.r = np.sqrt(np.einsum("ij,ij->i", self.dr, self.dr))
        self.qq = q[iu] * q[ju]
        if len(excl):
            key = excl[:, 0] * self.M + excl[:, 1]
            pair_key = iu * self.M + ju
            self.is_excl = np.isin(pair_key, key)
        else:
            self.is_excl = np.zeros(len(iu), dtype=bool)

    def strained(self, eps):
        """Return a copy under homogeneous strain x' = x (I+eps), H' = H (I+eps) (row vectors)."""
        A = np.eye(3) + eps
        return Sys(self.x @ A, self.H @ A, self.q, self.excl, self.ke)

    def moved(self, i, d, h):
        x = self.x.copy()
        x[i, d] += h
        return Sys(x, self.H, self.q, self.excl, self.ke)

    # radial pair helper: given mask, energy per pair u and g = -u'(r)/r
    def _pair_sum(self, mask, u, g, want_f=True):
        E = float(np.sum(u))
        F = np.zeros((self.M, 3))
        vir = np.zeros((3, 3))
        if want_f:
            dr = self.dr[mask]
            fij = g[:, None] * dr  # force on j (= -force on i)
            np.add.at(F, self.ju[mask], fij)
            np.add.at(F, self.iu[mask], -fij)
            vir = -0.5 * np.einsum("p,pa,pb->ab", g, dr, dr)
        return E, F, vir

    def real_space(self, alpha, rc, shift=0.0, include_excl=False, want_f=True):
        """sum_{pairs, r<rc} ke qq (erfc(a r)/r - shift); excluded pairs skipped unless include_excl."""
        m = self.r < rc
        if not include_excl:
            m &= ~self.is_excl
        r, qq = self.r[m], self.ke * self.qq[m]
        ar = alpha * r
        ec = erfc(ar)
        u = qq * (ec / r - shift)
        g = qq * (ec / r**3 + (2 * alpha / SQRT_PI) * np.exp(-ar * ar) / r**2)
        return self._pair_sum(m, u, g, want_f)

    def excl_erf(self, alpha, rc=np.inf, want_f=True):
        """Exclusion correction -sum_{excl pairs, r<rc} ke qq erf(a r)/r."""
        m = self.is_excl & (self.r < rc)
        r, qq = self.r[m], self.ke * self.qq[m]
        if len(r) == 0:
            return 0.0, np.zeros((self.M, 3)), np.zeros((3, 3))
        ar = alpha * r
        u = -qq * erf(ar) / r
        g = qq * ((2 * alpha / SQRT_PI) * np.exp(-ar * ar) / r**2 - erf(ar) / r**3)
        return self._pair_sum(m, u, g, want_f)

    def self_energy(self, alpha):
        return -self.ke * alpha / SQRT_PI * float(np.sum(self.q**2))

    def net_charge(self, alpha):
        Q = float(np.sum(self.q))
        E = -self.ke * math.pi * Q * Q / (2.0 * self.V * alpha * alpha)
        return E, -0.5 * E * np.eye(3)

    # ---- reciprocal direct sum over a fixed half-space n-set ----
    def kset(self, mmax, box_for_set=None):
        """Half-space integer vectors with |m| <= mmax for the (setup) box; fixed thereafter."""
        H = self.H if box_for_set is None else box_for_set
        Hinv = np.linalg.inv(H)
        nb = [int(math.floor(mmax * np.linalg.norm(H[a]))) + 1 for a in range(3)]
        g = np.stack(np.meshgrid(*[np.arange(-b, b + 1) for b in nb], indexing="ij"), -1).reshape(-1, 3)
        half = (g[:, 0] > 0) | ((g[:, 0] == 0) & (g[:, 1] > 0)) | ((g[:, 0] == 0) & (g[:, 1] == 0) & (g[:, 2] > 0))
        g = g[half]
        m = g @ Hinv.T
        m2 = np.einsum("ij,ij->i", m, m)
        keep = m2 <= mmax * mmax
        g, m2 = g[keep], m2[keep]
        return g[np.argsort(m2, kind="stable")]

    def recip(self, alpha, nset, want_f=True, checkpoints=None, chunk=1536, dtype_emul=None):
        """E = ke/(pi V) sum_half G|S|^2, G = exp(-pi^2 m^2/a^2)/m^2; F, Xi analytic.

        checkpoints: optional sorted list of k-counts at which cumulative (E, F, Xi) are recorded.
        """
        s = self.x @ self.Hinv
        m_all = nset @ self.Hinv.T
        m2_all = np.einsum("ij,ij->i", m_all, m_all)
        Gk = np.exp(-(math.pi**2) * m2_all / alpha**2) / m2_all
        pref = self.ke / (math.pi * self.V)
        nb = np.abs(nset).max(axis=0)
        tabs = [np.exp(2j * math.pi * np.outer(np.arange(-nb[a], nb[a] + 1), s[:, a])) for a in range(3)]
        E, F, vir = 0.0, np.zeros((self.M, 3)), np.zeros((3, 3))
        rec = []
        cps = sorted(set(int(c) for c in (checkpoints or []) if 0 < c <= len(nset)))
        bounds = sorted(set(cps) | set(range(0, len(nset), chunk)) | {len(nset)})
        for c0, c1 in zip(bounds[:-1], bounds[1:]):
            n = nset[c0:c1]
            ph = tabs[0][n[:, 0] + nb[0]] * tabs[1][n[:, 1] + nb[1]] * tabs[2][n[:, 2] + nb[2]]
            S = ph @ self.q
            S2 = (S.real**2 + S.imag**2)
            Ek = pref * Gk[c0:c1] * S2
            m, m2 = m_all[c0:c1], m2_all[c0:c1]
            E += float(Ek.sum())
            w = Ek * (1.0 / m2 + math.pi**2 / alpha**2)
            vir += -0.5 * Ek.sum() * np.eye(3) + np.einsum("k,ka,kb->ab", w, m, m)
            if want_f:
                im = S.real[:, None] * ph.imag - S.imag[:, None] * ph.real  # Im[S* e_j]
                F += (4.0 * self.ke / self.V) * self.q[:, None] * ((Gk[c0:c1, None] * m).T @ im).T
            if c1 in cps:
                rec.append((c1, E, F.copy(), vir.copy()))
        return E, F, vir, rec

    def total(self, alpha, rc, nset, want_f=True):
        Er, Fr, Vr = self.real_space(alpha, rc, include_excl=False, want_f=want_f)
        Ex, Fx, Vx = self.excl_erf(alpha, want_f=want_f)
        Ek, Fk, Vk, _ = self.recip(alpha, nset, want_f=want_f)
        Es = self.self_energy(alpha)
        En, Vn = self.net_charge(alpha)
        return {"E": Er + Ex + Ek + Es + En, "E_real": Er, "E_excl": Ex, "E_recip": Ek, "E_self": Es,
                "E_net": En, "F": Fr + Fx + Fk, "vir": Vr + Vx + Vk + Vn, "F_recip": Fk, "vir_recip": Vk}

    # ---- smooth PME emulation (GROMACS pme.cpp/pme_solve conventions) ----
    def spme(self, beta, grid, order):
        K = np.array(grid)
        s = (self.x @ self.Hinv) % 1.0
        u = s * K
        base = np.floor(u).astype(np.int64)
        w = u - base
        th, dth = bspline(w, order)  # (M,3,p)
        Q = np.zeros(K, dtype=np.float64)
        idx = [(base[:, a, None] - np.arange(order)[None, :]) % K[a] for a in range(3)]  # (M,p)
        wq = self.q[:, None, None, None] * th[:, 0, :, None, None] * th[:, 1, None, :, None] * th[:, 2, None, None, :]
        flat = ((idx[0][:, :, None, None] * K[1] + idx[1][:, None, :, None]) * K[2] + idx[2][:, None, None, :])
        np.add.at(Q.reshape(-1), flat.reshape(-1), wq.reshape(-1))
        Fq = np.fft.fftn(Q)
        n = [np.fft.fftfreq(K[a], 1.0 / K[a]) for a in range(3)]
        bmod = [bspline_moduli(K[a], order) for a in range(3)]
        Hit = self.Hinv.T
        # m = Hinv @ n for each grid frequency; build the |m|^2 and components lazily per x-plane
        E, vir = 0.0, np.zeros((3, 3))
        W = np.zeros(K, dtype=np.float64)
        ny, nz = np.meshgrid(n[1], n[2], indexing="ij")
        for ix in range(K[0]):
            nvec = np.stack([np.full_like(ny, n[0][ix]), ny, nz], -1)
            m = nvec @ Hit
            m2 = np.einsum("...a,...a->...", m, m)
            with np.errstate(divide="ignore", invalid="ignore"):
                Wp = np.exp(-(math.pi**2) * m2 / beta**2) / (m2 * bmod[0][ix] * bmod[1][:, None] * bmod[2][None, :])
            if ix == 0:
                Wp[0, 0] = 0.0
            W[ix] = Wp
            Em = (self.ke / (2 * math.pi * self.V)) * Wp * (Fq[ix].real**2 + Fq[ix].imag**2)
            E += float(Em.sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                wv = np.where(m2 > 0, Em * (1.0 / m2 + math.pi**2 / beta**2), 0.0)
            vir += -0.5 * Em.sum() * np.eye(3) + np.einsum("yz,yza,yzb->ab", wv, m, m)
        phi = (self.ke / (math.pi * self.V)) * Q.size * np.fft.ifftn(W * Fq).real  # dE/dQ(k)
        # forces: F_i = -q_i sum_grid grad(theta) phi
        dudx = (K[None, :] * self.Hinv)  # du_a/dx_b = K_a Hinv[b,a] -> matrix [b,a]
        g = phi.reshape(-1)[flat.reshape(self.M, -1)].reshape(self.M, order, order, order)
        F = np.zeros((self.M, 3))
        tx, ty, tz = th[:, 0], th[:, 1], th[:, 2]
        dx, dy, dz = dth[:, 0], dth[:, 1], dth[:, 2]
        gx = np.einsum("ijkl,ij,ik,il->i", g, dx, ty, tz)
        gy = np.einsum("ijkl,ij,ik,il->i", g, tx, dy, tz)
        gz = np.einsum("ijkl,ij,ik,il->i", g, tx, ty, dz)
        du = np.stack([gx, gy, gz], -1)  # dE/du_a per unit q
        F = -self.q[:, None] * (du @ dudx.T)
        Echeck = 0.5 * float(np.sum(Q * phi))
        return {"E": E, "E_half_Q_phi": Echeck, "F": F, "vir": vir}


def bspline(w, p):
    """Cardinal B-spline weights M_p(w+j), j=0..p-1, and their w-derivatives, for fractional parts w.

    Grid point (base - j) receives weight M_p(w + j) (Essmann et al. 1995), base = floor(u).
    """
    w = np.asarray(w, dtype=np.float64)[..., None]
    j = np.arange(p)
    x = w + j
    M = np.where(j == 0, w, np.where(j == 1, 1.0 - w, 0.0))  # M_2(w + j)
    dM = None
    for n in range(3, p + 1):
        Ms = np.concatenate([np.zeros_like(M[..., :1]), M[..., :-1]], axis=-1)  # M_{n-1}(w + j - 1)
        if n == p:
            dM = M - Ms  # M_p'(x) = M_{p-1}(x) - M_{p-1}(x - 1)
        M = (x * M + (n - x) * Ms) / (n - 1)
    return M, dM


def bspline_moduli(K: int, p: int) -> np.ndarray:
    """|sum_{k=0}^{p-2} M_p(k+1) exp(2 pi i m k / K)|^2 (GROMACS make_bspline_moduli/make_dft_mod)."""
    Mint = np.array([cardinal_bspline(k + 1.0, p) for k in range(p - 1)])
    m = np.arange(K)
    arg = 2 * math.pi * np.outer(m, np.arange(p - 1)) / K
    sc = (Mint[None, :] * np.cos(arg)).sum(1)
    ss = (Mint[None, :] * np.sin(arg)).sum(1)
    mod = sc * sc + ss * ss
    for i in range(K):
        if mod[i] < 1e-7:
            mod[i] = 0.5 * (mod[(i - 1) % K] + mod[(i + 1) % K])
    return mod


def cardinal_bspline(x: float, p: int) -> float:
    if p == 2:
        return max(0.0, 1.0 - abs(x - 1.0))
    return (x * cardinal_bspline(x, p - 1) + (p - x) * cardinal_bspline(x - 1.0, p - 1)) / (p - 1)


# ----------------------------------------------------------------------------------------------
# Float32 emulation of the planned CUDA reciprocal kernel (opus_ewald_recip.cuh)
# ----------------------------------------------------------------------------------------------
def coord_to_u32(s):
    s = s - np.floor(s)
    s = np.where(s >= 1.0, s - 1.0, s)
    return (s * 4294967296.0).astype(np.uint64).astype(np.uint32)


def emulate_f32_recip(sysm: Sys, alpha, nset):
    """FP32 arithmetic as in the kernel: exact integer phase n*u (mod 2^32), float sincospi,
    FP32 products/sums for S(k) and forces, FP64 energy/virial accumulation."""
    s = sysm.x @ sysm.Hinv
    u = coord_to_u32(s)  # (M,3)
    q32 = sysm.q.astype(np.float32)
    L = np.diag(sysm.H)
    if np.count_nonzero(sysm.H - np.diag(L)):
        raise ValueError("f32 emulation implemented for rectangular boxes")
    m = (nset / L[None, :])
    m2 = np.einsum("ij,ij->i", m, m)
    G = (np.exp(-(math.pi**2) * m2 / alpha**2) / m2)
    nb = np.abs(nset).max(axis=0)

    def table(a):
        nn = np.arange(0, nb[a] + 1, dtype=np.uint64)
        ph = ((nn[:, None] * u[None, :, a].astype(np.uint64)) & 0xFFFFFFFF).astype(np.uint32).view(np.int32)
        t = ph.astype(np.float32) * np.float32(2.0**-31)  # in [-1,1): angle = pi t
        c = np.cos(math.pi * t.astype(np.float64)).astype(np.float32)  # ~ correctly rounded sincospif
        sn = np.sin(math.pi * t.astype(np.float64)).astype(np.float32)
        return c, sn

    tabs = [table(a) for a in range(3)]

    def ph_of(a, n):
        c, sn = tabs[a]
        idx = np.abs(n)
        sign = np.where(n < 0, np.float32(-1), np.float32(1))
        return c[idx], sn[idx] * sign[:, None]

    E = 0.0
    vir = np.zeros((3, 3))
    F = np.zeros((sysm.M, 3), dtype=np.float32)
    pref = sysm.ke / (math.pi * sysm.V)
    fpref = np.float32(4.0 * sysm.ke / sysm.V)
    for c0 in range(0, len(nset), 1024):
        n = nset[c0:c0 + 1024]
        cx, sx = ph_of(0, n[:, 0])
        cy, sy = ph_of(1, n[:, 1])
        cz, sz = ph_of(2, n[:, 2])
        # (x*y) then *z in FP32, then *q
        cxy = cx * cy - sx * sy
        sxy = cx * sy + sx * cy
        ce = cxy * cz - sxy * sz
        se = cxy * sz + sxy * cz
        Sr = (ce * q32[None, :]).sum(axis=1, dtype=np.float32)
        Si = (se * q32[None, :]).sum(axis=1, dtype=np.float32)
        S2 = Sr.astype(np.float64) ** 2 + Si.astype(np.float64) ** 2
        Ek = pref * G[c0:c0 + 1024] * S2
        E += float(Ek.sum())
        mm, mm2 = m[c0:c0 + 1024], m2[c0:c0 + 1024]
        w = Ek * (1.0 / mm2 + math.pi**2 / alpha**2)
        vir += -0.5 * Ek.sum() * np.eye(3) + np.einsum("k,ka,kb->ab", w, mm, mm)
        Wk = (G[c0:c0 + 1024, None] * mm).astype(np.float32)  # per-k weights (kernel: computed in FP32 from box)
        im = Sr[:, None] * se - Si[:, None] * ce  # FP32
        F += (Wk.T @ im).T.astype(np.float32)
    F = (fpref * q32[:, None] * F).astype(np.float64)
    return E, F, vir


# ----------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------
def err_stats(F, Fref):
    d = F - Fref
    rms_ref = math.sqrt(float(np.mean(np.sum(Fref**2, 1))))
    return {"rel_rms": math.sqrt(float(np.mean(np.sum(d**2, 1)))) / rms_ref,
            "rel_max": float(np.sqrt(np.sum(d**2, 1)).max()) / rms_ref,
            "abs_rms": math.sqrt(float(np.mean(np.sum(d**2, 1)))), "ref_rms": rms_ref}


def vir6(V):
    return [V[0, 0], V[1, 1], V[2, 2], 0.5 * (V[0, 1] + V[1, 0]), 0.5 * (V[0, 2] + V[2, 0]), 0.5 * (V[1, 2] + V[2, 1])]


def read_stock_xvg(path: Path) -> dict:
    legends, vals = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("@") and " legend " in line and line.split()[1].startswith("s"):
            legends[int(line.split()[1][1:])] = line.split('"')[1]
        elif line and line[0] not in "#@":
            vals = [float(t) for t in line.split()]
            break
    return {legends[i]: vals[i + 1] for i in legends} if vals else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--gro", default="prod.gro")
    ap.add_argument("--top", default="system.top")
    ap.add_argument("--mdp", default="prod.mdp")
    ap.add_argument("--eps", type=float, default=1e-6, help="target relative accuracy of the re-split engine")
    ap.add_argument("--rc-frac", type=float, default=0.45, help="rcElec = rc_frac * L_min(setup)")
    ap.add_argument("--box-margin", type=float, default=0.03, help="k-set must hold eps for L*(1+margin)")
    ap.add_argument("--stock-xvg", nargs="*", default=[], help="stock step-0 energy.xvg files to compare")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "opus_sysC_ewald_ref.json")
    ap.add_argument("--quick", action="store_true", help="skip SPME, scans and FD (smoke test)")
    ap.add_argument("--charges-tsv", type=Path, default=ROOT / "results" / "astra_sysC" / "reference" / "charges.tsv",
                    help="optional TPR-exported charged atoms (id q x y z ...) for an identity cross-check")
    ap.add_argument("--force-dir", type=Path, default=ROOT / "results" / "opus_sysC",
                    help="per-charge oracle forces (TSV + N*3 little-endian float64)")
    ap.add_argument("--ke-double", action="store_true", help="use double ONE_4PI_EPS0/eps_r instead of the float32 epsfac GROMACS stores")
    args = ap.parse_args()
    t0 = time.time()
    bench = args.bench
    top = parse_topology(bench / args.top)
    x_all, H, gro_names = read_gro(bench / args.gro)
    mdp = read_mdp(bench / args.mdp)
    N = len(x_all)
    if len(top["q"]) != N:
        raise SystemExit(f"topology has {len(top['q'])} atoms, gro has {N}")
    name_mismatch = int(sum(a != b for a, b in zip(top["names"], gro_names)))
    qall = top["q"]
    charged = np.flatnonzero(qall != 0.0)
    q = qall[charged]
    Qnet = float(qall.sum())
    eps_r = float(mdp.get("epsilon-r", "1"))
    ke = ONE_4PI_EPS0 / eps_r if args.ke_double else float(np.float32(ONE_4PI_EPS0 / eps_r))
    rc_stock = float(np.float32(float(mdp["rcoulomb"])))  # interaction_const stores real (float)
    rtol = float(mdp.get("ewald-rtol", "1e-5"))
    order = int(mdp.get("pme-order", "4"))
    beta32 = calc_ewaldcoeff_q_float(rc_stock, rtol)
    tpr_check = None
    if args.charges_tsv and args.charges_tsv.is_file():
        rows = [ln.split("\t") for ln in args.charges_tsv.read_text().splitlines()[1:] if ln.strip()]
        ids = np.array([int(r[0]) for r in rows])
        tq = np.array([float(r[1]) for r in rows])
        tx = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in rows])
        same_ids = bool(np.array_equal(ids, np.flatnonzero(top["q"] != 0.0)))
        tpr_check = {"file": str(args.charges_tsv), "sha256": sha256(args.charges_tsv), "same_ids": same_ids,
                     "max_abs_dq": float(np.abs(tq - top["q"][ids]).max()) if same_ids else None,
                     "max_abs_dx_nm": float(np.abs(tx - x_all[ids]).max()) if same_ids else None}
        print(f"[oracle] TPR charges.tsv cross-check: {tpr_check}", flush=True)
    shift_stock = math.erfc(beta32 * rc_stock) / rc_stock if mdp.get("coulomb-modifier", "Potential-shift").lower().startswith("potential-shift") else 0.0
    # grid as grompp computes it for fourierspacing (calcFftGrid picks the smallest "nice" size >= L/spacing)
    excl_c = []
    pos = {int(a): k for k, a in enumerate(charged)}
    for a, b in top["excl_orig"]:
        excl_c.append((pos[a], pos[b]))
    excl_c = np.array(sorted(excl_c), dtype=np.int64).reshape(-1, 2)
    xs = x_all[charged]
    S0 = Sys(xs, H, q, excl_c, ke)
    L = np.diag(H)
    out: dict = {
        "tool": "src/opus_ewald_ref.py", "schema": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "inputs": {"gro": str(bench / args.gro), "gro_sha256": sha256(bench / args.gro),
                   "top": str(bench / args.top), "top_sha256": sha256(bench / args.top),
                   "mdp_sha256": sha256(bench / args.mdp), "N": N, "M": int(len(charged)),
                   "charged_fraction": len(charged) / N, "sum_q": Qnet, "sum_q2": float(np.sum(q * q)),
                   "charge_values": sorted({float(v) for v in q}), "n_charged_excl_pairs": int(len(excl_c)),
                   "gro_top_name_mismatches": name_mismatch, "box_rows_nm": H.tolist(), "volume_nm3": S0.V,
                   "positions": "GRO text -> float32 (as stored in the TPR) -> float64", "tpr_crosscheck": tpr_check},
        "conventions": {"ONE_4PI_EPS0": ONE_4PI_EPS0, "epsilon_r": eps_r, "ke": ke, "ke_double": ONE_4PI_EPS0 / eps_r,
                        "rc_stock": rc_stock, "ewald_rtol": rtol, "beta_stock_float32": beta32,
                        "beta_stock_1_over": 1.0 / beta32, "shift_stock": shift_stock, "pme_order": order,
                        "virial": "Xi = -1/2 sum r_ij (x) F_ij = 1/2 dE/dstrain; order xx,yy,zz,xy,xz,yz"},
        "charged_orig_index": charged.tolist(),
    }
    print(f"[oracle] N={N} M={len(charged)} sumq={Qnet:+.3e} sumq2={np.sum(q*q):.3f} excl={len(excl_c)} "
          f"box={L.tolist()} ke={ke:.12f} beta32={beta32!r} ({time.time()-t0:.1f}s)", flush=True)
    if abs(Qnet) > 1e-5:
        print(f"[oracle] WARNING net charge {Qnet}", flush=True)

    # ---- 1. exact reference at two independent splittings ----
    refs = []
    for a_t, frac in ((0.50, 0.4995), (0.56, 0.4995)):
        rc_t = frac * float(L.min())
        mmax_t = a_t * math.sqrt(math.log(1e18)) / math.pi
        ns = S0.kset(mmax_t)
        tt = time.time()
        R = S0.total(a_t, rc_t, ns)
        refs.append((a_t, rc_t, mmax_t, len(ns), R))
        print(f"[oracle] exact alpha={a_t} rc={rc_t:.3f} mmax={mmax_t:.3f} K_half={len(ns)} E={R['E']:.10f} "
              f"({time.time()-tt:.1f}s)", flush=True)
    R0, R1 = refs[0][4], refs[1][4]
    REF = R0
    conv = {"dE": R1["E"] - R0["E"], "dF": err_stats(R1["F"], R0["F"]),
            "dVir": (np.abs(R1["vir"] - R0["vir"]).max())}
    out["exact"] = {"settings": [{"alpha": a, "rc": rc, "mmax": mm, "K_half": k} for a, rc, mm, k, _ in refs],
                    "E_total": REF["E"], "components_at_alpha0": {k: REF[k] for k in ("E_real", "E_excl", "E_recip", "E_self", "E_net")},
                    "virial6": vir6(REF["vir"]), "virial_tensor": REF["vir"].tolist(),
                    "pressure_contrib_bar_trace": None, "convergence_between_splittings": {
                        "dE": conv["dE"], "dF_rel_rms": conv["dF"]["rel_rms"], "dF_rel_max": conv["dF"]["rel_max"],
                        "dVir_abs_max": conv["dVir"]},
                    "F_rms": conv["dF"]["ref_rms"]}
    print(f"[oracle] splitting invariance: dE={conv['dE']:.3e} dF_rel_rms={conv['dF']['rel_rms']:.3e} "
          f"dVir={conv['dVir']:.3e}", flush=True)
    out["force_files"] = {"exact": write_forces(args.force_dir, "exact", charged, q, REF["F"], N)}

    # ---- 2. stock conventions ----
    Esr_pair, Fsr_pair, Vsr_pair = S0.real_space(beta32, rc_stock, shift=0.0)
    m_in = (S0.r < rc_stock) & ~S0.is_excl
    E_shift = -ke * shift_stock * float(np.sum(S0.qq[m_in]))
    Eex_b, Fex_b, Vex_b = S0.excl_erf(beta32, rc=rc_stock)
    Eself_b = S0.self_energy(beta32)
    coul_sr = Esr_pair + E_shift + Eex_b + Eself_b
    # exact reciprocal part at beta via splitting invariance (a direct k-sum at beta needs |n| ~ 128):
    # recip(beta) = exact - real_full(beta) - excl_erf_full(beta) - self(beta) - net(beta)
    Erf_b, Frf_b, Vrf_b = S0.real_space(beta32, 0.4995 * float(L.min()), shift=0.0)
    Exf_b, Fxf_b, Vxf_b = S0.excl_erf(beta32)
    En_b, Vn_b = S0.net_charge(beta32)
    Erec_b_exact = (REF["E"] - Erf_b - Exf_b - Eself_b - En_b, REF["F"] - Frf_b - Fxf_b, REF["vir"] - Vrf_b - Vxf_b - Vn_b)
    stock = {"Coulomb_SR_pred": coul_sr, "SR_pair_unshifted": Esr_pair, "SR_shift_term": E_shift,
             "SR_excl_erf": Eex_b, "SR_self": Eself_b, "Coul_recip_exact_beta": Erec_b_exact[0] + En_b,
             "real_space_tail_beyond_rc": Erf_b - Esr_pair,
             "net_charge_term": En_b, "n_pairs_within_rc": int(m_in.sum()),
             "truncation_vs_exact": (coul_sr - E_shift + Erec_b_exact[0] + En_b) - REF["E"]}
    print(f"[oracle] stock-convention Coulomb (SR) = {coul_sr:.6f} (pair {Esr_pair:.6f} shift {E_shift:.6f} "
          f"excl {Eex_b:.6f} self {Eself_b:.6f}); exact recip(beta) = {Erec_b_exact[0]:.6f}", flush=True)
    if not args.quick:
        mesh = [int(v) for v in (mdp.get("fourier-nx"), mdp.get("fourier-ny"), mdp.get("fourier-nz"))] if mdp.get("fourier-nx") else None
        if mesh is None:  # grompp: smallest size with only factors 2,3,5,7 and >= L/spacing
            sp = float(mdp.get("fourierspacing", "0.12"))
            mesh = [nice_fft_size(math.ceil(float(np.linalg.norm(H[a])) / sp)) for a in range(3)]
        tt = time.time()
        P = S0.spme(beta32, mesh, order)
        print(f"[oracle] SPME {mesh} order {order}: E={P['E']:.6f} (1/2 Q.phi {P['E_half_Q_phi']:.6f}) "
              f"({time.time()-tt:.1f}s)", flush=True)
        F_stock = Fsr_pair + Fex_b + P["F"]
        V_stock = Vsr_pair + Vex_b + P["vir"] + Vn_b
        stock.update({"mesh": mesh, "Coul_recip_pred_spme": P["E"] + En_b,
                      "spme_minus_exact_recip": P["E"] - Erec_b_exact[0],
                      "Coul_total_pred": coul_sr + P["E"] + En_b,
                      "Coul_total_pred_minus_exact": coul_sr + P["E"] + En_b - REF["E"],
                      "force_err_vs_exact": err_stats(F_stock, REF["F"]),
                      "force_err_spme_only_vs_exact_recip": err_stats(P["F"], Erec_b_exact[1]),
                      "virial6_pred": vir6(V_stock), "virial6_err_vs_exact": vir6(V_stock - REF["vir"])})
        out["force_files"]["stock_emulated"] = write_forces(args.force_dir, "stock_emulated", charged, q, F_stock, N)
        print(f"[oracle] stock-emulated total Coulomb {coul_sr + P['E']:.6f} vs exact {REF['E']:.6f}: "
              f"dE={coul_sr + P['E'] - REF['E']:+.6f}; force rel_rms {stock['force_err_vs_exact']['rel_rms']:.3e} "
              f"rel_max {stock['force_err_vs_exact']['rel_max']:.3e}", flush=True)
    out["stock_convention"] = stock
    cmp = []
    for xp in args.stock_xvg:
        d = read_stock_xvg(Path(xp))
        if "Coulomb (SR)" in d:
            row = {"xvg": xp, "Coulomb (SR)": d["Coulomb (SR)"], "Coul. recip.": d.get("Coul. recip."),
                   "SR_minus_pred": d["Coulomb (SR)"] - coul_sr}
            if "Coul_recip_pred_spme" in stock:
                row["recip_minus_pred_spme"] = d["Coul. recip."] - stock["Coul_recip_pred_spme"]
                row["total_minus_exact"] = d["Coulomb (SR)"] + d["Coul. recip."] - REF["E"]
            cmp.append(row)
            print(f"[oracle] {xp}: SR {d['Coulomb (SR)']:.6f} (pred {coul_sr:.6f}, d={row['SR_minus_pred']:+.6f}) "
                  f"recip {d.get('Coul. recip.')} d={row.get('recip_minus_pred_spme')}", flush=True)
    out["stock_step0_comparison"] = cmp
    if args.quick:
        write(out, args.out, t0)
        return 0

    # ---- 3. re-split scan ----
    Lmin = float(L.min())
    rc_e = args.rc_frac * Lmin
    alphas = np.round(np.arange(0.28, 0.481, 0.02), 3)
    scan = []
    Fref, Eref, Vref = REF["F"], REF["E"], REF["vir"]
    for a in alphas:
        Er, Fr, Vr = S0.real_space(a, rc_e)
        Ex, Fx, Vx = S0.excl_erf(a)
        Es = S0.self_energy(a)
        En, Vn = S0.net_charge(a)
        mmax_big = a * math.sqrt(math.log(1e16)) / math.pi
        ns = S0.kset(mmax_big)
        mm = np.sqrt(np.einsum("ij,ij->i", ns @ S0.Hinv.T, ns @ S0.Hinv.T))
        cands = sorted({int(np.searchsorted(mm, c, side="right")) for c in np.linspace(0.45, 1.0, 23) * mmax_big})
        _, _, _, rec = S0.recip(a, ns, checkpoints=cands)
        rows = []
        for kc, Ek, Fk, Vk in rec:
            if kc == 0:
                continue
            Et = Er + Ex + Ek + Es + En
            fe = err_stats(Fr + Fx + Fk, Fref)
            ve = float(np.abs(Vr + Vx + Vk + Vn - Vref).max() / np.abs(Vref).max())
            rows.append({"K_half": kc, "mmax": float(mm[kc - 1]), "E_rel": abs(Et - Eref) / abs(Eref),
                         "F_rel_rms": fe["rel_rms"], "F_rel_max": fe["rel_max"], "Vir_rel_max": ve})
        realonly = err_stats(Fr + Fx + rec[-1][2], Fref)
        scan.append({"alpha": float(a), "rc_elec": rc_e, "erfc_alpha_rc": math.erfc(a * rc_e),
                     "real_trunc_F_rel_rms": realonly["rel_rms"], "rows": rows})
        print(f"[oracle] scan alpha={a:.2f} erfc(a rc)={math.erfc(a*rc_e):.2e} real-trunc F_rel_rms={realonly['rel_rms']:.2e}", flush=True)
    out["resplit_scan"] = {"rc_frac": args.rc_frac, "L_min": Lmin, "rc_elec": rc_e, "alphas": scan}

    # recommendation: smallest K_half meeting eps on all metrics with margin (box +margin keeps the n-set)
    best = None
    for sc in scan:
        ok = [r for r in sc["rows"] if max(r["E_rel"], r["F_rel_rms"], r["F_rel_max"] / 10.0, r["Vir_rel_max"]) <= args.eps]
        if not ok:
            continue
        r = min(ok, key=lambda z: z["K_half"])
        # margin: the k-sphere radius in n-space scales with L; require eps at L*(1+margin)
        mreq = r["mmax"] * (1.0 + args.box_margin)
        cost = len(q) ** 2 + 2 * len(q) * 0  # placeholder refined below
        cand = {"alpha": sc["alpha"], "mmax_eps": r["mmax"], "mmax_with_margin": mreq, "row": r}
        if best is None or S0.kset(mreq).shape[0] < best["K_half_margin"]:
            cand["K_half_margin"] = int(S0.kset(mreq).shape[0])
            best = cand
        del cost
    out["recommendation"] = best
    if best is None:
        print("[oracle] no alpha met eps", flush=True)
        write(out, args.out, t0)
        return 1
    a_opt, m_opt = best["alpha"], best["mmax_with_margin"]
    ns_opt = S0.kset(m_opt)
    T = S0.total(a_opt, rc_e, ns_opt)
    fe = err_stats(T["F"], Fref)
    best.update({"rc_elec": rc_e, "K_half": int(len(ns_opt)), "n_bound": np.abs(ns_opt).max(axis=0).tolist(),
                 "E_err": T["E"] - Eref, "F_err": fe, "vir6_err": vir6(T["vir"] - Vref),
                 "components": {k: T[k] for k in ("E_real", "E_excl", "E_recip", "E_self", "E_net")}})
    print(f"[oracle] RECOMMEND alpha={a_opt} rcElec={rc_e:.4f} mmax={m_opt:.4f} K_half={len(ns_opt)} "
          f"dE={T['E']-Eref:+.3e} F_rel_rms={fe['rel_rms']:.2e} F_rel_max={fe['rel_max']:.2e}", flush=True)
    # box-size margin check: scale x and H by (1 +/- margin) with the same n-set and (alpha, rc_e)
    margin_rows = []
    for sgn in (-1.0, 1.0):
        sc_ = 1.0 + sgn * args.box_margin
        Ss = Sys(S0.x * sc_, S0.H * sc_, q, excl_c, ke)
        Rs = Ss.total(refs[0][0], refs[0][1] * sc_, Ss.kset(refs[0][2]))
        if rc_e >= 0.5 * float(np.diag(Ss.H).min()):
            margin_rows.append({"scale": sc_, "rc_violation": True})
            continue
        Ts = Ss.total(a_opt, rc_e, ns_opt)
        fes = err_stats(Ts["F"], Rs["F"])
        margin_rows.append({"scale": sc_, "E_rel": abs(Ts["E"] - Rs["E"]) / abs(Rs["E"]), "F_rel_rms": fes["rel_rms"],
                            "F_rel_max": fes["rel_max"], "Vir_rel_max": float(np.abs(Ts["vir"] - Rs["vir"]).max() / np.abs(Rs["vir"]).max())})
    best["box_margin_checks"] = margin_rows
    print(f"[oracle] margin checks {margin_rows}", flush=True)
    # float32 emulation of the planned kernel at the recommended setting
    E32, F32, V32 = emulate_f32_recip(S0, a_opt, ns_opt)
    E64, F64, V64, _ = S0.recip(a_opt, ns_opt)
    best["f32_kernel_emulation"] = {"E_recip_rel": abs(E32 - E64) / abs(E64), "F_recip_err_vs_fp64": err_stats(F32, F64),
                                    "F_total_err_vs_exact": err_stats(T["F"] - F64 + F32, Fref),
                                    "vir6_abs_err": vir6(V32 - V64)}
    print(f"[oracle] f32 emulation: E_rel={abs(E32-E64)/abs(E64):.2e} F_recip rel_rms "
          f"{best['f32_kernel_emulation']['F_recip_err_vs_fp64']['rel_rms']:.2e}; total vs exact "
          f"{best['f32_kernel_emulation']['F_total_err_vs_exact']['rel_rms']:.2e}", flush=True)
    out["force_files"]["resplit_fp64"] = write_forces(args.force_dir, "resplit_fp64", charged, q, T["F"], N)
    out["force_files"]["resplit_f32emu"] = write_forces(args.force_dir, "resplit_f32emu", charged, q, T["F"] - F64 + F32, N)

    # ---- 4. finite-difference checks (alpha with negligible real-space truncation, fixed n-set) ----
    a_fd, rc_fd = 0.45, 0.4995 * Lmin
    ns_fd = S0.kset(a_fd * math.sqrt(math.log(1e14)) / math.pi)
    base = S0.total(a_fd, rc_fd, ns_fd)
    fd_f = []
    pick = list(np.argsort(-np.sum(base["F"] ** 2, 1))[:3]) + [0, len(q) // 2, len(q) - 1]
    h = 1e-5
    for i in pick:
        row = []
        for d in range(3):
            Ep = S0.moved(i, d, h).total(a_fd, rc_fd, ns_fd, want_f=False)["E"]
            Em = S0.moved(i, d, -h).total(a_fd, rc_fd, ns_fd, want_f=False)["E"]
            row.append(-(Ep - Em) / (2 * h))
        fd_f.append({"atom_compact": int(i), "atom_orig": int(charged[i]), "F_analytic": base["F"][i].tolist(),
                     "F_fd": row, "abs_err": float(np.abs(np.array(row) - base["F"][i]).max())})
    fd_v = {}
    hs = 1e-6
    for lab, (a_, b_) in (("xx", (0, 0)), ("yy", (1, 1)), ("zz", (2, 2)), ("xy", (0, 1)), ("xz", (0, 2)), ("yz", (1, 2))):
        e = np.zeros((3, 3))
        e[a_, b_] = e[b_, a_] = hs
        Ep = S0.strained(e).total(a_fd, rc_fd, ns_fd, want_f=False)["E"]
        Em = S0.strained(-e).total(a_fd, rc_fd, ns_fd, want_f=False)["E"]
        dEdh = (Ep - Em) / (2 * hs)
        fd_v[lab] = {"fd": dEdh / (2.0 if a_ == b_ else 4.0), "analytic": float(base["vir"][a_, b_])}
    out["finite_difference"] = {"alpha": a_fd, "rc": rc_fd, "K_half": int(len(ns_fd)), "h_x_nm": h, "h_strain": hs,
                                "forces": fd_f, "virial": fd_v}
    print(f"[oracle] FD forces max abs err {max(r['abs_err'] for r in fd_f):.3e}; virial "
          + ", ".join(f"{k}: fd {v['fd']:.6f} an {v['analytic']:.6f}" for k, v in fd_v.items()), flush=True)
    write(out, args.out, t0)
    return 0


def write_forces(force_dir: Path, tag: str, charged, q, F, N: int) -> dict:
    """Per-charge Coulomb forces: TSV (id q Fx Fy Fz, %.17g) and N*3 little-endian float64 (zeros for q=0)."""
    force_dir.mkdir(parents=True, exist_ok=True)
    tsv = force_dir / f"coul_forces_{tag}.tsv"
    with tsv.open("w") as fh:
        fh.write("id\tq\tFx\tFy\tFz\n")
        for i, a in enumerate(charged):
            fh.write(f"{int(a)}\t{q[i]:.17g}\t{F[i,0]:.17g}\t{F[i,1]:.17g}\t{F[i,2]:.17g}\n")
    full = np.zeros((N, 3), dtype="<f8")
    full[charged] = F
    f64 = force_dir / f"coul_forces_{tag}.f64"
    full.tofile(f64)
    return {"tsv": str(tsv), "tsv_sha256": sha256(tsv), "f64": str(f64), "f64_sha256": sha256(f64)}


def nice_fft_size(n: int) -> int:
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def write(out: dict, path: Path, t0: float) -> None:
    out["runtime_s"] = round(time.time() - t0, 2)

    def conv(o):
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        return o

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(conv(out), separators=(",", ":")))
    print(f"[oracle] wrote {path} ({path.stat().st_size} B, {out['runtime_s']} s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
