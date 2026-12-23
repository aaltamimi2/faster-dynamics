#!/usr/bin/env python3
"""LYRA's independent FP64 all-atom physics oracle for the gmx5x-AA track (Track A = exact stock Hamiltonian).

Owner: LYRA (gmx5x-triad:0.4), branch experimental/aa-gpu-kernel. Pure NumPy/SciPy on the CPU ($0).
No GROMACS code is used or linked. The functional forms below are the published GROMACS reference-manual
forms; every convention is exercised by `selftest` (finite differences, strain derivatives, exact Ewald,
the NaCl Madelung constant, an exact Newton SHAKE solve, analytic SETTLE, and a cross-check against OPUS's
frozen sparse-charge oracle, which is loaded read-only and sha-pinned).

Track A Hamiltonian (stock GROMACS, Verlet scheme, PME + force-switch LJ; parameters pinned by md.log):
  Coulomb (SR) = sum_{non-excl i<j, r<rc} f q_i q_j [erfc(b r)/r - erfc(b rc)/rc]   (potential-shift)
               + sum_{excl i<j, r<rc}      -f q_i q_j erf(b r)/r                      (Ewald exclusion correction)
               - f b/sqrt(pi) sum_i q_i^2                                             (Ewald self term)
  Coul. recip. = smooth PME (Essmann et al. 1995), cardinal B-splines of order p on the TPR grid K
               + net-charge (neutralising background) term -f pi Q^2 / (2 V b^2)      (0 when Q = 0)
  LJ (SR)      = sum_{non-excl i<j, r<rc} c12 Phi12(r) - c6 Phi6(r), force-switch rsw..rc, DispCorr no
  LJ-14, Coulomb-14 = c12/r^12 - c6/r^6 (gen-pairs: fudgeLJ x pair LJ) and fudgeQQ f q_i q_j / r
  Bond, Angle (harmonic); Proper Dih. (types 1/9); Improper Dih. (type 4 periodic, type 2 harmonic)
  Constraints: SETTLE (analytic Miyamoto-Kollman 1992; exact Newton SHAKE), LINCS (Hess 1997) with the
               GROMACS expansion order / iteration emulation, and the constraint virial.
Virial (GROMACS): Xi = -1/2 sum_pairs r_ij (x) F_ij = +1/2 dE/d(strain); P = 2/V (Ekin - Xi) * PRESFAC.
Units: nm, ps, amu, e, kJ/mol, kJ/mol/nm, K, bar.

Version 2.0 (AA-V2) changes no formula of 1.0. New: hydrogen mass repartitioning by stock's rule, and tests on the
meshes 48, 52, 54, 60, 64 and a mixed one (T15) and on the repartitioned masses (T16). The PME sum was always general in
the mesh and the order. The split PME kick (n_pme = 2) and runs of many steps are in aa_fp64_md.py.

Subcommands: selftest | eval | make-ref | compare | step0 | check-list   (see --help of each).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf, erfc
from scipy.spatial import cKDTree

ORACLE_VERSION = "aa_fp64_oracle/2.0"

# ---------------------------------------------------------------------------------------------------------------
# Physical constants: GROMACS units.h definitions (CODATA 2018 values).
# ---------------------------------------------------------------------------------------------------------------
EPSILON0_SI = 8.8541878128e-12
E_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
BOLTZMANN = 1.380649e-23
NANO, KILO = 1e-9, 1e3
EPSILON0 = (EPSILON0_SI * NANO * KILO) / (E_CHARGE * E_CHARGE * AVOGADRO)
ONE_4PI_EPS0 = 1.0 / (4.0 * math.pi * EPSILON0)
BOLTZ = BOLTZMANN * AVOGADRO / KILO  # kJ/mol/K
AMU = 1.66053906660e-27
PRESFAC = AMU / 1e-28  # GROMACS units.h c_presfac = 1/c_barMdunits = 16.605390666 bar per kJ/mol/nm^3
SQRT_PI = math.sqrt(math.pi)

# GROMACS energy-term names and NOVA's AaAccumulators slot order (src/aa_types.cuh, EnergySlot).
# type-4 periodic improper: stock 2026.4 names it "Per. Imp. Dih."; GROMACS 2021.5 (CHTC md.log) printed "Improper Dih."
GMX_TERMS = ["Bond", "Angle", "Proper Dih.", "Per. Imp. Dih.", "LJ-14", "Coulomb-14", "LJ (SR)", "Coulomb (SR)",
             "Coul. recip.", "Potential"]
NOVA_SLOTS = ["LJ_SR", "Coul_SR", "Coul_Excl", "PME_Recip", "LJ_14", "Coul_14", "Bond", "Angle", "Dih_Prop",
              "Dih_Imp", "Coul_Self", "Coul_Bg"]  # aa_types.cuh EnergySlot 0..11 (slot 10 -> Coulomb (SR), 11 -> recip)
TERMS = ["LJ_SR", "Coul_SR", "Coul_Excl", "Coul_Self", "PME_Recip", "Coul_Bg", "LJ_14", "Coul_14", "Bond", "Angle",
         "Dih_Prop", "Dih_Imp"]
VIR6 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]  # NOVA Virial6 order: xx yy zz xy xz yz


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Topology: a small cpp-like preprocessor and a GROMACS .top/.itp parser (subset used by GAFF2/AMBER/TIP3P).
# ---------------------------------------------------------------------------------------------------------------
class TopologyError(Exception):
    pass


def _preprocess(path: Path, defines: dict, include_dirs, depth=0):
    if depth > 30:
        raise TopologyError("include depth exceeded")
    out, stack = [], []
    for no, raw in enumerate(Path(path).read_text().splitlines(), 1):
        s = raw.strip()
        if s.startswith("#"):
            tok = s[1:].split()
            d = tok[0] if tok else ""
            if d in ("ifdef", "ifndef"):
                stack.append((tok[1] in defines) if d == "ifdef" else (tok[1] not in defines))
                continue
            if d == "else":
                stack[-1] = not stack[-1]
                continue
            if d == "endif":
                stack.pop()
                continue
            if not all(stack):
                continue
            if d == "define":
                defines[tok[1]] = " ".join(tok[2:])
            elif d == "undef":
                defines.pop(tok[1], None)
            elif d == "include":
                name = s.split(None, 1)[1].strip().strip('"<>')
                for c in [Path(path).parent / name] + [Path(p) / name for p in include_dirs]:
                    if c.is_file():
                        out += _preprocess(c, defines, include_dirs, depth + 1)
                        break
                else:
                    raise TopologyError(f"#include not found: {name}")
            else:
                raise TopologyError(f"unsupported directive: {s}")
            continue
        if not all(stack):
            continue
        t = raw.split(";", 1)[0].strip()
        if t:
            toks = [defines.get(w, w) if w in defines and defines.get(w) else w for w in t.split()]
            out.append((" ".join(toks), str(path), no))
    if stack:
        raise TopologyError(f"unbalanced #ifdef in {path}")
    return out


def parse_topology(top_path, include_dirs=(), defines=None) -> dict:
    lines = _preprocess(Path(top_path), dict(defines or {}), list(include_dirs))
    T = {"defaults": None, "atomtypes": {}, "pairtypes": {}, "nonbond_params": {}, "moltypes": {}, "molecules": [],
         "system": ""}
    sec, mt = None, None
    for text, fn, no in lines:
        m = re.match(r"^\[\s*([A-Za-z_]+)\s*\]$", text)
        if m:
            sec = m.group(1).lower()
            continue
        tok = text.split()
        try:
            if sec == "defaults":
                T["defaults"] = dict(nbfunc=int(tok[0]), comb=int(tok[1]),
                                     gen_pairs=(len(tok) > 2 and tok[2].lower().startswith("y")),
                                     fudgeLJ=float(tok[3]) if len(tok) > 3 else 1.0,
                                     fudgeQQ=float(tok[4]) if len(tok) > 4 else 1.0)
            elif sec == "atomtypes":
                if len(tok) < 6 or tok[-3] not in ("A", "S", "V", "D", "B"):
                    raise TopologyError("atomtypes format")
                T["atomtypes"][tok[0]] = dict(mass=float(tok[-5]), charge=float(tok[-4]), V=float(tok[-2]),
                                              W=float(tok[-1]), btype=tok[1] if len(tok) >= 7 else tok[0])
            elif sec == "pairtypes":
                T["pairtypes"][tuple(sorted(tok[:2]))] = (int(tok[2]), float(tok[3]), float(tok[4]))
            elif sec == "nonbond_params":
                T["nonbond_params"][tuple(sorted(tok[:2]))] = (int(tok[2]), float(tok[3]), float(tok[4]))
            elif sec == "moleculetype":
                mt = dict(name=tok[0], nrexcl=int(tok[1]), atoms=[], bonds=[], pairs=[], angles=[], dihedrals=[],
                          settles=[], exclusions=[], constraints=[])
                T["moltypes"][tok[0]] = mt
            elif sec == "atoms":
                a = dict(nr=int(tok[0]), type=tok[1], resnr=int(tok[2]), res=tok[3], name=tok[4],
                         charge=float(tok[6]) if len(tok) > 6 else None, mass=float(tok[7]) if len(tok) > 7 else None)
                if a["nr"] != len(mt["atoms"]) + 1:
                    raise TopologyError("non-sequential [atoms]")
                mt["atoms"].append(a)
            elif sec in ("bonds", "pairs", "angles", "dihedrals", "constraints"):
                n = {"bonds": 2, "pairs": 2, "angles": 3, "dihedrals": 4, "constraints": 2}[sec]
                mt[sec].append((tuple(int(t) - 1 for t in tok[:n]), int(tok[n]), [float(t) for t in tok[n + 1:]]))
            elif sec == "settles":
                mt["settles"].append((int(tok[0]) - 1, int(tok[1]), float(tok[2]), float(tok[3])))
            elif sec == "exclusions":
                mt["exclusions"].append([int(t) - 1 for t in tok])
            elif sec == "system":
                T["system"] += text
            elif sec == "molecules":
                T["molecules"].append((tok[0], int(tok[1])))
            else:
                raise TopologyError(f"unsupported section [{sec}]")
        except (ValueError, IndexError) as exc:
            raise TopologyError(f"{fn}:{no}: cannot parse '{text}' in [{sec}]: {exc}") from exc
    if T["defaults"] is None:
        raise TopologyError("no [defaults]")
    return T


def _lj_from_types(T, ta, tb):
    """Pair c6, c12 for atom types ta, tb from [nonbond_params] or the combination rule."""
    d = T["defaults"]
    key = tuple(sorted((ta, tb)))
    if key in T["nonbond_params"]:
        _, v, w = T["nonbond_params"][key]
        return (4 * w * v ** 6, 4 * w * v ** 12) if d["comb"] in (2, 3) else (v, w)
    A, B = T["atomtypes"][ta], T["atomtypes"][tb]
    if d["comb"] == 1:
        return math.sqrt(A["V"] * B["V"]), math.sqrt(A["W"] * B["W"])
    sig = 0.5 * (A["V"] + B["V"]) if d["comb"] == 2 else math.sqrt(A["V"] * B["V"])
    eps = math.sqrt(A["W"] * B["W"])
    return 4 * eps * sig ** 6, 4 * eps * sig ** 12


CHEMBOND_FUNCTS = {1, 2, 3, 4, 5, 6, 7, 8}  # bond functs that enter the exclusion graph (type 6/9 excepted)
CHEMBOND_FUNCTS.discard(6)


def build_system(T, constraints="h-bonds") -> dict:
    """Flatten [molecules] into global FP64 arrays and interaction lists (0-based global indices)."""
    d = T["defaults"]
    if d["nbfunc"] != 1:
        raise TopologyError("only LJ nbfunc 1 is supported")
    types = sorted(T["atomtypes"])
    tindex = {t: k for k, t in enumerate(types)}
    nt = len(types)
    c6m, c12m = np.zeros((nt, nt)), np.zeros((nt, nt))
    for a in range(nt):
        for b in range(nt):
            c6m[a, b], c12m[a, b] = _lj_from_types(T, types[a], types[b])
    S = dict(q=[], mass=[], tidx=[], names=[], resnames=[], molid=[], moltype=[], bonds=[], angles=[], dihs=[],
             pairs=[], cons=[], settles=[], excl=[], blocks=[])
    off, molcount = 0, 0
    for mname, count in T["molecules"]:
        mt = T["moltypes"][mname]
        na = len(mt["atoms"])
        q = np.array([a["charge"] if a["charge"] is not None else T["atomtypes"][a["type"]]["charge"]
                      for a in mt["atoms"]])
        m = np.array([a["mass"] if a["mass"] is not None else T["atomtypes"][a["type"]]["mass"] for a in mt["atoms"]])
        ti = np.array([tindex[a["type"]] for a in mt["atoms"]])
        names = [a["name"] for a in mt["atoms"]]
        # exclusion graph (nrexcl over chemical bonds + constraints type 1 + settle O-H)
        adj = {i: set() for i in range(na)}
        for (i, j), f, _ in mt["bonds"]:
            if f in CHEMBOND_FUNCTS:
                adj[i].add(j), adj[j].add(i)
        for (i, j), f, _ in mt["constraints"]:
            if f == 1:
                adj[i].add(j), adj[j].add(i)
        for o, f, doh, dhh in mt["settles"]:
            for h in (o + 1, o + 2):
                adj[o].add(h), adj[h].add(o)
        ex = set()
        for s0 in range(na):
            seen, frontier = {s0}, {s0}
            for _ in range(mt["nrexcl"]):
                frontier = {n for f0 in frontier for n in adj[f0]} - seen
                seen |= frontier
            ex |= {(min(s0, t), max(s0, t)) for t in seen if t != s0}
        for grp in mt["exclusions"]:
            ex |= {(min(grp[0], t), max(grp[0], t)) for t in grp[1:] if t != grp[0]}
        ex = np.array(sorted(ex), dtype=np.int64).reshape(-1, 2)
        # bonded terms (local)
        bonds, cons = [], []
        for (i, j), f, p in mt["bonds"]:
            if f != 1 or len(p) < 2:
                raise TopologyError(f"{mname}: bond funct {f} without explicit harmonic parameters is unsupported")
            is_h = names[i].upper().startswith("H") or names[j].upper().startswith("H")
            if constraints == "h-bonds" and is_h:
                cons.append((i, j, p[0]))
            else:
                bonds.append((i, j, p[0], p[1]))
        for (i, j), f, p in mt["constraints"]:
            cons.append((i, j, p[0]))
        angles = []
        for (i, j, k), f, p in mt["angles"]:
            if f != 1:
                raise TopologyError(f"{mname}: angle funct {f} unsupported")
            angles.append((i, j, k, math.radians(p[0]), p[1]))
        dihs = []
        for (i, j, k, l), f, p in mt["dihedrals"]:
            if f in (1, 4, 9):
                dihs.append((i, j, k, l, math.radians(p[0]), p[1], int(round(p[2])), 0 if f in (1, 9) else 1, f))
            elif f == 2:
                dihs.append((i, j, k, l, math.radians(p[0]), p[1], 0, 2, f))
            else:
                raise TopologyError(f"{mname}: dihedral funct {f} unsupported")
        pairs = []
        for (i, j), f, p in mt["pairs"]:
            if f != 1:
                raise TopologyError(f"{mname}: pair funct {f} unsupported")
            ta, tb = mt["atoms"][i]["type"], mt["atoms"][j]["type"]
            if p:
                c6, c12 = ((4 * p[1] * p[0] ** 6, 4 * p[1] * p[0] ** 12) if d["comb"] in (2, 3) else (p[0], p[1]))
            else:
                key = tuple(sorted((T["atomtypes"][ta]["btype"], T["atomtypes"][tb]["btype"])))
                if key in T["pairtypes"]:
                    _, v, w = T["pairtypes"][key]
                    c6, c12 = (4 * w * v ** 6, 4 * w * v ** 12) if d["comb"] in (2, 3) else (v, w)
                elif d["gen_pairs"]:
                    c6, c12 = _lj_from_types(T, ta, tb)
                    c6, c12 = d["fudgeLJ"] * c6, d["fudgeLJ"] * c12
                else:
                    raise TopologyError(f"{mname}: no pair parameters for {ta}-{tb}")
            pairs.append((i, j, c6, c12))
        settles = [(o, doh, dhh) for o, f, doh, dhh in mt["settles"]]
        offs = off + na * np.arange(count, dtype=np.int64)
        S["blocks"].append(dict(name=mname, count=count, natoms=na, start=off))
        S["q"].append(np.tile(q, count))
        S["mass"].append(np.tile(m, count))
        S["tidx"].append(np.tile(ti, count))
        S["names"] += names * count
        S["resnames"] += [mt["atoms"][k]["res"] for k in range(na)] * count
        S["molid"].append(np.repeat(np.arange(molcount, molcount + count), na))
        S["moltype"] += [mname] * (na * count)

        def tile(rows, nidx):
            if not rows:
                return None
            a = np.array(rows, dtype=np.float64)
            idx = a[:, :nidx].astype(np.int64)
            g = (idx[None, :, :] + offs[:, None, None]).reshape(-1, nidx)
            par = np.tile(a[:, nidx:], (count, 1))
            return g, par

        for key, rows, nidx in (("bonds", bonds, 2), ("angles", angles, 3), ("dihs", dihs, 4), ("pairs", pairs, 2),
                                ("cons", cons, 2), ("settles", settles, 1)):
            t = tile(rows, nidx)
            if t is not None:
                S[key].append(t)
        if len(ex):
            S["excl"].append((ex[None, :, :] + offs[:, None, None]).reshape(-1, 2))
        off += na * count
        molcount += count

    def cat(key, nidx, npar):
        if not S[key]:
            return np.zeros((0, nidx), np.int64), np.zeros((0, npar))
        return np.concatenate([g for g, _ in S[key]]), np.concatenate([p for _, p in S[key]])

    out = dict(natoms=off, q=np.concatenate(S["q"]), mass=np.concatenate(S["mass"]),
               tidx=np.concatenate(S["tidx"]).astype(np.int64), names=S["names"], resnames=S["resnames"],
               molid=np.concatenate(S["molid"]), moltype=S["moltype"], types=types, c6m=c6m, c12m=c12m,
               defaults=dict(d), blocks=S["blocks"])
    out["bonds"], out["bond_par"] = cat("bonds", 2, 2)
    out["angles"], out["angle_par"] = cat("angles", 3, 2)
    out["dihs"], out["dih_par"] = cat("dihs", 4, 5)
    out["pairs"], out["pair_par"] = cat("pairs", 2, 2)
    out["cons"], out["cons_par"] = cat("cons", 2, 1)
    out["settles"], out["settle_par"] = cat("settles", 1, 2)
    ex = np.concatenate(S["excl"]) if S["excl"] else np.zeros((0, 2), np.int64)
    out["excl"] = ex
    out["excl_keys"] = np.unique(ex[:, 0] * off + ex[:, 1])
    return out


def subset_system(S, keep) -> dict:
    """Sub-system with atoms `keep` (whole molecules); interactions fully inside the subset are kept."""
    keep = np.asarray(keep, dtype=np.int64)
    N = S["natoms"]
    newidx = -np.ones(N, np.int64)
    newidx[keep] = np.arange(len(keep))
    O = dict(S)
    O["natoms"] = len(keep)
    for k in ("q", "mass", "tidx", "molid"):
        O[k] = S[k][keep]
    O["names"] = [S["names"][i] for i in keep]
    O["resnames"] = [S["resnames"][i] for i in keep]
    O["moltype"] = [S["moltype"][i] for i in keep]
    for key, par in (("bonds", "bond_par"), ("angles", "angle_par"), ("dihs", "dih_par"), ("pairs", "pair_par"),
                     ("cons", "cons_par"), ("settles", "settle_par"), ("excl", None)):
        idx = S[key]
        if key == "settles":
            ok = np.all(newidx[np.concatenate([idx, idx + 1, idx + 2], 1)] >= 0, 1) if len(idx) else np.zeros(0, bool)
        else:
            ok = np.all(newidx[idx] >= 0, 1) if len(idx) else np.zeros(0, bool)
        O[key] = newidx[idx[ok]]
        if par:
            O[par] = S[par][ok]
    O["excl_keys"] = np.unique(O["excl"][:, 0] * O["natoms"] + O["excl"][:, 1])
    O["blocks"] = None
    return O


def repartition_masses(S, factor) -> dict:
    """Stock's mass-repartition-factor (grompp massrepartitioning.cpp): every atom lighter than m_min = factor x (lightest
    mass of the system) gets m_min, and its bond partner loses the difference. Water counts: its hydrogens hang on O.
    A light atom needs exactly one bond partner, and the partner must stay at or above m_min. Nothing else changes."""
    if factor < 1:
        raise TopologyError("mass-repartition-factor must be >= 1")
    m0 = S["mass"]
    if factor == 1:
        return S
    if m0.min() <= 0:
        raise TopologyError("massless particles are not supported")
    mmin = factor * float(m0.min())
    light = m0 < mmin * (1 - 1e-7)
    o = S["settles"][:, 0] if len(S["settles"]) else np.zeros(0, np.int64)
    b = np.concatenate([S["bonds"], S["cons"], np.stack([o, o + 1], 1), np.stack([o, o + 2], 1)]).astype(np.int64)
    n_partner = np.bincount(b.ravel(), minlength=S["natoms"])
    if (n_partner[light] != 1).any():
        raise TopologyError("a light atom does not have exactly one bond partner")
    m = m0.copy()
    for h, a in ((b[:, 0], b[:, 1]), (b[:, 1], b[:, 0])):
        k = light[h]
        np.subtract.at(m, a[k], mmin - m0[h[k]])
        m[h[k]] = mmin
    if (m < mmin * (1 - 1e-7)).any():
        raise TopologyError("a bond partner is too light for this factor")
    return dict(S, mass=m)


def ndof(S, comm_removal=True) -> int:
    return 3 * S["natoms"] - len(S["cons"]) - 3 * len(S["settles"]) - (3 if comm_removal else 0)


# ---------------------------------------------------------------------------------------------------------------
# Coordinate I/O: .gro, GROMACS .trr (XDR, single or double), raw little-endian .f32/.f64 dumps.
# ---------------------------------------------------------------------------------------------------------------
def read_gro(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1].split()[0])
    x = np.empty((n, 3))
    v = None
    first = lines[2]
    # fixed-width with variable precision: the first coordinate field starts at column 20
    dot1 = first.index(".", 20)
    dot2 = first.index(".", dot1 + 1)
    w = dot2 - dot1
    has_v = len(first.rstrip()) >= 20 + 6 * w
    if has_v:
        v = np.empty((n, 3))
    for k in range(n):
        s = lines[2 + k]
        x[k] = [float(s[20 + c * w:20 + (c + 1) * w]) for c in range(3)]
        if has_v:
            v[k] = [float(s[20 + (3 + c) * w:20 + (4 + c) * w]) for c in range(3)]
    bt = [float(t) for t in lines[2 + n].split()]
    H = np.diag(bt[:3])
    if len(bt) == 9:
        H[0, 1], H[0, 2], H[1, 0], H[1, 2], H[2, 0], H[2, 1] = bt[3], bt[4], bt[5], bt[6], bt[7], bt[8]
    names = [lines[2 + k][10:15].strip() for k in range(n)]
    return x, H, v, names


def write_gro(path, x32, H32, template_lines, title="aa_fp64_oracle G0 frame", prec=10):
    """Fixed-width .gro whose coordinates parse back (decimal -> nearest float32) to exactly x32 / H32.

    Residue/atom-name columns 0..15 are copied from template_lines (one per atom); atom numbers are renumbered.
    Returns the number of atoms whose float32 round trip failed (refuses to write if any fail)."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    x32 = np.asarray(x32, dtype=np.float32)
    w = prec + 5
    fmt = f"%{w}.{prec}f"
    rows = [title, f"{len(x32):5d}"]
    for k in range(len(x32)):
        rows.append(template_lines[k][:15] + f"{(k + 1) % 100000:5d}" + "".join(fmt % float(c) for c in x32[k]))
    Hd = np.asarray(H32, dtype=np.float32).astype(np.float64)
    bt = [Hd[0, 0], Hd[1, 1], Hd[2, 2]]
    if np.any(Hd[np.triu_indices(3, 1)] != 0) or np.any(Hd[np.tril_indices(3, -1)] != 0):
        bt += [Hd[0, 1], Hd[0, 2], Hd[1, 0], Hd[1, 2], Hd[2, 0], Hd[2, 1]]
    rows.append("".join(f"{b:{w}.{prec}f}" for b in bt))
    txt = "\n".join(rows) + "\n"
    # verify the round trip with the same fixed-width columns GROMACS uses
    back = np.array([[np.float32(r[20 + c * w:20 + (c + 1) * w]) for c in range(3)] for r in rows[2:2 + len(x32)]],
                    dtype=np.float32)
    bad = int(np.sum(np.any(back != x32, axis=1)))
    bback = np.array([np.float32(t) for t in rows[-1].split()], dtype=np.float32)
    if bad or np.any(bback[:3] != np.float32(bt[:3])):
        return bad if bad else -1
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(txt)
    os.replace(tmp, path)
    return 0


def read_trr(path):
    """All frames of a GROMACS .trr (XDR big-endian; float or double)."""
    data = Path(path).read_bytes()
    pos, frames = 0, []
    while pos < len(data):
        magic, slen, n = struct.unpack(">iii", data[pos:pos + 12])
        if magic != 1993:
            raise ValueError(f"not a trr frame at byte {pos}")
        pos += 12 + ((n + 3) // 4) * 4
        hdr = struct.unpack(">13i", data[pos:pos + 52])
        pos += 52
        ir, e, box, vir, pres, top, sym, xs, vs, fs, natoms, step, nre = hdr
        sz = (box // 9) if box else (xs // (3 * natoms) if xs else (vs // (3 * natoms) if vs else fs // (3 * natoms)))
        fmt = ">f" if sz == 4 else ">d"
        t, lam = struct.unpack(">" + ("ff" if sz == 4 else "dd"), data[pos:pos + 2 * sz])
        pos += 2 * sz + ir + e
        fr = dict(natoms=natoms, step=step, time=t, lam=lam, precision=sz)

        def take(nbytes, shape):
            nonlocal pos
            arr = np.frombuffer(data[pos:pos + nbytes], dtype=np.dtype(fmt)).astype(np.float64).reshape(shape)
            pos += nbytes
            return arr

        for key, nb, shape in (("box", box, (3, 3)), ("vir", vir, (3, 3)), ("pres", pres, (3, 3))):
            if nb:
                fr[key] = take(nb, shape)
        pos += top + sym
        for key, nb in (("x", xs), ("v", vs), ("f", fs)):
            if nb:
                fr[key] = take(nb, (natoms, 3))
        frames.append(fr)
    return frames


def write_trr(path, x, box, v=None, f=None, step=0, t=0.0):
    """Single-frame single-precision .trr (the canonical G0 input: float32 coordinates, as an engine stores them)."""
    n = len(x)
    head = struct.pack(">iii12s", 1993, 13, 12, b"GMX_trn_file")
    sizes = [0, 0, 36, 0, 0, 0, 0, 12 * n, 12 * n if v is not None else 0, 12 * n if f is not None else 0, n, step, 0]
    body = head + struct.pack(">13i", *sizes) + struct.pack(">ff", t, 0.0)
    body += np.asarray(box, dtype=">f4").tobytes()
    for arr in (x, v, f):
        if arr is not None:
            body += np.asarray(arr, dtype=">f4").tobytes()
    tmp = Path(str(path) + ".part")
    tmp.write_bytes(body)
    os.replace(tmp, path)


def write_raw(path, arr, dtype):
    tmp = Path(str(path) + ".part")
    np.ascontiguousarray(arr, dtype=dtype).tofile(tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# Run parameters: Ewald coefficient (FP64 root and GROMACS float bisection), force-switch constants, PME grid.
# ---------------------------------------------------------------------------------------------------------------
def ewald_beta_fp64(rc, rtol):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if erfc(mid * rc) > rtol:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def ewald_beta_gmx_float(rc, rtol):
    """GROMACS calc_ewaldcoeff_q() executed in `real` = float32 (mixed precision); returns the last midpoint."""
    f = np.float32
    rc32, rtol32, beta, i = f(rc), f(rtol), f(5.0), 0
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


def force_switch_consts(p, rsw, rc):
    """GROMACS manual force-switch for r^-p: F/p... written here as A, B, C with
    F_p(r) = p r^-(p+1) + A s^2 + B s^3 (s = r - rsw), Phi_p(r) = r^-p - A/3 s^3 - B/4 s^4 - C."""
    d = rc - rsw
    A = -p * ((p + 4) * rc - (p + 1) * rsw) / (rc ** (p + 2) * d * d)
    B = p * ((p + 3) * rc - (p + 1) * rsw) / (rc ** (p + 2) * d ** 3)
    C = rc ** (-p) - A / 3 * d ** 3 - B / 4 * d ** 4
    return A, B, C


GRID_INIT = (6, 8, 10, 12, 14, 16, 20, 24, 25, 28, 32, 36, 40, 42, 44)  # upstream fft/calcgrid.cpp grid_init
GRID_BASE = (45, 48, 50, 52, 54, 56, 60, 64, 70, 72, 75, 80, 81, 84)        # upstream fft/calcgrid.cpp grid_base


def gmx_fft_grid(H, spacing=0.12, min_points=0):
    """Mirror of upstream calcFftGrid() (fft/calcgrid.cpp) in float32 'real' arithmetic.

    nmin = int(|box_d| / spacing + 0.999); grids above 44 must be a multiple of 4 (90 allowed, 140 not), so any
    5.76012 <= L < 6.24012 nm gives 52 (a 6.000 nm box gets 52; 50 is never chosen). The TPR fourier-nx/ny/nz stays authoritative."""
    f32 = np.float32
    out = []
    for d in range(3):
        bs = f32(np.sqrt(np.sum(np.asarray(H[d], dtype=f32) ** 2, dtype=f32)))
        nmin = max(int(f32(bs / f32(spacing)) + f32(0.999)), int(min_points))
        if GRID_INIT[-1] >= nmin:
            n = next(g for g in GRID_INIT if g >= nmin)
        else:
            fac2 = 1
            while fac2 * GRID_BASE[-1] < nmin:
                fac2 *= 2
            n = None
            for i in range(len(GRID_BASE) - 1, 0, -1):  # upstream do { ... i--; } while (i > 0): index 0 never tried
                att = fac2 * GRID_BASE[i]
                if ((att % 4 == 0 and att != 140) or att == 90) and att >= nmin:
                    n = att
        out.append(int(n))
    return out


def read_mdp(path) -> dict:
    out = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.split(";", 1)[0]
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def run_params(mdp: dict, beta_mode="gmx_float", grid=None, order=None) -> dict:
    rc = float(mdp.get("rcoulomb", 1.0))
    rv = float(mdp.get("rvdw", rc))
    if abs(rv - rc) > 1e-12:
        raise ValueError("rvdw != rcoulomb is not supported (stock Verlet AA uses rc == rvdw here)")
    rtol = float(mdp.get("ewald-rtol", 1e-5))
    beta = ewald_beta_gmx_float(rc, rtol) if beta_mode == "gmx_float" else ewald_beta_fp64(rc, rtol)
    mod = mdp.get("vdw-modifier", "Potential-shift").lower()
    rsw = float(mdp.get("rvdw-switch", 0.0))
    if mod == "force-switch":
        A6, B6, C6 = force_switch_consts(6, rsw, rc)
        A12, B12, C12 = force_switch_consts(12, rsw, rc)
    elif mod == "potential-shift":
        A6 = B6 = A12 = B12 = 0.0
        C6, C12, rsw = rc ** -6, rc ** -12, rc
    else:
        raise ValueError(f"vdw-modifier {mod} unsupported")
    if mdp.get("dispcorr", "no").lower() != "no":
        raise ValueError("DispCorr must be No for the AA Track-A Hamiltonian")
    eps_r = float(mdp.get("epsilon-r", 1.0))
    g = grid or [int(mdp.get(k, 0)) for k in ("fourier-nx", "fourier-ny", "fourier-nz")]
    return dict(rc=rc, rtol=rtol, beta=beta, beta_mode=beta_mode, sh_ewald=float(erfc(beta * rc) / rc), rsw=rsw,
                fs=dict(A6=A6, B6=B6, C6=C6, A12=A12, B12=B12, C12=C12), fel=ONE_4PI_EPS0 / eps_r,
                grid=g, order=int(order or mdp.get("pme-order", 4)), dt=float(mdp.get("dt", 0.002)))


# ---------------------------------------------------------------------------------------------------------------
# Geometry: fractional minimum image and periodic pair search (rectangular boxes; tiny shears for strain tests).
# ---------------------------------------------------------------------------------------------------------------
def min_image(dx, H, Hinv):
    ds = dx @ Hinv
    ds -= np.round(ds)
    return ds @ H


def find_pairs(x, H, rcut):
    """All i<j with minimum-image |x_j - x_i| < rcut (strict). Returns i, j, dr = x_j - x_i, r2."""
    Hinv = np.linalg.inv(H)
    diag = np.diag(H).copy()
    off = float(np.abs(H - np.diag(diag)).sum())
    if off > 1e-3 * diag.min():
        raise ValueError("general triclinic boxes are not supported")
    margin = 2.0 * off + 1e-7
    if rcut + margin >= 0.5 * diag.min():
        raise ValueError("cut-off exceeds half the box")
    s = x @ Hinv
    s -= np.floor(s)
    xw = s * diag
    xw = np.where(xw >= diag, xw - diag, xw)
    xw = np.where(xw < 0.0, 0.0, xw)
    P = cKDTree(xw, boxsize=diag).query_pairs(rcut + margin, output_type="ndarray").astype(np.int64)
    i, j = P[:, 0], P[:, 1]
    sw = i > j
    i, j = np.where(sw, j, i), np.where(sw, i, j)
    dr = min_image(x[j] - x[i], H, Hinv)
    r2 = np.einsum("ij,ij->i", dr, dr)
    k = r2 < rcut * rcut
    return i[k], j[k], dr[k], r2[k]


def _acc(F, idx_i, idx_j, g, dr):
    """F_i += -g dr, F_j += g dr (force on i from a radial pair term with g = -V'(r)/r, dr = x_j - x_i)."""
    N = len(F)
    for c in range(3):
        w = g * dr[:, c]
        F[:, c] += np.bincount(idx_j, weights=w, minlength=N) - np.bincount(idx_i, weights=w, minlength=N)


def _pair_virial(g, dr):
    return -0.5 * np.einsum("p,pa,pb->ab", g, dr, dr)


# ---------------------------------------------------------------------------------------------------------------
# Short-range nonbonded: Ewald real space (potential-shift), Ewald exclusion correction, force-switch LJ.
# ---------------------------------------------------------------------------------------------------------------
def nb_short_range(S, x, H, P, want_forces=True, chunk=1_500_000):
    N = S["natoms"]
    beta, rc, sh, fel, rsw, fs = P["beta"], P["rc"], P["sh_ewald"], P["fel"], P["rsw"], P["fs"]
    i, j, dr, r2 = find_pairs(x, H, rc)
    isx = np.isin(i * N + j, S["excl_keys"])
    E = dict(LJ_SR=0.0, Coul_SR=0.0, Coul_Excl=0.0)
    F = {k: np.zeros((N, 3)) for k in E}
    V = {k: np.zeros((3, 3)) for k in E}
    cnt = dict(pairs_lt_rc=int(len(i)), excl_lt_rc=int(isx.sum()), lj_pairs_lt_rc=0, switch_pairs=0)
    q, ti, c6m, c12m = S["q"], S["tidx"], S["c6m"], S["c12m"]
    tb = 2.0 * beta / SQRT_PI
    for c0 in range(0, len(i), chunk):
        sl = slice(c0, c0 + chunk)
        ii, jj, d, rr2, ex = i[sl], j[sl], dr[sl], r2[sl], isx[sl]
        r = np.sqrt(rr2)
        qq = fel * q[ii] * q[jj]
        br = beta * r
        gauss = tb * np.exp(-br * br)
        # Coulomb, non-excluded
        m = ~ex
        rm, qm = r[m], qq[m]
        ec = erfc(br[m])
        E["Coul_SR"] += float(np.sum(qm * (ec / rm - sh)))
        if want_forces:
            g = qm * (ec / rm + gauss[m]) / (rm * rm)
            _acc(F["Coul_SR"], ii[m], jj[m], g, d[m])
            V["Coul_SR"] += _pair_virial(g, d[m])
        # Ewald exclusion correction (excluded pairs inside rc)
        if ex.any():
            rx, qx = r[ex], qq[ex]
            ef = erf(br[ex])
            E["Coul_Excl"] += float(np.sum(-qx * ef / rx))
            if want_forces:
                g = qx * (gauss[ex] - ef / rx) / (rx * rx)
                _acc(F["Coul_Excl"], ii[ex], jj[ex], g, d[ex])
                V["Coul_Excl"] += _pair_virial(g, d[ex])
        # LJ force-switch, non-excluded
        c6 = c6m[ti[ii[m]], ti[jj[m]]]
        c12 = c12m[ti[ii[m]], ti[jj[m]]]
        lj = (c6 != 0.0) | (c12 != 0.0)
        cnt["lj_pairs_lt_rc"] += int(lj.sum())
        rl, c6, c12, dl = rm[lj], c6[lj], c12[lj], d[m][lj]
        ri6 = rl ** -6
        ri12 = ri6 * ri6
        v6, v12 = ri6 - fs["C6"], ri12 - fs["C12"]
        f6, f12 = 6.0 * ri6 / rl, 12.0 * ri12 / rl
        s = rl - rsw
        sw = s > 0.0
        cnt["switch_pairs"] += int(sw.sum())
        if sw.any() and (fs["A6"] != 0.0 or fs["A12"] != 0.0):
            ss = s[sw]
            v6[sw] -= fs["A6"] / 3 * ss ** 3 + fs["B6"] / 4 * ss ** 4
            v12[sw] -= fs["A12"] / 3 * ss ** 3 + fs["B12"] / 4 * ss ** 4
            f6[sw] += fs["A6"] * ss ** 2 + fs["B6"] * ss ** 3
            f12[sw] += fs["A12"] * ss ** 2 + fs["B12"] * ss ** 3
        E["LJ_SR"] += float(np.sum(c12 * v12 - c6 * v6))
        if want_forces:
            g = (c12 * f12 - c6 * f6) / rl
            _acc(F["LJ_SR"], ii[m][lj], jj[m][lj], g, dl)
            V["LJ_SR"] += _pair_virial(g, dl)
    # excluded pairs at or beyond rc get no correction in the Verlet kernels: count them (must be 0 here)
    ex = S["excl"]
    if len(ex):
        Hinv = np.linalg.inv(H)
        dd = min_image(x[ex[:, 1]] - x[ex[:, 0]], H, Hinv)
        cnt["excl_total"] = int(len(ex))
        cnt["excl_beyond_rc"] = int(np.sum(np.einsum("ij,ij->i", dd, dd) >= rc * rc))
    return E, F, V, cnt


# ---------------------------------------------------------------------------------------------------------------
# Reciprocal space: smooth PME in FP64, exact Ewald reciprocal sum, self and net-charge terms.
# ---------------------------------------------------------------------------------------------------------------
def bspline_weights(w, p):
    """A[..., j] = M_p(w + j), dA[..., j] = M_p'(w + j) for j = 0..p-1 (w in [0,1)). Grid point base-j gets A[j]."""
    w = np.asarray(w, dtype=np.float64)[..., None]
    j = np.arange(p)
    A = np.where(j == 0, w, np.where(j == 1, 1.0 - w, 0.0))
    dA = None
    for n in range(3, p + 1):
        Am1 = np.concatenate([np.zeros_like(A[..., :1]), A[..., :-1]], axis=-1)
        if n == p:
            dA = A - Am1
        x = w + j
        A = (x * A + (n - x) * Am1) / (n - 1)
    if p == 2:
        dA = np.where(j == 0, 1.0, np.where(j == 1, -1.0, 0.0)) + 0 * w
    return A, dA


def bspline_moduli(K, p):
    """|sum_k M_p(k+1) e^{2 pi i m k/K}|^2 (inverse of |b(m)|^2); zeros (odd p) replaced by the neighbour mean."""
    Mint = np.array([bspline_weights(np.array([0.0]), p)[0][0, p - 1 - k] for k in range(p)])  # M_p(p-1-k)
    Mk = np.array([Mint[p - 1 - (k + 1)] if k + 1 <= p - 1 else 0.0 for k in range(p - 1)])  # M_p(k+1)
    m = np.arange(K)
    arg = 2.0 * math.pi * np.outer(m, np.arange(p - 1)) / K
    mod = (Mk * np.cos(arg)).sum(1) ** 2 + (Mk * np.sin(arg)).sum(1) ** 2
    for i in range(K):
        if mod[i] < 1e-7:
            mod[i] = 0.5 * (mod[(i - 1) % K] + mod[(i + 1) % K])
    return mod


def spme(x, q, H, K, p, beta, fel, want_forces=True):
    K = np.asarray(K, dtype=np.int64)
    N = len(q)
    Hinv = np.linalg.inv(H)
    V = abs(np.linalg.det(H))
    s = x @ Hinv
    s -= np.floor(s)
    u = s * K
    base = np.floor(u).astype(np.int64)
    w = u - base
    th, dth = bspline_weights(w, p)  # (N,3,p)
    idx = [(base[:, a, None] - np.arange(p)[None, :]) % K[a] for a in range(3)]
    flat = (idx[0][:, :, None, None] * K[1] + idx[1][:, None, :, None]) * K[2] + idx[2][:, None, None, :]
    wq = q[:, None, None, None] * th[:, 0, :, None, None] * th[:, 1, None, :, None] * th[:, 2, None, None, :]
    Q = np.bincount(flat.ravel(), weights=wq.ravel(), minlength=int(np.prod(K))).reshape(K)
    Fq = np.fft.fftn(Q)
    n = [np.fft.fftfreq(int(K[a]), 1.0 / int(K[a])) for a in range(3)]
    B = Hinv.T  # rows: reciprocal box vectors
    mx = n[0][:, None, None, None] * B[0] + n[1][None, :, None, None] * B[1] + n[2][None, None, :, None] * B[2]
    m2 = np.einsum("...a,...a->...", mx, mx)
    bm = [bspline_moduli(int(K[a]), p) for a in range(3)]
    den = m2 * bm[0][:, None, None] * bm[1][None, :, None] * bm[2][None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.exp(-(math.pi ** 2) * m2 / beta ** 2) / den
    W[0, 0, 0] = 0.0
    S2 = Fq.real ** 2 + Fq.imag ** 2
    Em = (fel / (2.0 * math.pi * V)) * W * S2
    E = float(Em.sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        wv = np.where(m2 > 0, Em * (1.0 / m2 + math.pi ** 2 / beta ** 2), 0.0)
    vir = -0.5 * E * np.eye(3) + np.einsum("xyz,xyza,xyzb->ab", wv, mx, mx)
    F = np.zeros((N, 3))
    if want_forces:
        phi = (fel / (math.pi * V)) * float(np.prod(K)) * np.fft.ifftn(W * Fq).real
        g = phi.ravel()[flat.reshape(N, -1)].reshape(N, p, p, p)
        tx, ty, tz = th[:, 0], th[:, 1], th[:, 2]
        dx, dy, dz = dth[:, 0], dth[:, 1], dth[:, 2]
        du = np.stack([np.einsum("ijkl,ij,ik,il->i", g, dx, ty, tz), np.einsum("ijkl,ij,ik,il->i", g, tx, dy, tz),
                       np.einsum("ijkl,ij,ik,il->i", g, tx, ty, dz)], -1)
        F = -q[:, None] * (du @ (K[None, :] * Hinv).T)
    return E, F, vir


def ewald_recip_exact(x, q, H, beta, fel, mcut, want_forces=True, chunk=256):
    """Exact Ewald reciprocal sum over the half space |m| <= mcut (nm^-1); E, F, virial."""
    Hinv = np.linalg.inv(H)
    B = Hinv.T
    V = abs(np.linalg.det(H))
    nb = [int(math.floor(mcut / np.linalg.norm(B[a]) * 1.0)) + 1 for a in range(3)]
    nb = [int(math.floor(mcut * np.linalg.norm(H[a]))) + 1 for a in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-b, b + 1) for b in nb], indexing="ij"), -1).reshape(-1, 3)
    half = (g[:, 0] > 0) | ((g[:, 0] == 0) & (g[:, 1] > 0)) | ((g[:, 0] == 0) & (g[:, 1] == 0) & (g[:, 2] > 0))
    g = g[half]
    m = g @ B
    m2 = np.einsum("ij,ij->i", m, m)
    keep = m2 <= mcut * mcut
    g, m, m2 = g[keep], m[keep], m2[keep]
    Gk = np.exp(-(math.pi ** 2) * m2 / beta ** 2) / m2
    s = x @ Hinv
    tabs = [np.exp(2j * math.pi * np.outer(np.arange(-nb[a], nb[a] + 1), s[:, a])) for a in range(3)]
    E, F, vir = 0.0, np.zeros((len(q), 3)), np.zeros((3, 3))
    pref = fel / (math.pi * V)
    for c0 in range(0, len(g), chunk):
        n = g[c0:c0 + chunk]
        ph = tabs[0][n[:, 0] + nb[0]] * tabs[1][n[:, 1] + nb[1]] * tabs[2][n[:, 2] + nb[2]]
        Sk = ph @ q
        Ek = pref * Gk[c0:c0 + chunk] * (Sk.real ** 2 + Sk.imag ** 2)
        mm, mm2 = m[c0:c0 + chunk], m2[c0:c0 + chunk]
        E += float(Ek.sum())
        vir += -0.5 * float(Ek.sum()) * np.eye(3) + np.einsum("k,ka,kb->ab", Ek * (1.0 / mm2 + math.pi ** 2 / beta ** 2),
                                                               mm, mm)
        if want_forces:
            im = Sk.real[:, None] * ph.imag - Sk.imag[:, None] * ph.real
            F += (4.0 * fel / V) * q[:, None] * ((Gk[c0:c0 + chunk, None] * mm).T @ im).T
    return E, F, vir, int(len(g))


def self_and_background(q, H, beta, fel):
    """Self energy, net-charge (background) energy and its virial in two conventions.

    phys : Xi_bg = +1/2 dE_bg/d(strain) = -1/2 E_bg I (strain-consistent; verified by finite differences).
    stock: upstream ewald.cpp ewald_charge_correction() adds vir[d][d] += vc with vc = -E_bg/V (an energy density),
           and force.cpp adds it unscaled; Track-A stock parity mirrors this. Both are 0 when Q = 0."""
    V = abs(np.linalg.det(H))
    E_self = -fel * beta / SQRT_PI * float(np.sum(q * q))
    Q = float(np.sum(q))
    E_bg = -fel * math.pi * Q * Q / (2.0 * V * beta * beta)
    return E_self, E_bg, -0.5 * E_bg * np.eye(3), Q, (-E_bg / V) * np.eye(3)


# ---------------------------------------------------------------------------------------------------------------
# Bonded interactions and 1-4 pairs (minimum-image bond vectors).
# ---------------------------------------------------------------------------------------------------------------
def _scatter(F, idx, f):
    N = len(F)
    for c in range(3):
        F[:, c] += np.bincount(idx, weights=f[:, c], minlength=N)


def bonded(S, x, H, P, want_forces=True):
    N = S["natoms"]
    Hinv = np.linalg.inv(H)
    E = dict(Bond=0.0, Angle=0.0, Dih_Prop=0.0, Dih_Imp=0.0, LJ_14=0.0, Coul_14=0.0)
    F = {k: np.zeros((N, 3)) for k in E}
    V = {k: np.zeros((3, 3)) for k in E}
    # bonds
    if len(S["bonds"]):
        i, j = S["bonds"][:, 0], S["bonds"][:, 1]
        b0, kb = S["bond_par"][:, 0], S["bond_par"][:, 1]
        rij = min_image(x[i] - x[j], H, Hinv)
        r = np.linalg.norm(rij, axis=1)
        E["Bond"] = float(np.sum(0.5 * kb * (r - b0) ** 2))
        fi = (-kb * (r - b0) / r)[:, None] * rij
        _scatter(F["Bond"], i, fi), _scatter(F["Bond"], j, -fi)
        V["Bond"] = -0.5 * np.einsum("pa,pb->ab", rij, fi)
    # angles
    if len(S["angles"]):
        i, j, k = S["angles"].T
        th0, kth = S["angle_par"][:, 0], S["angle_par"][:, 1]
        a = min_image(x[i] - x[j], H, Hinv)
        b = min_image(x[k] - x[j], H, Hinv)
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        c = np.clip(np.einsum("ij,ij->i", a, b) / (la * lb), -1.0, 1.0)
        th = np.arccos(c)
        E["Angle"] = float(np.sum(0.5 * kth * (th - th0) ** 2))
        dV = kth * (th - th0)
        st = np.sqrt(np.maximum(1.0 - c * c, 1e-300))
        fi = (dV / st)[:, None] * (b / (la * lb)[:, None] - (c / la ** 2)[:, None] * a)
        fk = (dV / st)[:, None] * (a / (la * lb)[:, None] - (c / lb ** 2)[:, None] * b)
        _scatter(F["Angle"], i, fi), _scatter(F["Angle"], k, fk), _scatter(F["Angle"], j, -fi - fk)
        V["Angle"] = -0.5 * (np.einsum("pa,pb->ab", a, fi) + np.einsum("pa,pb->ab", b, fk))
    # dihedrals (IUPAC sign; GROMACS dih_angle and do_dih_fup force distribution)
    if len(S["dihs"]):
        i, j, k, l = S["dihs"].T
        phs, kd, mult, kind = S["dih_par"][:, 0], S["dih_par"][:, 1], S["dih_par"][:, 2], S["dih_par"][:, 3]
        r_ij = min_image(x[i] - x[j], H, Hinv)
        r_kj = min_image(x[k] - x[j], H, Hinv)
        r_kl = min_image(x[k] - x[l], H, Hinv)
        mv = np.cross(r_ij, r_kj)
        nv = np.cross(r_kj, r_kl)
        mm, nn = np.einsum("ij,ij->i", mv, mv), np.einsum("ij,ij->i", nv, nv)
        cphi = np.clip(np.einsum("ij,ij->i", mv, nv) / np.sqrt(mm * nn), -1.0, 1.0)
        sgn = np.where(np.einsum("ij,ij->i", r_ij, nv) < 0.0, -1.0, 1.0)
        phi = sgn * np.arccos(cphi)
        per = kind < 2
        e = np.zeros(len(i))
        ddphi = np.zeros(len(i))
        arg = mult * phi - phs
        e[per] = kd[per] * (1.0 + np.cos(arg[per]))
        ddphi[per] = -kd[per] * mult[per] * np.sin(arg[per])
        hm = kind == 2
        if hm.any():
            dp = phi[hm] - phs[hm]
            dp = dp - 2 * math.pi * np.round(dp / (2 * math.pi))
            e[hm] = 0.5 * kd[hm] * dp ** 2
            ddphi[hm] = kd[hm] * dp
        nkj2 = np.einsum("ij,ij->i", r_kj, r_kj)
        nkj = np.sqrt(nkj2)
        f_i = (-ddphi * nkj / mm)[:, None] * mv
        f_l = (ddphi * nkj / nn)[:, None] * nv
        pp = np.einsum("ij,ij->i", r_ij, r_kj) / nkj2
        qq = np.einsum("ij,ij->i", r_kl, r_kj) / nkj2
        svec = pp[:, None] * f_i - qq[:, None] * f_l
        f_j = f_i - svec
        f_k = f_l + svec
        Fi, Fj, Fk, Fl = f_i, -f_j, -f_k, f_l
        for key, msk in (("Dih_Prop", kind == 0), ("Dih_Imp", kind >= 1)):
            if msk.any():
                E[key] = float(np.sum(e[msk]))
                _scatter(F[key], i[msk], Fi[msk]), _scatter(F[key], j[msk], Fj[msk])
                _scatter(F[key], k[msk], Fk[msk]), _scatter(F[key], l[msk], Fl[msk])
                # positions relative to j: i = j + r_ij, k = j + r_kj, l = k - r_kl
                V[key] = -0.5 * (np.einsum("pa,pb->ab", r_ij[msk], Fi[msk]) + np.einsum("pa,pb->ab", r_kj[msk], Fk[msk])
                                 + np.einsum("pa,pb->ab", (r_kj - r_kl)[msk], Fl[msk]))
    # 1-4 pairs: plain LJ and fudged plain Coulomb (no cut-off, no modifier)
    if len(S["pairs"]):
        i, j = S["pairs"][:, 0], S["pairs"][:, 1]
        c6, c12 = S["pair_par"][:, 0], S["pair_par"][:, 1]
        dr = min_image(x[j] - x[i], H, Hinv)
        r2 = np.einsum("ij,ij->i", dr, dr)
        r = np.sqrt(r2)
        ri6 = r2 ** -3
        E["LJ_14"] = float(np.sum(c12 * ri6 * ri6 - c6 * ri6))
        qq = P["fel"] * S["defaults"]["fudgeQQ"] * S["q"][i] * S["q"][j]
        E["Coul_14"] = float(np.sum(qq / r))
        g_lj = (12.0 * c12 * ri6 * ri6 - 6.0 * c6 * ri6) / r2
        g_c = qq / (r2 * r)
        for key, g in (("LJ_14", g_lj), ("Coul_14", g_c)):
            _acc(F[key], i, j, g, dr)
            V[key] = _pair_virial(g, dr)
    return E, F, V


# ---------------------------------------------------------------------------------------------------------------
# Full evaluation and term mappings
# ---------------------------------------------------------------------------------------------------------------
def evaluate(S, x, H, P, want_forces=True, terms=("nb", "pme", "bonded", "self"), grid=None):
    t0 = time.time()
    x = np.asarray(x, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    N = S["natoms"]
    E, F, V, cnt, tim = {}, {}, {}, {}, {}
    for k in TERMS:
        E[k], F[k], V[k] = 0.0, np.zeros((N, 3)), np.zeros((3, 3))
    if "nb" in terms:
        t = time.time()
        e, f, v, c = nb_short_range(S, x, H, P, want_forces)
        E.update(e), F.update(f), V.update(v), cnt.update(c)
        tim["nb_s"] = time.time() - t
    if "pme" in terms:
        t = time.time()
        e, f, v = spme(x, S["q"], H, grid or P["grid"], P["order"], P["beta"], P["fel"], want_forces)
        E["PME_Recip"], F["PME_Recip"], V["PME_Recip"] = e, f, v
        tim["pme_s"] = time.time() - t
    if "self" in terms:
        es, eb, vb, Q, vb_stock = self_and_background(S["q"], H, P["beta"], P["fel"])
        E["Coul_Self"], E["Coul_Bg"] = es, eb
        V["Coul_Bg"] = vb_stock if P.get("bg_virial", "stock") == "stock" else vb
        cnt["net_charge"] = Q
        cnt["bg_virial_phys_diag"] = float(vb[0, 0])
        cnt["bg_virial_stock_diag"] = float(vb_stock[0, 0])
    if "bonded" in terms:
        t = time.time()
        e, f, v = bonded(S, x, H, P, want_forces)
        E.update(e), F.update(f), V.update(v)
        tim["bonded_s"] = time.time() - t
    tim["total_s"] = time.time() - t0
    return dict(E=E, F=F, V=V, counts=cnt, timing=tim)


def gmx_energies(E: dict) -> dict:
    g = {"Bond": E["Bond"], "Angle": E["Angle"], "Proper Dih.": E["Dih_Prop"], "Per. Imp. Dih.": E["Dih_Imp"],
         "LJ-14": E["LJ_14"], "Coulomb-14": E["Coul_14"], "LJ (SR)": E["LJ_SR"],
         "Coulomb (SR)": E["Coul_SR"] + E["Coul_Excl"] + E["Coul_Self"], "Coul. recip.": E["PME_Recip"] + E["Coul_Bg"]}
    g["Potential"] = sum(g.values())
    return g


def nova_slots(E: dict) -> list:
    return [E[k] for k in NOVA_SLOTS]


def vir6(Vt):
    return [float(Vt[a, b]) for a, b in VIR6]


def grouped_virials(V: dict) -> dict:
    force = sum(V[k] for k in ("LJ_SR", "Coul_SR", "Coul_Excl", "LJ_14", "Coul_14", "Bond", "Angle", "Dih_Prop",
                               "Dih_Imp"))
    pme = V["PME_Recip"] + V["Coul_Bg"]
    return dict(virialForce=force, virialPme=pme, total_no_constraint=force + pme)


# ---------------------------------------------------------------------------------------------------------------
# Constraints: exact Newton SHAKE (forces along old bond vectors), analytic SETTLE, GROMACS-LINCS emulation.
# ---------------------------------------------------------------------------------------------------------------
def constraint_groups(S):
    """Constraint list (i, j, d) incl. SETTLE expanded to O-H1, O-H2, H1-H2; and the LINCS-only subset."""
    ci, cj, cd, kind = [], [], [], []
    if len(S["cons"]):
        ci.append(S["cons"][:, 0]), cj.append(S["cons"][:, 1]), cd.append(S["cons_par"][:, 0])
        kind.append(np.zeros(len(S["cons"]), np.int64))
    if len(S["settles"]):
        o = S["settles"][:, 0]
        doh, dhh = S["settle_par"][:, 0], S["settle_par"][:, 1]
        ci += [o, o, o + 1]
        cj += [o + 1, o + 2, o + 2]
        cd += [doh, doh, dhh]
        kind += [np.ones(len(o), np.int64)] * 3
    if not ci:
        return None
    return np.concatenate(ci), np.concatenate(cj), np.concatenate(cd), np.concatenate(kind)


def _components(ci, cj):
    """Connected components of the constraint graph: list of (constraint indices, atom indices)."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in zip(ci.tolist(), cj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comp = {}
    for c, a in enumerate(ci.tolist()):
        comp.setdefault(find(a), []).append(c)
    out = []
    for cl in comp.values():
        atoms = sorted(set(ci[cl].tolist()) | set(cj[cl].tolist()))
        out.append((np.array(cl), np.array(atoms)))
    return out


def shake_exact(x_old, x_unc, mass, ci, cj, d, H, tol=1e-15, maxit=60):
    """Exact SHAKE solution in FP64 (Newton on the multipliers, batched over identical-size components).

    Returns x_new and the per-atom constraint displacement dx = x_new - x_unc."""
    Hinv = np.linalg.inv(H)
    x_new = x_unc.copy()
    comps = _components(ci, cj)
    groups = {}
    for cl, at in comps:
        groups.setdefault((len(cl), len(at)), []).append((cl, at))
    worst, iters = 0.0, 0
    for (k, na), lst in groups.items():
        CL = np.array([c for c, _ in lst])  # (G,k)
        AT = np.array([a for _, a in lst])  # (G,na)
        G = len(lst)
        # local incidence C[g,b,a]
        Cm = np.zeros((G, k, na))
        loc = {(g, int(a)): t for g in range(G) for t, a in enumerate(AT[g])}
        for g in range(G):
            for b in range(k):
                Cm[g, b, loc[(g, int(ci[CL[g, b]]))]] = 1.0
                Cm[g, b, loc[(g, int(cj[CL[g, b]]))]] = -1.0
        ref = x_old[AT[:, 0]]
        xo = ref[:, None, :] + min_image(x_old[AT] - ref[:, None, :], H, Hinv)
        xu = ref[:, None, :] + min_image(x_unc[AT] - ref[:, None, :], H, Hinv)
        im = 1.0 / mass[AT]  # (G,na)
        so = np.einsum("gba,gac->gbc", Cm, xo)  # old constraint vectors (G,k,3)
        ru = np.einsum("gba,gac->gbc", Cm, xu)
        dd = d[CL]
        Kmat = np.einsum("gba,ga,gca->gbc", Cm, im, Cm)  # C M^-1 C^T
        lam = np.zeros((G, k))
        for it in range(maxit):
            rn = ru + np.einsum("gbc,gc,gcx->gbx", Kmat, lam, so)
            R = np.einsum("gbx,gbx->gb", rn, rn) - dd * dd
            err = float(np.max(np.abs(R) / (dd * dd)))
            if err < tol:
                break
            J = 2.0 * np.einsum("gbx,gbc,gcx->gbc", rn, Kmat, so)
            lam = lam - np.linalg.solve(J, R[..., None])[..., 0]
        iters = max(iters, it)
        rn = ru + np.einsum("gbc,gc,gcx->gbx", Kmat, lam, so)
        worst = max(worst, float(np.max(np.abs(np.sqrt(np.einsum("gbx,gbx->gb", rn, rn)) - dd) / dd)))
        dxl = im[..., None] * np.einsum("gba,gb,gbx->gax", Cm, lam, so)
        x_new[AT] = (xu + dxl) + (x_unc[AT] - xu)
    return x_new, x_new - x_unc, dict(max_rel_dev=worst, newton_iters=iters)


def settle_analytic(xo, xu, mO, mH, dOH, dHH):
    """Miyamoto-Kollman SETTLE (FP64), vectorised over waters. xo, xu: (W,3,3) whole-molecule O,H1,H2."""
    wt = mO + 2.0 * mH
    h = math.sqrt(dOH * dOH - 0.25 * dHH * dHH)
    ra = 2.0 * mH * h / wt
    rb = h - ra
    rc = 0.5 * dHH
    a0, b0, c0 = xo[:, 0], xo[:, 1], xo[:, 2]
    a1, b1, c1 = xu[:, 0], xu[:, 1], xu[:, 2]
    com = (mO * a1 + mH * b1 + mH * c1) / wt
    xa1, xb1, xc1 = a1 - com, b1 - com, c1 - com
    vb0, vc0 = b0 - a0, c0 - a0
    n0 = np.cross(vb0, vc0)
    n1 = np.cross(xa1, n0)
    n2 = np.cross(n0, n1)
    n0 /= np.linalg.norm(n0, axis=1)[:, None]
    n1 /= np.linalg.norm(n1, axis=1)[:, None]
    n2 /= np.linalg.norm(n2, axis=1)[:, None]
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    xb0d, yb0d = dot(n1, vb0), dot(n2, vb0)
    xc0d, yc0d = dot(n1, vc0), dot(n2, vc0)
    za1d = dot(n0, xa1)
    xb1d, yb1d, zb1d = dot(n1, xb1), dot(n2, xb1), dot(n0, xb1)
    xc1d, yc1d, zc1d = dot(n1, xc1), dot(n2, xc1), dot(n0, xc1)
    sinphi = za1d / ra
    cosphi = np.sqrt(1.0 - sinphi * sinphi)
    sinpsi = (zb1d - zc1d) / (2.0 * rc * cosphi)
    cospsi = np.sqrt(1.0 - sinpsi * sinpsi)
    ya2d = ra * cosphi
    xb2d = -rc * cospsi
    t1 = -rb * cosphi
    t2 = rc * sinpsi * sinphi
    yb2d, yc2d = t1 - t2, t1 + t2
    alpa = xb2d * (xb0d - xc0d) + yb0d * yb2d + yc0d * yc2d
    beta = xb2d * (yc0d - yb0d) + xb0d * yb2d + xc0d * yc2d
    gama = xb0d * yb1d - xb1d * yb0d + xc0d * yc1d - xc1d * yc0d
    al2be2 = alpa * alpa + beta * beta
    sinthe = (alpa * gama - beta * np.sqrt(al2be2 - gama * gama)) / al2be2
    costhe = np.sqrt(1.0 - sinthe * sinthe)
    a3 = np.stack([-ya2d * sinthe, ya2d * costhe, za1d], -1)
    b3 = np.stack([xb2d * costhe - yb2d * sinthe, xb2d * sinthe + yb2d * costhe, zb1d], -1)
    c3 = np.stack([-xb2d * costhe - yc2d * sinthe, -xb2d * sinthe + yc2d * costhe, zc1d], -1)
    R = np.stack([n1, n2, n0], 1)  # rows = axes
    back = lambda v: np.einsum("wi,wia->wa", v, R)
    return np.stack([com + back(a3), com + back(b3), com + back(c3)], 1)


def lincs_gmx(x_old, x_unc, mass, ci, cj, d, H, n_order=4, n_iter=1):
    """GROMACS LINCS (Hess 1997) emulated in FP64: expansion order n_order, n_iter rotational corrections.

    Returns x_new, displacement, mlambda, unit vectors r (old), and the rms relative deviation ('Constr. rmsd')."""
    Hinv = np.linalg.inv(H)
    im = 1.0 / mass
    xp = x_unc.copy()
    dx = min_image(x_old[ci] - x_old[cj], H, Hinv)
    r = dx / np.linalg.norm(dx, axis=1)[:, None]
    blc = 1.0 / np.sqrt(im[ci] + im[cj])
    nc = len(ci)
    # coupling: constraints sharing an atom
    rows, cols, coef = [], [], []
    atom_cons = {}
    for b in range(nc):
        atom_cons.setdefault(int(ci[b]), []).append(b)
        atom_cons.setdefault(int(cj[b]), []).append(b)
    for b in range(nc):
        for a1 in (int(ci[b]), int(cj[b])):
            for c in atom_cons[a1]:
                if c == b:
                    continue
                same = (a1 == ci[b] and a1 == ci[c]) or (a1 == cj[b] and a1 == cj[c])
                sign = -1.0 if same else 1.0
                rows.append(b), cols.append(c), coef.append(sign * im[a1] * blc[b] * blc[c])
    rows, cols, coef = np.array(rows, np.int64), np.array(cols, np.int64), np.array(coef)
    blcc = coef * np.einsum("ij,ij->i", r[rows], r[cols]) if len(rows) else coef

    def expand(rhs):
        sol = rhs.copy()
        cur = rhs
        for _ in range(n_order):
            nxt = np.bincount(rows, weights=blcc * cur[cols], minlength=nc) if len(rows) else np.zeros(nc)
            sol += nxt
            cur = nxt
        return sol

    def pdiff(a):
        return xp[ci] - xp[cj] if a is None else a

    def update(mvb):
        t = mvb[:, None] * r
        np.add.at(xp, ci, -im[ci][:, None] * t)
        np.add.at(xp, cj, im[cj][:, None] * t)

    dxp = min_image(xp[ci] - xp[cj], H, Hinv)
    rhs = blc * (np.einsum("ij,ij->i", r, dxp) - d)
    sol = expand(rhs)
    mlambda = blc * sol
    update(mlambda)
    for _ in range(n_iter):
        dxp = min_image(xp[ci] - xp[cj], H, Hinv)
        dlen2 = 2.0 * d * d - np.einsum("ij,ij->i", dxp, dxp)
        p = np.where(dlen2 > 0, np.sqrt(np.maximum(dlen2, 0.0)), 0.0)
        rhs = blc * (d - p)
        sol = expand(rhs)
        mvb = blc * sol
        mlambda = mlambda + mvb
        update(mvb)
    dxp = min_image(xp[ci] - xp[cj], H, Hinv)
    dev = (np.linalg.norm(dxp, axis=1) - d) / d
    return xp, xp - x_unc, mlambda, r, float(np.sqrt(np.mean(dev * dev))), float(np.max(np.abs(dev)))


def constraint_virial(S, x_old, dxc, H, dt):
    """Xi_c = -1/2 sum_i (x_i - x_ref) (x) m_i dx_i / dt^2 per molecule (reference cancels: sum m dx = 0)."""
    Hinv = np.linalg.inv(H)
    mol = S["molid"]
    first = np.zeros(mol.max() + 1, np.int64)
    first[mol[::-1]] = np.arange(len(mol))[::-1]
    rel = min_image(x_old - x_old[first[mol]], H, Hinv)
    fc = S["mass"][:, None] * dxc / (dt * dt)
    return -0.5 * np.einsum("ia,ib->ab", rel, fc)


# ---------------------------------------------------------------------------------------------------------------
# Leap-frog step-0 emulation (no T-coupling at step 0 when nsttcouple > 1): KE, T, P, constraint virial, rmsd.
# ---------------------------------------------------------------------------------------------------------------
def leapfrog_step0(S, x0, v_half, H, P, F_total, lincs=(4, 1), com_removal=True):
    dt = P["dt"]
    m = S["mass"]
    vu = v_half + dt * F_total / m[:, None]
    xu = x0 + dt * vu
    G = constraint_groups(S)
    ci, cj, cd, kind = G
    out = {}
    # exact constraint solution (reference physics)
    x_ex, dx_ex, info = shake_exact(x0, xu, m, ci, cj, cd, H)
    # stock algorithm: SETTLE (exact) for water + LINCS(order, iter) for the rest
    lm = kind == 0
    x_st = x_ex.copy()
    if lm.any():
        sol_atoms = np.unique(np.concatenate([ci[lm], cj[lm]]))
        xl, dxl, mlam, rr, rmsd, mx = lincs_gmx(x0, xu, m, ci[lm], cj[lm], cd[lm], H, *lincs)
        x_st[sol_atoms] = xl[sol_atoms]
        out["lincs_constr_rmsd"] = rmsd
        out["lincs_max_rel_dev"] = mx
    for tag, xn in (("exact", x_ex), ("stock_alg", x_st)):
        dxc = xn - xu
        v_new = (xn - x0) / dt
        if com_removal:
            vcm = (m[:, None] * v_new).sum(0) / m.sum()
            v_new = v_new - vcm
        ekh_old = 0.5 * np.einsum("i,ia,ib->ab", m, v_half, v_half)
        ekh_new = 0.5 * np.einsum("i,ia,ib->ab", m, v_new, v_new)
        ek = 0.5 * (ekh_old + ekh_new)
        vir_c = constraint_virial(S, x0, dxc, H, dt)
        out[tag] = dict(KE_half_old=float(np.trace(ekh_old)), KE_half_new=float(np.trace(ekh_new)),
                        KE_avg=float(np.trace(ek)), T_avg=2.0 * float(np.trace(ek)) / (ndof(S) * BOLTZ),
                        vir_constraint=vir_c, ekin_tensor=ek)
    out["shake_info"] = info
    return out


# ---------------------------------------------------------------------------------------------------------------
# G0 metrics
# ---------------------------------------------------------------------------------------------------------------
def force_metrics(Ft, Fr):
    d = Ft - Fr
    pa = np.linalg.norm(d, axis=1)
    ref = np.linalg.norm(Fr, axis=1)
    return dict(rel_l2=float(np.linalg.norm(d) / max(np.linalg.norm(Fr), 1e-300)),
                rms_abs=float(np.sqrt(np.mean(pa * pa))), max_abs=float(pa.max()), argmax=int(pa.argmax()),
                p99_abs=float(np.percentile(pa, 99.0)), ref_rms=float(np.sqrt(np.mean(ref * ref))),
                net_test=[float(v) for v in Ft.sum(0)], net_ref=[float(v) for v in Fr.sum(0)])


# ---------------------------------------------------------------------------------------------------------------
# Reference configurations
# ---------------------------------------------------------------------------------------------------------------
def settle_project(S, x, H):
    """Place each SETTLE water on the exact (dOH, dHH) geometry, keeping O, the bisector and the molecular plane."""
    x = x.copy()
    Hinv = np.linalg.inv(H)
    if not len(S["settles"]):
        return x
    o = S["settles"][:, 0]
    doh, dhh = S["settle_par"][:, 0], S["settle_par"][:, 1]
    u1 = min_image(x[o + 1] - x[o], H, Hinv)
    u2 = min_image(x[o + 2] - x[o], H, Hinv)
    e1 = u1 / np.linalg.norm(u1, axis=1)[:, None]
    e2 = u2 / np.linalg.norm(u2, axis=1)[:, None]
    bis = e1 + e2
    bis /= np.linalg.norm(bis, axis=1)[:, None]
    perp = e1 - np.einsum("ij,ij->i", e1, bis)[:, None] * bis
    perp /= np.linalg.norm(perp, axis=1)[:, None]
    half = np.arcsin(0.5 * dhh / doh)
    x[o + 1] = x[o] + doh[:, None] * (np.cos(half)[:, None] * bis + np.sin(half)[:, None] * perp)
    x[o + 2] = x[o] + doh[:, None] * (np.cos(half)[:, None] * bis - np.sin(half)[:, None] * perp)
    return x


def load_inputs(inputs_dir):
    d = Path(inputs_dir)
    T = parse_topology(d / "SURF74__q0__pH4p8-AA.top")
    S = build_system(T, constraints="h-bonds")
    x, H, v, names = read_gro(d / "pre_em.gro")
    if names != S["names"]:
        raise TopologyError("pre_em.gro atom names do not match the topology")
    return T, S, x, H


# ---------------------------------------------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------------------------------------------
def _small_system(S, x, H, nwat=60, box=3.2):
    """Solute + the nwat waters nearest to its centre, re-centred in a cubic box (vacuum around: a test system)."""
    sol = np.where(np.array(S["moltype"]) != "SOL")[0]
    o = S["settles"][:, 0]
    Hinv = np.linalg.inv(H)
    c = x[sol].mean(0)
    dO = np.linalg.norm(min_image(x[o] - c, H, Hinv), axis=1)
    pick = o[np.argsort(dO)[:nwat]]
    keep = np.concatenate([sol, np.sort(np.concatenate([pick, pick + 1, pick + 2]))])
    Ss = subset_system(S, keep)
    xs = c + min_image(x[keep] - c, H, Hinv)
    Hs = np.eye(3) * box
    xs = xs - c + 0.5 * box
    return Ss, xs, Hs


def _fd_forces(S, x, H, P, term_keys, atoms, h=1e-6, terms=None, grid=None):
    worst = 0.0
    R = evaluate(S, x, H, P, True, terms=terms, grid=grid)
    Fa = sum(R["F"][k] for k in term_keys)
    num = np.zeros((len(atoms), 3))
    for n, a in enumerate(atoms):
        for c in range(3):
            xp_, xm_ = x.copy(), x.copy()
            xp_[a, c] += h
            xm_[a, c] -= h
            ep = sum(evaluate(S, xp_, H, P, False, terms=terms, grid=grid)["E"][k] for k in term_keys)
            em = sum(evaluate(S, xm_, H, P, False, terms=terms, grid=grid)["E"][k] for k in term_keys)
            num[n, c] = -(ep - em) / (2 * h)
    err = np.abs(num - Fa[atoms])
    scale = max(float(np.abs(Fa[atoms]).max()), 1.0)
    worst = float(err.max() / scale)
    return worst, float(err.max()), scale


def _fd_virial(S, x, H, P, term_keys, terms=None, grid=None, h=1e-7):
    R = evaluate(S, x, H, P, True, terms=terms, grid=grid)
    Va = sum(R["V"][k] for k in term_keys)
    num = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            out = []
            for sgn in (1.0, -1.0):
                eps = np.zeros((3, 3))
                eps[a, b] = sgn * h
                A = np.eye(3) + eps
                out.append(sum(evaluate(S, x @ A, H @ A, P, False, terms=terms, grid=grid)["E"][k] for k in term_keys))
            num[a, b] = 0.5 * (out[0] - out[1]) / (2 * h)
    err = float(np.abs(num - Va).max())
    scale = max(float(np.abs(Va).max()), 1e-3)
    return err / scale, err, scale


def selftest(inputs_dir, outdir, opus_path=None, full_exact=True):
    res, t0 = {}, time.time()

    def rec(name, ok, **kw):
        res[name] = dict(ok=bool(ok), **kw)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: " + ", ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    # T1 constants
    rec("T1_constants", abs(ONE_4PI_EPS0 - 138.93545764438198) < 1e-11 and abs(BOLTZ - 0.0083144626181532) < 1e-15,
        one_4pi_eps0=repr(ONE_4PI_EPS0), boltz=repr(BOLTZ), presfac=PRESFAC)
    # T2 Ewald coefficient
    b64, b32 = ewald_beta_fp64(1.2, 1e-5), ewald_beta_gmx_float(1.2, 1e-5)
    rec("T2_ewald_beta", abs(1.0 / b32 - 0.384195) < 5e-7 and abs(b64 - b32) / b64 < 2e-7,
        beta_fp64=repr(b64), beta_gmx_float=repr(b32), float32_of_fp64=repr(float(np.float32(b64))),
        same_float=bool(float(np.float32(b64)) == b32), inv_beta=round(1.0 / b32, 7),
        sh_ewald=repr(float(erfc(b32 * 1.2) / 1.2)))
    # T3 force switch constants and continuity
    ok3, det = True, {}
    for p, shift in ((6, -5.349e-01), (12, -2.648e-01)):
        A, B, C = force_switch_consts(p, 1.0, 1.2)
        d = 0.2
        F_rc = p * 1.2 ** -(p + 1) + A * d * d + B * d ** 3
        dF_rc = -(p * (p + 1)) * 1.2 ** -(p + 2) + 2 * A * d + 3 * B * d * d
        Phi_rc = 1.2 ** -p - A / 3 * d ** 3 - B / 4 * d ** 4 - C
        ok3 &= abs(-C - shift) < 5e-5 and abs(F_rc) < 1e-9 and abs(dF_rc) < 1e-7 and abs(Phi_rc) < 1e-12
        det[f"p{p}"] = dict(A=A, B=B, C=C, F_rc=F_rc, dF_rc=dF_rc, Phi_rc=Phi_rc)
    rec("T3_force_switch", ok3, **{k: {kk: float(f"{vv:.9g}") for kk, vv in v.items()} for k, v in det.items()})
    # T4 B-splines
    w = np.random.default_rng(1).random(1000)
    A, dA = bspline_weights(w, 4)
    mod4 = bspline_moduli(52, 4)
    closed = (2.0 + np.cos(2 * math.pi * np.arange(52) / 52)) ** 2 / 9.0
    rec("T4_bspline", np.abs(A.sum(1) - 1).max() < 1e-14 and np.abs(dA.sum(1)).max() < 1e-14
        and np.abs((A * (np.arange(4) + w[:, None])).sum(1) - 2.0).max() < 1e-13
        and np.abs(mod4 - closed).max() < 1e-14, max_mod_vs_closed=float(np.abs(mod4 - closed).max()))
    # T5 NaCl Madelung constant via exact Ewald (two splittings)
    a0, nc = 0.5640, 4
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(nc) for j in range(nc) for k in range(nc)], float)
    na_ = ((cells[:, None, :] + basis[None]) * a0).reshape(-1, 3)
    cl_ = ((cells[:, None, :] + basis[None] + np.array([0.5, 0, 0])) * a0).reshape(-1, 3)
    xs = np.concatenate([na_, cl_])
    qs = np.concatenate([np.ones(len(na_)), -np.ones(len(cl_))])
    Hs = np.eye(3) * a0 * nc
    Ms = []
    for beta, rcut in ((5.4, 1.1), (6.0, 1.1)):
        i, j, dr, r2 = find_pairs(xs, Hs, rcut)
        r = np.sqrt(r2)
        Er = float(np.sum(ONE_4PI_EPS0 * qs[i] * qs[j] * erfc(beta * r) / r))
        Ek = ewald_recip_exact(xs, qs, Hs, beta, ONE_4PI_EPS0, 6.6 * beta / math.pi, False)[0]
        Es = -ONE_4PI_EPS0 * beta / SQRT_PI * float(np.sum(qs * qs))
        Ms.append(-(Er + Ek + Es) * (a0 / 2) / (len(na_) * ONE_4PI_EPS0))
    madelung = 1.7475645946331821
    rec("T5_madelung_nacl", abs(Ms[0] - madelung) < 1e-9 and abs(Ms[1] - madelung) < 1e-9,
        M_beta54=repr(Ms[0]), M_beta60=repr(Ms[1]), M_ref=madelung)
    # inputs and the projected full system
    T, S, x, H = load_inputs(inputs_dir)
    xp_ = settle_project(S, x, H)
    Ss, xs, Hs = _small_system(S, xp_, H)
    mdp = read_mdp(Path(inputs_dir) / "md.mdp")
    P = run_params(mdp, grid=[52, 52, 52], order=4)
    # T6 finite-difference forces per term family (small system; vacuum-separated cluster)
    rng = np.random.default_rng(7)
    atoms = np.concatenate([np.arange(35), 35 + rng.choice(Ss["natoms"] - 35, 15, replace=False)])
    for name, keys, terms, grid, tol in (
            ("bonded", ["Bond", "Angle", "Dih_Prop", "Dih_Imp"], ("bonded",), None, 1e-7),
            ("pairs14", ["LJ_14", "Coul_14"], ("bonded",), None, 1e-7),
            ("lj_sr", ["LJ_SR"], ("nb",), None, 1e-7),
            ("coul_sr_excl", ["Coul_SR", "Coul_Excl"], ("nb",), None, 1e-7),
            ("pme_32_o4", ["PME_Recip"], ("pme",), [32, 32, 32], 1e-7)):
        rel, ab, sc = _fd_forces(Ss, xs, Hs, P, keys, atoms, terms=terms, grid=grid)
        rec(f"T6_fd_forces_{name}", rel < tol, rel_err=float(f"{rel:.3e}"), abs_err=float(f"{ab:.3e}"),
            force_scale=float(f"{sc:.4g}"))
    # T7 strain-derivative virials (all 9 components)
    for name, keys, terms, grid, tol in (
            ("nb", ["LJ_SR", "Coul_SR", "Coul_Excl"], ("nb",), None, 1e-6),
            ("bonded_14", ["Bond", "Angle", "Dih_Prop", "Dih_Imp", "LJ_14", "Coul_14"], ("bonded",), None, 1e-6),
            ("pme", ["PME_Recip"], ("pme",), [32, 32, 32], 1e-6)):
        rel, ab, sc = _fd_virial(Ss, xs, Hs, P, keys, terms=terms, grid=grid)
        rec(f"T7_fd_virial_{name}", rel < tol, rel_err=float(f"{rel:.3e}"), abs_err=float(f"{ab:.3e}"),
            vir_scale=float(f"{sc:.4g}"))
    # T8 background term: energy invariance in beta and virial sign by strain derivative (charged copy)
    qc = Ss["q"].copy()
    qc[:3] += 0.7  # net charge +2.1 e on a test copy
    Sc = dict(Ss)
    Sc["q"] = qc
    tot = []
    for beta in (3.6, 4.4):
        Pb = dict(P, beta=beta, sh_ewald=0.0)
        i, j, dr, r2 = find_pairs(xs, Hs, 1.55)
        r = np.sqrt(r2)
        isx = np.isin(i * Sc["natoms"] + j, Sc["excl_keys"])
        qq = ONE_4PI_EPS0 * qc[i] * qc[j]
        Er = float(np.sum(np.where(isx, -qq * erf(beta * r) / r, qq * erfc(beta * r) / r)))
        Ek = ewald_recip_exact(xs, qc, Hs, beta, ONE_4PI_EPS0, 6.4 * beta / math.pi, False)[0]
        es, eb, vb, Q, _ = self_and_background(qc, Hs, beta, ONE_4PI_EPS0)
        tot.append(float(Er + Ek + es + eb))
    h = 1e-6
    vnum = np.zeros(3)
    for a in range(3):
        eps = np.zeros((3, 3))
        eps[a, a] = h
        ep = self_and_background(qc, Hs @ (np.eye(3) + eps), 4.0, ONE_4PI_EPS0)[1]
        em = self_and_background(qc, Hs @ (np.eye(3) - eps), 4.0, ONE_4PI_EPS0)[1]
        vnum[a] = 0.5 * (ep - em) / (2 * h)
    eb, vb, _, vbs = self_and_background(qc, Hs, 4.0, ONE_4PI_EPS0)[1:]
    rec("T8_background_charged", abs(tot[0] - tot[1]) / abs(tot[0]) < 1e-9 and np.abs(vnum - np.diag(vb)).max()
        < 1e-6 * abs(eb), Q=float(np.sum(qc)), E_total_beta36=repr(tot[0]), E_total_beta44=repr(tot[1]),
        E_bg=float(f"{eb:.9g}"), Xi_bg_diag_analytic=float(f"{vb[0, 0]:.9g}"), Xi_bg_diag_fd=float(f"{vnum[0]:.9g}"),
        sign_rule="Xi_bg = -1/2 E_bg I (E_bg < 0 => Xi_bg > 0)",
        stock_convention_diag=float(f"{vbs[0, 0]:.9g}"),
        stock_note="upstream ewald_charge_correction adds vc = -E_bg/V (energy density) to vir[d][d]")
    # T9 SPME vs exact Ewald reciprocal: high order converges; stock order 4 error reported
    Ee, Fe, Ve, nk = ewald_recip_exact(xs, Ss["q"], Hs, P["beta"], P["fel"], 6.4 * P["beta"] / math.pi)
    E8, F8, V8 = spme(xs, Ss["q"], Hs, [96, 96, 96], 12, P["beta"], P["fel"])
    E4, F4, V4 = spme(xs, Ss["q"], Hs, [28, 28, 28], 4, P["beta"], P["fel"])
    m8, m4 = force_metrics(F8, Fe), force_metrics(F4, Fe)
    rec("T9_spme_vs_exact", abs(E8 - Ee) / abs(Ee) < 1e-9 and m8["rel_l2"] < 1e-8 and np.abs(V8 - Ve).max()
        < 1e-8 * np.abs(Ve).max(), n_kvec=nk, E_exact=repr(Ee), E_p12_96=repr(E8), relF_p12_96=m8["rel_l2"],
        E_p4_28=repr(E4), relF_p4_28=m4["rel_l2"])
    # T10 constraints: exact SHAKE == analytic SETTLE; LINCS(order, iter) converges; momentum; virial symmetry
    o = Ss["settles"][:, 0]
    rng = np.random.default_rng(3)
    xu = xs + rng.normal(scale=0.004, size=xs.shape)
    ci, cj, cd, kind = constraint_groups(Ss)
    x_ex, dxe, info = shake_exact(xs_c := settle_project(Ss, xs, Hs), xu, Ss["mass"], ci, cj, cd, Hs)
    W = np.stack([o, o + 1, o + 2], 1)
    x_an = settle_analytic(xs_c[W], xu[W], Ss["mass"][o[0]], Ss["mass"][o[0] + 1], 0.09572, 0.15139)
    d_settle = float(np.abs(x_an - x_ex[W]).max())
    mom = float(np.abs((Ss["mass"][:, None] * dxe).sum(0)).max())
    lm = kind == 0
    xl_hi = lincs_gmx(xs_c, xu, Ss["mass"], ci[lm], cj[lm], cd[lm], Hs, 12, 12)[0]
    sol = np.unique(np.concatenate([ci[lm], cj[lm]]))
    d_lincs_hi = float(np.abs(xl_hi[sol] - x_ex[sol]).max())
    xl41, _, _, _, rmsd41, max41 = lincs_gmx(xs_c, xu, Ss["mass"], ci[lm], cj[lm], cd[lm], Hs, 4, 1)
    vc = constraint_virial(Ss, xs_c, x_ex - xu, Hs, 0.002)
    rec("T10_constraints", info["max_rel_dev"] < 1e-13 and d_settle < 1e-12 and mom < 1e-12 and d_lincs_hi < 1e-11
        and np.abs(vc - vc.T).max() < 1e-8 * np.abs(vc).max(), shake_max_rel_dev=info["max_rel_dev"],
        newton_iters=info["newton_iters"], settle_analytic_vs_exact_nm=d_settle, momentum=mom,
        lincs_12_12_vs_exact_nm=d_lincs_hi, lincs_4_1_rmsd=rmsd41, lincs_4_1_max_rel=max41,
        vir_c_asym=float(np.abs(vc - vc.T).max()))
    # T11 OPUS frozen oracle cross-check (independent code; read-only, sha-pinned)
    if opus_path and Path(opus_path).is_file():
        sha = sha256_file(opus_path)
        sys.dont_write_bytecode = True
        spec = importlib.util.spec_from_file_location("opus_ewald_ref_ro", opus_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sel = np.arange(min(Ss["natoms"], 35 + 60))
        ex = Ss["excl"]
        osys = mod.Sys(xs[sel], Hs, Ss["q"][sel], ex[np.all(ex < len(sel), 1)], ONE_4PI_EPS0)
        Er_o, Fr_o, Vr_o = osys.real_space(P["beta"], P["rc"], shift=P["sh_ewald"])
        Ex_o, Fx_o, _ = osys.excl_erf(P["beta"], P["rc"])
        Sub = subset_system(Ss, sel)
        R = evaluate(Sub, xs[sel], Hs, P, True, terms=("nb",))
        sp_o = osys.spme(P["beta"], [32, 32, 32], 4)
        Esp, Fsp, Vsp = spme(xs[sel], Sub["q"], Hs, [32, 32, 32], 4, P["beta"], P["fel"])
        dE = max(abs(Er_o - R["E"]["Coul_SR"]), abs(Ex_o - R["E"]["Coul_Excl"]), abs(sp_o["E"] - Esp))
        dF = max(float(np.abs(Fr_o - R["F"]["Coul_SR"]).max()), float(np.abs(Fx_o - R["F"]["Coul_Excl"]).max()),
                 float(np.abs(sp_o["F"] - Fsp).max()))
        rec("T11_opus_crosscheck", dE < 1e-8 and dF < 1e-8 and np.abs(sp_o["vir"] - Vsp).max() < 1e-8,
            opus_sha256_16=sha[:16], max_dE=dE, max_dF=dF)
    else:
        rec("T11_opus_crosscheck", False, note="OPUS oracle not available")
    # T14 upstream calcFftGrid mirror (fourier-spacing 0.12): band edges and the CHTC/M0 box
    gcases = {5.76: 48, 5.7602: 52, 6.0: 52, 6.24: 52, 6.2402: 56, 12.0: 100, 3.2: 28}
    gout = {str(L): gmx_fft_grid(np.diag([L] * 3))[0] for L in gcases}
    rec("T14_gmx_fft_grid", all(gout[str(L)] == n for L, n in gcases.items()), grids=gout,
        note="grids > 44 must be multiples of 4 (90 ok, 140 not): 6.000 nm -> 52")
    # T12 full AA DDAO system (projected pre_em): per-term energies, counts, timing; stock PME error vs exact
    R = evaluate(S, xp_, H, P, True)
    g = gmx_energies(R["E"])
    Ftot = sum(R["F"][k] for k in TERMS)
    rec("T12_full_system", R["counts"]["excl_beyond_rc"] == 0 and R["counts"]["excl_lt_rc"] == len(S["excl_keys"]),
        natoms=S["natoms"], ndof=ndof(S), counts=R["counts"], timing={k: round(v, 2) for k, v in R["timing"].items()},
        gmx_energies={k: float(f"{v:.10g}") for k, v in g.items()}, rms_force=float(np.sqrt((Ftot ** 2).sum(1).mean())),
        max_force=float(np.linalg.norm(Ftot, axis=1).max()))
    if full_exact:
        t = time.time()
        Ee, Fe, Ve, nk = ewald_recip_exact(xp_, S["q"], H, P["beta"], P["fel"], 6.0 * P["beta"] / math.pi)
        mf = force_metrics(R["F"]["PME_Recip"], Fe)
        mtot = force_metrics(Ftot, Ftot - R["F"]["PME_Recip"] + Fe)
        P50 = dict(P, grid=[50, 50, 50])
        E50, F50, V50 = spme(xp_, S["q"], H, [50, 50, 50], 4, P["beta"], P["fel"])
        m50 = force_metrics(F50, Fe)
        mtot50 = force_metrics(Ftot - R["F"]["PME_Recip"] + F50, Ftot - R["F"]["PME_Recip"] + Fe)
        dV52 = float(np.abs(R["V"]["PME_Recip"] - Ve).max())
        dV50 = float(np.abs(V50 - Ve).max())
        rec("T13_stock_pme_vs_exact_full", bool(np.isfinite(Ee) and mf["rel_l2"] < 0.05 and m50["rel_l2"] < 0.05),
            n_kvec=nk, E_exact=repr(Ee), E_spme_52_o4=repr(R["E"]["PME_Recip"]), E_spme_50_o4=repr(E50),
            dE52=float(R["E"]["PME_Recip"] - Ee), dE50=float(E50 - Ee), recip_force_52=mf, recip_force_50=m50,
            total_force_rel_l2_52=mtot["rel_l2"], total_force_rel_l2_50=mtot50["rel_l2"],
            dVir52_max=dV52, dVir50_max=dV50, vir_exact_diag=[float(Ve[i, i]) for i in range(3)],
            seconds=round(time.time() - t, 1))
        # T15 the meshes AA-V2 may use: the error against the exact sum falls with the spacing; mixed sizes work
        t = time.time()
        table = {}
        for K in ([48] * 3, [54] * 3, [60] * 3, [64] * 3, [54, 60, 64], [64, 48, 60]):
            Eg, Fg, Vg = spme(xp_, S["q"], H, K, 4, P["beta"], P["fel"])
            table["x".join(map(str, K))] = dict(force=force_metrics(Fg, Fe)["rel_l2"], dE=float(Eg - Ee),
                                                dVir=float(np.abs(Vg - Ve).max()))
        fr = {k: v["force"] for k, v in table.items()}
        e48, e52, e54, e60, e64 = (fr["48x48x48"], mf["rel_l2"], fr["54x54x54"], fr["60x60x60"], fr["64x64x64"])
        slope = math.log(e48 / e64) / math.log(64 / 48)
        rec("T15_general_meshes", e48 > e52 > e54 > e60 > e64 and 2.5 < slope < 5.5
            and e64 < fr["54x60x64"] < e54 and e64 < fr["64x48x60"] < e48, force_error_falls_as_h_to=round(slope, 2),
            table=table, force_52=mf["rel_l2"], seconds=round(time.time() - t, 1))
    # T16 repartitioned masses against the masses stock's grompp wrote into its .tpr (factor 3, 2026-12-23)
    Sh = repartition_masses(S, 3)
    got = {}
    for k in np.concatenate([np.arange(35), S["settles"][0, 0] + np.arange(3)]):
        got[round(float(Sh["mass"][k]), 4)] = got.get(round(float(Sh["mass"][k]), 4), 0) + 1
    want = {3.024: 24, 7.978: 9, 5.962: 1, 12.01: 1, 13.984: 1, 16.0: 1, 11.968: 1}
    same = all(np.array_equal(S[k], Sh[k]) for k in ("q", "tidx", "bonds", "bond_par", "cons", "cons_par", "settles",
                                                     "settle_par", "angles", "dihs", "pairs", "excl"))
    mol = np.bincount(S["molid"], weights=Sh["mass"] - S["mass"])
    refused = 0
    for bad in (0.5, 6.0):  # below 1; so large that a CH3 carbon would become too light
        try:
            repartition_masses(S, bad)
        except TopologyError:
            refused += 1
    rec("T16_mass_repartition", got == want and same and np.abs(mol).max() < 1e-12 and ndof(Sh) == ndof(S)
        and refused == 2, masses=got, molecule_mass_change=float(np.abs(mol).max()), refused=refused)
    res["_meta"] = dict(version=ORACLE_VERSION, seconds=round(time.time() - t0, 1),
                        n_pass=sum(1 for k, v in res.items() if not k.startswith("_") and v["ok"]),
                        n_fail=sum(1 for k, v in res.items() if not k.startswith("_") and not v["ok"]))
    return res


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _new_dir(p):
    p = Path(p)
    if p.exists():
        raise SystemExit(f"refusing to overwrite existing {p}")
    p.mkdir(parents=True)
    return p


def _write_json(path, obj):
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=False) + "\n")
    os.replace(tmp, path)


def cmd_selftest(a):
    out = _new_dir(a.out)
    res = selftest(a.inputs, out, a.opus, not a.no_full_exact)
    _write_json(out / "selftest.json", dict(oracle_sha256=sha256_file(__file__), results=res))
    print(json.dumps(res["_meta"]))
    return 0 if res["_meta"]["n_fail"] == 0 else 1


def cmd_make_ref(a):
    """Offline G0 reference bundle on pre_em: float32 coordinates (.gro exact round trip, .trr, raw .f32) and FP64
    per-term energies / forces / virials. Variants: <sys>_proj (waters on the exact SETTLE geometry; primary) and
    <sys>_raw (pre_em as shipped, SPC-like water geometry) for sys in ddao (+ w7018 with --water-only)."""
    out = _new_dir(a.out)
    T, S, x, H = load_inputs(a.inputs)
    gro_lines = (Path(a.inputs) / "pre_em.gro").read_text().splitlines()[2:2 + S["natoms"]]
    xp_ = settle_project(S, x, H)
    mdp = read_mdp(Path(a.inputs) / "md.mdp")
    grid = [int(g) for g in a.grid.split(",")]
    P = run_params(mdp, grid=grid, order=4)
    wat = np.where(np.array(S["moltype"]) == "SOL")[0]
    variants = [("ddao_proj", S, xp_, np.arange(S["natoms"])), ("ddao_raw", S, x, np.arange(S["natoms"]))]
    if a.water_only:
        Sw = subset_system(S, wat)
        variants += [("w7018_proj", Sw, xp_[wat], wat), ("w7018_raw", Sw, x[wat], wat)]
    manifest = {}
    for tag, Sv, xv, sel in variants:
        x32 = xv.astype(np.float32)
        H32 = H.astype(np.float32)
        bad = write_gro(out / f"g0_{tag}.gro", x32, H32, [gro_lines[i] for i in sel], title=f"aa_fp64_oracle G0 {tag}")
        if bad:
            raise SystemExit(f"{tag}: float32 .gro round trip failed for {bad} atoms")
        write_trr(out / f"g0_{tag}.trr", x32, H32)
        write_raw(out / f"g0_{tag}_x.f32", x32, "<f4")
        x64 = x32.astype(np.float64)
        H64 = H32.astype(np.float64)
        R = evaluate(Sv, x64, H64, P, True)
        for k in TERMS:
            if np.any(R["F"][k]):
                write_raw(out / f"g0_{tag}_F_{k}.f64", R["F"][k], "<f8")
        Ftot = sum(R["F"][k] for k in TERMS)
        write_raw(out / f"g0_{tag}_F_total.f64", Ftot, "<f8")
        gv = grouped_virials(R["V"])
        meta = dict(tag=tag, natoms=Sv["natoms"], n_solute=int(np.sum(np.array(Sv["moltype"]) != "SOL")),
                    ndof=ndof(Sv), box_nm=H64.tolist(), params=P, gmx_calcgrid=gmx_fft_grid(H64),
                    energies_fp64=R["E"], gmx_energies=gmx_energies(R["E"]),
                    nova_slots=dict(zip(NOVA_SLOTS, nova_slots(R["E"]))),
                    virial_terms={k: R["V"][k] for k in TERMS}, virial6_force=vir6(gv["virialForce"]),
                    virial6_pme=vir6(gv["virialPme"]), virial_total_no_constraint=gv["total_no_constraint"],
                    counts=R["counts"], timing=R["timing"], rms_force=float(np.sqrt((Ftot ** 2).sum(1).mean())),
                    files=dict(gro=f"g0_{tag}.gro", trr=f"g0_{tag}.trr", x_f32=f"g0_{tag}_x.f32",
                               F_total=f"g0_{tag}_F_total.f64", F_terms=f"g0_{tag}_F_<term>.f64 (nonzero terms)"))
        if a.grid_alt:
            K2 = [int(g) for g in a.grid_alt.split(",")]
            e2, f2, v2 = spme(x64, Sv["q"], H64, K2, 4, P["beta"], P["fel"])
            write_raw(out / f"g0_{tag}_F_PME_Recip_grid{K2[0]}.f64", f2, "<f8")
            meta["pme_alt_grid_sensitivity"] = dict(grid=K2, E=e2, virial=v2, note="not a stock grid")
        _write_json(out / f"g0_{tag}_ref.json", meta)
        manifest[tag] = dict(natoms=Sv["natoms"], potential=gmx_energies(R["E"])["Potential"])
        print(tag, json.dumps(_jsonable(gmx_energies(R["E"]))), flush=True)
    sums = {p.name: sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / "SHA256SUMS.txt").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()))
    _write_json(out / "manifest.json", dict(oracle=ORACLE_VERSION, oracle_sha256=sha256_file(__file__),
                                            inputs_pre_em_sha256=sha256_file(Path(a.inputs) / "pre_em.gro"),
                                            grid=grid, variants=manifest))
    return 0


def cmd_eval(a):
    T = parse_topology(a.top)
    S = build_system(T)
    mdp = read_mdp(a.mdp)
    P = run_params(mdp, grid=[int(g) for g in a.grid.split(",")] if a.grid else None, order=None)
    if a.coords.endswith(".trr"):
        fr = read_trr(a.coords)[a.frame]
        x, H = fr["x"], fr["box"]
    elif a.coords.endswith(".gro"):
        x, H, _, _ = read_gro(a.coords)
    else:
        x = np.fromfile(a.coords, dtype="<f4" if a.coords.endswith(".f32") else "<f8").reshape(-1, 3).astype(float)
        H = np.diag([float(v) for v in a.box.split(",")])
    R = evaluate(S, x, H, P, True)
    print(json.dumps(_jsonable(dict(gmx=gmx_energies(R["E"]), terms=R["E"], counts=R["counts"],
                                    virial=grouped_virials(R["V"]), timing=R["timing"])), indent=1))
    return 0


def cmd_step0(a):
    """Stock step-0 emulation from a zero-step .trr (x, v = v(-dt/2), optional f): KE, T, virials, pressure."""
    T = parse_topology(a.top)
    S = build_system(T)
    mdp = read_mdp(a.mdp)
    P = run_params(mdp, grid=[int(g) for g in a.grid.split(",")])
    fr = read_trr(a.trr)[a.frame]
    x, v, H = fr["x"], fr["v"], fr["box"]
    R = evaluate(S, x, H, P, True)
    F_or = sum(R["F"][k] for k in TERMS)
    gv = grouped_virials(R["V"])
    Vol = abs(np.linalg.det(H))
    out = dict(oracle=ORACLE_VERSION, trr_sha256=sha256_file(a.trr), natoms=S["natoms"], ndof=ndof(S),
               gmx_energies=gmx_energies(R["E"]), nova_slots=dict(zip(NOVA_SLOTS, nova_slots(R["E"]))),
               counts=R["counts"], virial_force=gv["virialForce"], virial_pme=gv["virialPme"])
    cases = [("oracle_forces", F_or)] + ([("trr_forces", fr["f"])] if "f" in fr else [])
    for tag, F in cases:
        st = leapfrog_step0(S, x, v, H, P, F, lincs=(a.lincs_order, a.lincs_iter), com_removal=False)
        out[f"{tag}.lincs_constr_rmsd"] = st.get("lincs_constr_rmsd")
        out[f"{tag}.lincs_max_rel_dev"] = st.get("lincs_max_rel_dev")
        for alg in ("exact", "stock_alg"):
            d = st[alg]
            vir_tot = gv["total_no_constraint"] + d["vir_constraint"]
            Pt = 2.0 / Vol * (d["ekin_tensor"] - vir_tot) * PRESFAC
            out[f"{tag}.{alg}"] = dict(KE_half_old=d["KE_half_old"], KE_half_new=d["KE_half_new"], KE_avg=d["KE_avg"],
                                       T_avg=d["T_avg"], vir_constraint=d["vir_constraint"], vir_total=vir_tot,
                                       pres_tensor=Pt, pres_scalar=float(np.trace(Pt) / 3.0))
    if "f" in fr:
        out["force_metrics_trr_vs_oracle"] = force_metrics(fr["f"], F_or)
    txt = json.dumps(_jsonable(out), indent=1)
    if a.out:
        if Path(a.out).exists():
            raise SystemExit(f"refusing to overwrite {a.out}")
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0


def cmd_to_gro(a):
    """trr frame -> fixed-width .gro whose coordinates parse back to the exact float32 trr values (engine input)."""
    fr = read_trr(a.trr)[a.frame]
    x32 = np.asarray(fr["x"], dtype=np.float32)
    H32 = np.asarray(fr["box"], dtype=np.float32)
    tl = Path(a.template).read_text().splitlines()[2:2 + len(x32)]
    if len(tl) != len(x32):
        raise SystemExit("template .gro has fewer atoms than the trr frame")
    bad = write_gro(a.out, x32, H32, tl, title=f"aa_fp64_oracle exact float32 frame {a.frame} of {Path(a.trr).name}")
    print(json.dumps(dict(out=a.out, natoms=len(x32), roundtrip_failures=bad,
                          sha256=sha256_file(a.out) if not bad else None)))
    return 0 if bad == 0 else 2


def cmd_compare(a):
    """Compare a test force array (raw .f32/.f64 or trr frame f) with a reference .f64 array."""
    Fr = np.fromfile(a.ref, dtype="<f8").reshape(-1, 3)
    if a.test.endswith(".trr"):
        Ft = read_trr(a.test)[a.frame]["f"]
    else:
        Ft = np.fromfile(a.test, dtype="<f4" if a.test.endswith(".f32") else "<f8").reshape(-1, 3).astype(float)
    print(json.dumps(force_metrics(Ft, Fr), indent=1))
    return 0


def cmd_check_list(a):
    """Pair-list completeness (k < count): every atom pair with r < radius must be covered by a listed entity pair."""
    x = np.fromfile(a.x, dtype="<f4").reshape(-1, 3).astype(float)
    H = np.diag([float(v) for v in a.box.split(",")])
    ent = np.fromfile(a.entity, dtype="<i4").astype(np.int64)
    lst = np.fromfile(a.list, dtype="<i4").astype(np.int64)
    count = int(lst[0])
    pairs = lst[1:1 + 2 * count].reshape(-1, 2)  # only entries k < count are valid
    have = np.unique(np.minimum(pairs[:, 0], pairs[:, 1]) * (ent.max() + 1) + np.maximum(pairs[:, 0], pairs[:, 1]))
    i, j, _, _ = find_pairs(x, H, float(a.radius))
    ei, ej = ent[i], ent[j]
    inter = ei != ej
    need = np.unique(np.minimum(ei[inter], ej[inter]) * (ent.max() + 1) + np.maximum(ei[inter], ej[inter]))
    missing = np.setdiff1d(need, have)
    print(json.dumps(dict(count=count, required_entity_pairs=int(len(need)), missing=int(len(missing)),
                          first_missing=[[int(m // (ent.max() + 1)), int(m % (ent.max() + 1))] for m in missing[:20]])))
    return 0 if len(missing) == 0 else 2


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("selftest")
    s.add_argument("--inputs", required=True, help="directory with SURF74 top/itp files and pre_em.gro")
    s.add_argument("--out", required=True)
    s.add_argument("--opus", default=str(Path(__file__).resolve().parent / "opus_ewald_ref.py"))
    s.add_argument("--no-full-exact", action="store_true")
    s.set_defaults(fn=cmd_selftest)
    s = sp.add_parser("make-ref")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--grid", default="52,52,52")
    s.add_argument("--grid-alt", default="", help="optional non-stock sensitivity grid, e.g. 48,48,48")
    s.add_argument("--water-only", action="store_true")
    s.set_defaults(fn=cmd_make_ref)
    s = sp.add_parser("eval")
    s.add_argument("--top", required=True)
    s.add_argument("--mdp", required=True)
    s.add_argument("--coords", required=True)
    s.add_argument("--box", default="")
    s.add_argument("--grid", default="")
    s.add_argument("--frame", type=int, default=0)
    s.set_defaults(fn=cmd_eval)
    s = sp.add_parser("step0")
    s.add_argument("--top", required=True)
    s.add_argument("--mdp", required=True)
    s.add_argument("--trr", required=True)
    s.add_argument("--grid", required=True, help="TPR fourier-nx,ny,nz")
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--lincs-order", type=int, default=4)
    s.add_argument("--lincs-iter", type=int, default=1)
    s.add_argument("--out", default="")
    s.set_defaults(fn=cmd_step0)
    s = sp.add_parser("to-gro")
    s.add_argument("--trr", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--template", required=True, help=".gro with the same atom order (names/residues copied)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_to_gro)
    s = sp.add_parser("compare")
    s.add_argument("--ref", required=True)
    s.add_argument("--test", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.set_defaults(fn=cmd_compare)
    s = sp.add_parser("check-list")
    s.add_argument("--x", required=True)
    s.add_argument("--box", required=True)
    s.add_argument("--entity", required=True, help="int32 per-atom list entity (molecule for waters, atom otherwise)")
    s.add_argument("--list", required=True, help="int32: count, then count entity pairs")
    s.add_argument("--radius", required=True)
    s.set_defaults(fn=cmd_check_list)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
