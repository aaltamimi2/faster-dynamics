#!/usr/bin/env python3
"""FP64 reference of the AA-v3 physics (ORION). NumPy and SciPy, one CPU core, no code shared with the engine or its loader.

It reads .top files with its own parser, resolves the parameters by grompp's rules, and computes energies, forces and virials of
  bonds, angles, Urey-Bradley, periodic dihedrals (1, 4, 9), Ryckaert-Bellemans (3) and Fourier (5), harmonic impropers (2), CMAP, 1-4 pairs,
  Lennard-Jones with potential-shift or force-switch, Ewald direct part, exclusions, smooth PME (order 4), background of a net charge,
  tail correction, 3-site and 4-site water (virtual site M), exact constraints and one leap-frog step.
`check-stock` compares all of this with a double precision GROMACS run of one step.

Conventions (contract, section 2): nm, ps, kJ/mol, e, g/mol; virial Xi = -1/2 sum dr F; P = 2/V (Ekin - Xi).
"""
import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.special import erf, erfc

VERSION = "aa_v3_fp64_oracle/1.0"
E_CHARGE, AVOGADRO, KB = 1.602176634e-19, 6.02214076e23, 1.380649e-23
EPS0 = 8.8541878128e-12 * 1e-9 * 1e3 / (E_CHARGE * E_CHARGE * AVOGADRO)
FC = 1.0 / (4.0 * math.pi * EPS0)                 # 138.935 kJ mol^-1 nm e^-2
BOLTZ = KB * AVOGADRO / 1e3
PRESFAC = 1.66053906660e-27 / 1e-28              # bar per kJ/mol/nm^3
V6 = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


class TopError(Exception):
    pass


# ================================================================================================= topology
def preprocess(path, defines, include_dirs, depth=0):
    """(text, file, line) of all active lines, with macros replaced and comments cut."""
    if depth > 30:
        raise TopError("includes nested too deeply")
    out, stack, pending = [], [], ""
    for no, raw in enumerate(Path(path).read_text().splitlines(), 1):
        line = pending + raw.split(";", 1)[0].rstrip()
        if line.endswith("\\"):
            pending = line[:-1] + " "
            continue
        pending = ""
        s = line.strip()
        if not s or s[0] == "*":                                  # the headers of the force fields are framed by stars
            continue
        if s[0] == "#":
            tok = s[1:].split()
            cmd = tok[0] if tok else ""
            if cmd in ("ifdef", "ifndef"):
                stack.append((tok[1] in defines) == (cmd == "ifdef"))
            elif cmd == "else":
                stack[-1] = not stack[-1]
            elif cmd == "endif":
                stack.pop()
            elif not all(stack):
                pass
            elif cmd == "define":
                defines[tok[1]] = " ".join(tok[2:])
            elif cmd == "undef":
                defines.pop(tok[1], None)
            elif cmd == "include":
                name = s.split(None, 1)[1].strip().strip('"<>')
                for d in [Path(path).parent, *map(Path, include_dirs)]:
                    if (d / name).is_file():
                        out += preprocess(d / name, defines, include_dirs, depth + 1)
                        break
                else:
                    raise TopError(f"{path}:{no}: include file {name} not found")
            else:
                raise TopError(f"{path}:{no}: unknown directive {s}")
        elif all(stack):
            out.append((" ".join(defines[w] if defines.get(w) else w for w in s.split()), str(path), no))
    if stack:
        raise TopError(f"{path}: #ifdef without #endif")
    return out


ATOMS_OF = {"bonds": 2, "pairs": 2, "constraints": 2, "angles": 3, "dihedrals": 4, "cmap": 5, "virtual_sites3": 4}


def parse_top(path, include_dirs=(), defines=None):
    T = dict(defaults=None, atomtypes={}, pairtypes={}, nonbond_params={}, bondtypes={}, angletypes={}, constrainttypes={},
             dihedraltypes=[], cmaptypes={}, moltypes={}, molecules=[])
    sec = mt = None
    for text, fn, no in preprocess(path, dict(defines or {}), include_dirs):
        m = re.match(r"^\[\s*(\w+)\s*\]", text)
        if m:
            sec = m.group(1).lower()
            continue
        t = text.split()
        try:
            if sec == "defaults":
                T["defaults"] = dict(func=int(t[0]), rule=int(t[1]), gen=len(t) > 2 and t[2].lower()[0] == "y",
                                     fLJ=float(t[3]) if len(t) > 3 else 1.0, fQQ=float(t[4]) if len(t) > 4 else 1.0)
            elif sec == "atomtypes":
                p = len(t) - 3
                if t[p] not in ("A", "D", "V", "S", "B"):
                    raise TopError("no particle type")
                bonded = t[1] if p >= 4 and not t[1].lstrip("-").isdigit() else t[0]
                T["atomtypes"][t[0]] = dict(bonded=bonded, mass=float(t[p - 2]), q=float(t[p - 1]), V=float(t[-2]), W=float(t[-1]))
            elif sec in ("pairtypes", "nonbond_params"):
                T[sec][frozenset(t[:2])] = (int(t[2]), float(t[3]), float(t[4]))
            elif sec in ("bondtypes", "constrainttypes"):
                T[sec][(frozenset(t[:2]), int(t[2]))] = [float(v) for v in t[3:]]
            elif sec == "angletypes":
                T[sec][(t[1], frozenset((t[0], t[2])), int(t[3]))] = [float(v) for v in t[4:]]
            elif sec == "dihedraltypes":
                short = len(t[2]) == 1 and t[2].isdigit()
                f = int(t[2] if short else t[4])
                if short:
                    names = (t[0], "X", "X", t[1]) if f == 2 else ("X", t[0], t[1], "X")
                else:
                    names = tuple(t[:4])
                f = 1 if f == 9 else f
                par = [float(v) for v in t[3 if short else 5:]]
                D = T[sec]
                if D and D[-1][0] == f and D[-1][1] == names:
                    D[-1][2].append(par)
                else:
                    D.append((f, names, [par]))
            elif sec == "cmaptypes":
                n = int(t[6]) * int(t[7])
                if t[5] != "1" or t[6] != t[7] or len(t) != 8 + n:
                    raise TopError("unexpected cmaptypes entry")
                T[sec][tuple(t[:5])] = np.array([float(v) for v in t[8:]]).reshape(int(t[6]), int(t[7]))
            elif sec == "moleculetype":
                mt = dict(name=t[0], nrexcl=int(t[1]), atoms=[], exclusions=[], settles=[], **{k: [] for k in ATOMS_OF})
                T["moltypes"][t[0]] = mt
            elif sec == "atoms":
                a = T["atomtypes"][t[1]]
                mt["atoms"].append(dict(type=t[1], name=t[4], q=float(t[6]) if len(t) > 6 else a["q"], m=float(t[7]) if len(t) > 7 else a["mass"]))
            elif sec in ATOMS_OF:
                n = ATOMS_OF[sec]
                mt[sec].append((tuple(int(v) - 1 for v in t[:n]), int(t[n]), [float(v) for v in t[n + 1:]]))
            elif sec == "settles":
                mt[sec].append((int(t[0]) - 1, float(t[2]), float(t[3])))
            elif sec == "exclusions":
                mt[sec].append([int(v) - 1 for v in t])
            elif sec == "molecules":
                T[sec].append((t[0], int(t[1])))
            elif sec not in ("system", "position_restraints", "implicit_genborn_params"):
                raise TopError(f"section [ {sec} ] is not supported")
        except (ValueError, IndexError, KeyError, TopError) as e:
            raise TopError(f"{fn}:{no}: [ {sec} ] {text[:80]}: {e!r}") from e
    return T


def lj_pair(T, a, b):
    """C6 and C12 of two atom types."""
    rule = T["defaults"]["rule"]
    own = T["nonbond_params"].get(frozenset((a, b)))
    if own:
        return (own[1], own[2]) if rule == 1 else (4 * own[2] * own[1] ** 6, 4 * own[2] * own[1] ** 12)
    A, B = T["atomtypes"][a], T["atomtypes"][b]
    if rule == 1:
        return math.sqrt(A["V"] * B["V"]), math.sqrt(A["W"] * B["W"])
    s = 0.5 * (A["V"] + B["V"]) if rule == 2 else math.sqrt(A["V"] * B["V"])
    e = math.sqrt(A["W"] * B["W"])
    return 4 * e * s ** 6, 4 * e * s ** 12


def find_dihedral(T, f, names):
    """The block with the most exact (not wildcard) matches, the first of equals; function 9 may have several lines."""
    best, score = None, -1
    for g, pat, rows in T["dihedraltypes"]:
        if g != (1 if f == 9 else f):
            continue
        for order in (names, names[::-1]):
            if all(p in ("X", n) for p, n in zip(pat, order)):
                k = sum(p != "X" for p in pat)
                if k > score:
                    best, score = rows, k
        if score == 4:
            break
    if best is None:
        raise TopError(f"no dihedraltypes for {names} function {f}")
    return best


def is_h(name):
    return name[:1].upper() == "H" or (name[:1].isdigit() and name[1:2].upper() == "H")


def build(T, constraints="h-bonds"):
    """All atoms and interactions in input order. Angles in radians."""
    d = T["defaults"]
    used = sorted({a["type"] for m, n in T["molecules"] if n for a in T["moltypes"][m]["atoms"]})
    tix = {t: k for k, t in enumerate(used)}
    c6, c12 = (np.array(v) for v in np.moveaxis(np.array([[lj_pair(T, a, b) for b in used] for a in used]), 2, 0))
    rows = {k: [] for k in ("bond", "angle", "ub", "dih", "imp", "rb", "cmap", "p14", "cons", "excl", "vsite", "settle")}
    q, mass, tid, names, mol, blocks = [], [], [], [], [], []
    tables, tableIx, off, nmol = [], {}, 0, 0
    for mname, count in T["molecules"]:
        M = T["moltypes"][mname]
        A = M["atoms"]
        n = len(A)
        L = {k: [] for k in rows}
        bt = [T["atomtypes"][a["type"]]["bonded"] for a in A]
        adj = [set() for _ in A]
        for (i, j), f, p in M["bonds"]:
            if f != 1:
                raise TopError(f"{mname}: bond function {f}")
            p = p or T["bondtypes"][(frozenset((bt[i], bt[j])), f)]
            adj[i].add(j), adj[j].add(i)
            if constraints == "all-bonds" or (constraints == "h-bonds" and (is_h(A[i]["name"]) or is_h(A[j]["name"]))):
                L["cons"].append((i, j, p[0]))
            else:
                L["bond"].append((i, j, p[0], p[1]))
        for (i, j), f, p in M["constraints"]:
            p = p or T["constrainttypes"][(frozenset((bt[i], bt[j])), f)]
            L["cons"].append((i, j, p[0]))
            if f == 1:
                adj[i].add(j), adj[j].add(i)
        for o, doh, dhh in M["settles"]:
            L["settle"].append((o, doh, dhh))
            for h in (o + 1, o + 2):
                adj[o].add(h), adj[h].add(o)
        for (i, j, k), f, p in M["angles"]:
            p = p or T["angletypes"].get((bt[j], frozenset((bt[i], bt[k])), f))
            if p is None:
                raise TopError(f"{mname}: no angletypes for {bt[i]} {bt[j]} {bt[k]} function {f}")
            if f == 1:
                L["angle"].append((i, j, k, math.radians(p[0]), p[1]))
            elif f == 5:
                L["ub"].append((i, j, k, math.radians(p[0]), p[1], p[2], p[3]))
            else:
                raise TopError(f"{mname}: angle function {f}")
        for ix, f, p in M["dihedrals"]:
            for r in ([p] if p else find_dihedral(T, f, tuple(bt[a] for a in ix))):
                if f in (1, 4, 9):
                    L["dih"].append((*ix, math.radians(r[0]), r[1], round(r[2]), float(f == 4)))
                elif f == 2:
                    L["imp"].append((*ix, math.radians(r[0]), r[1]))
                elif f == 3:
                    L["rb"].append((*ix, *r[:6]))
                elif f == 5:
                    f1, f2, f3, f4 = (r + [0.0] * 4)[:4]
                    L["rb"].append((*ix, f2 + 0.5 * (f1 + f3), 0.5 * (3 * f3 - f1), 4 * f4 - f2, -2 * f3, -4 * f4, 0.0))
                else:
                    raise TopError(f"{mname}: dihedral function {f}")
        for ix, f, _ in M["cmap"]:
            key = tuple(bt[a] for a in ix)
            if key not in tableIx:
                tableIx[key] = len(tables)
                tables.append(T["cmaptypes"][key])
            L["cmap"].append((*ix, tableIx[key]))
        for (i, j), f, p in M["pairs"]:
            if f != 1:
                raise TopError(f"{mname}: pair function {f}")
            a, b = A[i]["type"], A[j]["type"]
            own = T["pairtypes"].get(frozenset((a, b)))
            conv = (lambda v, w: (v, w)) if d["rule"] == 1 else (lambda v, w: (4 * w * v ** 6, 4 * w * v ** 12))
            if p:
                c = conv(p[0], p[1])
            elif own:
                c = conv(own[1], own[2])
            elif d["gen"]:
                c = tuple(d["fLJ"] * v for v in lj_pair(T, a, b))
            else:
                raise TopError(f"{mname}: no pairtypes for {a} {b}")
            L["p14"].append((i, j, c[0], c[1], d["fQQ"] * FC * A[i]["q"] * A[j]["q"]))
        for (s, i, j, k), f, p in M["virtual_sites3"]:
            if f != 1:
                raise TopError(f"{mname}: virtual_sites3 function {f}")
            L["vsite"].append((s, i, j, k, p[0], p[1]))
        ex = set()
        for s in range(n):
            seen = front = {s}
            for _ in range(M["nrexcl"]):
                front = {b for a in front for b in adj[a]} - seen
                seen = seen | front
            ex |= {(min(s, t), max(s, t)) for t in seen if t != s}
        for g in M["exclusions"]:
            ex |= {(min(g[0], t), max(g[0], t)) for t in g[1:] if t != g[0]}
        L["excl"] = sorted(ex)
        at = off + n * np.arange(count)
        width = dict(bond=2, angle=3, ub=3, dih=4, imp=4, rb=4, cmap=5, p14=2, cons=2, excl=2, vsite=4, settle=1)
        for k, v in L.items():
            if v:
                a = np.array(v, dtype=float)
                b = np.tile(a, (count, 1))
                b[:, :width[k]] += np.repeat(at, len(a))[:, None]
                rows[k].append(b)
        q.append(np.tile([a["q"] for a in A], count))
        mass.append(np.tile([a["m"] for a in A], count))
        tid.append(np.tile([tix[a["type"]] for a in A], count))
        names += [a["name"] for a in A] * count
        mol.append(np.repeat(np.arange(nmol, nmol + count), n))
        blocks.append((mname, count, n, off))
        off, nmol = off + n * count, nmol + count
    S = dict(n=off, q=np.concatenate(q), m=np.concatenate(mass), t=np.concatenate(tid), names=names, mol=np.concatenate(mol), types=used,
             c6=c6, c12=c12, blocks=blocks, cmap_grid=np.array(tables))
    width = dict(bond=(2, 2), angle=(3, 2), ub=(3, 4), dih=(4, 4), imp=(4, 2), rb=(4, 6), cmap=(5, 1), p14=(2, 3), cons=(2, 1), excl=(2, 0),
                 vsite=(4, 2), settle=(1, 2))
    for k, (a, b) in width.items():
        v = np.concatenate(rows[k]) if rows[k] else np.zeros((0, a + b))
        S[k], S[k + "_p"] = v[:, :a].astype(np.int64), v[:, a:]
    e = S["excl"]
    S["excl_key"] = np.unique(e.min(axis=1) * off + e.max(axis=1))
    S["excl"] = np.stack([S["excl_key"] // off, S["excl_key"] % off], axis=1)
    return S


# ================================================================================================= bonded terms
def mic(d, L):
    return d - L * np.rint(d / L)


def unwrap(x, ix, L):
    """Positions [term, atom, 3] of the atoms of each term, each beside the one before."""
    u = x[ix].copy()
    for k in range(1, ix.shape[1]):
        u[:, k] = u[:, k - 1] + mic(u[:, k] - u[:, k - 1], L)
    return u


def book(F, ix, u, f):
    """Adds the forces f [term, atom, 3] and returns the virial."""
    for k in range(ix.shape[1]):
        np.add.at(F, ix[:, k], f[:, k])
    return -0.5 * np.einsum("tka,tkb->ab", u - u[:, :1], f)


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def e_bond(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    d = u[:, 0] - u[:, 1]
    r = np.sqrt(dot(d, d))
    g = (-p[:, 1] * (r - p[:, 0]) / r)[:, None] * d
    return 0.5 * np.sum(p[:, 1] * (r - p[:, 0]) ** 2), book(F, ix, u, np.stack([g, -g], 1))


def angle_forces(u, dVdt):
    a, b = u[:, 0] - u[:, 1], u[:, 2] - u[:, 1]
    ra, rb = np.sqrt(dot(a, a)), np.sqrt(dot(b, b))
    a, b = a / ra[:, None], b / rb[:, None]
    c, s = dot(a, b), np.linalg.norm(np.cross(a, b), axis=1)
    fa = (dVdt / (ra * s))[:, None] * (b - c[:, None] * a)
    fb = (dVdt / (rb * s))[:, None] * (a - c[:, None] * b)
    return np.stack([fa, -fa - fb, fb], 1)


def theta(u):
    a, b = u[:, 0] - u[:, 1], u[:, 2] - u[:, 1]
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), dot(a, b))


def e_angle(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    t = theta(u) - p[:, 0]
    return 0.5 * np.sum(p[:, 1] * t * t), book(F, ix, u, angle_forces(u, p[:, 1] * t))


def e_ub(x, L, ix, p, F):
    e1, w1 = e_angle(x, L, ix, p[:, :2], F)
    e2, w2 = e_bond(x, L, ix[:, [0, 2]], p[:, 2:], F)
    return e1 + e2, w1 + w2


def torsion(u):
    """phi (trans = 180 degrees) and its derivatives with respect to the four atoms."""
    a, b, c = u[:, 1] - u[:, 0], u[:, 2] - u[:, 1], u[:, 3] - u[:, 2]
    m, n = np.cross(a, b), np.cross(b, c)
    lb = np.sqrt(dot(b, b))
    phi = np.arctan2(lb * dot(a, n), dot(m, n))
    di = -(lb / dot(m, m))[:, None] * m
    dl = (lb / dot(n, n))[:, None] * n
    s, t = (dot(a, b) / lb ** 2)[:, None], (dot(c, b) / lb ** 2)[:, None]
    dj = -(1.0 + s) * di + t * dl
    return phi, np.stack([di, dj, -di - dj - dl, dl], 1)


def e_dih(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    phi, g = torsion(u)
    arg = p[:, 2] * phi - p[:, 0]
    e = p[:, 1] * (1.0 + np.cos(arg))
    w = book(F, ix, u, (p[:, 1] * p[:, 2] * np.sin(arg))[:, None, None] * g)
    imp = p[:, 3] > 0
    return e[~imp].sum(), e[imp].sum(), w


def e_imp(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    phi, g = torsion(u)
    d = phi - p[:, 0]
    d -= 2 * np.pi * np.rint(d / (2 * np.pi))
    return 0.5 * np.sum(p[:, 1] * d * d), book(F, ix, u, (-p[:, 1] * d)[:, None, None] * g)


def e_rb(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    phi, g = torsion(u)
    c, s = np.cos(phi - np.pi), np.sin(phi - np.pi)
    k = np.arange(6)
    e = np.sum(p * c[:, None] ** k)
    dVdc = np.sum(p[:, 1:] * k[1:] * c[:, None] ** (k[1:] - 1), axis=1)
    return e, book(F, ix, u, (dVdc * s)[:, None, None] * g)


def cmap_cells(grid):
    """16 coefficients of every cell, [phi cell, psi cell, power of t, power of u]; grompp's splines: natural ones on the doubled grid."""
    n = len(grid)
    h = 360.0 / n
    k = (np.arange(2 * n) + n // 2) % n
    at = -180.0 - h * n / 2 + h * np.arange(2 * n)
    big, node = grid[np.ix_(k, k)], at[n // 2:n // 2 + n]
    spl = CubicSpline(at, big, axis=1, bc_type="natural")
    dpsi = spl(node, 1)                                         # [2 n, n]
    dphi = CubicSpline(at, big[:, n // 2:n // 2 + n], axis=0, bc_type="natural")(node, 1)
    both = CubicSpline(at, dpsi, axis=0, bc_type="natural")(node, 1)
    dpsi = dpsi[n // 2:n // 2 + n]
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [-3, 3, -2, -1], [2, -2, 1, 1]], float)  # Hermite: values at 0 and 1, slopes at 0 and 1
    r = lambda v, a, b: np.roll(v, (-a, -b), (0, 1))
    M = np.empty((n, n, 4, 4))
    for a in (0, 1):
        for b in (0, 1):
            M[..., a, b] = r(grid, a, b)
            M[..., a + 2, b] = r(dphi, a, b) * h
            M[..., a, b + 2] = r(dpsi, a, b) * h
            M[..., a + 2, b + 2] = r(both, a, b) * h * h
    return np.einsum("im,pqmn,jn->pqij", H, M, H)


def e_cmap(x, L, ix, p, F, cells):
    if not len(ix):
        return 0.0, np.zeros((3, 3))
    u = unwrap(x, ix, L)
    phi, g1 = torsion(u[:, :4])
    psi, g2 = torsion(u[:, 1:])
    n = cells.shape[1]
    h = 2 * np.pi / n
    a, b = (phi + np.pi) / h, (psi + np.pi) / h
    ka, kb = np.floor(a).astype(int) % n, np.floor(b).astype(int) % n
    t, s = a - np.floor(a), b - np.floor(b)
    C = cells[p[:, 0].astype(int), ka, kb]
    k = np.arange(4)
    T, U = t[:, None] ** k, s[:, None] ** k
    dT = np.concatenate([np.zeros((len(t), 1)), k[1:] * t[:, None] ** (k[1:] - 1)], 1)
    dU = np.concatenate([np.zeros((len(t), 1)), k[1:] * s[:, None] ** (k[1:] - 1)], 1)
    e = np.einsum("tij,ti,tj->t", C, T, U)
    d1, d2 = np.einsum("tij,ti,tj->t", C, dT, U) / h, np.einsum("tij,ti,tj->t", C, T, dU) / h
    f = np.zeros_like(u)
    f[:, :4] -= d1[:, None, None] * g1
    f[:, 1:] -= d2[:, None, None] * g2
    return e.sum(), book(F, ix, u, f)


def e_p14(x, L, ix, p, F):
    u = unwrap(x, ix, L)
    d = u[:, 0] - u[:, 1]
    r2 = dot(d, d)
    i6, ir = r2 ** -3, r2 ** -0.5
    g = ((12 * p[:, 1] * i6 * i6 - 6 * p[:, 0] * i6 + p[:, 2] * ir) / r2)[:, None] * d
    return np.sum(p[:, 1] * i6 * i6 - p[:, 0] * i6), np.sum(p[:, 2] * ir), book(F, ix, u, np.stack([g, -g], 1))


# ================================================================================================= long-range and pair forces
def ewald_beta(rc, rtol, real=float):
    """grompp's bisection; real = np.float32 repeats that of a mixed precision build."""
    f = (lambda v: float(np.float32(v))) if real is np.float32 else float
    rc, rtol, b = f(rc), f(rtol), 5.0
    while f(math.erfc(f(b * rc))) > rtol:
        b *= 2
    lo, hi = 0.0, b
    for _ in range(60):
        b = f(0.5 * f(lo + hi))
        if f(math.erfc(f(b * rc))) > rtol:
            lo = b
        else:
            hi = b
    return b


def force_switch(p, r1, rc):
    A = -p * ((p + 4) * rc - (p + 1) * r1) / (rc ** (p + 2) * (rc - r1) ** 2)
    B = p * ((p + 3) * rc - (p + 1) * r1) / (rc ** (p + 2) * (rc - r1) ** 3)
    return A, B, rc ** -p - A / 3 * (rc - r1) ** 3 - B / 4 * (rc - r1) ** 4


def lj_shape(r, p, P):
    """-dPhi/dr and Phi of r^-p with the modifier of the run."""
    f, v = p * r ** (-p - 1), r ** -p
    if P["switch"]:
        A, B, C = force_switch(p, P["switch"], P["rc"])
        s = np.maximum(r - P["switch"], 0.0)
        return f + A * s ** 2 + B * s ** 3, v - A / 3 * s ** 3 - B / 4 * s ** 4 - C
    return f, v - P["rc"] ** -p


def e_pairs(S, x, L, P, F, chunk=2_000_000):
    """Lennard-Jones and direct Coulomb of all pairs below rc that are not excluded; then the excluded pairs."""
    rc, beta, n = P["rc"], P["beta"], S["n"]
    y = np.mod(x, L)
    y[y >= L[None].repeat(n, 0)] = 0.0
    ij = cKDTree(y, boxsize=L).query_pairs(rc * (1 + 1e-12), output_type="ndarray").astype(np.int64)
    ij.sort(axis=1)
    keep = ~np.isin(ij[:, 0] * n + ij[:, 1], S["excl_key"], assume_unique=False)
    ij = ij[keep]
    eLJ = eC = 0.0
    W = np.zeros((3, 3))
    for a in range(0, len(ij), chunk):
        i, j = ij[a:a + chunk].T
        d = mic(x[i] - x[j], L)
        r = np.sqrt(dot(d, d))
        ok = r < rc
        i, j, d, r = i[ok], j[ok], d[ok], r[ok]
        c6, c12, qq = S["c6"][S["t"][i], S["t"][j]], S["c12"][S["t"][i], S["t"][j]], FC * S["q"][i] * S["q"][j]
        f6, v6 = lj_shape(r, 6, P)
        f12, v12 = lj_shape(r, 12, P)
        ec = erfc(beta * r) / r
        eLJ += np.sum(c12 * v12 - c6 * v6)
        eC += np.sum(qq * (ec - math.erfc(beta * rc) / rc))
        g = ((c12 * f12 - c6 * f6 + qq * (ec + 2 * beta / math.sqrt(math.pi) * np.exp(-(beta * r) ** 2)) / r) / r)[:, None] * d
        for k in range(3):
            F[:, k] += np.bincount(i, g[:, k], n) - np.bincount(j, g[:, k], n)
        W -= 0.5 * d.T @ g
    i, j = S["excl"].T
    d = mic(x[i] - x[j], L)
    r = np.sqrt(dot(d, d))
    far = int(np.sum(r >= rc))
    qq = FC * S["q"][i] * S["q"][j]
    eX = -np.sum(qq * erf(beta * r) / r)
    g = (qq * (2 * beta / math.sqrt(math.pi) * np.exp(-(beta * r) ** 2) - erf(beta * r) / r) / r ** 2)[:, None] * d
    for k in range(3):
        F[:, k] += np.bincount(i, g[:, k], n) - np.bincount(j, g[:, k], n)
    W -= 0.5 * d.T @ g
    return eLJ, eC, eX, W, dict(pairs=len(ij), excluded_beyond_rc=far)


def e_mesh(S, x, L, P, F):
    """Smooth PME with splines of order 4 on the mesh of the run: energy, forces, virial."""
    K, beta, q = np.array(P["grid"]), P["beta"], S["q"]
    use = np.nonzero(q)[0]
    s = np.mod(x[use] / L, 1.0) * K
    k0 = np.floor(s).astype(int)
    w = s - k0
    # M4 at w + 3 - j for the node k0 - 3 + 1 + j ... : weights of the nodes k0 .. k0 + 3 in stock's order; a common shift cancels
    th = np.stack([(1 - w) ** 3 / 6, (3 * w ** 3 - 6 * w ** 2 + 4) / 6, (-3 * w ** 3 + 3 * w ** 2 + 3 * w + 1) / 6, w ** 3 / 6], 1)  # [atom, 4, xyz]
    dth = np.stack([-(1 - w) ** 2 / 2, (9 * w ** 2 - 12 * w) / 6, (-9 * w ** 2 + 6 * w + 3) / 6, w ** 2 / 2], 1)
    ix = [(k0[:, None, d] + np.arange(4)) % K[d] for d in range(3)]
    flat = ((ix[0][:, :, None, None] * K[1] + ix[1][:, None, :, None]) * K[2] + ix[2][:, None, None, :]).reshape(len(use), 64)
    wt = np.einsum("ai,aj,ak->aijk", th[..., 0], th[..., 1], th[..., 2]).reshape(len(use), 64)
    Q = np.bincount(flat.ravel(), (q[use, None] * wt).ravel(), K.prod()).reshape(K)
    G = np.fft.rfftn(Q)
    V = L.prod()
    bsq = []
    for d in range(3):
        m = np.arange(K[d])
        den = sum(c * np.exp(2j * np.pi * m * j / K[d]) for j, c in enumerate((1 / 6, 4 / 6, 1 / 6)))
        bsq.append(1.0 / np.abs(den) ** 2)
    m = [np.fft.fftfreq(K[0], 1 / K[0]), np.fft.fftfreq(K[1], 1 / K[1]), np.arange(K[2] // 2 + 1)]
    mx, my, mz = np.meshgrid(*[m[d] / L[d] for d in range(3)], indexing="ij")
    m2 = mx ** 2 + my ** 2 + mz ** 2
    m2[0, 0, 0] = 1.0
    B = bsq[0][:, None, None] * bsq[1][None, :, None] * bsq[2][None, None, :K[2] // 2 + 1]
    infl = FC / (math.pi * V) * np.exp(-(math.pi / beta) ** 2 * m2) / m2 * B
    infl[0, 0, 0] = 0.0
    dbl = np.full(K[2] // 2 + 1, 2.0)
    dbl[0] = 1.0
    if K[2] % 2 == 0:
        dbl[-1] = 1.0
    ek = 0.5 * infl * np.abs(G) ** 2 * dbl
    vf = 2.0 * (1.0 / m2 + (math.pi / beta) ** 2)
    W = np.zeros((3, 3))
    mm = (mx, my, mz)
    for a in range(3):
        for b in range(3):
            W[a, b] = -0.5 * np.sum(ek * ((a == b) - vf * mm[a] * mm[b]))
    pot = np.fft.irfftn(infl * G, s=K, axes=(0, 1, 2)) * K.prod()
    pv = pot.ravel()[flat].reshape(len(use), 4, 4, 4)
    for d in range(3):
        t = [th[..., c] if c != d else dth[..., c] for c in range(3)]
        F[use, d] -= q[use] * K[d] / L[d] * np.einsum("aijk,ai,aj,ak->a", pv, *t)
    return ek.sum(), W


def lj_tail(S, P, V):
    """DispCorr = EnerPres: energy in kJ/mol and pressure in bar, for potential-shift or force-switch."""
    n = np.bincount(S["t"], minlength=len(S["types"])).astype(float)
    pairs = n.sum() * (n.sum() - 1) / 2 - len(S["excl"])
    c = 0.5 * (n @ S["c6"] @ n - n @ np.diag(S["c6"]))
    c -= S["c6"][S["t"][S["excl"][:, 0]], S["t"][S["excl"][:, 1]]].sum()
    c /= pairs
    rc, r1, N = P["rc"], P["switch"] or P["rc"], n.sum()
    # what the pair kernel adds to or leaves out of -1/r^6
    shift = force_switch(6, r1, rc)[2] if P["switch"] else rc ** -6
    e = 4 * math.pi * (r1 ** 3 / 3 * -shift) - 4 * math.pi / (3 * r1 ** 3)
    w = 8 * math.pi / r1 ** 3
    if P["switch"]:
        r = np.linspace(r1, rc, 20001)
        f, v = lj_shape(r, 6, P)
        simpson = lambda y: (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()) * (r[1] - r[0]) / 3
        e += simpson(4 * math.pi * r ** 2 * v)
        w -= simpson(4 * math.pi * r ** 3 * f)
    return 0.5 * N * c * (N / V * e + shift), -PRESFAC * N * N / (V * V) * c * w / 6, c


# ================================================================================================= all terms together
def place_sites(S, x, L):
    if len(S["vsite"]):
        s, i, j, k = S["vsite"].T
        a, b = S["vsite_p"].T
        x = x.copy()
        x[s] = x[i] + a[:, None] * mic(x[j] - x[i], L) + b[:, None] * mic(x[k] - x[i], L)
    return x


def spread_sites(S, F):
    if len(S["vsite"]):
        s, i, j, k = S["vsite"].T
        a, b = (v[:, None] for v in S["vsite_p"].T)
        f = F[s].copy()
        np.add.at(F, i, (1 - a - b) * f), np.add.at(F, j, a * f), np.add.at(F, k, b * f)
        F[s] = 0.0


def evaluate(S, x, L, P):
    """Energies by name, forces on all atoms (none left on virtual sites), virials by origin."""
    L = np.asarray(L, float)
    x = place_sites(S, np.asarray(x, float), L)
    F = {k: np.zeros((S["n"], 3)) for k in ("bond", "angle", "ub", "dih", "imp", "rb", "cmap", "p14", "pair", "mesh")}
    E, W = {}, {}
    E["Bond"], W["bond"] = e_bond(x, L, S["bond"], S["bond_p"], F["bond"])
    E["Angle"], W["angle"] = e_angle(x, L, S["angle"], S["angle_p"], F["angle"])
    E["U-B"], W["ub"] = e_ub(x, L, S["ub"], S["ub_p"], F["ub"])
    E["Proper Dih."], E["Per. Imp. Dih."], W["dih"] = e_dih(x, L, S["dih"], S["dih_p"], F["dih"])
    E["Improper Dih."], W["imp"] = e_imp(x, L, S["imp"], S["imp_p"], F["imp"])
    E["Ryckaert-Bell."], W["rb"] = e_rb(x, L, S["rb"], S["rb_p"], F["rb"])
    if "cmap_cells" not in S:
        S["cmap_cells"] = np.array([cmap_cells(g) for g in S["cmap_grid"]])
    E["CMAP Dih."], W["cmap"] = e_cmap(x, L, S["cmap"], S["cmap_p"], F["cmap"], S["cmap_cells"])
    E["LJ-14"], E["Coulomb-14"], W["p14"] = e_p14(x, L, S["p14"], S["p14_p"], F["p14"])
    E["LJ (SR)"], cd, cx, W["pair"], info = e_pairs(S, x, L, P, F["pair"])
    q = S["q"]
    self_e = -FC * P["beta"] / math.sqrt(math.pi) * np.sum(q * q)
    bg = -FC * math.pi * q.sum() ** 2 / (2 * L.prod() * P["beta"] ** 2)
    rec, W["mesh"] = e_mesh(S, x, L, P, F["mesh"])
    E["Coulomb (SR)"], E["Coul. recip."] = cd + cx + self_e, rec + bg
    W["mesh"] = W["mesh"] + np.eye(3) * (-bg / L.prod() if P.get("stock_background", True) else -0.5 * bg)
    dc = (0.0, 0.0, 0.0)
    if P.get("dispcorr"):
        dc = lj_tail(S, P, L.prod())
        E["Disper. corr."] = dc[0]
    for f in F.values():
        spread_sites(S, f)
    E["Potential"] = sum(E.values())
    parts = dict(coul_direct=cd, coul_excluded=cx, coul_self=self_e, mesh=rec, background=bg)
    return dict(E=E, F=sum(F.values()), F_parts=F, W=W, parts=parts, pdc=dc[1], avc6=dc[2], info=info, x=x)


# ================================================================================================= constraints, one step
def constraint_groups(S):
    """Constraints of the run (waters as three) as groups of coupled ones: list of (atom pairs [g, c, 2], lengths [g, c])."""
    ci, cd = S["cons"], S["cons_p"][:, 0]
    if len(S["settle"]):
        o = S["settle"][:, 0]
        doh, dhh = S["settle_p"].T
        ci = np.concatenate([ci, np.stack([o, o + 1], 1), np.stack([o, o + 2], 1), np.stack([o + 1, o + 2], 1)])
        cd = np.concatenate([cd, doh, doh, dhh])
    root = np.arange(S["n"])

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for a, b in ci:
        ra, rb = find(a), find(b)
        root[max(ra, rb)] = min(ra, rb)
    top = np.array([find(a) for a in ci[:, 0]]) if len(ci) else np.zeros(0, int)
    order = np.argsort(top, kind="stable")
    _, start, size = np.unique(top[order], return_index=True, return_counts=True)
    atoms = np.unique(np.concatenate([np.stack([top, ci[:, k]], 1) for k in (0, 1)]), axis=0) if len(ci) else np.zeros((0, 2), int)
    natoms = np.unique(atoms[:, 0], return_counts=True)[1]                            # a water and a CH3 both have 3 constraints
    out = []
    for c, a in np.unique(np.stack([size, natoms], 1), axis=0):
        at = start[(size == c) & (natoms == a)]
        pick = order[at[:, None] + np.arange(c)]
        out.append((ci[pick], cd[pick]))
    return out


def constrain(S, x0, xu, L, groups=None, rounds=60):
    """Exact solution: every constraint pushes along its direction in x0 until all lengths are right (what SETTLE solves and LINCS approaches)."""
    im = np.divide(1.0, S["m"], out=np.zeros(S["n"]), where=S["m"] > 0)
    x, worst = xu.copy(), 0.0
    for ix, d in groups if groups is not None else constraint_groups(S):
        i, j = ix[..., 0], ix[..., 1]
        s = mic(x0[i] - x0[j], L)                                                     # [g, c, 3]
        same = lambda a, b: (a[:, :, None] == b[:, None, :]).astype(float)
        # how the vector of constraint c moves when constraint e pushes with 1
        A = im[i][:, :, None] * (same(i, i) - same(i, j)) - im[j][:, :, None] * (same(j, i) - same(j, j))
        r0 = mic(xu[i] - xu[j], L)
        lam = np.zeros(d.shape)
        for _ in range(rounds):
            r = r0 + np.einsum("gce,ge,gek->gck", A, lam, s)
            err = np.einsum("gck,gck->gc", r, r) - d * d
            if np.max(np.abs(err) / d ** 2) < 1e-15:
                break
            J = 2 * np.einsum("gck,gek,gce->gce", r, s, A)
            lam -= np.linalg.solve(J, err[..., None])[..., 0]
        worst = max(worst, float(np.max(np.abs(err) / d ** 2)))
        push = lam[..., None] * s
        np.add.at(x, i, im[i][..., None] * push), np.add.at(x, j, -im[j][..., None] * push)
    return x, worst


def leapfrog(S, x, v, F, L, dt, groups=None):
    """One step from x(t), v(t - dt/2): x(t + dt), v(t + dt/2), constraint virial, both kinetic energy tensors."""
    m = S["m"][:, None]
    im = np.divide(1.0, m, out=np.zeros_like(m), where=m > 0)
    vu = v + F * im * dt
    xu = x + vu * dt
    xc, worst = constrain(S, x, xu, L, groups)
    push = (xc - xu) / dt
    vn = vu + push
    # forces of the constraints and the virial, with the atoms of a group beside its first atom
    W = np.zeros((3, 3))
    for ix, _ in groups if groups is not None else constraint_groups(S):
        atoms = np.array([np.unique(g) for g in ix.reshape(len(ix), -1)])
        u = mic(x[atoms] - x[atoms[:, :1]], L)
        W -= 0.5 * np.einsum("gka,gkb->ab", u, S["m"][atoms][..., None] * push[atoms] / dt)
    ke = lambda w: 0.5 * (m * w).T @ w
    vn[S["m"] == 0] = 0.0
    return place_sites(S, xc, L), vn, W, ke(v), ke(vn), worst


# ================================================================================================= files of GROMACS
def read_trr(path):
    """Frames of a .trr in either precision: list of dict(step, t, box, x, v, f)."""
    b, at, out = Path(path).read_bytes(), 0, []
    while at < len(b):
        magic, slen = struct.unpack_from(">ii", b, at)
        if magic != 1993:
            raise ValueError("not a .trr frame")
        n = struct.unpack_from(">i", b, at + 8)[0]
        at += 12 + (n + 3) // 4 * 4
        h = struct.unpack_from(">13i", b, at)
        at += 52
        box, vir, pres, xs, vs, fs, natoms, step = h[2], h[3], h[4], h[7], h[8], h[9], h[10], h[11]
        wide = box == 72 or max(xs, vs, fs) == natoms * 24
        t = struct.unpack_from(">dd" if wide else ">ff", b, at)[0]
        at += 16 if wide else 8
        ty, fr = ">f8" if wide else ">f4", dict(step=step, t=t)
        for key, size, shape in (("box", box, (3, 3)), ("vir", vir, (3, 3)), ("pres", pres, (3, 3)), ("x", xs, (-1, 3)), ("v", vs, (-1, 3)), ("f", fs, (-1, 3))):
            if size:
                fr[key] = np.frombuffer(b, ty, size // int(ty[-1]), at).reshape(shape).astype(float)
                at += size
        out.append(fr)
    return out


def read_xvg(path):
    names, rows = [], []
    for line in Path(path).read_text().splitlines():
        m = re.match(r'@ s\d+ legend "(.*)"', line)
        if m:
            names.append(m.group(1))
        elif line and line[0] not in "#@":
            rows.append([float(v) for v in line.split()])
    return [dict(zip(names, r[1:]), t=r[0]) for r in rows]


def read_mdp(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        k, eq, v = line.split(";", 1)[0].partition("=")
        if eq:
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def run_params(mdp, real=float):
    rc = float(mdp["rcoulomb"])
    if float(mdp["rvdw"]) != rc:
        raise ValueError("rcoulomb and rvdw differ")
    mod = mdp.get("vdw-modifier", "Potential-shift").lower()
    if mod not in ("potential-shift", "force-switch"):
        raise ValueError(f"vdw-modifier {mod}")
    return dict(rc=rc, switch=float(mdp["rvdw-switch"]) if mod == "force-switch" else 0.0, beta=ewald_beta(rc, float(mdp.get("ewald-rtol", 1e-5)), real),
                grid=[int(mdp[f"fourier-n{d}"]) for d in "xyz"], dispcorr=mdp.get("dispcorr", "no").lower() == "enerpres",
                dt=float(mdp.get("dt", 0.001)))


# ================================================================================================= commands
def check_stock(a):
    """One step of stock GROMACS in double precision against this file."""
    top = Path(a.dir)
    S = build(parse_top(top / "topol.top", a.include), "h-bonds")
    P = run_params(read_mdp(top / f"{a.run}.mdp"))
    fr, en = read_trr(top / f"{a.run}.trr"), read_xvg(top / f"{a.run}.xvg")
    L = np.diag(fr[0]["box"])
    rep, bad = {}, []

    def line(name, mine, stock, limit, unit=""):
        err = abs(mine - stock)
        ok = err <= limit
        rep[name] = dict(oracle=float(mine), stock=float(stock), diff=float(mine - stock), limit=float(limit), ok=bool(ok))
        if not ok:
            bad.append(name)
        print(f"  {name:24s} {mine:22.10f} {stock:22.10f} {mine - stock:11.2e} {'' if ok else '  <-- limit %.1e' % limit} {unit}")

    groups = constraint_groups(S)
    print(f"{a.dir}: {S['n']} atoms, terms " + ", ".join(f"{k} {len(S[k])}" for k in ("bond", "angle", "ub", "dih", "imp", "rb", "cmap", "p14", "cons", "settle", "vsite", "excl") if len(S[k])))
    for k in range(len(fr)):
        R = evaluate(S, fr[k]["x"], L, P)
        e = next((r for r in en if abs(r["t"] - fr[k]["t"]) < 1e-6), {})
        print(f" step {fr[k]['step']}  (reference, stock, difference)" + ("" if e else ", no energies"))
        scale = abs(R["E"]["Potential"])
        both = R["E"]["Improper Dih."] + R["E"]["Per. Imp. Dih."]
        for name, v in R["E"].items():
            if name in e:
                v = both if name == "Improper Dih." and "Per. Imp. Dih." not in e else v
                line(f"{name} {k}", v, e[name], a.tol * max(abs(e[name]), 1e-3 * scale))
            elif e and abs(v) > 0 and not (name == "Per. Imp. Dih." and "Improper Dih." in e):
                bad.append(name)
                print(f"  {name}: not in the energy file, reference {v}")
        d = np.linalg.norm(R["F"] - fr[k]["f"], axis=1)
        rms = math.sqrt(np.mean(np.sum(fr[k]["f"] ** 2, axis=1)))
        # on energy steps stock takes the 1-4 forces from a table
        line(f"largest force error {k}", d.max(), 0.0, (a.ftol14 if e and len(S["p14"]) else a.ftol) * rms, f"kJ/mol/nm, forces rms {rms:.0f}")
        if a.verbose:
            pairs14 = np.zeros(S["n"], bool)
            pairs14[S["p14"].ravel()] = True
            for label, sel in (("atoms with 1-4 pairs", pairs14), ("other atoms", ~pairs14)):
                print(f"  force error, {label}: largest {d[sel].max():.2e}, rms {math.sqrt(np.mean(d[sel] ** 2)):.2e}, worst atom {np.nonzero(sel)[0][d[sel].argmax()]}")
        if k + 1 < len(fr):
            x1, v1, Wc, k0, k1, worst = leapfrog(S, fr[k]["x"], fr[k]["v"], fr[k]["f"], L, P["dt"], groups)
            Wf = sum(R["W"].values())
            tot = Wf + Wc
            tail = -0.5 * L.prod() * R["pdc"] / PRESFAC                                 # stock's energy file has the tail in the virial
            for c, (i, j) in enumerate(V6 if e else []):
                line(f"Vir-{'XYZ'[i]}{'XYZ'[j]} {k}", tot[i, j] + tail * (i == j), e[f"Vir-{'XYZ'[i]}{'XYZ'[j]}"], a.tol * scale)
            ek = 0.5 * (k0 + k1)
            pres = 2.0 / L.prod() * (ek - tot) * PRESFAC + np.eye(3) * R["pdc"]
            for i in range(3 if e else 0):
                line(f"Pres-{'XYZ'[i]}{'XYZ'[i]} {k}", pres[i, i], e[f"Pres-{'XYZ'[i]}{'XYZ'[i]}"], a.tol * scale * 2 * PRESFAC / L.prod())
            if e:
                if P["dispcorr"]:
                    line(f"Pres. DC {k}", R["pdc"], e["Pres. DC"], 1e-9 * abs(R["pdc"]))
                line(f"Kinetic En. {k}", np.trace(ek), e["Kinetic En."], a.tol * scale)
            dx, dv = np.abs(mic(x1 - fr[k + 1]["x"], L)).max(), np.abs(v1 - fr[k + 1]["v"])[S["m"] > 0].max()
            line(f"largest dx after step {k}", dx, 0.0, a.xtol, "nm")
            line(f"largest dv after step {k}", dv, 0.0, a.xtol / P["dt"] * 2, "nm/ps")
    print(("PASS" if not bad else "FAIL: " + ", ".join(bad)) + f"  ({len(rep)} numbers)")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(version=VERSION, dir=str(a.dir), ok=not bad, rows=rep), indent=1))
    return 0 if not bad else 1


def export(a):
    """Reference data of the first frame for tests in other languages. All indices and arrays are in input order, M sites included."""
    top, out = Path(a.dir), Path(a.out)
    S = build(parse_top(top / "topol.top", a.include), "h-bonds")
    P = run_params(read_mdp(top / f"{a.run}.mdp"))
    fr = read_trr(top / f"{a.run}.trr")
    L = np.diag(fr[0]["box"])
    R = evaluate(S, fr[0]["x"], L, P)
    out.mkdir(parents=True, exist_ok=True)
    raw = lambda name, v: np.asarray(v, "<f8").tofile(out / f"{name}.f64")
    raw("x", R["x"]), raw("v", fr[0]["v"])
    for k, f in R["F_parts"].items():
        if np.any(f):
            raw(f"f_{k}", f)
    G = constraint_groups(S)
    # the step with the forces of this file, exact constraints, and the same with free atoms
    x1, v1, Wc, k0, k1, _ = leapfrog(S, R["x"], fr[0]["v"], R["F"], L, P["dt"], G)
    raw("x_next", x1), raw("v_next", v1)
    mats = {k: [float(w[i, j]) for i, j in V6] for k, w in R["W"].items()}
    head = dict(version=VERSION, atoms=S["n"], box=L.tolist(), params=P, units="nm ps kJ/mol; *.f64 = little endian doubles [atoms][3]; virials -1/2 sum dr F, xx yy zz xy xz yz",
                energy={k: float(v) for k, v in R["E"].items()}, energy_parts={k: float(v) for k, v in R["parts"].items()}, virial=mats,
                virial_constraints=[float(Wc[i, j]) for i, j in V6], kinetic_start=[float(k0[i, j]) for i, j in V6], kinetic_next=[float(k1[i, j]) for i, j in V6],
                tail=dict(pressure_bar=float(R["pdc"]), average_c6=float(R["avc6"])), pairs=R["info"])
    (out / "reference.json").write_text(json.dumps(head, indent=1))
    terms = dict(molecules=[[b[0], b[1], b[2]] for b in S["blocks"]], charge=S["q"].tolist(), mass=S["m"].tolist(), type=S["t"].tolist(), type_names=S["types"],
                 c6=S["c6"].tolist(), c12=S["c12"].tolist(), names=S["names"], excluded=S["excl"].tolist())
    for k in ("bond", "angle", "ub", "dih", "imp", "rb", "cmap", "p14", "cons", "settle", "vsite"):
        terms[k] = [[*map(int, i), *map(float, p)] for i, p in zip(S[k], S[k + "_p"])]
    terms["columns"] = dict(bond="i j r0 k", angle="i j k theta0/rad k", ub="i j k theta0/rad k r13 kub", dih="i j k l phi0/rad k n type4", imp="i j k l xi0/rad k",
                            rb="i j k l C0..C5", cmap="a b c d e table", p14="i j C6 C12 qq*138.935*fudge", cons="i j r0", settle="O dOH dHH", vsite="M O H1 H2 a b")
    (out / "terms.json").write_text(json.dumps(terms))
    # the same as plain text for C++: section, rows, columns, numbers
    with open(out / "system.txt", "w") as f:
        def section(name, rows):
            rows = np.asarray(rows, float)
            rows = rows.reshape(len(rows), -1) if len(rows) else np.zeros((0, 1))
            f.write(f"{name} {rows.shape[0]} {rows.shape[1]}\n")
            np.savetxt(f, rows, fmt="%.17g")
        section("box", [L])
        section("params", [[P["rc"], P["switch"], P["beta"], *P["grid"], P["dt"], float(P["dispcorr"])]])
        section("atom", np.stack([S["q"], S["m"], S["t"]], 1))
        section("c6", S["c6"]), section("c12", S["c12"])
        for k in ("bond", "angle", "ub", "dih", "imp", "rb", "cmap", "p14", "cons", "settle", "vsite", "excl"):
            section(k, np.concatenate([S[k], S[k + "_p"]], 1) if k != "excl" else S[k])
        section("cmap_grid", S["cmap_grid"])
        section("cmap_cells", np.reshape(S.get("cmap_cells", np.zeros((0, 16))), (-1, 16)))
        section("tail", [[R["pdc"], R["avc6"], R["E"].get("Disper. corr.", 0.0)]])
    if len(S["cmap_grid"]):
        np.asarray(S["cmap_cells"], "<f8").tofile(out / "cmap_cells.f64")      # [table][phi][psi][power of t][power of u]
    print(f"{out}: {S['n']} atoms, {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.1f} MB")
    return 0


def selftest(_):
    """Forces and virials against differences of the energy, on random small systems; no GROMACS needed."""
    rng, fails = np.random.default_rng(3), []

    def check(name, err, limit):
        print(f"  {name:44s} {err:9.2e}  (limit {limit:.0e}) {'ok' if err <= limit else 'FAIL'}")
        if not err <= limit:
            fails.append(name)

    L = np.array([2.0, 2.3, 2.7])
    grid = np.cumsum(rng.normal(size=(24, 24)), axis=0) * 0.0 + 8 * np.sin(np.radians(15 * np.arange(24)))[:, None] * np.cos(np.radians(15 * np.arange(24)))[None] + rng.normal(size=(24, 24))
    cells = np.array([cmap_cells(grid)])
    n = 400
    five = np.cumsum(rng.normal(size=(8 * n, 5, 3)) * 0.09, axis=1)
    step = np.diff(five, axis=1)
    sine = np.linalg.norm(np.cross(step[:, :-1], step[:, 1:]), axis=2) / np.linalg.norm(step[:, :-1], axis=2) / np.linalg.norm(step[:, 1:], axis=2)
    five = five[(sine.min(axis=1) > 0.3) & (np.linalg.norm(step, axis=2).min(axis=1) > 0.05)][:n] + rng.uniform(size=(n, 1, 3)) * L  # no straight angles
    x0 = np.mod(five.reshape(-1, 3), L)
    ix = np.arange(5 * n).reshape(n, 5)
    one = np.ones(n)
    u = lambda a, b: rng.uniform(a, b, n)
    terms = {
        "bond": (lambda x, L, F: e_bond(x, L, ix[:, :2], np.stack([u0[0], u0[1]], 1), F)),
        "angle": (lambda x, L, F: e_angle(x, L, ix[:, :3], np.stack([u0[2], u0[3]], 1), F)),
        "Urey-Bradley": (lambda x, L, F: e_ub(x, L, ix[:, :3], np.stack([u0[2], u0[3], u0[0], u0[1]], 1), F)),
        "periodic dihedral": (lambda x, L, F: (lambda r: (r[0] + r[1], r[2]))(e_dih(x, L, ix[:, :4], np.stack([u0[4], u0[5], u0[6], 0 * one], 1), F))),
        "harmonic improper": (lambda x, L, F: e_imp(x, L, ix[:, :4], np.stack([imp0, u0[3]], 1), F)),
        "Ryckaert-Bellemans": (lambda x, L, F: e_rb(x, L, ix[:, :4], rbc, F)),
        "CMAP": (lambda x, L, F: e_cmap(x, L, ix, 0 * one[:, None], F, cells)),
        "1-4 pair": (lambda x, L, F: (lambda r: (r[0] + r[1], r[2]))(e_p14(x, L, ix[:, [0, 3]], np.stack([1e-3 * one, 1e-6 * one, 20 * one], 1), F))),
    }
    u0 = [u(0.1, 0.2), u(1e3, 1e5), u(1.5, 2.2), u(200, 600), u(0, 3.1), u(1, 10), rng.integers(1, 7, n).astype(float)]
    rbc = rng.normal(size=(n, 6)) * 5
    imp0 = torsion(unwrap(x0, ix[:, :4], L))[0] + u(-0.5, 0.5)
    for name, f in terms.items():
        F = np.zeros_like(x0)
        E, W = f(x0, L, F)
        worst, h = 0.0, 2e-6
        for _ in range(3):
            d = rng.normal(size=x0.shape)
            o = np.zeros_like(x0)
            quotient = lambda h: -(f(x0 + h * d, L, o)[0] - f(x0 - h * d, L, o)[0]) / (2 * h)
            num = (4 * quotient(h) - quotient(2 * h)) / 3
            worst = max(worst, abs(num - np.sum(F * d)) / math.sqrt(np.sum((F * d) ** 2)))
        check(f"{name}: force", worst, 1e-8)
        k, h = np.unravel_index(rng.integers(9), (3, 3)), 1e-7
        for a in range(3):
            s = np.ones(3)
            s[a] = 1 + h
            r = np.ones(3)
            r[a] = 1 - h
            o = np.zeros_like(x0)
            num = 0.5 * (f(x0 * s, L * s, o)[0] - f(x0 * r, L * r, o)[0]) / (2 * h)
            worst = abs(num - W[a, a]) / (np.abs(W).max() + 1e-3 * abs(E))
            check(f"{name}: virial {'xyz'[a] * 2}", worst, 2e-6)
    # a small box of 4-site waters and ions with net charge: total force and virial, PME included
    m = 60
    g = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing="ij"), -1).reshape(-1, 3)[:m + 3]
    c = (g + 0.5) * L / 4 + rng.normal(size=(m + 3, 3)) * 0.01
    a, doh, dhh = 0.13193828, 0.09572, 0.15139
    half, high = dhh / 2, math.sqrt(doh ** 2 - dhh ** 2 / 4)
    R = np.linalg.qr(rng.normal(size=(m, 3, 3)))[0]
    w = np.stack([c[:m], c[:m] + high * R[..., 0] + half * R[..., 1], c[:m] + high * R[..., 0] - half * R[..., 1], c[:m]], 1)
    x = np.concatenate([w.reshape(-1, 3), c[m:]])
    N = len(x)
    o = 4 * np.arange(m)
    ex = np.concatenate([np.stack([o + i, o + j], 1) for i in range(4) for j in range(i + 1, 4)])
    S = dict(n=N, q=np.concatenate([np.tile([0, 0.5564, 0.5564, -1.1128], m), [1, 1, -1]]), m=np.concatenate([np.tile([16, 1.008, 1.008, 0], m), [23, 23, 35]]),
             t=np.concatenate([np.tile([0, 1, 1, 1], m), [2, 2, 2]]), types=["O", "H", "ion"], cmap_grid=np.zeros((0, 24, 24)),
             c6=np.array([[3e-3, 0, 1e-3], [0, 0, 0], [1e-3, 0, 5e-4]]), c12=np.array([[3e-6, 0, 1e-6], [0, 0, 0], [1e-6, 0, 5e-7]]))
    for k, b in dict(bond=(2, 2), angle=(3, 2), ub=(3, 4), dih=(4, 4), imp=(4, 2), rb=(4, 6), cmap=(5, 1), p14=(2, 3), cons=(2, 1)).items():
        S[k], S[k + "_p"] = np.zeros((0, b[0]), int), np.zeros((0, b[1]))
    S["excl"] = ex[np.lexsort(ex.T[::-1])]
    S["excl_key"] = S["excl"][:, 0] * N + S["excl"][:, 1]
    S["vsite"], S["vsite_p"] = np.stack([o + 3, o, o + 1, o + 2], 1), np.full((m, 2), a)
    S["settle"], S["settle_p"] = o[:, None], np.tile([doh, dhh], (m, 1))
    for sw in (0.0, 0.8):
        P = dict(rc=0.9, switch=sw, beta=ewald_beta(0.9, 1e-5), grid=[24, 25, 30], dispcorr=False, stock_background=False)
        # the direct part has a small step in the force at the cutoff; leave it out by moving little
        Q = evaluate(S, x, L, P)
        free = S["m"] > 0
        worst, h = 0.0, 1e-7
        for _ in range(3):
            d = rng.normal(size=x.shape) * free[:, None]
            num = -(evaluate(S, x + h * d, L, P)["E"]["Potential"] - evaluate(S, x - h * d, L, P)["E"]["Potential"]) / (2 * h)
            worst = max(worst, abs(num - np.sum(Q["F"] * d)) / math.sqrt(np.sum((Q["F"] * d) ** 2)))
        check(f"4-site water, ions, switch {sw}: force", worst, 1e-6)
        W = sum(Q["W"].values())
        for k in range(3):
            s, r, h = np.ones(3), np.ones(3), 1e-7
            s[k], r[k] = 1 + h, 1 - h
            num = 0.5 * (evaluate(S, x * s, L * s, P)["E"]["Potential"] - evaluate(S, x * r, L * r, P)["E"]["Potential"]) / (2 * h)
            check(f"4-site water, ions, switch {sw}: virial {'xyz'[k] * 2}", abs(num - W[k, k]) / np.abs(W).max(), 1e-5)
    # one step keeps the waters rigid, the momentum and, with the constraint forces, the virial theorem of a rigid body
    v = rng.normal(size=x.shape) * 0.4 * (S["m"] > 0)[:, None]
    x1, v1, Wc, *_, worst = leapfrog(S, x, v, Q["F"], L, 0.002)
    check("constraints: lengths after a step", worst, 1e-12)
    p = lambda w: (S["m"][:, None] * w).sum(axis=0)
    check("constraints: momentum", np.abs(p(v1) - p(v) - 0.002 * Q["F"].sum(axis=0)).max(), 1e-9)
    print("PASS" if not fails else "FAIL: " + ", ".join(fails))
    return 0 if not fails else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest").set_defaults(fn=selftest)
    p = sub.add_parser("check-stock", help="folder with topol.top, RUN.mdp, RUN.trr and RUN.xvg (gmx energy -dp) of a one-step run")
    p.add_argument("dir")
    p.add_argument("--run", default="one")
    p.add_argument("--include", action="append", default=[], help="folder of the force fields")
    p.add_argument("--tol", type=float, default=1e-8, help="relative limit of energies and virials")
    p.add_argument("--ftol", type=float, default=1e-9, help="largest force error over the rms force")
    p.add_argument("--ftol14", type=float, default=1e-6, help="the same for steps on which stock uses its table for 1-4 pairs")
    p.add_argument("--xtol", type=float, default=1e-10, help="nm")
    p.add_argument("--json")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(fn=check_stock)
    p = sub.add_parser("export", help="reference data of the first frame of such a run as raw doubles and JSON")
    p.add_argument("dir")
    p.add_argument("--run", default="one")
    p.add_argument("--include", action="append", default=[])
    p.add_argument("--out", required=True)
    p.set_defaults(fn=export)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
