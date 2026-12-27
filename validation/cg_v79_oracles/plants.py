"""Planted errors: one for every part of the engine that could be wrong. selftest.py puts each of them into a perfect engine (beadjudge/fake.py) and asks the judge."""
import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from beadjudge import bonded, forces as fo, judge, noise, step
from beadjudge.bonded import TERMS, edges, near, pairs14, rows
from beadjudge.fake import pair_force, pairs_between
from beadjudge.forces import ewald_beta, force_switch
from beadjudge.sites import Sites


@dataclass
class Plant:
    name: str
    system: str
    steps: int
    stage: str
    do: Callable
    stop: int = 0                                                  # restart after so many steps
    way: str = ""                                                  # what the judge asks for where dihedrals have an end on their axis (judge.AXIS), if only one way is allowed
    every: int = 0                                                 # energies only every so many steps instead of what the run input says; the steps between them are plain ones (step.Stepper.plain)


PLANTS, ALLOWED = [], []                                           # errors; things that a program may do differently and that have to pass


def plant(name, system, stage, steps=12, stop=0, where=PLANTS, way="", every=0):
    def put(f):
        where.append(Plant(name, system, steps, stage, f, stop, way, every))
        return f
    return put


ONCE = 6                                                           # the step at which something goes wrong a single time


# ---------------------------------------------------------------------------------------------------------------- helpers
def replace(e, r, x, L, name, right, wrong):
    """Puts wrong(F) -> (energy, virial) in the place of right(F) for one kind of force."""
    F0, F1 = np.zeros_like(x), np.zeros_like(x)
    (e0, w0), (e1, w1) = right(F0), wrong(F1)
    d, dw = F1 - F0, w1 - w0
    r["vir"][name] = r["vir"].get(name, 0.0) + dw
    if e.S["sites"].any:
        r["vir"]["sites"] = r["vir"]["sites"] + e.S["sites"].spread(d, r["x"], L, virial=True)
    r["near"] = r["near"] + d
    r["E"][name] = r["E"].get(name, 0.0) + e1 - e0


def pairs(e, r, x, L, pr, weight):
    """Adds the force of some pairs between beads, times weight."""
    f = pair_force(e.S, e.P, pr[:, 0], pr[:, 1], r["x"], L) * weight
    d = np.zeros_like(x)
    np.add.at(d, pr[:, 1], f)
    np.add.at(d, pr[:, 0], -f)
    if e.S["sites"].any:
        e.S["sites"].spread(d, r["x"], L)
    r["near"] = r["near"] + d


def row(kind, change):
    """Changes the table of parameters of one kind: change(p) -> p."""
    def do(e):
        e.S[kind + "_p"] = change(e.S[kind + "_p"].copy())
        if kind.startswith("VSITE"):
            e.S["sites"] = Sites(e.S)
    return do


def next_row(p):
    """One term gets the parameters of the one after it that differs."""
    k = next(k for k in range(len(p)) if not np.array_equal(p[k], p[(k + 1) % len(p)]))
    p[k] = p[(k + 1) % len(p)]
    return p


def wrap(obj, name, f):
    """obj.name becomes f(old, ...)."""
    old = getattr(obj, name)
    setattr(obj, name, lambda *a, **k: f(old, *a, **k))


# ---------------------------------------------------------------------------------------------------------------- pairs within the cutoff
@plant("types from 256 on read the table 256 lower", "types512", "input", 3)
def _(e):
    k = e.S["type"]
    e.S["type"] = np.where(k >= 256, k - 256, k)


@plant("types from 1,024 on read the table 1,024 lower", "types1100", "input", 3)
def _(e):
    k = e.S["type"]
    e.S["type"] = np.where(k >= 1024, k - 1024, k)


@plant("types from 32 on read the table 32 lower", "types34", "input", 3)
def _(e):
    k = e.S["type"]
    e.S["type"] = np.where(k >= 32, k - 32, k)


@plant("types above 31 spill into the temperature group", "types512", "input")
def _(e):
    e.S["tc"] = (e.S["tc"] + (e.S["type"] > 31)) % 3


@plant("one entry of the table off by 1 %", "neutral", "input")
def _(e):
    e.S["c6"] = e.S["c6"].copy()
    e.S["c6"][2, 5] = e.S["c6"][5, 2] = 1.01 * e.S["c6"][2, 5]


@plant("cutoff 1 pm too short", "chains", "input")
def _(e):
    e.P["rc"] -= 0.001


@plant("cutoff 1 pm too long", "neutral", "input")
def _(e):
    e.P["rc"] += 0.001


@plant("force switch acts on excluded pairs, too, as in GROMACS", "switch_lump", "force", 3)
def _(e, s, x, L, r):
    fo.switch_on_excluded(e.S, e.P, r, L)


@plant("force switch begins 5 pm late", "switch64", "input", 3)
def _(e):
    a, b = e.P["rsw"] + 0.005, e.P["rc"]
    e.P.update(rsw=a, d6=force_switch(6, a, b), d12=force_switch(12, a, b))


@plant("dielectric constant beyond the cutoff 1 instead of infinity", "chains", "input", 3)
def _(e):
    q = e.P["rq"]
    e.P["krf"] = 0.0
    e.P["crf"] = 1.0 / q


@plant("dielectric constant beyond the cutoff 1 % off", "switch64", "input")
def _(e):
    e.P["krf"] *= 1.01


@plant("one pair lost at 0.8 rc in one step", "neutral", "force")
def _(e, s, x, L, r):
    if s == ONCE:
        pairs(e, r, x, L, pairs_between(e.S, x, L, 0.75 * e.P["rc"], 0.8 * e.P["rc"])[:1], -1.0)


@plant("one pair counted twice in one step", "chains", "force")
def _(e, s, x, L, r):
    if s == ONCE:
        pairs(e, r, x, L, pairs_between(e.S, x, L, 0.75 * e.P["rc"], 0.8 * e.P["rc"])[:1], 1.0)


@plant("old list: 5 % of the pairs in the last 2 pm lost at steps 8 and 9 of ten", "neutral", "force", 20)
def _(e, s, x, L, r):
    if s % 10 in (8, 9):
        pr = pairs_between(e.S, x, L, e.P["rc"] - 0.002, e.P["rc"])
        pairs(e, r, x, L, pr[e.rng.random(len(pr)) < 0.05], -1.0)


@plant("list without cutoff test: 5 % of the pairs in the first 2 pm beyond it act at steps 8 and 9 of ten", "neutral", "force", 20)
def _(e, s, x, L, r):
    if s % 10 in (8, 9):
        pr = pairs_between(e.S, x, L, e.P["rc"], e.P["rc"] + 0.002)
        pairs(e, r, x, L, pr[e.rng.random(len(pr)) < 0.05], 1.0)


@plant("tilted box: the surroundings of a brick are cut by the edges of the box instead of its heights", "dodecahedron", "force", 3)
def _(e, s, x, L, r):
    H, pr = np.asarray(rows(L)), pairs_between(e.S, x, L, 0.0, e.P["rc"])
    to = np.linalg.inv(H)
    side = (x @ to) % 1.0 < 0.5                                                             # two bricks along each axis
    far = np.abs(near(x[pr[:, 0]] - x[pr[:, 1]], L) @ to) * np.linalg.norm(H, axis=1) > e.P["rc"]
    pairs(e, r, x, L, pr[(far & (side[pr[:, 0]] != side[pr[:, 1]])).any(1)], -1.0)


@plant("one pair across the edge of the box lost where the middle is empty", "drop", "force")
def _(e, s, x, L, r):
    if s == ONCE:
        pr = pairs_between(e.S, x, L, 0.7 * e.P["rc"], 0.8 * e.P["rc"])
        y = x % L
        pairs(e, r, x, L, pr[(np.abs(y[pr[:, 0]] - y[pr[:, 1]]) > 0.5 * L).any(1)][:1], -1.0)


@plant("nearest image along x first in one step", "skew", "force")
def _(e, s, x, L, r):
    if s == ONCE:
        pr = pairs_between(e.S, x, L, 0.0, e.P["rc"])
        d = x[pr[:, 0]] - x[pr[:, 1]]
        for k in (0, 1, 2):
            d = d - np.rint(d[:, k : k + 1] / L[k, k]) * L[k]
        pairs(e, r, x, L, pr[np.linalg.norm(d, axis=1) > e.P["rc"]], -1.0)


@plant("one excluded pair acts", "chains", "force", 3)
def _(e, s, x, L, r):
    pr = e.S["excl"][:1]
    if np.linalg.norm(near(x[pr[0, 0]] - x[pr[0, 1]], L)) < e.P["rc"]:
        pairs(e, r, x, L, pr, 1.0)


def _excluded(e, s, x, L, r):
    """The correction of one excluded pair of charges is missing."""
    q = e.S["charge"]
    i, j = next(p for p in e.S["excl"] if q[p[0]] * q[p[1]] != 0)
    d = near(x[j] - x[i], L)
    a, qq = float(np.sqrt(d @ d)), e.P["fel"] * q[i] * q[j]
    if e.P["kind"] == "ewald":
        b = e.P["beta"]
        g = qq * (2 * b / np.sqrt(np.pi) * np.exp(-(b * a) ** 2) - step.math.erf(b * a) / a) / a ** 2
    else:
        g = -2.0 * qq * e.P["krf"]
    f = np.zeros_like(x)
    f[j], f[i] = -g * d, g * d
    if e.S["sites"].any:
        e.S["sites"].spread(f, r["x"], L)
    r["near"] = r["near"] + f


plant("reaction field of one excluded pair missing", "types512", "force", 3)(_excluded)
plant("Ewald correction of one excluded pair missing", "octahedron", "force", 3)(_excluded)


def beyond(e, x, L, r, some):
    """Takes excluded pairs of charges that are farther apart than the cutoff off the mesh as well."""
    q, (i, j) = e.S["charge"], e.S["excl"].T
    d = near(x[j] - x[i], L)
    a, qq = np.linalg.norm(d, axis=1), e.P["fel"] * q[i] * q[j]
    k = np.flatnonzero((a > e.P["rq"] + 1e-4) & (qq != 0))[some]
    f = np.zeros_like(x)
    g = (qq[k] / a[k] ** 3)[:, None] * d[k]
    np.add.at(f, i[k], g)
    np.add.at(f, j[k], -g)
    r["near"] = r["near"] + f


@plant("excluded charges beyond the cutoff don't see each other", "far_excluded", "force", 3)
def _(e, s, x, L, r):
    beyond(e, x, L, r, slice(None))


@plant("one pair of excluded charges beyond the cutoff forgotten", "far_excluded", "force", 3)
def _(e, s, x, L, r):
    beyond(e, x, L, r, slice(7, 8))


@plant("self energy of the charges missing", "chains", "force", 3)
def _(e, s, x, L, r):
    r["E"]["self"] = 0.0


@plant("dispersion correction missing in the pressure", "switch64", "force", 3)
def _(e, s, x, L, r):
    r["vir"]["tail"] = np.zeros((3, 3))
    r["p_tail"] = 0.0


@plant("dispersion correction with the cutoff as it is, not rounded up as in stock", "odd_cutoff", "input", 3)
def _(e):
    e.P["rc_tail"] = e.P["rc"]


@plant("dispersion correction with the C6 of the first type", "plain", "input", 3)
def _(e):
    e.S["c6_mean"] = float(e.S["c6"][0, 0])


@plant("one of 511 exclusions of a bead forgotten", "exclusions", "force", 3)
def _(e, s, x, L, r):
    i, j = e.S["excl"].T
    a = np.linalg.norm(near(x[i] - x[j], L), axis=1)
    k = np.flatnonzero((np.bincount(e.S["excl"].ravel(), minlength=len(x))[i] > 200) & (a > 0.5) & (a < 0.7))[-1]
    pairs(e, r, x, L, e.S["excl"][k : k + 1], 1.0)


# ---------------------------------------------------------------------------------------------------------------- charges
@plant("the largest charges are 0.1 % too small on the mesh", "salts", "force", 3)
def _(e, s, x, L, r):
    big = np.abs(e.S["charge"]) > 5
    r["mesh"] = r["mesh"].copy()
    r["mesh"][big] *= 0.999


@plant("mesh forces 0.02 % too large", "sites_mesh", "force")
def _(e, s, x, L, r):
    r["mesh"] = r["mesh"] * 1.0002


@plant("mesh keeps the box of the start", "pr_semi", "force")
def _(e, s, x, L, r):
    if s > ONCE:
        q = step.evaluate(e.S, x, e.first[1], e.P)
        r["mesh"], r["E"]["mesh"], r["vir"]["mesh"] = q["mesh"], q["E"]["mesh"], q["vir"]["mesh"]


@plant("mesh with a tilt 0.1 % off", "prism", "force", 3)
def _(e, s, x, L, r):
    B = L.copy()
    B[1, 0] *= 1.001
    q = step.evaluate(e.S, x, B, e.P)
    r["mesh"], r["E"]["mesh"], r["vir"]["mesh"] = q["mesh"], q["E"]["mesh"], q["vir"]["mesh"]


@plant("one charge doesn't enter the mesh", "octahedron", "force", 3)
def _(e, s, x, L, r):
    k = e.S["charged"][-1]
    r["mesh"] = r["mesh"].copy()
    r["mesh"][k] = 0.0


@plant("one charge sits on another bead of its ring", "held_charges", "force", 3)
def _(e, s, x, L, r):
    """What one wrong entry in a table charge -> bead does."""
    S = {k: v for k, v in e.S.items() if k != "_charges"}
    q = S["charge"] = S["charge"].copy()
    i, j = next(p for p in S["CONSTR"] if (q[p[0]] != 0) != (q[p[1]] != 0))
    q[[i, j]] = q[[j, i]]
    S["charged"] = np.flatnonzero(q)
    w = step.evaluate(S, x, L, e.P)
    for k in ("near", "mesh", "E", "vir"):
        r[k] = w[k]


@plant("two excluded charges on a constraint see each other on the mesh", "held_charges", "force", 3)
def _(e, s, x, L, r):
    i, j = next(p for p in e.S["CONSTR"] if e.S["charge"][p[0]] * e.S["charge"][p[1]] != 0)
    d = near(x[j] - x[i], L)
    a, qq, b = float(np.sqrt(d @ d)), e.P["fel"] * e.S["charge"][i] * e.S["charge"][j], e.P["beta"]
    g = qq * (step.math.erf(b * a) / a - 2 * b / np.sqrt(np.pi) * np.exp(-(b * a) ** 2)) / a ** 2 * d
    f = np.zeros_like(x)
    f[j], f[i] = g, -g
    r["near"] = r["near"] + f


# Stock's own term for the background in the virial, Cs/V^2 (it lacks the factor V/2), is far below every rounding: a program without it passes, and should.
@plant("net charge: background missing in the energy", "net_charge", "force", 3)
def _(e, s, x, L, r):
    r["E"]["background"] = 0.0


@plant("net charge: pressure with the true virial instead of stock's", "net_charge", "force", 3)
def _(e, s, x, L, r):
    r["vir"]["background"] = r["vir"]["background"] * r["V"] / 2


# ---------------------------------------------------------------------------------------------------------------- bonded terms, [ pairs ], restraints
for _k in ("BONDS", "G96BONDS", "HARMONIC", "ANGLES", "G96ANGLES", "RESTRANGLES", "UREY_BRADLEY", "PDIHS", "IDIHS", "LJ14"):
    plant(f"{_k}: one term with the parameters of the next one", "chains", "input", 3)(row(_k, next_row))


def _scaled(columns, factor, rows_=slice(None)):
    def change(p):
        p[rows_, columns] *= factor
        return p
    return change


def strongest(S, kind):
    """The term with the largest force at the start; an error in a term at rest can't be seen."""
    f, x, F = TERMS[kind][1], S["x"].astype(float), []
    for k in range(len(S[kind])):
        F.append(np.zeros_like(x))
        f({**S, kind: S[kind][k : k + 1], kind + "_p": S[kind + "_p"][k : k + 1]}, x, np.asarray(S["box"], float), F[-1])
    return int(np.argmax([np.abs(g).max() for g in F]))


def one_scaled(kind, columns, factor=1.01):
    return lambda e: row(kind, _scaled(columns, factor, strongest(e.S, kind)))(e)


for _k, _c in (("RBDIHS", slice(0, 6)), ("FOURDIHS", slice(0, 6)), ("CBTDIHS", slice(0, 6)), ("PIDIHS", 1)):
    plant(f"{_k}: one term 1 % too strong", "chains", "input", 3)(one_scaled(_k, _c))
plant("RESTRDIHS: one term 1 % too strong", "torsion10", "input", 3)(one_scaled("RESTRDIHS", 1))
plant("FENEBONDS: one term 0.5 % too strong", "springs", "input", 3)(one_scaled("FENEBONDS", 1, 1.005))
plant("FENEBONDS: one term 0.2 % too long", "springs", "input", 3)(one_scaled("FENEBONDS", 0, 1.002))
plant("RESTRBONDS: one term 0.5 % too strong", "springs", "input", 3)(one_scaled("RESTRBONDS", 3, 1.005))


@plant("RESTRBONDS: the parabola goes on beyond its end", "springs", "input", 3)
def _(e):
    e.S["RESTRBONDS_p"] = e.S["RESTRBONDS_p"].copy()
    e.S["RESTRBONDS_p"][:, 2] += 1.0
plant("restricted bending 0.05 % too strong everywhere", "chains", "input")(row("RESTRANGLES", _scaled(1, 1.0005)))
plant("POSRES: one restraint 1 % too strong", "held_no", "input", 3)(row("POSRES", _scaled(slice(3, 6), 1.01, 5)))
plant("springs of a network 0.05 % too strong", "network", "input", 3)(row("BONDS", _scaled(1, 1.0005)))


@plant("one torsion from the positions of the step before in one step", "chains", "force")
def _(e, s, x, L, r):
    if s == ONCE:
        f, one = TERMS["PDIHS"][1], {**e.S, "PDIHS": e.S["PDIHS"][:1], "PDIHS_p": e.S["PDIHS_p"][:1]}
        replace(e, r, x, L, "proper", lambda F: f(one, r["x"], L, F), lambda F: f(one, e.before[0], L, F))


@plant("one spring of a network counted twice", "network", "force", 2)
def _(e, s, x, L, r):
    f, one = TERMS["BONDS"][1], {**e.S, "BONDS": e.S["BONDS"][-1:], "BONDS_p": e.S["BONDS_p"][-1:]}
    replace(e, r, x, L, "bond", lambda F: (0.0, np.zeros((3, 3))), lambda F: f(one, r["x"], L, F))


@plant("one listed pair missing", "chains", "input", 3)
def _(e):
    e.S["LJ14"], e.S["LJ14_p"] = np.delete(e.S["LJ14"], 7, 0), np.delete(e.S["LJ14_p"], 7, 0)


@plant("listed pairs end at the cutoff", "chains", "force", 3)
def _(e, s, x, L, r):
    i, j = e.S["LJ14"].T
    far = np.linalg.norm(near(x[i] - x[j], L), axis=1) > e.P["rc"]
    T = {**e.S, "LJ14": e.S["LJ14"][far], "LJ14_p": e.S["LJ14_p"][far]}
    T.pop("LJC14_Q", None)
    F = np.zeros_like(x)
    a, b, w = pairs14(T, r["x"], L, e.P, F)
    r["near"] = r["near"] - F
    r["E"]["lj14"], r["E"]["coul14"], r["vir"]["14"] = r["E"]["lj14"] - a, r["E"]["coul14"] - b, r["vir"]["14"] - w


@plant("virial of the listed pairs missing", "chains", "force", 3)
def _(e, s, x, L, r):
    r["vir"]["14"] = np.zeros((3, 3))


@plant("reaction field in the charges of the listed pairs", "chains", "force", 3)
def _(e, s, x, L, r):
    r["E"]["coul14"] *= 0.9


@plant("references of the restraints don't follow the box", "held_all", "force", 23)
def _(e, s, x, L, r):
    f, T = TERMS["POSRES"][1], {**e.S, "POSRES_x": e.S["POSRES_x"] * edges(e.first[1]) / edges(L)}
    replace(e, r, x, L, "posres", lambda F: f(e.S, x, L, F), lambda F: f(T, x, L, F))


@plant("one restraint with the centre of the other group", "held_com", "force", 3)
def _(e, s, x, L, r):
    f, g = TERMS["POSRES"][1], e.S["com"].copy()
    g[e.S["POSRES"][3, 0]] ^= 1
    T = {**e.S, "com": g}
    replace(e, r, x, L, "posres", lambda F: f(e.S, x, L, F), lambda F: f(T, x, L, F))


@plant("virial of the restraints from the displacements only", "held_no", "force", 3)
def _(e, s, x, L, r):
    i, x0 = e.S["POSRES"][:, 0], e.S["POSRES_x"]
    d = near(x[i] - x0, L)
    r["vir"]["posres"] = np.diag(-0.5 * (d * -e.S["POSRES_p"][:, 3:6] * d).sum(0))


@plant("one flat-bottomed restraint a cylinder instead of a sphere", "held_no", "input", 12)
def _(e):
    p = e.S["FBPOSRES_p"] = e.S["FBPOSRES_p"].copy()
    d = near(e.S["x"][e.S["FBPOSRES"][:, 0]] - e.S["FBPOSRES_x"], e.S["box"])

    def force(use):
        r = np.maximum(np.linalg.norm(d * use, axis=1), 1e-9)
        return (p[:, 5] * np.maximum(r - np.abs(p[:, 4]), 0.0) / r)[:, None] * d * use
    change = np.linalg.norm(force([1, 1, 1]) - force([1, 1, 0]), axis=1) * (p[:, 0] == 1) * (p[:, 4] > 0)
    assert change.max() > 5.0, "no such restraint is at work"
    p[change.argmax(), 0] = 8


@plant("one torsion restraint without its flat part", "held_com", "input", 3)
def _(e):
    p = e.S["DIHRES_p"] = e.S["DIHRES_p"].copy()
    p[np.flatnonzero(p[:, 1] > 0)[2], 1] = 0.0


# ---------------------------------------------------------------------------------------------------------------- virtual sites
def busiest(S, P, kind):
    """The row of the site of this kind with the largest force at the start; of a site of type N the second atom, because the first one is the origin of the others."""
    size, keep = {}, S["sites"].spread

    def spread(F, x, L, virial=False):
        size["f"] = np.linalg.norm(F, axis=1)
        return keep(F, x, L, virial)
    S["sites"].spread = spread
    step.evaluate(S, S["x"].astype(float), np.asarray(S["box"], float), P)
    del S["sites"].spread
    k = int(np.argmax(size["f"][S[kind][:, 0]]))
    return k + 1 if kind == "VSITEN" else k


def _wrong(kind, column, factor):
    def table(e):
        p = e.S[kind + "_p"].copy()
        p[busiest(e.S, e.P, kind), column] *= factor
        return p
    return table


def _spread_wrong(kind, column):
    def do(e):
        right, wrong = copy.copy(e.S["sites"]), Sites({**e.S, kind + "_p": _wrong(kind, column, 1.02)(e)})
        right.spread = wrong.spread
        e.S["sites"] = right
    return do


def _placed_wrong(kind, column):
    def do(e):
        e.S[kind + "_p"] = _wrong(kind, column, 1.005)(e)
        e.S["sites"] = Sites(e.S)
    return do


for _k, _c in (("VSITE2", 0), ("VSITE2FD", 0), ("VSITE3", 1), ("VSITE3FD", 0), ("VSITE3FAD", 1), ("VSITE3OUT", 2), ("VSITE4FDN", 0), ("VSITEN", 1)):
    plant(f"{_k}: forces of one site handed on with a weight 2 % off", "sites_mesh", "input", 3)(_spread_wrong(_k, _c))
    plant(f"{_k}: one site put 0.5 % away from its place", "sites_mesh", "input", 3)(_placed_wrong(_k, _c))


@plant("a site on a single bead keeps its force", "exclusions", "input", 3)
def _(e):
    right, wrong = copy.copy(e.S["sites"]), copy.copy(e.S["sites"])
    wrong.rounds = [g for g in wrong.rounds if g[0] != "VSITE1"]
    right.spread = wrong.spread
    e.S["sites"] = right


@plant("sites move with the box and aren't placed again", "sites_mesh", "after")
def _(e, s, x, v, L, o):
    if e.q.p_step(s):
        k, inv = e.S["sites"].is_site, np.linalg.inv(o["mu"])
        o["x"][k] = (e.S["sites"].place(o["x"].astype(float) @ inv, rows(o["L"].astype(float)) @ inv) @ o["mu"])[k]


@plant("sites are written with the velocities of their first beads", "sites_mesh", "after")
def _(e, s, x, v, L, o):
    site, at = next((k[1], k[2]) for k in e.S["sites"].rounds if k[0] != "VSITEN")
    o["v"][site] = o["v"][at[:, 0]]


@plant("sites are written with their velocities of the step before", "skew", "after")
def _(e, s, x, v, L, o):
    site = e.S["sites"].is_site
    o["v"][site] = v[site]


@plant("sites stay behind in one step", "groups", "after")
def _(e, s, x, v, L, o):
    if s == ONCE:
        k = e.S["sites"].is_site
        o["x"][k] = x[k]


@plant("forces of sites on sites handed on in the wrong order", "types512", "input", 3)
def _(e):
    st = copy.copy(e.S["sites"])
    turned = copy.copy(st)
    turned.rounds = st.rounds[::-1]
    st.spread = turned.spread
    e.S["sites"] = st


@plant("a site of type N built from another one of type N: its force stays on that one, as in GROMACS", "nested", "input", 3)
def _(e):
    right, wrong = copy.copy(e.S["sites"]), copy.copy(e.S["sites"])
    wrong.forward = True
    right.spread = wrong.spread
    e.S["sites"] = right


@plant("a site of type N built from one of type 2 before that one is put in place", "nested", "after", 3)
def _(e, s, x, v, L, o):
    early, before = copy.copy(e.S["sites"]), o["x"].astype(float)
    two = next(r for r in early.rounds if r[0] == "VSITE2")[1]
    early.rounds = [next(r for r in early.rounds if r[0] == "VSITEN")]
    before[two], n = x[two], early.rounds[0][1]
    o["x"][n] = early.place(before, o["L"].astype(float))[n]


@plant("one of the constraints that share no bead is left out", "nested", "step", 12)
def _(e):
    q = e.q.lincs
    q.blc = q.blc.copy()
    q.blc[0] = 0.0


@plant("what handing on the forces of the sites does to the virial is missing", "sites_mesh", "force", 3)
def _(e, s, x, L, r):
    r["vir"]["sites"] = np.zeros((3, 3))


# ---------------------------------------------------------------------------------------------------------------- constraints, frozen beads
@plant("LINCS: one correction less", "rods", "step", 3)
def _(e):
    e.q.lincs.iter -= 1


@plant("LINCS: one term of the expansion less", "rods", "step", 3)
def _(e):
    e.q.lincs.order -= 1


@plant("LINCS: a long chain cut into two parts that don't know of each other", "cables", "step", 3)
def _(e):
    k = len(e.q.lincs.rows) // 2                                                           # one coupling in the middle, in both directions
    a, b = e.q.lincs.rows[k], e.q.lincs.cols[k]
    keep = ~(((e.q.lincs.rows == a) & (e.q.lincs.cols == b)) | ((e.q.lincs.rows == b) & (e.q.lincs.cols == a)))
    for key, v in list(vars(e.q.lincs).items()):
        if isinstance(v, np.ndarray) and len(v) == len(keep) and v.ndim == 1:
            setattr(e.q.lincs, key, v[keep])


@plant("LINCS: triangles without their extra terms", "rods", "step", 3)
def _(e):
    e.q.lincs.tri = np.zeros_like(e.q.lincs.tri)


plant("one constraint with the length of the next one", "groups", "input", 3)(row("CONSTR", next_row))


@plant("one constraint missing", "types512", "input", 3)
def _(e):
    k = int(np.argmax(e.S["type"][e.S["CONSTR"]].max(1)))                                # one with a type far above 32
    e.S["CONSTR"], e.S["CONSTR_p"] = np.delete(e.S["CONSTR"], k, 0), np.delete(e.S["CONSTR_p"], k, 0)


@plant("one side of all rigid triangles 0.01 % too long", "triangles", "input", 3)
def _(e):
    e.S["SETTLE_p"] = e.S["SETTLE_p"].copy()
    e.S["SETTLE_p"][:, 0] *= 1.0001


@plant("virial of the constraints 0.3 % too small", "rods", "step", 3)
def _(e):
    wrap(e.q, "constrain", lambda f, *a: (lambda x, w: (x, 0.997 * w))(*f(*a)))


@plant("a frozen axis lets go in one step", "frozen", "after")
def _(e, s, x, v, L, o):
    if s == ONCE:
        k = np.flatnonzero(~e.q.free.all(1) & e.q.has)[0]
        o["x"][k] += 1e-5


@plant("a bead frozen along one axis is frozen along all", "frozen", "step", 3)
def _(e):
    some = e.q.free.any(1) & ~e.q.free.all(1)
    e.q.im = e.q.im.copy()
    e.q.im[np.flatnonzero(some & ~e.q.held)[0]] = 0.0


# ---------------------------------------------------------------------------------------------------------------- temperature, centre of mass
@plant("thermostat reads a kinetic energy 0.2 % off", "chains", "step")
def _(e):
    wrap(e.q, "lambdas", lambda f, s, ek: f(s, ek * 1.002))


@plant("thermostat with the random numbers of the next step", "chains", "step")
def _(e):
    e.q.r = e.own_input()

    def next_one(f, s, ek):
        e.q.r.ld_seed += 1
        out = f(s, ek)
        e.q.r.ld_seed -= 1
        return out
    wrap(e.q, "lambdas", next_one)


@plant("a constraint is too long by 1e-4 of its length in a frame that follows a scaling of the box, seen from frames 20 steps apart", "every_step", "after", stop=-1)
def _(e, s, x, v, L, o):
    if (s + 1) % 20 == 0:
        c, y = e.q.lincs, o["x"].astype(float)
        d = near(y[c.i[0]] - y[c.j[0]], np.asarray(o["L"], float))
        o["x"][c.i[0]] = (y[c.i[0]] + 1e-4 * d).astype(np.float32)


for _what, _name, _which, _step in (("the random numbers of the thermostat begin again after 256 couplings", "every_bath", "lambdas", lambda s: s % 256),
                                    ("the first coupling after 256 has the random numbers of the last one before it", "every_bath", "lambdas", lambda s: s - (s == 256)),
                                    ("the random numbers of the barostat begin again after 256 couplings", "every_step", "mu", lambda s: s % 256)):
    plant(_what, _name, "step", 262)(lambda e, which=_which, step_=_step: wrap(e.q, which, lambda f, s, *a: f(step_(s), *a)))


for _what, _which in (("thermostat", "lambdas"), ("barostat", "mu")):
    plant(f"the random numbers of the {_what} count the steps with 32 bits", "far_ahead", "step", 14)(lambda e, which=_which: wrap(e.q, which, lambda f, s, *a: f(s - 2 ** 32 * (s >= 2 ** 31), *a)))


def squares(change):
    """Another number of squared random numbers for the thermostat of groups with fewer than three degrees of freedom."""
    def do(e):
        def lambdas(f, s, ek):
            kept = noise.thermostat
            noise.thermostat = lambda nf, step, seed, real: change(kept, nf, step, seed, real) if nf < 3.0001 else kept(nf, step, seed, real)
            try:
                return f(s, ek)
            finally:
                noise.thermostat = kept
        wrap(e.q, "lambdas", lambdas)
    return do


for _name in ("few_ways", "one_way", "lone_ions"):
    plant("a group with fewer than three degrees of freedom gets as many squared random numbers as it has degrees, one too many", _name, "step", 7)(squares(lambda f, nf, *a: f(nf + 1, *a)))
plant("a group with two degrees of freedom gets the random numbers of one with three", "few_ways", "step", 7)(squares(lambda f, nf, *a: f(3, *a)))


@plant("thermostat at every second of its steps", "intervals", "step")
def _(e):
    e.q.r = e.own_input()
    e.q.r.nsttcouple *= 2


@plant("barostat one step late", "intervals", "step")
def _(e):
    wrap(e.q, "p_step", lambda f, s: f(s - 1))


@plant("factors of two temperature groups swapped", "groups", "step")
def _(e):
    wrap(e.q, "lambdas", lambda f, s, ek: (lambda lam, h: (lam[[1, 0, *range(2, len(lam))]], h))(*f(s, ek)))


@plant("the group without a thermostat gets one", "groups", "step")
def _(e):
    r = e.q.r = e.own_input()
    r.tau_t = np.where(r.tau_t < 0, 1.0, r.tau_t)


@plant("Berendsen's thermostat with the target of the other group", "berendsen_t", "step")
def _(e):
    r = e.q.r = e.own_input()
    r.ref_t = np.asarray(r.ref_t, float) * np.array([1.0, 1.01])


@plant("beads outside of all groups lose the motion of the centre of mass", "groups", "step")
def _(e):
    def drift(f, v):
        u, less = f(v)
        k = e.S["com"] >= e.q.ngc
        w = e.q.m[k]
        less[k] = (w[:, None] * v[k]).sum(0) / w.sum()
        return u, less
    wrap(e.q, "drift", drift)


@plant("one centre of mass keeps moving", "groups", "step")
def _(e):
    wrap(e.q, "drift", lambda f, v: (lambda u, less: (u, np.where((e.S["com"] == 1)[:, None], 0.0, less)))(*f(v)))


# ---------------------------------------------------------------------------------------------------------------- pressure
def _one_number(f, *a):
    old = noise.barostat
    noise.barostat = lambda s, seed, n, real: [old(s, seed, 1, real)[0]] * n
    try:
        return f(*a)
    finally:
        noise.barostat = old


plant("C-rescale with one random number for all axes", "tension_cr", "step", 3)(lambda e: wrap(e.q, "mu", _one_number))


@plant("the barostat works with a pressure half a bar off the one in the file", "dodecahedron", "step", 12)
def _(e):
    wrap(e.q, "mu", lambda f, s, p, V, H: f(s, p + 0.5 * np.eye(3), V, H))


@plant("C-rescale's noise from a bath 5 K warmer", "intervals", "step", 12)
def _(e):
    r = e.q.r = e.own_input()
    r.ensemble_t += 5.0


@plant("C-rescale doesn't scale the velocities", "dodecahedron", "after")
def _(e, s, x, v, L, o):
    if e.q.p_step(s):
        o["v"] = (o["v"].astype(float) @ o["mu"]).astype(np.float32)


@plant("one coupling step leaves the tilt of the box as it was", "dodecahedron", "after", 12)
def _(e, s, x, v, L, o):
    if s == 10:
        o["L"] = o["L"].copy()
        k = np.tril_indices(3, -1)
        o["L"][k] = L[k]


@plant("Berendsen's barostat scales the velocities, too", "ber_aniso", "after")
def _(e, s, x, v, L, o):
    if e.q.p_step(s):
        o["v"] = (o["v"].astype(float) @ np.linalg.inv(o["mu"])).astype(np.float32)


@plant("pressure along z in the coupling of the plane", "ber_semi", "step", 3)
def _(e):
    wrap(e.q, "mu", lambda f, s, p, V, H: f(s, p[[2, 1, 2]][:, [2, 1, 2]], V, H))


@plant("surface tension 1 % too small", "tension_cr", "step", 12)
def _(e):
    e.q.pref = e.q.pref * np.array([[0.99, 1, 1], [1, 0.99, 1], [1, 1, 1]])


@plant("Parrinello-Rahman: surface tension divided by the height, not as stock does", "tension_pr", "step", 23)
def _(e):
    keep = e.q.pref

    def push(f, H, bv, p):
        e.q.pref = keep * np.array([[H[0, 0] / H[2, 2], 1, 1], [1, H[1, 1] / H[2, 2], 1], [1, 1, 1]])
        out = f(H, bv, p)
        e.q.pref = keep
        return out
    wrap(e.q, "pr_push", push)


@plant("Parrinello-Rahman with the pressure of one coupling earlier", "pr_iso", "step", 23)
def _(e):
    def push(f, H, bv, p):
        old, e.memo = e.memo, p.copy()
        return f(H, bv, np.zeros((3, 3)) if old is None else old)
    wrap(e.q, "pr_push", push)


@plant("Parrinello-Rahman: the box velocity of the input is forgotten", "pr_moving", "step", 13)
def _(e):
    e.q.bv = 0.0 * e.q.bv


@plant("Parrinello-Rahman without its friction on the velocities", "pr_iso", "step", 23)
def _(e):
    wrap(e.q, "of_box", lambda f, H, A: f(H, A) * (0.0 if A is e.q.bv else 1.0))


@plant("Parrinello-Rahman: anisotropic coupling with the mean pressure", "pr_aniso", "step", 23)
def _(e):
    wrap(e.q, "pr_push", lambda f, H, bv, p: f(H, bv, np.eye(3) * np.trace(p) / 3))


@plant("pressure from the kinetic energy of one half step", "pr_semi", "record", 3)
def _(e, s, rec):
    rec["Pressure"] += 0.004 * 2 * step.PRESFAC / rec["Volume"] * rec["Kinetic En."] / 3


@plant("conserved energy without the share of the box", "pr_semi", "record", 23)
def _(e, s, rec):
    e.first_box = getattr(e, "first_box", e.q.box_energy(e.L.astype(float), e.q.bv))
    rec["Conserved En."] -= e.q.box_energy(e.L.astype(float), e.q.bv) - e.first_box


@plant("conserved energy without the work of the barostat", "sites_mesh", "record")
def _(e, s, rec):
    e.memo = (e.memo or 0.0) + e.o["work"]
    rec["Conserved En."] -= e.memo


# ---------------------------------------------------------------------------------------------------------------- pulling
def _pull(change):
    """change(p, s, x, L, F, energy, virial) -> energy, virial; F holds only the forces of the pulling."""
    def do(e):
        p = e.q.extras[0]

        def forces(f, s, x, L, F):
            G = np.zeros_like(F)
            name, V, W = f(s, x, L, G)
            V, W = change(e, p, s, x, L, G, V, W)
            F += G
            return name, V, W
        wrap(p, "forces", forces)
    return do


def _no_reaction(e, p, s, x, L, F, V, W):
    F[p.p.groups[p.p.coords[0].group[0]].atoms] = 0.0
    return V, W


plant("pulling: no force on the reference group", "pull_plate", "step", 3)(_pull(_no_reaction))
def _not_on_sites(e, p, s, x, L, F, V, W):
    F[e.S["sites"].is_site] = 0.0
    return V, W


plant("pulling: forces on sites lost", "tug_sites", "step", 3)(_pull(_not_on_sites))
plant("virial of the pulling missing", "pull_all", "step", 3)(_pull(lambda e, p, s, x, L, F, V, W: (V, 0.0 * W)))
plant("virial of the pulling transposed", "pull_all", "step", 3)(_pull(lambda e, p, s, x, L, F, V, W: (V, W.T)))


def _flat_weights(e, p, s, x, L, F, V, W):
    g = p.p.groups[p.p.coords[0].group[0]].atoms
    F[g, :2] = 0.0                                                 # the axis is z: only the weights push sideways
    return V, W


plant("pulling in a cylinder: weights without their slope", "pull_plate", "step", 3)(_pull(_flat_weights))


def _sum_of_axes(e, p, s, x, L, F, V, W):
    c = p.p.coords[0]
    v, R2, ix, m = c.vec.astype(float), p.p.cylinder_r ** 2, p.p.groups[c.group[0]].atoms, p.w[c.group[0]]
    dx = near(x[ix] - (p.seen[s][c.group[1]] - p.reference(c, p.t0 + s * p.dt) * v), L)
    a = dx @ v
    rho = dx - a[:, None] * v
    q = (rho ** 2).sum(1) / R2
    w, dw = np.where(q < 1, (1 - q) ** 2, 0.0), np.where(q < 1, -2 * (1 - q) / R2, 0.0)
    M = (m * w).sum()
    d = p.scalars[0] * (m / M * (1 - v.sum()) * (m * w * a).sum() / M * 2 * dw)[:, None] * rho
    F[ix] -= d
    k = c.group[1]
    F[p.p.groups[k].atoms] += (p.w[k] / p.w[k].sum())[:, None] * d.sum(0)
    return V, W


plant("pulling in a cylinder along -z with the radial forces of GROMACS (cyl_dev)", "pull_origin", "step", 3)(_pull(_sum_of_axes))


@plant("pulling: the reference of a dihedral taken back by one turn only, as by GROMACS and V79.0", "pull_turns", "step")
def _(e):
    e.q.extras[0].fold = lambda d: d - math.copysign(2 * math.pi, d) if abs(d) > math.pi else d


@plant("pulling: moving reference one step late", "pull_all", "step", 3)
def _(e):
    p = e.q.extras[0]
    wrap(p, "reference", lambda f, c, t: f(c, t - p.dt))


@plant("pulling: one group without its weights", "pull_all", "step", 3)
def _(e):
    p = e.q.extras[0]
    k = next(k for k, g in enumerate(p.p.groups) if len(g.weights))
    p.w[k] = p.m[p.p.groups[k].atoms]


def _left_over(e, p, s, x, L, F, V, W):
    c = p.p.coords[0]
    f = np.array([3.0, -2.0, 1.0])                                 # what stock takes from an earlier coordinate
    for g, sign in ((c.group[3], 1.0), (c.group[2], -1.0)):
        w = p.w[g]
        F[p.p.groups[g].atoms] += sign * (w / w.sum())[:, None] * f
    return V, W


plant("pulling along two other groups: a force that nobody set, as in stock", "pull_relative", "step", 3)(_pull(_left_over))


# ---------------------------------------------------------------------------------------------------------------- PLUMED
def _bias(change):
    """change(e, s, forces, virial) -> forces, virial of the bias, with the forces on sites handed on already."""
    def do(e):
        def finish(f, s, x, L, r, energy):
            old = r["near"]
            f(s, x, L, r, energy)
            g, w = change(e, s, r["biased"], r["vir"]["plumed"])
            r["near"], r["vir"]["plumed"] = old + g, w
            return r
        wrap(e.q.plumed, "finish", finish)
    return do


def _late(e, s, f, w):
    old, e.memo = e.memo, (f, w)
    return old or (0 * f, 0 * w)


plant("PLUMED: bias of the step before", "bias_metad", "bias", 3)(_bias(_late))
plant("PLUMED: virial missing", "bias_metad", "bias", 3)(_bias(lambda e, s, f, w: (f, 0 * w)))
plant("PLUMED: whole virial instead of half of it", "bias_opes", "bias", 3)(_bias(lambda e, s, f, w: (f, 2 * w)))
plant("PLUMED: virial transposed", "bias_walkers", "bias", 3)(_bias(lambda e, s, f, w: (f, w.T)))
plant("PLUMED: only the diagonal of the virial", "bias_learned", "bias", 3)(_bias(lambda e, s, f, w: (f, np.diag(np.diag(w)))))
plant("PLUMED: no bias on every second step", "bias_learned", "bias", 3)(_bias(lambda e, s, f, w: (f * (s % 2 == 0), w * (s % 2 == 0))))


@plant("PLUMED: forces on sites lost", "tug_sites", "bias", 3)
@plant("PLUMED: forces on sites lost", "bias_walkers", "bias", 3)
def bias_not_on_sites(e):
    st = e.q.plumed.sites = copy.copy(e.q.plumed.sites)

    def spread(F, x, L, virial=False):
        F[st.is_site] = 0.0
        return np.zeros((3, 3))
    st.spread = spread


@plant("PLUMED gets the box of the start", "bias_walkers", "bias")
def _(e):
    def finish(f, s, x, L, r, energy):
        e.box0 = getattr(e, "box0", L.copy())
        return f(s, x, e.box0, r, energy)
    wrap(e.q.plumed, "finish", finish)


@plant("PLUMED isn't called on steps that need no bead", "bias_nothing", "bias")
def _(e):
    wrap(e.q.plumed, "finish", lambda f, s, x, L, r, energy: f(s, x, L, r, energy) if s % 4 == 0 else r)


@plant("PLUMED's stop flag ignored", "bias_stop", "bias", 14)
def _(e):
    e.deaf = True


@plant("the run ends in the step of PLUMED's stop flag, not one step later", "bias_stop", "bias", 14)
def _(e):
    e.hasty = True


@plant("PLUMED computes one step twice", "bias_opes", "bias")
def _(e):
    def finish(f, s, x, L, r, energy):
        if s == 10:
            f(s, x, L, {**r, "vir": dict(r["vir"])}, energy)
            e.q.plumed.last = None
        return f(s, x, L, r, energy)
    wrap(e.q.plumed, "finish", finish)


@plant("PLUMED is told another temperature", "bias_learned", "input")
def _(e):
    e.told = dict(e.S)
    e.told["tpr"] = t = copy.copy(e.S["tpr"])
    t.ir = copy.copy(t.ir)
    t.ir.ensemble_t += 10.0


@plant("PLUMED's clock runs a millionth too fast", "bias_nothing", "input")
def _(e):
    e.told = dict(e.S)
    e.told["tpr"] = t = copy.copy(e.S["tpr"])
    t.ir = copy.copy(t.ir)
    t.ir.dt *= 1 + 1e-6


@plant("PLUMED's bias on the energy scales only the forces", "bias_energy", "bias", 3)
@plant("a second part judged alone: PLUMED's bias on the energy scales only the forces", "bias_energy", "bias", 6, stop=-11)
def _(e):
    def finish(f, s, x, L, r, energy):
        w = dict(r["vir"])
        f(s, x, L, r, energy)
        r["vir"] = {**w, "plumed": np.zeros((3, 3))}
        return r
    wrap(e.q.plumed, "finish", finish)


@plant("PLUMED is told the energy of the step before", "bias_energy", "bias", 3)
def _(e):
    def finish(f, s, x, L, r, energy):
        old, e.memo = e.memo, energy()
        return f(s, x, L, r, lambda: e.memo if old is None else old)
    wrap(e.q.plumed, "finish", finish)


# What V79.2 RC1 did in a step that it had to begin again because the box had left the range of its plans: what the first try had added up was still there
@plant("PLUMED is told twice the energy in one step after a change of the box", "squeeze_energy", "bias", 14)
def _(e):
    wrap(e.q.plumed, "finish", lambda f, s, x, L, r, energy: f(s, x, L, r, (lambda: 2 * energy()) if s == 11 else energy))


@plant("the virial of one pressure step counts twice", "squeeze_tens", "force", 14)
def _(e, s, x, L, r):
    if s == 10:
        r["vir"] = {k: 2 * np.asarray(w) for k, w in r["vir"].items()}


@plant("the energies of one step count twice", "squeeze_energy", "record", 14)
def _(e, s, rec):
    if s == 11:
        rec["Potential"] *= 2


@plant("the waves of the first step after a jump of the box are those of the old box", "leap_card", "force", 14)
def _(e, s, x, L, r):
    if s == 11:
        assert np.max(np.abs(np.asarray(L) - np.asarray(e.before[1]))) > 0.1
        r["mesh"] = e.q.forces(s, x, e.before[1])["mesh"]


def network(name):
    """A script whose network is another one of data/ (make_model.py)."""
    return lambda text: text.replace("FILE=../model.ptc", f"FILE={Path(__file__).resolve().parent / 'data' / name}")


plant("a network calculated on another kind of CPU, so with other last digits", "bias_learned", "script", where=ALLOWED)(network("model_other_cpu.ptc"))
plant("a second part judged alone: a network calculated on another kind of CPU", "bias_learned", "script", stop=-11, where=ALLOWED)(network("model_other_cpu.ptc"))
plant("the outputs of a network are off by a millionth", "bias_learned", "script")(network("model_wrong.ptc"))
plant("a second part judged alone: the outputs of a network are off by a millionth", "bias_learned", "script", stop=-11)(network("model_wrong.ptc"))


def instead(old, new):
    """A script that says something else at one place."""
    def do(text):
        if text.count(old) != 1:
            raise ValueError(f"{old!r} stands {text.count(old)} times in the script")
        return text.replace(old, new)
    return do


for _what, _old, _new in (("a centre is made whole in the order of the input, not in that of the script", "g: CENTER ATOMS=b\n", "g: CENTER ATOMS=sorted\n"),
                          ("a centre of mass with the same weight for each bead", "h: COM ", "h: CENTER "),
                          ("a gyration tensor without the masses", " MASS_WEIGHTED", ""),
                          ("contacts: the list is made one step too late", "NL_CUTOFF=0.9 NL_STRIDE=4", "NL_CUTOFF=0.9 NL_STRIDE=5"),
                          ("contacts: a list for every step", "NL_CUTOFF=0.9 NL_STRIDE=4", "NL_CUTOFF=0.9 NL_STRIDE=1"),
                          ("contacts: the list reaches a thousandth of a nanometre too far", "NL_CUTOFF=0.9 ", "NL_CUTOFF=0.901 "),
                          ("contacts: the function isn't stretched to end at zero", " D_MAX=1.2}", " D_MAX=1.2 NOSTRETCH}"),
                          ("contacts: two beads that are in both groups count only once", "both: COORDINATION GROUPA=b GROUPB=o R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.0 NL_STRIDE=3\n",
                           "twice: COORDINATION GROUPA=b GROUPB=o R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.0 NL_STRIDE=3\nextra: COORDINATION GROUPA=shared R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.0 NL_STRIDE=3\n"
                           "both: COMBINE ARG=twice,extra COEFFICIENTS=1,-1 PERIODIC=NO\n")):
    plant(f"PLUMED's sums on the card: {_what}", "bias_card", "script")(instead(_old, _new))


@plant("PLUMED's sums on the card: the force on a centre of mass goes to its beads in equal shares", "bias_card", "bias", 3)
def _(e):
    t, first = e.S["tpr"], 0
    for b in t.blocks:
        if t.moltypes[b.type].name == "ROD_1":
            break
        first += b.n * t.moltypes[b.type].nr
    k = first + np.arange(t.moltypes[b.type].nr)

    def finish(f, s, x, L, r, energy):
        old = r["near"]
        f(s, x, L, r, energy)
        g = r["biased"].copy()
        g[k] = g[k].sum(0) / len(k)                                # nothing else in the script acts on these beads but their contacts, which stay small
        r["near"] = old + g
        return r
    wrap(e.q.plumed, "finish", finish)


def written(name, column, change):
    """Changes the numbers of one column in the last block of a file of PLUMED, the one of this run: change(value, line) -> value."""
    def do(folder):
        lines = (folder / name).read_text().split("\n")
        head = max(i for i, w in enumerate(lines) if w.startswith("#! FIELDS"))
        j = lines[head].split()[2:].index(column)
        for k, i in enumerate(i for i in range(head + 1, len(lines)) if lines[i].strip() and lines[i].lstrip()[0] != "#"):
            w = lines[i].split()
            lines[i] = " ".join([*w[:j], repr(change(float(w[j]), k)), *w[j + 1:]])
        (folder / name).write_text("\n".join(lines))
    return do


for _what, _stage, _where in (("sums from the card with other last digits", "card", ALLOWED), ("the same other last digits, though the engine leaves all sums to PLUMED", "files", PLANTS)):
    plant(f"PLUMED: {_what}", "bias_metad", _stage, where=_where)(written("HILLS_METAD", "ncn", lambda v, k: v + 5e-12 * (-1) ** k))
plant("PLUMED's sums on the card: added up in single precision", "bias_card", "card")(written("COLVAR", "one", lambda v, k: float(np.float32(v))))


@plant("PLUMED: a weight in the head of the last state of OPES is off by a billionth", "bias_opes", "card")
def _(folder):
    a, b, c = (p := folder / "STATE").read_text().rpartition("#! SET sum_weights ")
    v, new, rest = c.partition("\n")
    p.write_text(a + b + repr(float(v) + 1e-9 * max(1.0, float(v)) * 1.5) + new + rest)


plant("PLUMED: one sum of contacts from the card is off by a billionth", "bias_metad", "card")(written("HILLS_METAD", "ncn", lambda v, k: v + 1e-9 * (k == 3)))


# ---------------------------------------------------------------------------------------------------------------- dihedrals with an end on their axis
def soft_limit(kinds):
    """kinds: function (step, does it have neither energies nor a virial?) -> the kinds of dihedrals that get the soft limit (bonded.SOFT); all others are cut off."""
    def do(e):
        e.q.soft = lambda s: kinds(s, e.q.plain(s))
    return do


def other_limits(soft, hard, only=slice(None), rule=None):
    """These numbers in the place of stock's, for all dihedrals or for some terms of each kind. rule: "soft" or "hard" in every step, or None: the one that the kind has in this step."""
    def do(e, s, x, L, r):
        for key in ("PDIHS", "PIDIHS", "IDIHS", "RBDIHS", "FOURDIHS", "DIHRES"):
            (name, fun), some = TERMS[key], {**e.S, key: e.S[key][only], key + "_p": e.S[key + "_p"][only]}
            own = "soft" if name in e.q.soft(s) else "hard"

            def by(*how):
                def do_(F):
                    before = bonded.Axis.rule, bonded.SOFT, bonded.HARD
                    bonded.Axis.rule, bonded.SOFT, bonded.HARD = how
                    try:
                        return fun(some, r["x"], L, F)
                    finally:
                        bonded.Axis.rule, bonded.SOFT, bonded.HARD = before
                return do_
            replace(e, r, x, L, name, by(own, bonded.SOFT, bonded.HARD), by(rule or own, soft, hard))
    return do


def turned(e, s, x, L, r, of):
    """Proper dihedrals of the numbers of(products, sizes) get the forces that belong to -phi. products: their triple products (bonded.LOST) in units of what rounding can hide; sizes: how much this changes the force."""
    ix, p, fun, x = e.S["PDIHS"], e.S["PDIHS_p"], TERMS["PDIHS"][1], r["x"]
    b1, b2, b3 = (near(x[ix[:, k + 1]] - x[ix[:, k]], L) for k in range(3))
    size = lambda v: np.linalg.norm(v, axis=1)
    t = np.abs((b1 * np.cross(b2, b3)).sum(1)) / (bonded.LOST * size(b1) * size(b2) * size(b3))

    def wrong(k):
        def do_(F):
            G = np.zeros_like(F)
            v, w = fun({**e.S, "PDIHS": ix[k], "PDIHS_p": p[k] * np.where(np.arange(p.shape[1]) == 0, -1.0, 1.0)}, x, L, G)          # V'(-phi; phi0) = -V'(phi; -phi0)
            F -= G
            return v, -w
        return do_

    def right(k):
        return lambda F: fun({**e.S, "PDIHS": ix[k], "PDIHS_p": p[k]}, x, L, F)
    change = np.zeros(len(ix))
    for k in np.flatnonzero(t < 20):
        A, B = np.zeros_like(x), np.zeros_like(x)
        right([k])(A), wrong([k])(B)
        change[k] = np.linalg.norm(A - B, axis=1).max()
    k = of(t, change)
    if len(k):
        replace(e, r, x, L, "proper", right(k), wrong(k))


@plant("the sign of phi is lost in the rounding where both ends of a dihedral are on its axis, as in every program in single precision", "straight", "force", where=ALLOWED)
def _(e, s, x, L, r):
    if e.q.plain(s):
        turned(e, s, x, L, r, lambda t, change: np.flatnonzero((t < 0.5) & (e.rng.random(len(t)) < 0.5)))


@plant("the sign of phi is wrong in one dihedral with both ends close to the axis, though rounding doesn't explain it", "straight", "force")
def _(e, s, x, L, r):
    if e.q.plain(s) and s >= ONCE and e.memo is None:
        def one(t, change):
            k = np.flatnonzero((t > 1.5) & (t < 20) & (change > 1))
            e.memo = k[np.argsort(change[k])[len(k) // 2]][None]
            return e.memo
        turned(e, s, x, L, r, one)


for _tail, _stop in (("", 0), (", seen from frames 20 steps apart", -1)):
    _stock, _cut, _soft = (lambda s, plain: bonded.SIMD if plain else ()), (lambda s, plain: ()), (lambda s, plain: bonded.EVERY)
    plant(f"dihedrals with an end on their axis: cut off in every step, as on a GPU and by V79.0{_tail}", "straight", "step", stop=_stop, where=ALLOWED)(soft_limit(_cut))
    plant(f"dihedrals with an end on their axis: the soft limit in every step for all kinds, as by V79.1{_tail}", "straight", "step", stop=_stop, where=ALLOWED)(soft_limit(_soft))
    for _what, _way, _do in (("as GROMACS on a CPU, though V79.1's way is asked for", "soft", _stock), ("cut off in every step, though V79.1's way is asked for", "soft", _cut),
                             ("the soft limit in every step, though V79.0's way is asked for", "cut", _soft), ("the soft limit in every step, though GROMACS's way on a CPU is asked for", "stock", _soft)):
        plant(f"dihedrals with an end on their axis: {_what}{_tail}", "straight", "step", stop=_stop, way=_way)(soft_limit(_do))
    plant(f"dihedrals with an end on their axis: no limit{_tail}", "straight", "force", stop=_stop)(other_limits(0.0, 0.0))
for _what, _do in (("the soft limit in steps with energies or a virial, too", lambda s, plain: bonded.SIMD), ("the soft limit in a step with a virial, but no energies", lambda s, plain: bonded.SIMD if plain or s == 5 else ()),
                   ("the soft limit in a step with energies", lambda s, plain: bonded.SIMD if plain or s == 4 else ()), ("the soft limit for impropers and restraints, too", lambda s, plain: bonded.EVERY if plain else ()),
                   ("the soft limit in every step, but not for restraints", lambda s, plain: (*bonded.SIMD, "improper")), ("the soft limit in every step, but not for impropers", lambda s, plain: (*bonded.SIMD, "dihres")),
                   ("the soft limit in every step but one, which has energies", lambda s, plain: () if s == 4 else bonded.EVERY), ("the soft limit in every step but one, which has a virial and no energies", lambda s, plain: () if s == 5 else bonded.EVERY),
                   ("the soft limit in every step but one plain one", lambda s, plain: () if s == ONCE else bonded.EVERY),
                   ("the soft limit for restraints, too", lambda s, plain: (*bonded.SIMD, "dihres") if plain else ()), ("one plain step cut off", lambda s, plain: bonded.SIMD if plain and s != ONCE else ()),
                   ("one kind cut off in plain steps, too", lambda s, plain: bonded.SIMD[:3] if plain else ()), ("cut off in every step up to 6, then as on a CPU", lambda s, plain: bonded.SIMD if plain and s > 6 else ())):
    plant(f"dihedrals with an end on their axis: {_what}", "straight", "step")(soft_limit(_do))
for _what, _how in (("soft limit at 0.001 nm", (1e-6, bonded.HARD)), ("cut off at 4.9e-4 nm instead of 3.5e-4", (bonded.SOFT, bonded.SOFT)), ("soft limit at 4.5e-4 nm instead of 4.9e-4", (2e-7, bonded.HARD)),
                    ("a single one of each kind is cut off in every step", (bonded.SOFT, bonded.HARD, slice(26, 27), "hard"))):
    plant(f"dihedrals with an end on their axis: {_what}", "straight", "force")(other_limits(*_how))


# ---------------------------------------------------------------------------------------------------------------- sums that blocks of a launch share
def in_shares(n, m=0, p=None, says=None):
    """The force that a charge gets from the others falls into n more parts than one, each rounded to the grid, in steps with neither energies nor a virial, into p more in those with a virial only, into m more in all others.
    The log says so (judge.shares), or something else: says."""
    p = m if p is None else p

    def do(e, s, x, L, r):
        e.shares, k = says or (n, m, p), np.flatnonzero((e.S["charge"] != 0) & e.q.has)
        r["mesh"][k] += fo.GRID * e.rng.uniform(-0.5, 0.5, ((n, m, p)[e.q.books(s)], len(k), 3)).sum(0)
    return do


plant("the waves of a direct Ewald sum in 55 rounded shares, as by V79.1", "triangles", "force", where=ALLOWED, every=4)(in_shares(55))
plant("the same in 56 rounded shares, and in 74 in steps with a virial, as by the third state of V79.1", "triangles", "force", where=ALLOWED, every=4)(in_shares(56, 74))
plant("the same in 237 small pieces, also in steps with a virial but without energies, as by V79.2", "triangles", "force", where=ALLOWED, every=4)(in_shares(237, 0, 237))
plant("the waves in 237 rounded pieces in steps with energies, too, and the log doesn't say so", "triangles", "force", every=4)(in_shares(237, 237, 237, says=(237, 0, 237)))
plant("the waves in 237 rounded pieces in steps with a virial, too, and the log doesn't say so", "triangles", "force", every=4)(in_shares(237, 0, 237, says=(237, 0, 0)))
plant("a reaction field without lists in 32 rounded shares, as by V79.1", "chains", "force", where=ALLOWED)(in_shares(31, 31))


@plant("one of 55 shares of the waves is missing for one charge in one step", "triangles", "force", every=4)
def _(e, s, x, L, r):
    in_shares(55)(e, s, x, L, r)
    if s >= ONCE and e.memo is None and e.q.plain(s):
        k = np.flatnonzero((e.S["charge"] != 0) & e.q.has)
        e.memo = k[np.argsort(np.linalg.norm(r["mesh"][k], axis=1))[len(k) // 4]]          # three quarters of the others are pulled harder
        r["mesh"][e.memo] *= 1 - 1 / 55


@plant("one of 74 shares of the waves is missing for one charge in one step with a virial", "triangles", "force", every=4)
def _(e, s, x, L, r):
    in_shares(56, 74)(e, s, x, L, r)
    if s >= ONCE and e.memo is None and not e.q.plain(s):
        k = np.flatnonzero((e.S["charge"] != 0) & e.q.has)
        e.memo = k[np.argsort(np.linalg.norm(r["mesh"][k], axis=1))[len(k) // 4]]
        r["mesh"][e.memo] *= 1 - 1 / 74


@plant("one of 32 ranges of partners is missing for one charge in one step", "chains", "force")
def _(e, s, x, L, r):
    in_shares(31, 31)(e, s, x, L, r)
    if s == ONCE:
        c, q = np.flatnonzero(e.S["charge"]), e.S["charge"]
        pr = pairs_between(e.S, r["x"], L, 0.0, e.P["rq"])
        pr = pr[(q[pr] != 0).all(1)]
        pr = np.concatenate([pr, pr[:, ::-1]])
        pr = pr[e.q.has[pr[:, 0]]]
        f = pair_force({**e.S, "c6": 0 * e.S["c6"], "c12": 0 * e.S["c12"]}, e.P, pr[:, 1], pr[:, 0], r["x"], L)      # what the second one does to the first
        key, at = np.unique(pr[:, 0] * 32 + np.searchsorted(c, pr[:, 1]) * 32 // len(c), return_inverse=True)
        share = np.stack([np.bincount(at, weights=f[:, k], minlength=len(key)) for k in range(3)], axis=1)
        k = np.argsort(np.linalg.norm(share, axis=1))[len(key) // 4]
        r["near"][key[k] // 32] -= share[k]


# ---------------------------------------------------------------------------------------------------------------- restarts
def last_hill(e, change):
    """Changes the last line of the file of hills, which the next part reads. Returns the function that puts the old one back."""
    p = e.q.plumed.folder / "HILLS"
    old = p.read_text()
    lines = old.rstrip("\n").split("\n")
    lines[-1] = "  ".join(change([k.split() for k in lines if k.strip() and k.lstrip()[0] != "#"]))
    p.write_text("\n".join(lines) + "\n")
    return lambda: p.write_text(p.read_text().replace(lines[-1], old.rstrip("\n").split("\n")[-1]))


# Stopped after 50 steps, a search step. Elsewhere the beads jump into the box where the part ends, and a variable without periodic images jumps with them, so far that the old hills don't matter any more.
# The place along the first variable, whose hills are 0.3 wide: along the second one, 2 wide, 1e-5 changes the bias by less than its last printed digit.
@plant("a restart reads the last hill 1e-5 beside its place", "bias_contacts", "restart", 12, stop=50)
def _(e, cpt):
    cpt["undo"] = [last_hill(e, lambda w: [w[-1][0], repr(float(w[-1][1]) + 1e-5), *w[-1][2:]])]


@plant("the last hill before a stop lies where the one before it lies", "bias_contacts", "restart", 12, stop=12)
def _(e, cpt):
    last_hill(e, lambda w: [w[-1][0], *w[-2][1:3], *w[-1][3:]])


@plant("restart forgets the velocities of the box", "pr_semi", "restart", 6, stop=17)
def _(e, cpt):
    cpt["bv"] = 0.0 * cpt["bv"]


@plant("restart forgets the stored pressure", "pr_iso", "restart", 6, stop=11)
def _(e, cpt):
    cpt["pprev"] = 0.0 * cpt["pprev"]


@plant("restart takes the thermostat's energy from the new velocities", "sites_mesh", "restart", 6, stop=11)
def _(e, cpt):
    cpt["ek"] = None


@plant("restart one step too early", "chains", "restart", 6, stop=7)
def _(e, cpt):
    f = e.frames[-2]
    cpt.update(x=f["x"], v=f["v"], L=f["box"])


@plant("restart begins the sum of the conserved energy anew", "sites_mesh", "restart", 6, stop=11)
def _(e, cpt):
    cpt["booked"] = 0.0


def other_image(off, speed=0.0):
    """The second part begins with some beads in another image of the box, one of them off (nm) beside its place, and one bead that is speed (nm/ps) too fast."""
    def do(e, cpt):
        H, x = rows(np.asarray(cpt["L"], float)), np.array(cpt["x"])
        k = np.arange(3, len(x), 7)
        x[k] = (x[k] + np.random.default_rng(5).integers(-1, 2, (len(k), 3)) @ H).astype(x.dtype)
        x[k[0], 1] += off
        cpt["x"] = x
        if speed:
            cpt["v"] = np.array(cpt["v"])
            cpt["v"][np.flatnonzero(e.q.has)[40], 2] += speed
    return do


for name_ in ("sites_mesh", "skew"):
    plant("the second part puts beads into the box first, as V79 does with a checkpoint of GROMACS", name_, "restart", 6, stop=11, where=ALLOWED)(other_image(0.0))
    plant("the second part puts beads into the box first, one of them 1e-5 nm beside its place", name_, "restart", 6, stop=11)(other_image(1e-5))
    plant("the second part puts beads into the box first, and one of them gets 1e-6 nm/ps faster", name_, "restart", 6, stop=11)(other_image(0.0, 1e-6))


# ---------------------------------------------------------------------------------------------------------------- a part of a run whose past no frame tells
@plant("a second part judged alone: the thermostat of its first step is 0.4 % off", "sites_mesh", "step", 6, stop=-11)
def _(e):
    old = e.q.lambdas

    def lambdas(s, ek):
        lam, heat = old(s, ek)
        return lam * (1.004 if s == 11 else 1.0), heat
    e.q.lambdas = lambdas


@plant("a second part judged alone: one bead gets a wrong force in its first step", "sites_mesh", "force", 6, stop=-11)
def _(e, s, x, L, r):
    if s == 11:
        k = np.flatnonzero(e.q.has & ~e.S["sites"].is_site)[-1]
        r["near"][k] += (0.0, 3.0, 0.0)


@plant("a second part judged alone: the box is pushed twice in its third step", "pr_always", "step", 6, stop=-11)
def _(e):
    def push(f, H, bv, p):
        e.memo = (e.memo or 0) + 1
        bv = f(H, bv, p)
        return f(H, bv, p) if e.memo == 3 else bv
    wrap(e.q, "pr_push", push)


@plant("a second part judged alone: PLUMED has forgotten its hills", "bias_learned", "bias", 6, stop=-11)
def _(e):
    """In the second part PLUMED starts anew, as if there had been no first one: it moves the old hills out of the way."""
    if [k for k in (e.q.plumed.folder / "HILLS").read_text().split("\n") if k.strip() and k.lstrip()[0] != "#"]:
        e.q.plumed.close()
        e.q.plumed = e.make(e.told, False)


# ---------------------------------------------------------------------------------------------------------------- files of the pulling
def turns(e):
    """Columns with the value and the reference of the first dihedral."""
    return [i for i, w in enumerate(e.q.extras[0].what) if w == "turn"][:2]


@plant("a restart forgets the sums of the pull files", "pull_prints", "restart", 12, stop=11)
def _(e, cpt):
    cpt["since"] = [[], []]


@plant("a mean in the pull files leaves out the step of its own line", "pull_prints", "line")
def _(e, k):
    if len(e.since[k]) > 1:
        e.since[k].pop()


@plant("the file of the pull forces holds those of the step, not the mean", "pull_prints", "line")
def _(e, k):
    if k == 1:
        e.since[k] = e.since[k][-1:]


@plant("the pull file holds the reference of the step before", "pull_prints", "line")
def _(e, k):
    if k == 0:
        c = e.q.extras[0].p.coords[4]
        for row_ in e.since[0]:
            row_[turns(e)[1]] -= math.degrees(c.rate) * e.q.dt


@plant("the pull file holds the centre of the wrong group", "pull_prints", "line")
def _(e, k):
    if k == 0:
        what = e.q.extras[0].what
        for row_ in e.since[0]:
            for d in (0, 2):                                       # the first coordinate knows no y
                row_[what.index((0, d))] = row_[what.index((1, d))]


@plant("the pull file holds the parts of a vector with the wrong sign", "pull_prints", "line")
def _(e, k):
    if k == 0:
        for row_ in e.since[0]:
            row_[2] *= -1


# ---------------------------------------------------------------------------------------------------------------- pair lists that are used for ten steps
def shorter(e, by):
    e.lists = e.lists._replace(radius=e.lists.radius - by)


def charge_lists(e, by=0.0, every=None):
    r, k, *split = e.lists.charges
    e.lists = e.lists._replace(charges=(r - by, every or k, *split))


def one_pair_gone(e, s, x, L, r):
    """A pair within the cutoff that the list has had all the time is missing in steps 13 to 16 of every twenty."""
    if s % 20 not in range(13, 17):
        return
    if s % 20 == 13:
        rc = e.P["rc"]
        pr = pairs_between(e.S, r["x"], L, 0.70 * rc, 0.85 * rc)
        f = np.linalg.norm(pair_force(e.S, e.P, pr[:, 0], pr[:, 1], r["x"], L), axis=1)
        e.memo = pr[np.argsort(f)[-len(f) // 3]][None]             # an ordinary one: a third of the others pull harder
    pairs(e, r, x, L, e.memo, -1.0)


@plant("one row of the lists lacks four partners at the densest place", "grain_2", "force")
def row_too_short(e, s, x, L, r):
    """V79 on 25 December 2026: a row too few where two beads share more than 255 partners, and no flag."""
    if s < ONCE:
        return
    if e.memo is None:
        rc, n = e.P["rc"], e.S["n"]
        pr = pairs_between(e.S, r["x"], L, 0.0, rc)
        most = np.bincount(pr.ravel(), minlength=n).argmax()
        mine = pr[(pr == most).any(1)]
        d = np.linalg.norm(near(r["x"][mine[:, 1]] - r["x"][mine[:, 0]], L), axis=1)
        mine = mine[(d > 0.70 * rc) & (d < 0.95 * rc)]
        f = np.linalg.norm(pair_force(e.S, e.P, mine[:, 0], mine[:, 1], r["x"], L), axis=1)
        e.memo = mine[np.argsort(f)[np.linspace(0, len(f) - 1, 6).astype(int)[1:-1]]]      # neither the strongest nor the weakest
    pairs(e, r, x, L, e.memo, -1.0)


for stop_, how_ in ((-2, ""), (-3, ", seen from frames 20 steps apart")):
    plant(f"the pair lists end 0.03 nm earlier than the program says{how_}", "plain", "input", 30, stop=stop_)(lambda e: shorter(e, 0.03))
    plant(f"the pair lists are made every 20 steps, not every ten as the program says{how_}", "salts", "input", 30, stop=stop_)(lambda e: setattr(e, "lists", e.lists._replace(every=20)))
    plant(f"one pair is missing in the list for four steps{how_}", "sites_mesh", "force", 30, stop=stop_)(one_pair_gone)


    plant(f"the lists of the charges end 0.05 nm earlier than the program says{how_}", "melt_2", "input", 30, stop=stop_)(lambda e: charge_lists(e, 0.05))
    plant(f"the lists of the charges are never made again, not every 20 steps as the program says{how_}", "melt_2", "input", 30, stop=stop_)(lambda e: charge_lists(e, every=10 ** 9))


@plant("after a restart the pair lists end 0.03 nm earlier than the program says", "plain", "input", 30, stop=-12)
def _(e):
    if e.lists.every == 7:                                         # the plan of the second part
        shorter(e, 0.03)


def later_plan(e, **what):
    """Changes the plan that the engine makes on the way."""
    first, (n, later, *more) = e.lists.all
    e.lists = judge.Plans(first[1], None, [(n, later._replace(**what), *more)])


plant("after new plans on the way the pair lists end 0.03 nm earlier than the program says", "plain", "input", 30, stop=-22)(lambda e: later_plan(e, radius=e.lists.at(13).radius - 0.03))
# from frames 20 steps apart 0.03 nm is just below what the judge can see here (2.8 and 3.0 times the farthest twin, limit 3)
plant("after new plans on the way the pair lists end 0.04 nm earlier than the program says, seen from frames 20 steps apart", "plain", "input", 30, stop=-23)(
    lambda e: later_plan(e, radius=e.lists.at(13).radius - 0.04))


@plant("new plans on the way, with lists that end 0.05 nm earlier, and the program doesn't say so", "plain", "input", 30, stop=-2)
def _(e):
    e.lists = judge.Plans(e.lists, None, [(13, e.lists._replace(radius=e.lists.radius - 0.05), None, (0, 0))])


@plant("the lists of the charges are planned for 2.5 times the energy that they may lose, and the program says so", "melt_2", "input", 30, stop=-2)
def _(e):
    charge_lists(e, 0.04)
    e.says = e.lists


@plant("the lists of the charges end 0.02 nm behind the cutoff, and the program says so", "melt_2", "input", 30, stop=-2)
def _(e):
    charge_lists(e, 0.08)
    e.says = e.lists


@plant("the pair lists end 0.05 nm behind the cutoff, and the program says so", "plain", "input", 30, stop=-2)
def _(e):
    shorter(e, 0.05)
    e.says = e.lists


# ---------------------------------------------------------------------------------------------------------------- a list is full: the steps since the last search once more, with new plans (selftest: -24)
def told_wrong(change):
    def do(e):
        first, (n, later, search, shares, front) = e.lists.all
        e.says = judge.Plans(first[1], first[2], [(n, later, search, shares, *change(n, front))])
    return do


plant("a list was full, and the program doesn't say in which step", "plain", "input", 30, stop=-24)(told_wrong(lambda n, front: ()))
plant("a list was full, and the program names a step that is 3 too early", "plain", "input", 30, stop=-24)(told_wrong(lambda n, front: (front - 3,)))
plant("a list was full, and the program names a step that is 3 too late", "plain", "input", 30, stop=-24)(told_wrong(lambda n, front: (front + 3,)))


@plant("the last frame before a full list has a force that is off by 0.1 kJ/(mol nm)", "plain", "force", 30, stop=-24)
def _(e, s, x, L, r):
    if s == e.lists.again() - 1 and not e.second:
        r["near"][100] += 0.1


@plant("in the steps that are made again one force is off by 0.05 kJ/(mol nm)", "plain", "force", 30, stop=-24)
def _(e, s, x, L, r):
    if s < e.lists.again() and e.second:
        r["near"][100] += 0.05


@plant("in the steps that are made again one pair is missing that the list has", "sites_mesh", "force", 30, stop=-24)
def _(e, s, x, L, r):
    if e.memo is None:
        rc = e.P["rc"]
        pr = pairs_between(e.S, r["x"], L, 0.70 * rc, 0.85 * rc)
        f = np.linalg.norm(pair_force(e.S, e.P, pr[:, 0], pr[:, 1], r["x"], L), axis=1)
        e.memo = pr[np.argsort(f)[len(f) // 2]][None]
    if s < e.lists.again() and e.second:
        pairs(e, r, x, L, e.memo, -1.0)


@plant("in the steps that are made again the lists end 0.03 nm earlier than the program says", "melt_2", "force", 30, stop=-24)
def _(e, s, x, L, r):
    if e.second and e.says is None:                                # the list of this very step is right
        e.says = e.lists
        first, (n, later, *more) = e.lists.all
        e.lists = judge.Plans(first[1], first[2], [(n, later._replace(radius=later.radius - 0.03), *more)])
    elif e.second and s == e.lists.again() - 1:
        e.lists = e.says


@plant("the program goes back with velocities that are one step younger", "salts", "restart", 30, stop=-24)
def _(e, cpt):
    if not e.second:
        cpt["v"] = e.frames[cpt["s"] + 1]["v"]


@plant("the program goes back, and the box keeps the velocity that it had when the list was full", "pr_aniso", "restart", 30, stop=-24)
def _(e, cpt):
    if not e.second:
        cpt["bv"] = np.asarray(e.q.bv).astype(np.float32)


plant("the program goes back, and the random numbers of its thermostat go on", "salts", "step", 30, stop=-24)(
    lambda e: wrap(e.q, "lambdas", lambda f, s, ek: f(s + 20 * e.second, ek)))


plant("the pull files have the lines twice of the steps that are made again", "pull_prints", "restart", 30, stop=-24)(lambda e, cpt: e.twice.add("lines"))
plant("the steps that are made again count twice in the means of the pull files", "pull_prints", "restart", 30, stop=-24)(lambda e, cpt: e.twice.add("means"))


@plant("PLUMED sees the steps twice that are made again", "bias_metad", "restart", 30, stop=-24)
def _(e, cpt):
    e.heard.clear()


# ---------------------------------------------------------------------------------------------------------------- frames judged by themselves, 20 steps apart
@plant("a site stays behind in the step before a frame, seen in single frames", "sites_mesh", "after", stop=-1)
def _(e, s, x, v, L, o):
    if s == 19:
        k = np.flatnonzero(e.S["sites"].is_site)[0]
        o["x"][k] = x[k]


@plant("one constraint is 0.001 nm too long in a frame, seen in single frames", "chains", "after", stop=-1)
def _(e, s, x, v, L, o):
    if s == 19:
        c = e.q.lincs
        d = near(x[c.i[:1]] - x[c.j[:1]], L)[0]
        o["x"][c.i[0]] += (0.001 * d / np.linalg.norm(d)).astype(np.float32)


@plant("one force in a frame is 0.1 % too small, seen in single frames", "pr_semi", "after", stop=-1)
def _(e, s, x, v, L, o):
    if s == 20:
        f = e.frames[-1]["f"]
        f[np.argsort(np.linalg.norm(f, axis=1))[len(f) // 2]] *= 0.999


@plant("Lennard-Jones energy 0.003 % too large, seen in single frames", "pr_aniso", "record", stop=-1)
def _(e, s, rec):
    for k in ("LJ (SR)", "Potential", "Total Energy", "Conserved En."):
        rec[k] += 3e-5 * abs(e.records[-1]["LJ (SR)"] if e.records else rec["LJ (SR)"])


@plant("pressure from the kinetic energy of one half step, seen in single frames", "octahedron", "record", stop=-1)
def _(e, s, rec):
    rec["Pressure"] += 0.004 * 2 * step.PRESFAC / rec["Volume"] * rec["Kinetic En."] / 3


def barostat_off(e, bar, when=None):
    wrap(e.q, "mu", lambda f, s, p, V, H: f(s, p + (bar if when in (None, s) else 0.0) * np.eye(3), V, H))


# In long_cable the first FP64 step after a frame may be off by up to 3.4 bar, which is taken out of the comparison. What is wrong in a later step, or by more, has to be found all the same.
plant("the barostat works with a pressure 2 bar off, seen from frames 20 steps apart", "long_cable", "step", stop=-1)(lambda e: barostat_off(e, 2.0))
plant("the barostat is 6 bar off in the step of a frame, seen from frames 20 steps apart", "long_cable", "step", stop=-1)(lambda e: barostat_off(e, 6.0, 20))
plant("the barostat is 0.2 bar off in the step of a frame, seen from frames 20 steps apart", "types512", "step", stop=-1)(lambda e: barostat_off(e, 0.2, 20))


@plant("a free bead is 0.0003 nm off after one step, seen from frames 20 steps apart", "long_cable", "after", stop=-1)
def _(e, s, x, v, L, o):
    if s == 25:
        o["x"][-1] += np.float32([0, 3e-4, 0])                     # not one of the cable: its constraints would bring it back


@plant("a constraint of a molecule without frozen beads is 0.001 nm too long, seen in single frames", "frozen", "after", stop=-1)
def _(e, s, x, v, L, o):
    if s == 19:
        c = e.q.lincs
        k = np.flatnonzero(e.q.free[c.i].all(1) & e.q.free[c.j].all(1) & np.isin(e.sys.body[c.i], np.setdiff1d(e.sys.body, e.sys.body[~e.q.free.all(1)])))[0]
        d = near(x[c.i[k]] - x[c.j[k]], L)
        o["x"][c.i[k]] += (0.001 * d / np.linalg.norm(d)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------------------- split of the Ewald sum
def other_split(e, rc):
    p = e.P
    p["beta_in"], p["rq"], p["beta"] = p["beta"], rc, ewald_beta(rc, p["rtol"])
    p["coul_shift"] = math.erfc(p["beta"] * rc) / rc if p["coul_shift"] else 0.0


for name_, rc_ in (("sites_mesh", 1.6), ("net_charge", 1.35), ("small_mesh", 1.3)):
    plant(f"an Ewald sum split at a cutoff of its own, {rc_} nm", name_, "input", where=ALLOWED)(lambda e, rc=rc_: other_split(e, rc))


@plant("a split of its own, and the virial of the net charge with it", "net_charge", "input")
def _(e):
    other_split(e, 1.35)
    del e.P["beta_in"]


@plant("a split of its own, but the self energy of the input's", "sites_mesh", "record")
def _(e, s, rec):
    b = ewald_beta(1.6, e.P["rtol"])
    d = -e.P["fel"] * (b - e.P["beta"]) / math.sqrt(math.pi) * float((e.S["charge"] ** 2).sum())
    for k in ("Coulomb (SR)", "Potential", "Total Energy", "Conserved En."):
        rec[k] += d


# ---------------------------------------------------------------------------------------------------------------- what V79 runs since version 79.2
def not_in_a_molecule(S, kind):
    """Rows of the terms that come from [ intermolecular_interactions ]: they stand at the end of the list of their kind."""
    n = S["tpr"].between[kind].reshape(-1, S[kind].shape[1] + 1).shape[0]
    return np.arange(len(S[kind]) - n, len(S[kind]))


def left_out(S, kind, rows_):
    S[kind], S[kind + "_p"] = np.delete(S[kind], rows_, 0), np.delete(S[kind + "_p"], rows_, 0)


for _k in ("HARMONIC", "RESTRBONDS", "ANGLES", "G96ANGLES", "RESTRANGLES", "PDIHS", "IDIHS"):
    plant(f"{_k} between molecules: the last one is left out", "between", "input", 3)(lambda e, k=_k: left_out(e.S, k, not_in_a_molecule(e.S, k)[-1:]))


@plant("a bond between molecules keeps its two beads from seeing each other", "between", "force", 3)
def _(e, s, x, L, r):
    pr = e.S["HARMONIC"][not_in_a_molecule(e.S, "HARMONIC")]
    pairs(e, r, x, L, pr[:1], -1.0)


def around(S, kind):
    """Rows of the terms of endless chains whose beads lie on both sides of the edge where the molecule begins."""
    k = S[kind]
    return np.flatnonzero((np.ptp(k, axis=1) >= 12) & (S["molid"][k[:, 0]] < 6))


for _k in ("BONDS", "ANGLES", "G96ANGLES", "PDIHS"):
    plant(f"{_k} of an endless chain: one across its beginning is left out", "endless", "input", 3)(lambda e, k=_k: left_out(e.S, k, around(e.S, k)[:1]))


@plant("neighbours across the beginning of an endless chain see each other", "endless", "force", 3)
def _(e, s, x, L, r):
    pr = e.S["excl"]
    pr = pr[(np.abs(pr[:, 0] - pr[:, 1]) == 15) & (e.S["molid"][pr[:, 0]] < 6)]
    pairs(e, r, x, L, pr[:1], 1.0)


@plant("SHAKE at the start stops at five times shake-tol", "shaken", "step", 3)
def _(e):
    e.q.shake.tol *= 5


@plant("SHAKE at the start takes one bead for twice as light as it is", "shaken", "step", 3)
def _(e):
    e.q.shake.im = e.q.shake.im.copy()
    e.q.shake.im[e.q.shake.i[7]] *= 2


@plant("nothing puts the start onto its constraints", "shaken", "step", 3)
def _(e):
    wrap(e.q, "prepare", lambda f, x, v, L: (x, f(x, v, L)[1]))


@plant("the start is put onto its constraints, but its velocities aren't", "shaken", "step", 3)
def _(e):
    wrap(e.q, "prepare", lambda f, x, v, L: (f(x, v, L)[0], v - e.q.drift(v)[1]))


@plant("SHAKE replaced by LINCS that is no finer than the input's settings for LINCS", "shaken", "step", 3)
def _(e):
    e.q.lincs.order, e.q.lincs.iter = e.q.r.lincs_order, e.q.r.lincs_iter


@plant("constraints solved exactly instead of with LINCS", "shaken", "step", 12, where=ALLOWED)
def _(e):
    e.q.lincs.order, e.q.lincs.iter = 8, 12


@plant("energy groups: the pairs between them are missing in the sums", "teams", "record")
def _(e, s, rec):
    x, L, P = e.x.astype(float), e.L.astype(float), e.P
    pr = pairs_between(e.S, x, L, 0.0, P["rc"])
    g = e.S["tpr"].group["energy"]
    pr = pr[g[pr[:, 0]] != g[pr[:, 1]]]
    t, r = e.S["type"][pr], np.linalg.norm(near(x[pr[:, 0]] - x[pr[:, 1]], L), axis=1)
    lj = (e.S["c12"][t[:, 0], t[:, 1]] / r ** 12 - e.S["c6"][t[:, 0], t[:, 1]] / r ** 6).sum()
    for k in ("LJ (SR)", "Potential", "Total Energy", "Conserved En."):
        rec[k] -= lj
