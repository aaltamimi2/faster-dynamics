"""Judges every step of a run from the files it wrote, against one FP64 step from the run's own state before it.

What is known about step s from the frames s and s + 1: x(s), v(s - 1/2), box(s) -> x(s + 1), v(s + 1/2), box(s + 1), and f(s) if the run wrote forces. From the change of the
velocities follows the force that acted on every body (beads held together by constraints), whatever the constraints did. So kernels that leave no forces behind can be judged, too.
What has a memory (Parrinello-Rahman's box velocities, the thermostat's kinetic energy, pulling around the centre of the step before, the hills of PLUMED) is followed by the judge
itself from the first frame on, so the frames have to be consecutive.

Limits. None of them comes from results of the program under test.
  force      z = error / expected rounding error (forces.evaluate(noise=True); for forces from velocities also the rounding of the velocities, and that of the constraints):
             rms(z) <= 3, no bead or body above 10
  terms      factor that is missing in one kind of force (Lennard-Jones, Coulomb, mesh, every bonded term, restraints, pulling, PLUMED): |b| <= 2e-5 + 6 standard errors
  lost pairs mean factor of the pairs in a shell below the cutoff: |c| <= 0.002 + 6 standard errors, over all steps of a run and for each age of the list; no single pair lost
  extra pairs the same for shells beyond the cutoff: no pair may go on acting there
  velocity   beads in constraints: 5 units in the last place of a position / dt
  position   half a unit for every rounding, more than the velocity explains: moved by a box vector in either file, drift, barostat, and each pass of LINCS over each constraint of
             the bead; where the barostat acts, 6e-8 of the coordinate for its rounded factor
  site       where its beads put it, with the rounding of their positions; its velocity in the file 1e-5 nm/ps times (1 + the factor by which it magnifies the rounding of its beads)
  two parts  the last frame of one part and the first one of the next hold the same state to the last bit, but for beads in another image of the box and the velocities of the sites (same_state)
  thermostat factor of each group good to 1e-6 + 6 standard errors     box: 2 units in the last place + the effect of the pressure limit
  energy     0.002 kT sqrt(Ndf / 2) for every term, 0.2 % of the natural fluctuation of the kinetic energy, and 2 units in the last place of the number in the file
  pressure   0.02 kT sqrt(2 Ndf) / 3V: 2 % of the natural fluctuation of the kinetic part, and one unit in the last place of the distances inside of what constraints hold; single
             components 3 times as much
"""
import math
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsmr

from . import bonded, files, forces as fo, pull, tpr
from .bonded import near, rows, volume
from .step import Stepper

ZRMS, ZMAX, TERM, SHELL, LAMBDA = 3.0, 10.0, 2e-5, 2e-3, 1e-6
NINE = {a + b: (i, j) for i, a in enumerate("XYZ") for j, b in enumerate("XYZ")}


class JudgeError(Exception):
    pass


class Check(NamedTuple):
    """One question about a run. numbers: what -> (value, limit). It is passed if no value is above its limit (NaN is), so that everybody can calculate the verdict again."""
    name: str
    text: str
    numbers: dict

    @property
    def ok(self):
        return bool(self.numbers) and all(abs(v) <= m for v, m in self.numbers.values())


class Result(NamedTuple):
    """All checks of a run."""
    title: str
    info: str
    checks: list

    @property
    def ok(self):
        return bool(self.checks) and all(c.ok for c in self.checks)

    @property
    def text(self):
        return "\n".join([f"{self.title}: {'PASS' if self.ok else 'FAIL'}" + (f"   ({self.info})" if self.info else ""), *(f"  {'ok  ' if c.ok else 'FAIL'} {c.name}: {c.text}" for c in self.checks)])

    def receipt(self):
        """For the release gate: {check: {what: {"value", "limit"}}}."""
        return {c.name: {k: {"value": float(v), "limit": float(m)} for k, (v, m) in c.numbers.items()} for c in self.checks}


def yes(ok):
    """The number of a question that has no better one."""
    return {"wrong": (0 if ok else 1, 0)}


def most(values):
    """The largest of some numbers, NaN if one of them is."""
    v = np.fromiter(values, float)
    return float(v.max()) if len(v) else 0.0


def ulp(x):
    return np.spacing(np.abs(np.asarray(x)).astype(np.float32)).astype(float)


def box_ulp(L):
    """What the box may be off by: 2 units in the last place for an edge. The sideways part of a tilted box may be kept as a fixed ratio to an edge: the error of the edge, and three
    roundings."""
    u = 2 * ulp(L)
    if np.ndim(L) == 2:
        d = np.diag(L)
        u = np.where(np.eye(3) > 0, u, np.abs(L) / d * 2 * ulp(d) + 1.5 * ulp(L))
    return u


def energy_limit(r):
    """What an energy may be off by, from the run parameters."""
    return 0.002 * fo.BOLTZ * ((float(r.ref_t.max()) if r.etc else 0.0) or 300.0) * math.sqrt(float(r.nrdf.sum()) / 2)


# What a program may do with dihedrals that have an outer bead on their axis (bonded.SOFT). A whole run has to go one of these ways. Name -> function (does the step have neither energies nor a virial?) that
# gives the kinds of dihedrals with the soft limit; all others are cut off. stock: mdrun with bonded forces on the CPU. cut: mdrun with bonded forces on a GPU, and the universal loop of V79.0.
# soft: V79.1, by a decision of the PI on 26 December 2026.
AXIS = {"stock": lambda plain: bonded.SIMD if plain else (), "cut": lambda plain: (), "soft": lambda plain: bonded.EVERY}
SAID = {"stock": "as GROMACS on a CPU", "cut": "cut off in every step as GROMACS on a GPU", "soft": "soft limit in every step as V79.1"}
ALLOWED = list(AXIS)                                                                     # suite.py --dihedrals takes away all but one


class System:
    """Everything about a .tpr that doesn't change during a run. plumed: a function (S) -> plumed.Plumed, if the run had a bias."""

    def __init__(self, path, real=np.float32, order=None, iterations=None, ewald="exact", plumed=None):
        self.t = tpr.read(path)
        self.S = S = fo.prepare(tpr.flatten(self.t))
        self.P = fo.run_params(self.t, real, ewald)
        r, n = self.t.ir, S["n"]
        files.FIRST = r.init_step
        self.step = q = Stepper(S, self.P, order, iterations, extras=pull.attach(S), real=real, plumed=plumed(S) if plumed else None)
        e = [np.zeros((0, 2), int)]
        if q.lincs is not None:
            e.append(np.c_[q.lincs.i, q.lincs.j])
        if q.w is not None:
            e += [q.w[:, [0, 1]], q.w[:, [0, 2]]]
        e = np.concatenate(e)
        self.nb, self.body = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
        self.loose = q.has & ~q.held                                                    # beads that no constraint touches
        self.ndf = float(r.nrdf.sum())
        links = np.bincount(e.ravel(), minlength=n) if len(e) else np.zeros(n)
        self.rounds = 5.0 + (1 + q.iterations) * links
        x, L = S["x"].astype(float), np.asarray(S["box"], float)
        first = np.zeros(self.nb, int)
        first[self.body[::-1]] = np.arange(n)[::-1]
        self.held_var, self.held_vir, self.held_random = np.zeros(n), 0.0, 0.0
        if len(e):                                                                      # distances from the centre of each body, along its constraints
            y = self.whole(e, x, L)
            m = q.m
            y = y - (self.sum(m[:, None] * y) / np.maximum(self.sum(m), 1e-30)[:, None])[self.body]
            k = q.held & q.has
            self.held_random = 0.5 * math.sqrt(float(((m[:, None] * y * ulp(np.abs(x)))[k] ** 2).sum()) / 6) / q.dt ** 2       # positions before and after the constraints, rounded once
            y = np.linalg.norm(y, axis=1)
            self.held_var = np.where(k, self.rounds * ulp(y) ** 2 / 12, 0.0)             # variance of one component of what the constraints move
            self.held_vir = 0.5 * float((m * ulp(y) * y)[k].sum()) / q.dt ** 2           # one unit in the last place of every y in their virial
        self.T = (float(r.ref_t.max()) if r.etc else 0.0) or 300.0
        self.reach = self.amplification(x, L) if S["sites"].any else None
        self.parts = n <= 200000
        self.ends = []                                                                  # times of the last frames of the parts of a run, noted by steps()
        self.split = None                                                               # (1/nm) where the program splits its Ewald sum, if not where the input does
        self.axis = list(ALLOWED)                                                       # the ways in AXIS that this run may still have gone

    def plain(self, s):
        """See Stepper.plain."""
        return self.step.plain(s)

    def soft(self, s, way=None):
        """The kinds of dihedrals that get the soft limit in step s if the program goes this way."""
        return AXIS[way or self.axis[0]](self.plain(s))

    def whole(self, e, x, L):
        """Positions of the beads of each body relative to one of them."""
        n, y, known = len(x), np.zeros_like(x), np.zeros(len(x), bool)
        known[np.unique(self.body, return_index=True)[1]] = True
        d = near(x[e[:, 1]] - x[e[:, 0]], L)
        for _ in range(n):
            a, b = known[e[:, 0]] & ~known[e[:, 1]], known[e[:, 1]] & ~known[e[:, 0]]
            if not (a | b).any():
                break
            y[e[a, 1]] = y[e[a, 0]] + d[a]
            y[e[b, 0]] = y[e[b, 1]] - d[b]
            known[e[a, 1]] = known[e[b, 0]] = True
        return y

    def amplification(self, x, L):
        """How far a site moves if all beads move at random by one unit, root of the mean square."""
        rng, st = np.random.default_rng(1), self.S["sites"]
        x0, s, h = st.place(x, L), np.zeros(len(x)), 1e-6
        for _ in range(8):
            u = rng.normal(size=x.shape)
            s += (near(st.place(x0 + h * u, L) - x0, L) ** 2).sum(1) / (3 * h * h)
        return np.sqrt(s / 8)

    def planned(self, p):
        """What the program's plans (Plans) say about the forces in its files holds from now on."""
        self.step.shares, self.step.own_mesh = p.shares, p.mesh

    def sum(self, a):
        """Sums over the beads of each body."""
        a = np.asarray(a)
        if a.ndim == 1:
            return np.bincount(self.body, weights=a, minlength=self.nb)
        return np.stack([np.bincount(self.body, weights=a[:, d], minlength=self.nb) for d in range(a.shape[1])], 1)

    def held_pressure(self, V):
        """(bar) How far the pressure of an FP64 step can be off because it starts from a rounded frame. The step corrects what rounding has left in the lengths of the constraints, all at once
        and often in the same direction; that is no pressure of the system. In a chain of 2,079 constraints it makes -0.35 bar, for GROMACS as for V79, though both agree with FP64 that runs on."""
        return (2 * self.held_vir + 12 * self.held_random) / (3 * V) * fo.PRESFAC

    def limits(self, V):
        kt = fo.BOLTZ * self.T
        return energy_limit(self.t.ir), 0.02 * kt * math.sqrt(2 * self.ndf) / (3 * V) * fo.PRESFAC + self.held_pressure(V)


def shells(rc):
    """Six shells below the cutoff, six beyond it."""
    d = (0.1, 0.05, 0.02, 0.01, 0.005, 0.002)
    return [rc - a for a in d] + [rc] + [rc + a for a in d[::-1]]


def judge_forces(sys_, x, L, r, err, var, body, parts, gather=lambda f: f):
    """err: (nb, 3) error of the force on each body, var: expected (sum of the three components). Fits a factor for every kind of force and looks for lost pairs. gather: from forces on beads to those on bodies."""
    ok = var > 0
    z = np.sqrt((err[ok] ** 2).sum(1) / var[ok])
    out = {"z_rms": float(np.sqrt((z ** 2).mean())), "z_max": float(z.max()), "z_at": int(np.flatnonzero(ok)[z.argmax()]), "rms": float(np.sqrt((err ** 2).sum(1).mean()))}
    w = np.where(ok, 3.0 / np.where(ok, var, 1.0), 0.0)
    names = [k for k, f in parts.items() if (w[:, None] * f * f).sum() > 1e-12]
    A = np.array([[(w[:, None] * parts[a] * parts[b]).sum() for b in names] for a in names]).reshape(len(names), len(names))        # also if nothing pushes at all
    y = np.array([(w[:, None] * parts[a] * err).sum() for a in names])
    d = 1.0 / np.sqrt(np.diag(A))
    C = np.linalg.pinv(A * d[:, None] * d, rcond=1e-10, hermitian=True) * d[:, None] * d
    scale = max(1.0, out["z_rms"])
    b, se = C @ y, scale * np.sqrt(np.maximum(np.diag(C), 0.0))
    if r.get("met") and names:                                                           # next to the axis a few huge forces decide, and rounding hits all beads of such a dihedral together: a molecule is one sample, not many
        left = err - np.einsum("k,kij->ij", b, np.array([parts[k] for k in names]))
        mol = sys_.S["molid"][np.unique(body, return_index=True)[1]]
        each = C @ np.array([np.bincount(mol, weights=w * (parts[k] * left).sum(1)) for k in names])
        se = np.maximum(se, np.sqrt((each ** 2).sum(1)))
    out["terms"] = {k: (float(u), float(v)) for k, u, v in zip(names, b, se)}
    what = "both" if sys_.P["kind"] == "field" else "lj"                                 # the program may split an Ewald sum at a cutoff of its own
    c, se, n, k, found = fo.lost_pairs(sys_.S, x, L, sys_.P, body, err, var / 3.0, shells(sys_.P["rc"]), what=what)
    if k and r.get("own_mesh"):                                                          # close to the cutoff these forces may be smaller than what the interpolation on the program's own mesh does to a charge.
        out["seen"] = k                                                                  # FP64 can calculate that error: whatever stands out without it, too, is a pair
        *_, k, found = fo.lost_pairs(sys_.S, x, L, sys_.P, body, err - gather(fo.mesh_error(sys_.S, r["x"], L, sys_.P, *r["own_mesh"])), var / 3.0, shells(sys_.P["rc"]), what=what)
    both = [(float(a), float(scale * b), int(m)) for a, b, m in zip(c, se, n)]
    half = shells(sys_.P["rc"]).index(sys_.P["rc"])
    out["shells"], out["beyond"] = both[:half], both[half:]
    out["single"], out["found"] = k, found[:5].tolist()
    return out


def frames_of(source, n):
    """Frames of a .trr, of several of them one after the other, or any other iterable of frames."""
    if isinstance(source, (str, Path)):
        source = [source]
    for a in source:
        if isinstance(a, (str, Path)):
            yield from files.read_trr(a)
        else:
            yield a


class Lists(NamedTuple):
    """Pair lists that a program uses for several steps: their radius, and every how many steps they are made anew (at multiples of that, and at the start).
    charges: the same for lists of the charges, if they have some of their own, and the cutoff and splitting (1/nm) of the program's Ewald sum. The first two numbers are for Lennard-Jones then.
    search: every how many steps the program looks for the neighbours anew; the lists of the charges count from the last search on.
    outer: V78's loop only looks for neighbours at a search, within this larger radius, and cuts the lists out of what it has found, every so many steps after that. So they lack a pair as well if it was
    farther apart than outer at the last search."""
    radius: float
    every: int
    charges: tuple = None
    search: int = None
    outer: float = None

    def due(self, step):
        """Does the program make the lists for Lennard-Jones and those of the charges in this step? It counts by the step alone, not from the start of the run."""
        since = step % self.search if self.search else step
        return (since if self.outer else step) % self.every == 0, since % (self.charges[1] if self.charges else self.every) == 0

    @classmethod
    def read(cls, line):
        """From the program's line GMX5X_PATH; None if it takes all pairs without lists. The line has three decimals of each radius; that of V78's loop has all of them."""
        v78 = re.search(r" inner=([\d.]+) outer=([\d.]+) renew=(\d+) search=(\d+)", line)
        if v78:
            return cls(float(v78[1]) - 1e-6, int(v78[3]), None, int(v78[4]), float(v78[2]) - 1e-6)
        a, b = (re.search(what + r"bricks=\S*?,r=([\d.]+),every=(\d+)", line) for what in ("(?<!charge)", "charge"))
        e = re.search(r" rcoulomb=([\d.]+) beta=([\d.]+)", line)
        b = (float(b[1]) - 5.1e-4, int(b[2]), *(map(float, e.groups()) if e else (0.0, 0.0))) if b else None
        n = searches(line)
        return cls(float(a[1]) - 5.1e-4, int(a[2]), b, n) if a else cls(math.inf, 1, b, n) if b else None


def searches(line):
    """Every how many steps the program looks for the neighbours anew and puts all beads into the box for that, from its line GMX5X_PATH; None if it doesn't say. With the switch GMX5X_SEARCH it does so more often
    than planned (search=), and the line names what it really does at its end."""
    n = re.search(r"\bGMX5X_SEARCH=(\d+)", line) or re.search(r"\bsearch=(\d+)", line)
    return int(n[1]) if n else None


def shares(line):
    """V79.1 lets several blocks of a launch add up the force on a charge, and each block rounds its share to the grid. Into how many more parts than one that force falls, in steps with neither energies nor a
    virial, in those with energies, and in those with a virial only, from the line GMX5X_PATH. Direct Ewald sum: one for each block of waves, the first number of inside=. In steps with energies or a virial it is the first number of virial=, from the
    third state of V79.1 on; without that number, or with virial=old, one sum. A mesh inside of that launch: one for each of 6 planes, none if they are joined (inside+join). So SOLIS, who has written these sums.
    From version 79.2 on the waves are added up in small pieces, pieces=N, each of them rounded: N of them in plain steps and, if the line says virial=pieces, also in those with a virial but without energies.
    How many there are in steps with energies isn't in the line, so nothing is allowed for there (SOLIS, 27 December 2026).
    Reaction field without lists: 32 ranges of partners in place of one sum (contract, section 6); version 79.2 calls it "together". Ewald without lists of charges: split=N means that N blocks share the partners of a
    charge, in all steps (ATLAS), or in version 79.2 N at most: "together" adds nothing there (ORION).
    With lists nothing is added: ",excluded-with-terms" at their end only says which launch takes off the excluded pairs (ORION)."""
    if "chargebricks=none,with-terms" in line or "field chargebricks=none,together" in line:
        return 31, 31, 31
    m, v = (re.search(rf"\bewald=direct\([^)]*\b{what}=(\d+)x", line) for what in ("inside", "virial"))
    if n := re.search(r"\bewald=direct\([^)]*\bpieces=(\d+)", line):
        m = n
    waves = int(m[1]) if m else 6 if re.search(r"\bewald=mesh\([^)]*,inside\)", line) else 0
    m = re.search(r"\bchargebricks=none[ ,]split=(\d+)", line)
    more = int(m[1]) - 1 if m else 0
    due = int(v[1]) if v else 0
    return waves + more, due + more, (waves if re.search(r"\bewald=direct\([^)]*\bpieces=\d+[^)]*\bvirial=pieces\b", line) else due) + more


def own_mesh(line):
    """The mesh that the program calculates its Ewald sum with, from the line GMX5X_PATH or GMX5X_PLANS: number of points along each edge, splitting, and where its real space ends. None: it has none, or doesn't say so.
    The order of its splines doesn't stand there; in all plans in checkpoints so far it is 6 (forces.mesh_error)."""
    m = re.search(r"\bewald=mesh\((\d+)x(\d+)x(\d+)\b.* rcoulomb=([\d.]+) beta=([\d.]+)", line)
    return (tuple(map(int, m.groups()[:3])), float(m[5]), float(m[4])) if m else None


def own_lincs(line):
    """Order and iterations of LINCS as the program says it has done them (GMX5X_PATH ... lincs=8/3, since version 79.2, if there are constraints). None: it says nothing, so it has to do what the input asks for."""
    m = re.search(r"\blincs=(\d+)/(\d+)", line)
    return (int(m[1]), int(m[2])) if m else None


def in_order(lines):
    """(step, what) line by line -> step: what. Each line replaces those of its step and of all later ones."""
    out = {}
    for n, what in lines:
        out = {**{k: v for k, v in out.items() if k < n}, n: what}
    return out


def told_plans(text):
    """step -> line GMX5X_PLANS, from the log of one part of a run. After an overflow the run goes back to an older step, so a later line can name an earlier one. It holds from there on, and plans of later steps that
    stand before it have never been used. Steps that were written before the list was full stay in the files as they are (Plans): behind the line of such a plan stands written=N, the first step whose frame comes from
    it. That is the step in which the list was full, as the line in front says, or a later one if the run had been farther before. The switch GMX5X_SEARCH stands only in the line GMX5X_PATH, but it holds for all plans:
    a new search every so many steps, or as soon after that as the inner lists end (every=), and never less often than planned."""
    front, lines, more_often = 0, [], re.search(r"GMX5X_PATH .*\bGMX5X_SEARCH=(\d+)", text)
    for w in text.split("\n"):
        if m := re.search(r"GMX5X_V79 step (\d+):(?: in step (\d+))? .*back to this step with new plans", w):
            front = max(front, int(m[2] or m[1]))
        elif "GMX5X_PLANS " in w:
            w = w[w.index("GMX5X_PLANS ") + 12 :].strip()
            n = int(re.search(r"\bstep=(\d+)", w)[1])
            if more_often and "GMX5X_SEARCH=" not in w and (own := Lists.read(w)) and own.search:
                w += f" GMX5X_SEARCH={min(own.search, math.ceil(int(more_often[1]) / own.every) * own.every)}"
            lines.append((n, f"{w} written={front}" if front > n else w))
    return in_order(lines)


class Plans:
    """The plans that one part of a run follows: the first one, and those that the program makes on the way when a list has no more room or the box has changed too much. V79.1 writes a line
    GMX5X_PLANS step=N ... for each of these, in the form of GMX5X_PATH: from step N on the new lists hold, and they are made in that step. RC1 only counts them, so there the first plan stands for all.
    When a list is full, the program goes back to its last search and does the steps from there on once more, with the new plan. In production every step that is written is a search, so no frame is older than that.
    With GMX5X_OUTPUT_KEEPS_LISTS=1 it isn't: frames that were written before the list was full stay in the file, and they come from the old plan. The first one from the new plan is that of the step in which
    the list was full. So there are two questions: with which lists does the program calculate a step in the end (now, at, due), and from which plan is the frame that stands in the file (written)?"""

    def __init__(self, lists, search=None, later=(), shares=(0, 0, 0)):
        """later: (step, lists, search, shares) of each new plan, in the order in which the program made them: of two for the same step the second one holds. A fifth number: the first step whose frame comes from it,
        if that isn't its own one. shares: see above."""
        self.all = [(-math.inf, lists, search, shares, -math.inf), *sorted(((*k, k[0])[:5] for k in later), key=lambda k: k[0])]
        self.meshes = {}                                                                 # step of the plan -> own_mesh

    @classmethod
    def read(cls, path, later=()):
        """path: the line GMX5X_PATH; later: the lines GMX5X_PLANS, with written=N behind those whose first frame isn't that of their own step."""
        made = [int(re.search(r"\bstep=(\d+)", w)[1]) for w in later]
        p = cls(Lists.read(path), searches(path), [(n, Lists.read(w), searches(w), shares(w), *map(int, re.findall(r"\bwritten=(\d+)", w))) for n, w in zip(made, later)], shares(path))
        p.meshes = {-math.inf: own_mesh(path), **{n: own_mesh(w) for n, w in zip(made, later)}}
        return p

    def at(self, step):
        """The lists that hold in this step (None: the program takes all pairs)."""
        return self.now(step)[1]

    def search(self, step):
        """For PLUMED, which sees every step only once."""
        return self.written(step)[2]

    def shares(self, step):
        """For the forces in the file."""
        return self.written(step)[3]

    def mesh(self, step):
        """For them, too."""
        return self.meshes.get(self.written(step)[0])

    def now(self, step):
        return [k for k in self.all if k[0] <= step][-1]

    def written(self, step):
        return [k for k in self.all if k[4] <= step][-1]

    def again(self):
        """Steps below this one may have been made twice. 0: none has."""
        return max((k[4] for k in self.all if k[4] > k[0]), default=0)

    def due(self, step, plan=None):
        """Are new lists made in this step, for Lennard-Jones and for the charges? plan: one of self.all, if not the one that this step is calculated with."""
        k = plan or self.now(step)
        return (True, True) if k[1] is None or k[0] == step else k[1].due(step)


def plans(k):
    """What a caller may give as the lists of a part: nothing, one judge.Lists for all of its steps, or judge.Plans."""
    return k if isinstance(k, Plans) else Plans(k)


def as_seen(before, fr, begin, search, dt):
    """The positions of the last step of a part as PLUMED has seen them. V79 puts all beads into the box when it reads out the state at the end of a part, and then PLUMED has already done its work; only in a
    step that looks for the neighbours anew (the first one of the part, and all multiples of search) it does so before. Whole edges of the box matter to variables that know no periodic images (NOPBC).
    before: the frame of the step before; search: None if the frames show what PLUMED has seen."""
    if search is None or before is None or fr["step"] != before["step"] + 1 or fr["step"] == begin or fr["step"] % search == 0 or any(k is None for k in (before["x"], fr["v"])):
        return fr["x"]
    d = fr["x"].astype(float) - before["x"] - fr["v"] * dt
    return fr["x"] + (near(d, np.asarray(fr["box"], float)) - d)


def steps(sys_, source, edr=None, first=None, last=None, edge_ulps=3.0, on_step=None, lists=None, search=None):
    """Yields a record for each step that can be judged. A step that comes twice in a row is taken as the end of one part of the run and the start of the next: PLUMED starts anew there, too.
    lists: the run has kept its lists over the steps it has written, so some pairs may be missing: judge.Lists, or judge.Plans if it has planned anew on the way; a list of them if the parts of the run have
    plans of their own. search: see as_seen; if it isn't given, what the plans say.
    Where the program has gone back and frames of the pass before stand in the file (judge.Plans), the next frame doesn't follow from the last one of them. The record of that last one has a key "seam": the state
    that would have followed. The forces of the frame are judged as always; whoever calls this has to judge the pass that began again, from its first step to the next frame. The energies of these steps in the .edr
    are those of the new pass, which has other pairs missing in its lists: they aren't compared with frames of the pass before."""
    q, made = sys_.step, {}
    now, *others = map(plans, lists if isinstance(lists, list) and lists else [lists])
    en = {}
    for e in ([edr] if isinstance(edr, (str, Path)) else edr or []):
        en.update({int(k["step"]): k for k in (files.read_edr(e) if isinstance(e, (str, Path)) else [e])})
    before, old, begin, ek, ek_step, behind, q.known, sys_.biases = None, None, None, None, None, None, False, {}
    sys_.planned(now)

    def lists_made(s, fr, new=False):
        """For each plan that step s has been calculated with: the frames at which its lists for Lennard-Jones and those of the charges were made. new: nothing is known of the steps before."""
        out = {}
        for k in now.all:
            if k[0] <= s and (k[4] > s or k is now.written(s)):
                out[k[0]] = [fr if new or f is None or due else f for f, due in zip(made.get(k[0], (None, None)), now.due(s, k))]
        return out
    for fr in frames_of(source, sys_.S["n"]):
        s = fr["step"]
        if last is not None and s > last + 1:
            break
        if first is not None and s < first:
            continue
        for k in ("x", "v", "f"):
            if fr[k] is not None and not np.isfinite(fr[k]).all():
                raise JudgeError(f"step {s}: {k} in the file is not finite")
        if old is not None and s == old["step"]:                                         # the last frame of one part and the first of the next
            if not same_state(sys_, fr, old):
                raise JudgeError(f"step {s} is in the files twice, with different numbers")
            if q.plumed is not None:                                                     # the end of the first part belongs to it, the start of the second one to the next
                sys_.ends.append(s * q.dt)
                q.forces(s, as_seen(before, old, begin, search or now.search(s), q.dt), fr["box"])
                q.plumed = q.plumed.again(s * q.dt)
            old, begin = {**old, **{k: fr[k] for k in ("x", "v", "f") if fr[k] is not None or k == "f"}}, s
            if ek_step == s and old["v"] is not None:                                        # who made the first part may have had other forces than this judge: the thermostat goes on from the velocities in its file
                ek = q.kinetic(old["v"].astype(float)) + behind
            now = others.pop(0) if others else now
            made = lists_made(s, old, new=True)                                              # the next part has made lists of its own
            sys_.planned(now)
            continue
        if old is not None and s == old["step"] + 1 and all(f[k] is not None for f in (old, fr) for k in ("x", "v")):
            u, plan, after = old["step"], now.written(old["step"]), now.written(s)
            seam = after is not plan and after[0] < s
            energies = en.get(u) if plan is now.now(u) else None                             # those of a step that has been made twice are from the second time
            rec, ek = one(sys_, u, old, None if seam else fr, ek if ek_step == u else None, energies, edge_ulps, (made[plan[0]], plan[1]) if plan[1] and any(k is not old for k in made[plan[0]]) else None)
            ek_step, behind = u + 1, rec["behind"]
            if seam:
                ek_step, q.known = None, False
            if q.plumed is not None and u < now.again():                                    # for whoever judges the pass that made these steps again
                sys_.biases[u] = q.plumed.last                                         # (step, forces, virial, slope)
            if on_step:
                on_step(rec)
            yield rec
        elif old is not None:
            q.known = False
        made = lists_made(s, fr, new=old is None or s != old["step"] + 1)
        before, old, begin = old, fr, s if begin is None else begin
    if q.plumed is not None and old is not None and last is None:                        # PLUMED sees the last step as well
        sys_.ends.append(old["step"] * q.dt)
        q.forces(old["step"], as_seen(before, old, begin, search or now.search(old["step"]), q.dt), old["box"])
        q.plumed.close()


def same_state(sys_, a, b):
    """Do two frames of one step hold the same state? A program that goes on from a checkpoint of another one may put all beads into the box first: a bead may be in another image of it, rounded once more. And it may
    put the virtual sites in place anew: they have no motion of their own, so their places and velocities may have other last digits. Nothing else may differ."""
    def there(k):
        return a[k] is not None and b[k] is not None
    site = sys_.S["sites"].is_site if sys_.S["sites"].any else None
    if there("box") and not np.array_equal(a["box"], b["box"]):
        return False
    if there("v"):
        d = np.abs(a["v"].astype(float) - b["v"]).max(axis=1)
        if (d if site is None else d[~site]).any() or (site is not None and d.max() > 1e-5):
            return False
    if there("x"):
        x, y = a["x"].astype(float), b["x"].astype(float)
        off, ux = (x != y).any(axis=1), float(ulp(max(0.999 * np.max(a["box"]), np.abs(x).max(), np.abs(y).max())))
        H, x, y = rows(np.asarray(a["box"], float)), x[off], y[off]
        n = np.rint((x - y) @ np.linalg.inv(H))
        room, moved = 1.01 * ulp(np.maximum(np.abs(x), np.abs(y))), n.any(axis=1)
        if site is not None:                                                             # twice what a site may be off by itself: see sites_of
            room, moved = np.where(site[off, None], 2.0 * ux * (1.5 + 2.5 * sys_.reach[off, None]), room), moved | site[off]
        return bool(moved.all() and (np.abs(x - y - n @ H) <= room).all())
    return True


def left_out(A, y, odds=9.0):
    """Which columns of A add up to y? Each of them counts whole or not at all, and nearly all do. A: the pushes of the pairs that a list may lack, y: the error of the forces, both in units of the expected rounding.
    First a fit with one factor for each column that holds it at 1 unless the forces show something else by three standard errors (odds: the square of that; 98 or 99 of 100 such pairs are missing). Then, as long as that
    makes the error smaller, one column more or less: where the pushes on a bead have nearly the same direction, or lie in one plane, factors don't tell which of them it is."""
    seen, k = np.asarray(A.multiply(A).sum(axis=0)).ravel(), math.sqrt(odds)
    unit = 1.0 / np.sqrt(seen + odds)
    c = unit * lsmr(vstack([A.multiply(unit), diags(k * unit)]).tocsr(), np.concatenate([y, np.full(len(seen), k)]), atol=1e-10, btol=1e-10, maxiter=2000)[0]
    gone, B = c > 0.5, A.T.tocsr()
    r = y - A @ gone.astype(float)
    for _ in range(min(len(seen), 2000)):
        less = np.where(gone, -1.0, 1.0) * (2.0 * (B @ r) + odds) - seen                   # how much smaller the sum of squares gets if this one alone changes sides
        i = int(less.argmax())
        if less[i] <= 1e-6 * odds:
            break
        r += (1.0 if gone[i] else -1.0) * A[:, [i]].toarray().ravel()
        gone[i] = not gone[i]
    return gone


def grown_old(sys_, r, L, f, s, made, lists):
    """Pairs that were outside of a list when it was made and are within its cutoff now. Those that are missing in the forces of the file are taken out of r: the energies lack them, too.
    made: the frames at which the lists for Lennard-Jones and those of the charges were made."""
    q, S = sys_.step, sys_.S
    rows_, m = fo.old_pairs(S, r["x"], L, sys_.P, lists, *([(k["x"], k["box"])] if k["step"] != s else [] for k in made))
    charge, size, gone = np.arange(len(rows_)) >= m, np.abs(rows_[:, 4] + rows_[:, 5]) * rows_[:, 2], np.zeros(len(rows_), bool)
    if f is None:                                                                        # nobody knows which: room for all of them
        for k in (0, 1):
            np.add.at(r["edge"], rows_[:, k].astype(int), size)
            np.add.at(r["cut"], rows_[:, k].astype(int), size)
    elif len(rows_):
        # all at once: which of them are missing? A pair that two lists may lack comes twice
        w = r["noise"] ** 2 + r["edge"] ** 2
        w = np.repeat(np.where(w > 0, 3.0 / np.where(w > 0, w, 1.0), 0.0), 3)
        J = fo.pushes(S, r, L, rows_)
        on = np.flatnonzero(np.diff(J.indptr))                                           # only few beads have such pairs; a big box has very many pairs, so nothing here is a full matrix
        J, y = J[on].multiply(np.sqrt(w[on])[:, None]).tocsc(), np.sqrt(w[on]) * np.where(q.has[:, None], f - r["near"] - r["mesh"], 0.0).ravel()[on]
        gone = left_out(J, y)
    lost = rows_[gone]
    if len(lost):
        fo.without(S, r, L, lost)
    out = {"pressure": float(((lost[:, 4] + lost[:, 5]) * lost[:, 2] ** 2).sum()) / (3.0 * r["V"]) * fo.PRESFAC}
    for tag, take, k in (("", ~charge, made[0]), ("_q", charge, made[1])):
        if lists.charges or not tag:
            out.update({"age" + tag: s - k["step"], "could" + tag: int(take.sum()), "missing" + tag: int((take & gone).sum()),
                        **{k + tag: float((np.abs(rows_[take & gone][:, 6:8].sum(1)) ** n).sum()) for k, n in (("energy", 1), ("square", 2))}})
    return out


def by_their_rules(sys_, s, r, f):
    """Stock has two rules for a dihedral with an outer bead closer to the axis than 4.9e-4 nm (bonded.SOFT). For each kind of dihedral in step s this finds the one that fits the forces f of the frame better.
    Returns r with the forces and the virial by these rules, and r["rules"]: kind -> rule, for all kinds where rounding can't hide which one it is. Whether the program may do so: verdict()."""
    if "hard" not in r:
        return r
    if f is None:                                                                        # no forces in the file: as the run is known or allowed to do it
        hard, sure = {k: k not in sys_.soft(s) for k in r["hard"]}, {}
    else:
        hard, sure, err = dict.fromkeys(r["hard"], False), {}, f - r["near"] - r["mesh"]
        for k in 2 * list(hard):                                                         # twice, since two kinds may push the same bead
            d = r["hard"][k][0]
            at = d.any(1)
            turned = err[at] + (d[at] if hard[k] else -d[at])                            # the error with the other rule for this kind
            sure[k] = float((((turned ** 2).sum(1) - (err[at] ** 2).sum(1)) / (r["noise"][at] ** 2 + r["edge"][at] ** 2 + r["hard"][k][3][at] ** 2)).sum())
            if sure[k] < 0:
                err[at], hard[k] = turned, not hard[k]
    r = {**r, "rules": {k: "hard" if h else "soft" for k, h in hard.items() if abs(sure.get(k, 0.0)) > 25}, "vir": dict(r["vir"])}
    for k in (k for k, h in hard.items() if h):
        d, w, turn, e = r["hard"][k]
        r["near"], r["bonded"], r["vir"][k] = r["near"] + d, r["bonded"] + d, r["vir"][k] + w
        if r.get("edge") is not None:
            r["edge"] = np.hypot(r["edge"], e)
        if "sites" in r["vir"]:
            r["vir"]["sites"] = r["vir"]["sites"] + turn
        if "parts" in r:
            r["parts"] = {**r["parts"], k: r["parts"][k] + d}
    return r


def kinds(sys_, r):
    return {**{k: r[k] for k in ("lj", "coul", "mesh")}, **(r["parts"] if sys_.parts else {"bonded": r["bonded"]})}


def file_force(sys_, x, L, r, f, parts):
    full = r["near"] + r["mesh"]
    err = np.where(sys_.step.has[:, None], f, 0.0) - full
    k = slice(None) if r.get("poor") is None else ~r["poor"]
    return {**judge_forces(sys_, x, L, r, err, r["noise"] ** 2 + r["edge"] ** 2, np.arange(sys_.S["n"]), parts, lambda f: np.where(sys_.step.has[:, None], f, 0.0)), "relF": float(np.sqrt((err[k] ** 2).sum() / (full[k] ** 2).sum())),
            "poor": 0 if r.get("poor") is None else int((r["poor"] & sys_.step.has).sum())}


def frame(sys_, fr, made=None, lists=None, edge_ulps=3.0, energies=None, ek=None):
    """A record for one frame by itself: its forces (if it has some), where its virtual sites sit, how long its constraints are, and its energies if they are given. made: as for grown_old. ek: the kinetic energies
    of the groups that the step before has booked, if they are known (a checkpoint holds them)."""
    q, S, s, x, L = sys_.step, sys_.S, fr["step"], fr["x"], fr["box"]
    ux = float(ulp(max(0.999 * np.max(L), np.abs(x).max())))
    r = by_their_rules(sys_, s, q.forces(s, x, L, edge=edge_ulps * ux, noise=True, parts=sys_.parts), fr["f"])
    rec = {"step": s, "far": r["far"], **({"axis": (r["met"], r["rules"], sys_.plain(s))} if "rules" in r else {}), **({"old": grown_old(sys_, r, L, fr["f"], s, made, lists)} if lists else {}), **({} if fr["f"] is None else {"file_force": file_force(sys_, x, L, r, fr["f"], kinds(sys_, r))})}
    if S["sites"].any:
        rec.update(sites_of(sys_, x, L, fr["f"], ux))
    if energies is not None:
        o = q.advance(s, x, fr["v"], L, ek, r)                                           # only for the kinetic energy and the pressure: they need the velocities half a step later
        if q.lincs is not None:                                                          # a barostat that scales positions stretches the constraints for one step: not in this frame
            back = np.linalg.inv(o["mu"]) if o.get("mu") is not None and q.p_step(s) else np.eye(3)
            partly = q.free.any(1) & ~q.free.all(1)                                      # LINCS knows nothing of frozen axes: those lengths go their own way, another one in every step
            keep = ~(sys_.sum(partly.astype(float)) > 0)[sys_.body][q.lincs.i]
            if s == q.r.init_step and q.shake and not q.r.continuation:                  # GROMACS's own SHAKE has made these lengths, in any program: as good as shake-tol, not as LINCS (measured as in shake.cpp)
                h = np.linalg.norm(near(x[q.lincs.i] - x[q.lincs.j], L), axis=1) / q.lincs.d
                rec["shaken"] = float((np.abs(h * h - 1) / 2 / (q.shake.tol + 3 * ux / q.lincs.d)).max())
            elif keep.any() and (s > q.r.init_step or not q.r.continuation):               # the first frame of a continuation is the input: another program has made those lengths
                rec["bonds"] = lengths(q.lincs, *relaxed(q, s, x, L, keep), {"x": o["x"] @ back, "L": rows(o["L"]) @ back}, keep)
        if not no_history(q, s, ek):
            rec["energy"] = judge_energies(sys_, o, r, energies, L, *sys_.limits(volume(L)))
    return rec


def no_history(q, s, ek):
    """The thermostat takes the kinetic energy that the step before has booked. After a step that has changed the velocities behind that, a frame doesn't tell it."""
    return bool(ek is None and q.t_step(s) and s > q.r.init_step and ((q.p_step(s - 1) and q.epc == "c-rescale") or q.com_step(s - 1)))


def sites_of(sys_, x, L, f, ux, v=None):
    """A site is written, too: it has to sit where its beads put it, with the velocity that theirs give it, and no force may be left on it. The velocities of the sites move nothing, they are only for those who read the
    file. Their limit: 1e-5 nm/ps times 1 + the factor by which the sites magnify the rounding of their beads (what GROMACS writes is off by up to 3e-7)."""
    st = sys_.S["sites"]
    k = st.is_site
    d = np.linalg.norm(near(x - st.place(x, L), L)[k], axis=1)
    out = {"site": float(d.max()), "site_share": float((d / (ux * (1.5 + 2.5 * sys_.reach[k]))).max()), **({"site_force": float(np.abs(f[k]).max())} if f is not None else {})}
    if v is not None:
        d = np.linalg.norm((v - st.speeds(np.asarray(x, float), np.asarray(v, float), L))[k], axis=1)
        out.update(site_speed=float(d.max()), site_speed_share=float((d / (1e-5 * (1.0 + sys_.reach[k]))).max()))
    return out


def relaxed(q, s, x, L, keep):
    """A frame that follows a scaling of the box, without that scaling. All barostats scale the positions at the end of a step, after the constraints, so all constraints of the next frame are
    longer or shorter together. A single frame doesn't tell by how much: the strain is taken that explains its lengths best, one number for isotropic coupling, two for semi-isotropic, else one for each axis.
    Only up to 1 %; what is left is judged as in any other frame."""
    if q.epc == "no" or s <= q.r.init_step or not q.p_step(s - 1):
        return x, L
    c = q.lincs
    d2 = near(x[c.i] - x[c.j], L)[keep] ** 2 / c.d[keep, None] ** 2
    A = 2 * np.stack({0: [d2.sum(1)], 1: [d2[:, 0] + d2[:, 1], d2[:, 2]]}.get(q.r.epct, list(d2.T)), axis=1)
    e = np.linalg.lstsq(A, d2.sum(1) - 1, rcond=None)[0]
    if np.abs(e).max() > 0.01:
        return x, L
    back = np.diag(1 - e[{0: [0, 0, 0], 1: [0, 0, 1]}.get(q.r.epct, [0, 1, 2])])
    return x @ back, rows(L) @ back


def lengths(c, x, L, o, keep=slice(None)):
    """Constraints of a frame, against those of an FP64 step."""
    d = [(np.linalg.norm(near(y[c.i] - y[c.j], M), axis=1) / c.d - 1)[keep] for y, M in ((x, L), (o["x"], o["L"]))]
    return float(np.sqrt((d[0] ** 2).mean())), float(np.sqrt((d[1] ** 2).mean())), float(np.abs(d[0] - d[1]).max())


def one(sys_, s, a, b, ek, energies, edge_ulps, old=None):
    """Judges step s: frame a (time s) and frame b (time s + 1). old: (frames at which the pair lists were made, Lists). b: None if no frame follows from a. Then b is what FP64 makes of a: so everything that a frame
    tells by itself is judged, its forces, its energies, and the rest agrees by itself. The record has b in "seam"."""
    q, S, alone = sys_.step, sys_.S, b is None
    b = a if alone else b
    x, v, L, m, dt = a["x"], a["v"], a["box"], q.m, q.dt
    ux = float(ulp(max(0.999 * np.max(L), np.abs(x).max(), np.abs(b["x"]).max())))        # beads may sit outside of the box
    pr, new_run = q.epc == "parrinello-rahman", s == q.r.init_step                       # the box velocity stands in the input then
    guess = pr and q.p_step(s) and not (q.known or new_run)
    if guess and alone:
        raise JudgeError(f"step {s}: the program has gone back, and nobody knows how fast the box was changing")
    if guess:                                                                           # history unknown: the box velocity is what the box did
        q.given = (np.array(rows(b["box"]), float) - rows(L)) / (q.r.nstpcouple * dt)
    r = by_their_rules(sys_, s, q.forces(s, x, L, edge=edge_ulps * ux, noise=True, parts=sys_.parts), a["f"])
    aged = grown_old(sys_, r, L, a["f"], s, *old) if old else None
    # the barostat follows the pressure that the run itself has written, if there is one: that pressure has a check of its own, and what the box makes of it can be checked to the last place
    q.heard = np.array([[energies[f"Pres-{a}{b}"] for b in "XYZ"] for a in "XYZ"], float) if energies is not None and all(f"Pres-{k}" in energies for k in NINE) else None
    before = q.given, q.bv, q.pprev                                                     # Parrinello-Rahman: a step moves the velocities of the box, so whoever repeats one starts from the same
    heard, o, fitted = q.heard is not None, q.advance(s, x, v, L, ek, r), 0.0
    if alone:
        box = np.asarray(o["L"], np.float32)
        b = {"step": s + 1, "x": S["sites"].place(o["x"], box.astype(float)).astype(np.float32) if S["sites"].any else o["x"].astype(np.float32), "v": o["v"].astype(np.float32), "box": box}
    if no_history(q, s, ek):                                                            # nobody knows the kinetic energy that the thermostat has seen: its factors are those that fit the velocities best
        # the step before may have scaled the velocities by up to 1 % and taken away the common motion of a group, three of its degrees of freedom, with up to five times their usual energy
        k0, scaling = q.kinetic(v), 0.02 if q.p_step(s - 1) and q.epc == "c-rescale" else 0.0
        lam0, room = (q.lambdas(s, [k * f for k, f in zip(k0, 1.0 + u * (scaling + (15.0 / np.maximum(np.asarray(q.r.nrdf, float), 1.0) if q.com_step(s - 1) else 0.0) * np.ones(q.ngt)))])[0]
                      for u in (0.0, 1.0))
        for _ in range(3):
            w, t = m[:, None] * v * q.free * q.has[:, None], np.diag(rows(b["box"])) / np.diag(rows(o["L"])) if q.p_step(s) and q.epc == "c-rescale" else 1.0
            more = [(float((w[k] * (b["v"][k] - (o["v"] / t)[k])).sum()), float((w[k] * v[k]).sum())) for k in (S["tc"] == g for g in range(q.ngt))]
            q.factor = o["lam"] + np.array([a / c if c > 0 else 0.0 for a, c in more])
            q.given, q.bv, q.pprev = before
            o = q.advance(s, x, v, L, ek, r)
        fitted = float((np.abs(o["lam"] - lam0) / (np.abs(room - lam0) + 1e-6)).max())
    q.heard = None
    if q.p_step(s):                                                                      # the box has a check of its own: x and v are compared in the box that the run has made, whatever its pressure was
        t = np.diag(rows(b["box"])) / np.diag(rows(o["L"]))
        o["x"] = np.where(q.free, o["x"] * t, o["x"])
        if q.epc == "c-rescale":
            o["v"] = np.where(q.free, o["v"] / t, o["v"])
    if pr:                                                                              # known: box velocity and the stored pressure behind it
        q.known = q.known or new_run or (guess and q.p_stored(s)) or (q.p_stored(s) and q.r.nstpcouple == 1)
        if guess:
            q.half_known = True
        elif q.p_stored(s) and getattr(q, "half_known", False):
            q.known = True
    has, rec = q.has, {"step": s, **(pull_record(q, s) if q.extras else {}), "missing_history": no_history(q, s, ek), "fitted": fitted, **({"seam": b} if alone else {})}
    if aged:
        rec["old"] = aged
    if "rules" in r:
        rec["axis"] = r["met"], r["rules"], sys_.plain(s)
    # ---- velocities: net force on every body, then every bead
    dv = np.where(has[:, None], b["v"] - o["v"], 0.0)
    err = sys_.sum(dv * (m / dt)[:, None])
    uv = ulp(np.maximum(np.abs(b["v"]), np.abs(v)))
    var = sys_.sum(r["noise"] ** 2 + r["edge"] ** 2 + (m / dt) ** 2 * (4.0 * uv ** 2 / 12.0 + sys_.held_var[:, None] / dt ** 2).sum(1))
    if q.com_step(s):                                                                    # a pair on the cutoff may count for one of its beads only. Then the group gets a push, and all its bodies answer when its motion is taken away.
        push = r["cut"] ** 2                                                             # nothing else pushes: what rounding does to a bonded term cancels within the group
        g = np.minimum(S["com"], q.ngc)
        var += sys_.sum(m * np.sqrt(np.r_[np.bincount(g, weights=push * has, minlength=q.ngc + 1)[: q.ngc] / q.gm ** 2, 0.0])[g]) ** 2
    parts = kinds(sys_, r)
    rec["F_rms"] = float(np.sqrt((sys_.sum(o["F"]) ** 2).sum(1).mean()))
    net = lambda f: sys_.sum(f * q.free if q.frozen else f)
    rec["force"] = judge_forces(sys_, x, L, r, err, var, sys_.body, {k: net(f) for k, f in parts.items()}, net)
    com = err / np.maximum(sys_.sum(m), 1e-30)[:, None] * dt                             # what the error of the net force explains
    own = dv - com[sys_.body] * has[:, None]
    held = has & q.held
    rec["v_held"] = float(np.abs(own[held]).max()) if held.any() else 0.0
    rec["v_held_rms"] = float(np.sqrt((own[held] ** 2).mean())) if held.any() else 0.0
    # a constraint whose directions turn answers to errors of the forces inside of the body as well
    inner = float((np.sqrt(r["noise"] ** 2 + r["edge"] ** 2) * np.where(held, dt / np.maximum(m, 1e-30), 0.0)).max()) if held.any() else 0.0
    rec["v_limit"] = 5.0 * ux / dt + 6.0 * inner
    dx = near(b["x"] - o["x"], b["box"])[has]
    more = np.abs(dx) - dt * np.abs(dv[has])
    lim = 0.5 * sys_.rounds[has, None] * ux + (1.2e-7 * np.abs(b["x"][has]) if q.p_step(s) else 0.0)     # rounding of the scaling factor and of the edges
    rec["x"], rec["x_share"], rec["x_rms"] = float(more.max()), float((more / lim).max()), float(np.sqrt((dx ** 2).mean()) / ux)
    if S["sites"].any:
        rec.update(sites_of(sys_, b["x"], b["box"], a["f"], ux, None if alone else b["v"]))
    if q.frozen:                                                                         # along a frozen axis: no velocity, and the position stays
        k = ~q.free & has[:, None]
        rec["frozen"] = (float(np.abs(b["v"][k]).max()), float(np.abs(near(b["x"] - x, L)[k]).max()) / ux)
    # ---- lengths of the constraints in the new frame, against those of the FP64 step
    if q.lincs is not None:
        rec["bonds"] = lengths(q.lincs, b["x"], b["box"], o)
    # ---- thermostat, box
    tc = S["tc"]
    g, se = [], []
    for t in range(q.ngt):                                                               # from the scatter of the beads: matters for groups of a hundred
        k = has & (tc == t)
        w = m[k, None] * o["v"][k]
        size = float((w * o["v"][k]).sum())
        g.append(float((w * dv[k]).sum()) / size if size > 0 else 0.0)
        se.append(math.sqrt(float(((w * (dv[k] - g[-1] * o["v"][k])) ** 2).sum())) / size if size > 0 else 0.0)
    rec["lambda"], rec["lambda_error"], rec["lambda_over"], rec["scaled"] = o["lam"].tolist(), g, max(abs(c) - 6 * d for c, d in zip(g, se)), q.t_step(s)
    V = volume(L)
    tolE, tolP = sys_.limits(V)
    rec["box"], soft = (np.asarray(b["box"] - o["L"]) / ulp(np.where(np.asarray(o["L"]) == 0, 1.0, o["L"]))).ravel().tolist(), 0.0
    if q.p_step(s):
        beta, n = float(np.abs(q.beta).max()), q.r.nstpcouple
        if pr:                                                                           # the errors of all pressures so far sit in the box velocity
            soft = q.unheard * (n * dt) ** 2 * 4 * math.pi ** 2 * beta / (3 * q.r.tau_p ** 2) * tolP
        elif not heard:
            soft = beta * n * dt / q.r.tau_p * tolP * (0.5 if q.shape == "surface-tension" else 1 / 3) * (1.0 if q.shape == "isotropic" else 3.0)
    if pr and q.p_stored(s) and not heard:                                                 # counts from the next push on
        q.unheard += 1
    rec["box_guess"] = bool(guess)
    allowed = box_ulp(o["L"]) + soft * np.max(np.abs(np.asarray(o["L"])))
    rec["box_share"] = float((np.abs(b["box"] - o["L"]) / allowed).max())
    rec["moved"], rec["vcm"] = float(np.abs(np.asarray(o["L"]) - L).max()), float(np.abs(o["vcm"]).max())
    rec["pairs"], rec["edge_pairs"], rec["far"], rec["closest"] = r["pairs"], r["edge_pairs"], r["far"], r["closest"]
    # ---- forces in the file
    if a["f"] is not None:
        rec["file_force"] = file_force(sys_, x, L, r, a["f"], parts)
    if energies is not None and not rec["missing_history"]:                                # half of the kinetic energy in the record of such a step is of the one before
        rec["energy"] = judge_energies(sys_, o, r, energies, L, tolE, tolP)
    rec["behind"] = o["ek"] - q.kinetic(o["v"])                                            # what the barostat and the removal of common motion took from the velocities after the kinetic energy had been booked
    return rec, o["ek"]


def pull_record(q, s):
    p = q.extras[0]
    return {"pull": [p.t0 + q.dt * s, list(p.columns), list(p.scalars)], "pull_what": list(p.what), "pull_k": [c.k if c.type != "constant-force" else 0.0 for c in p.p.coords],
            "pull_deg": [c.geometry in pull.DEGREES for c in p.p.coords]}


def pull_share(theirs, mine, k, kinds, n, H, room=0.0):
    """How far the numbers in a line of a pull file are off, as shares of the limit. k: 1 coordinates, 2 forces. kinds: pull_record() of any step. n: steps in a mean. room: nm that the beads themselves may be off."""
    what = kinds["pull_what"] if k == 1 else ["degrees" if d else "nm" for d in kinds["pull_deg"]]
    deg, turn = np.array([w in ("degrees", "turn") for w in what]), np.array([w == "turn" for w in what])
    stiff = np.maximum(np.abs(np.array(kinds["pull_k"])), 1e-3) if k == 2 else 1.0
    off = theirs - mine
    off -= np.where(turn, 360.0 / n * np.rint(off * n / 360.0), 0.0)
    off = in_any_image(off, what, H / n)
    return np.abs(off) / (1.1e-5 * np.abs(mine) + (3e-6 + room) * np.where(deg, 60.0, 1.0) * stiff)


def pull_files(recs, x, f, p, L, start=0):
    """The files of the pulling, number by number, as checks for report(). A number has six digits; a coordinate follows from positions rounded to single precision.
    x, f: a file, or one for each part of the run. The step at which one part ends and the next begins is in both. p: the pulling of the run input, L: the box, start: the first step of the run.
    With pull-xout-average or pull-fout-average a line holds the mean over all steps since the last line, whatever happened in between, a restart, too. If the records begin later than that, it can't be
    checked. A centre may sit in another image of the box."""
    out, H, first = [], rows(np.asarray(L, float)), recs[0]["step"]
    for paths, k, nst, mean in ((x, 1, p.nstxout, p.xout_average), (f, 2, p.nstfout, p.fout_average)):
        have, bad, worst, lost, count, back = [], [], [], 0, 0, 0
        for q in [paths] if isinstance(paths, (str, Path)) else paths:
            have.append({round(r[0], 4): r[1:] for r in files.read_xvg(q)[1]})
            t = [round(r[0], 4) for r in files.read_xvg(q)[1]]
            again = [b for a, b in zip(t, t[1:]) if b <= a]
            bad += [f"after a later line there is one for {b:.4f} ps" for b in again]
            back += len(again)
        since, room, known = [], 0.0, not mean or first == start or nst == 0 or (first - 1) % nst == 0  # the numbers of all steps since the last line
        for r in recs:
            since.append(r["pull"][k])
            room = max(room, r.get("pull_room", 0.0))                                   # nm: steps that were made again (suite.done_again)
            if nst == 0 or r["step"] % nst:
                continue
            mine, n, t = np.mean(since, axis=0) if mean else np.array(r["pull"][k]), len(since) if mean else 1, round(r["pull"][0], 4)
            since, far, room = [], room, 0.0
            if not known:
                known = True
                continue
            for theirs in [h.get(t) for h in have if h and min(h) <= t <= max(h)] or [None]:
                if theirs is None or len(theirs) != len(mine):
                    bad.append(f"step {r['step']}: {'no line' if theirs is None else f'{len(theirs)} numbers instead of {len(mine)}'}")
                    lost += 1
                    continue
                share = pull_share(theirs, mine, k, recs[0], n, H, far)
                worst.append(float(share.max()))
                count += len(mine)
                if not share.max() <= 1:
                    i = int(share.argmax())
                    bad.append(f"step {r['step']}, {'column' if k == 1 else 'coordinate'} {i + 1}: {theirs[i]:.6g} instead of {mine[i]:.6g}")
        if count or lost or back or recs[-1]["step"] - first >= nst > 0:
            out.append(Check(f"file of the pull {'coordinates' if k == 1 else 'forces'}", f"{count} numbers, {100 * most(worst):.0f} % of the limit" + (f"; {len(bad)} bad, first: {bad[0]}" if bad else ""),
                             {"share of the limit": (most(worst), 1), "missing lines": (lost, 0), "lines that go back in time": (back, 0)}))
    return out


def in_any_image(off, what, H):
    """Differences of the numbers in a line; those of centres without whole edges of the box."""
    centres = {}
    for i, w in enumerate(what):
        if isinstance(w, tuple):
            centres.setdefault(w[0], {})[w[1]] = i
    for c in centres.values():
        d = np.zeros(3)
        d[list(c)] = off[list(c.values())]
        d -= np.rint(d @ np.linalg.inv(H)) @ H
        off[list(c.values())] = d[list(c)]
    return off


def plumed_files(mine, theirs, ends=(), skip=("PLUMED.OUT", "judge_plumed.err", "judge_rounded.dat"), card=0.0, until=None):
    """What the two runs of PLUMED wrote, number by number, as checks for report(). ends: times at which parts of the run ended (System.ends). card: plumed.CARD if the program has added up on the card.
    until: only the lines up to this time (ps): a run that has stopped may have shown PLUMED one step more."""
    from . import plumed
    out = []
    for a in sorted(Path(mine).iterdir()):
        if a.name in skip or a.name.startswith("bck.") or not a.is_file():
            continue
        b = Path(theirs) / a.name
        if not b.exists():
            out.append(Check(f"PLUMED: {a.name}", "the program's PLUMED didn't write it", yes(False)))
            continue
        twin = Path(f"{mine}_shadow") / a.name
        lines, bad = plumed.compare_files(a, b, shadow=twin if twin.exists() else None, ends=ends, card=card, until=until)
        out.append(Check(f"PLUMED: {a.name}", f"{lines} lines" + (f"; {len(bad)} differ, first: {bad[0][:160]}" if bad else " agree") + (f"; sums from the card, {card:.0e} allowed" if card else ""), {"lines that differ": (len(bad), 0)}))
    return out


def without_frames(t, kinds, whole, mine, heard, upto, room=0.0, share=0.01, card=0.0, loose=None):
    """What the pulling and PLUMED have written up to the step upto of a run whose steps left no frames, against the run that wrote every step and has been judged line by line; both have the input t but for the
    output. whole: the folder of that run; mine, heard: folders with the pull files and with those of PLUMED. kinds: pull_record() of any step, or None. room: nm that the beads of the two runs may be apart.
    share: what a number of PLUMED may be off, of its largest change from line to line: a line that belongs to the step before is off by all of that. loose(): how far the numbers move if the positions are as far
    apart as those of the two runs are, after one try, two, ... (plumed.loose, suite.shaken); asked only if some differ by more, and for a further try only if that one wasn't enough.
    A mean that begins in these steps and ends after a stop stands in the pull files of the second part, whose own frames can't show it: it is compared here, too."""
    from . import plumed
    out, p, ir, H, tries, moved = [], t.ir.pull, t.ir, rows(np.asarray(t.box, float)), None, []
    for k, name, nst, mean in ((1, "pullx", p.nstxout, p.xout_average), (2, "pullf", p.nstfout, p.fout_average)) if kinds else ():
        if nst == 0:
            continue
        said = lambda p, last: [r for r in (files.read_xvg(p)[1] if p.exists() else ()) if r[0] < ir.init_t + (last + 0.5) * ir.dt]
        after = Path(mine) / f"run.part0002_{name}.xvg"
        last = (upto // nst + 1) * nst if mean and upto % nst and after.exists() else upto
        a, b = said(Path(whole) / f"run_{name}.xvg", last), said(Path(mine) / f"run_{name}.xvg", upto) + (said(after, last) if last > upto else [])
        same, worst = [round(r[0], 4) for r in a] == [round(r[0], 4) for r in b], [math.inf]
        if same:
            worst = [float(pull_share(r[1:], q[1:], k, kinds, nst if mean else 1, H, room).max()) for q, r in zip(a, b)]
        out.append(Check(f"pull {'coordinates' if k == 1 else 'forces'} in steps without a frame", f"{len(b)} lines, " + f"the last one a mean over the stop in step {upto}, " * (last > upto) + (f"{100 * most(worst):.0f} % of the limit" if same else f"{len(a)} in the run that wrote every step, or "
                         "other times"), {"share of the limit": (most(worst), 1)}))
    for a in sorted(Path(whole).iterdir()) if heard else ():
        if not a.is_file() or a.name.startswith("bck.") or a.open(errors="replace").readline().split()[:3] != ["#!", "FIELDS", "time"]:
            continue
        if plumed.read_fields(a)[0][1].get("action", "").endswith("_state"):          # OPES writes its whole state at every checkpoint, too, and the two runs have them in other steps
            continue
        if not (heard / a.name).exists():
            out.append(Check(f"PLUMED in steps without a frame: {a.name}", "the program's PLUMED didn't write it", yes(False)))
            continue
        lines, bad = plumed.compare_files(a, heard / a.name, until=upto * ir.dt, share=share, card=card)
        tight = 0
        while bad and loose:
            if tight == len(moved):
                tries = tries or loose()
                if (more := next(tries, None)) is None:
                    break
                moved.append(more)
            lines, bad = plumed.compare_files(a, heard / a.name, until=upto * ir.dt, share=share, card=card, moved=moved[tight].get(a.name))
            tight += 1
        out.append(Check(f"PLUMED in steps without a frame: {a.name}", f"{lines} lines" + (f"; {len(bad)} differ, first: {bad[0][:160]}" if bad else " agree" + ", some only within what the rounding of the positions does" * bool(tight)), {"lines that differ": (len(bad), 0)}))
    return out


def length(sys_, recs, steps_):
    """Did the run do all its steps, or end one step after the one in which PLUMED set its stop flag (contract, section 9, point 7)? A check for report()."""
    p, last = sys_.step.plumed, recs[-1]["step"] + 1 if recs else None
    if p is not None and p.stopped is not None:
        return Check("ends with PLUMED's stop flag", f"flag in step {p.stopped}, last frame of step {last}", {"steps after the flag, less 1": (last - p.stopped - 1, 0), "steps missing": (last - recs[0]["step"] - len(recs), 0)})
    return Check("all steps are there", f"{len(recs)} of {steps_}", {"steps missing": (steps_ - len(recs), 0)})


def start(sys_, fr, mdrun=True):
    """The first frame of a run against the input: the same state, or what has to be made of it if the run is no continuation.
    The constraints may be as good as LINCS with the settings of the run makes them, or better; with SHAKE as good as shake-tol, for this is GROMACS's own work. mdrun: False for ORION's program orion_v79_md, which leaves
    the constraints and sites of the input as they are (in mdrun GROMACS itself does this) and only takes away frozen velocities and the drift."""
    q, S = sys_.step, sys_.S
    x, v, L, has = S["x"].astype(float), np.where(q.has[:, None], S["v"], 0.0), np.asarray(S["box"], float), q.has
    more, X, V, lengths, words = np.zeros(2), fr["x"].astype(float), fr["v"].astype(float), {}, ""
    ux = float(ulp(max(0.999 * np.max(L), np.abs(fr["x"]).max(), np.abs(S["x"]).max())))
    if not q.r.continuation and not mdrun:
        v = v * q.free
        v = np.where(has[:, None], v - q.drift(v)[1] if q.r.comm_mode == 0 else v, 0.0)
    elif not q.r.continuation and q.shake:
        q.shake.moved[:] = 0
        q.prepare(x, v, L)
        add = 6 * math.sqrt(q.shake.moved.max() / 12) * ux                                # a program in single precision rounds a bead each time SHAKE moves it
        (X, x), (V, v), a, b = q.to_the_end(x, v, X, V, L)
        a, b = [float((k / (q.shake.tol + (3 * ux + m) / q.shake.d)).max()) for k, m in ((a, 0.0), (b, 1.5 * add))]
        more, lengths, words = np.outer((add, add / q.dt), np.ones(S["n"])), {"lengths": (max(a, b), 1)}, f" by SHAKE, lengths off by up to {100 * a:.0f} % of what shake-tol allows, a step earlier by {100 * b:.0f} %; put on them to the end"
    elif not q.r.continuation:
        a, b = q.prepare(x, v, L), q.prepare(x, v, L, converged=True)
        more, (x, v) = [2 * np.abs(c - d).max(1) for c, d in zip(a, b)], b
    x = S["sites"].place(x, L) if mdrun else x
    dx, dv = np.abs(near(X - x, L)).max(1), np.abs(V - v)[has].max(1)
    held = q.held & (not q.r.continuation)
    lim = (np.where(held, 5.0 * ux / q.dt, 4.0 * ulp(np.abs(v).max())) + more[1])[has]
    room = 0.5 * sys_.rounds * ux + more[0]
    if sys_.reach is not None:
        room = room + 2.5 * ux * sys_.reach * S["sites"].is_site + more[0].max() * S["sites"].is_site
    a, b, c = float((dx / room).max()), float((dv / lim).max()), float(np.abs(fr["box"] - L).max())
    return Check("start", f"{'continuation' if q.r.continuation else 'put on the constraints' + words if mdrun else 'as in the input'}: positions off by {dx.max():.1e} nm ({100 * a:.0f} % of the limit), "
                 f"velocities by {dv.max():.1e} nm/ps ({100 * b:.0f} %), box by {c:.1e}; input moved by {np.abs(near(S['x'] - x, L))[has].max():.1e} nm",
                 {"positions": (a, 1), "velocities": (b, 1), **lengths, "box": (c, float(ulp(np.max(L))))})


def energy_terms(q, o, r, L):
    """All numbers of an energy record that a step fixes, under the names of gmx energy."""
    S, V = q.S, volume(L)
    out = fo.gromacs_terms(r["E"])
    out["Kinetic En."], out["Total Energy"] = o["ekin"], out["Potential"] + o["ekin"]
    ndf = float(q.r.nrdf.sum())
    out["Temperature"] = 2 * o["ekin"] / (ndf * fo.BOLTZ) if ndf > 0 else 0.0
    if q.ngt > 1:
        for name, k, d in zip(S["tpr"].groupnames["tc"], o["ekin_groups"], q.r.nrdf):
            out[f"T-{name}"] = 2 * k / (d * fo.BOLTZ) if d > 0 else 0.0
    out["Pressure"], out["Volume"] = float(np.trace(o["p"]) / 3), V
    out["Density"] = float(q.m.sum()) / V * fo.AMU * 1e27
    if r.get("p_tail"):
        out["Pres. DC"] = r["p_tail"]
    xi = o["fvir"] + o["cvir"]
    for k, (a, b) in NINE.items():
        out["Vir-" + k], out["Pres-" + k] = float(xi[a, b]), float(o["p"][a, b])
    H = np.asarray(rows(L))                                                              # stock writes X, Y, Z, or all six XX to ZY if the compressibility can tilt the box; both may be there
    out.update({**{f"Box-{k}": H[NINE[k]] for k in ("XX", "YY", "ZZ", "YX", "ZX", "ZY")}, "Box-X": H[0, 0], "Box-Y": H[1, 1], "Box-Z": H[2, 2]})
    return out


OTHERS = ("step", "t", "Conserved En.", "Constr. rmsd", "pV", "Enthalpy", "#Surf*SurfTen")
MAY_LACK = ("Volume", "Density", "Box-", "T-", "Pres-YX", "Pres-ZX", "Pres-ZY", "Vir-YX", "Vir-ZX", "Vir-ZY", "Pres. DC")      # stock leaves some of them out, by ensemble


def room_for(sys_, k, y, tolE, tolP, V):
    """By how much a term k of the energy file may be off its value y."""
    q, last = sys_.step, 2 * float(ulp(y))
    if k == "Temperature":
        return 2 * tolE / (sys_.ndf * fo.BOLTZ) + last
    if k.startswith("T-"):
        nf = float(q.r.nrdf[list(q.S["tpr"].groupnames["tc"]).index(k[2:])])
        return 0.002 * 2 * sys_.T / math.sqrt(2 * max(nf, 1.0)) + last
    if k in ("Pressure", "Pres. DC"):
        return tolP + last
    if k.startswith("Pres-"):
        return 3 * tolP + last
    if k.startswith("Vir-"):
        return 3 * tolP * V / (2 * fo.PRESFAC) + last
    return last if k.startswith("Box-") else 1e-6 * y if k in ("Volume", "Density") else tolE + last


def judge_energies(sys_, o, r, e, L, tolE, tolP):
    q, V, out, bad, two = sys_.step, volume(L), {}, [], ("Coulomb (SR)", "Coul. recip.")
    turns, turn_w = r.get("turned") or ({}, 0.0)                                         # dihedrals whose sign single precision can't know (bonded.LOST)
    room = sum(turns.values())
    mine = energy_terms(q, o, r, L)
    if "charges" in r and all(k in e for k in two):                                      # forces don't depend on the split, these two energies do: found once, then fixed
        if sys_.split is None and abs(e[two[1]] - mine[two[1]]) > tolE + 2 * float(ulp(e[two[1]])):
            sys_.split = fo.find_split(q.S, r["x"], L, sys_.P, r["charges"], e[two[1]])
        if sys_.split is not None:
            sys_.split_rc, a, b = fo.split_at(q.S, r["x"], L, sys_.P, r["charges"], sys_.split)
            a = r["charges"] - b if a is None else a                                     # a cutoff beyond half the box: what it cuts away is below ewald-rtol
            for k in ("Potential", "Total Energy"):
                mine[k] += a + b - mine[two[0]] - mine[two[1]]
            mine.update(zip(two, (a, b)))
    for k, y in mine.items():
        if k not in e:
            if not k.startswith(MAY_LACK):
                bad.append(f"{k} is missing")
            continue
        d, tol = e[k] - y, room_for(sys_, k, y, tolE, tolP, V)
        if k in ("LJ (SR)", "Coulomb (SR)", "Potential", "Total Energy"):
            tol += float(np.abs(r["edgeE"]).sum())
        tol += room if k in ("Potential", "Total Energy") else turns.get(k, 0.0) if not k.startswith("Pres-") else 2 * fo.PRESFAC / V * turn_w
        tol += turn_w if k.startswith("Vir-") else 0.0
        out[k] = (float(d), float(d / tol))
        if not abs(d) <= tol:
            bad.append(f"{k} off by {d:.4g} (limit {tol:.3g})")
    # names that stock writes and that say nothing new (pV, Enthalpy, ...) are left alone; a term with a value that the judge doesn't have is an error
    for k, y in e.items():
        if k not in mine and k not in OTHERS and y != 0 and k[:5] not in ("Lamb-", "Box-V") and k[:4] not in ("T-Re", "Mu-X", "Mu-Y", "Mu-Z") and k[:2] != "T-":
            bad.append(f"{k} = {y:.4g}, but nothing in the input gives it")
    now = mine["Potential"] + o["ekin"] + o["box_energy"]
    return {"terms": out, "bad": bad, "conserved": e.get("Conserved En."), "now": now, "heat": o["heat"], "work": o["work"], "room": room}


# ------------------------------------------------------------------------------------------------------------------------- verdict of a run
def pool(recs, key, side="shells"):
    """Weighted mean of the shells of lost pairs (or of extra pairs: side "beyond") over some steps."""
    out = []
    for i in range(min(len(r[key][side]) for r in recs)):
        c, se = np.array([r[key][side][i][:2] for r in recs]).T
        ok = np.isfinite(se) & (se > 0)
        w = 1.0 / se[ok] ** 2
        out.append((float((w * c[ok]).sum() / w.sum()), float(1 / math.sqrt(w.sum()))) if ok.any() else (0.0, math.inf))
    return out


def pool_terms(recs, key):
    out = {}
    for name in dict.fromkeys(k for r in recs for k in r[key]["terms"]):
        v = np.array([r[key]["terms"][name] for r in recs if name in r[key]["terms"]])
        v = v[v[:, 1] > 0]
        if len(v):
            w = 1.0 / v[:, 1] ** 2
            out[name] = (float((w * v[:, 0]).sum() / w.sum()), float(1 / math.sqrt(w.sum())))
    return out


def verdict(sys_, recs, cycle=10):
    """List of checks. cycle: steps between two lists, for the search for lost pairs by the age of the list."""
    if not recs:
        raise JudgeError("no step could be judged: the run has to write x and v at consecutive steps")
    out = []

    def add(name, text, value, limit=1, what="share of the limit", **more):
        out.append(Check(name, text, {what: (value, limit), **more}))

    def far(p):
        return most(abs(c) / (SHELL + 6 * se) for c, se in p)
    for key, what in (("force", "net force, from the velocities"), ("file_force", "forces in the file")):
        rr = [r for r in recs if key in r]
        if not rr:
            continue
        zm = max(rr, key=lambda r: r[key]["z_max"])
        z = max(r[key]["z_rms"] for r in rr)
        add(what,
            f"{len(rr)} steps, error / expected rounding: rms {z:.2f} (worst step), largest {zm[key]['z_max']:.1f} (step {zm['step']}, {'body' if key == 'force' else 'bead'} {zm[key]['z_at']})"
            + (f", relF {max(r[key]['relF'] for r in rr):.1e}" + (f" without the up to {n} beads that rounding decides" if (n := max(r[key]["poor"] for r in rr)) else "") if key == "file_force" else ""), most(r[key]["z_rms"] for r in rr), ZRMS, "rms", largest=(most(r[key]["z_max"] for r in rr), ZMAX))
        t = pool_terms(rr, key)
        share = {k: abs(b) / (TERM + 6 * se) for k, (b, se) in t.items()}
        top = sorted(t, key=lambda k: -share[k])
        add(what + ": terms", f"{len(t)} kinds, largest errors of the factor: " + ", ".join(f"{k} {t[k][0]:+.1e}({t[k][1]:.0e})" for k in top[:4]), most(share.values()))
        for side, name, text in (("shells", "pairs near the cutoff", "factor in the last 100/50/20/10/5/2 pm: "), ("beyond", "pairs beyond the cutoff", "factor in the first 2/5/10/20/50/100 pm: ")):
            p = pool(rr, key, side)
            add(f"{what}: {name}", text + " ".join(f"{c:+.4f}({se:.4f})" for c, se in p), far(p))
        ages = {}
        for r in rr:
            ages.setdefault(r["step"] % cycle, []).append(r)
        for side, i, name in (("shells", -1, "last 2 pm"), ("beyond", 0, "first 2 pm beyond")):
            a = {k: p[i] for k, v in sorted(ages.items()) for p in [pool(v, key, side)] if p}
            if a:
                worst = max(a, key=lambda k: abs(a[k][0]) / (SHELL + 6 * a[k][1]))
                add(what + f": {name} by step mod {cycle}", f"largest at {worst}: {a[worst][0]:+.4f}({a[worst][1]:.4f})", far(a.values()))
        n = sum(r[key]["single"] for r in rr)
        gone = sum(r[key]["seen"] - r[key]["single"] for r in rr if "seen" in r[key])
        add(what + ": single lost pairs", f"{n}" + (f", first {[r[key]['found'][0] for r in rr if r[key]['single']][0]}" if n else "")
            + (f"; {gone} more look like one, but not without the interpolation error of the program's own mesh" if gone > 0 else ""), n, 0, "pairs")
    if close := [(r["step"], *r["axis"]) for r in recs if "axis" in r]:                  # the forces fit the rules that the program has used; are they the ones that this kind of step has to have?
        used, wrong = {}, {}
        for _, _, rules, _ in close:
            for k, rule in rules.items():
                used.setdefault(rule, {}).setdefault(k, []).append(1)
        for way, soft in AXIS.items():
            wrong[way] = [f"{k} {'soft' if rule == 'soft' else 'cut off'} in step {s}" for s, _, rules, plain in close for k, rule in sorted(rules.items())
                          if (rule == "soft") != (k in soft(plain)) and not (plain is None and way == "stock")]
        fits = [way for way in sys_.axis if not wrong[way]]
        said = [f"{what}: " + ", ".join(f"{k} in {len(v)}" for k, v in sorted(used[rule].items())) for rule, what in (("soft", "soft limit"), ("hard", "cut off")) if rule in used]
        out.append(Check("dihedrals with an end on their axis", f"{sum(n for _, n, _, _ in close)} terms in {len(close)} steps within 4.9e-4 nm, {sum(p is True for *_, p in close)} of them without energies and virial; "
                         + ("; ".join(said) + " steps" if said else "no force that tells the rules apart") + "; "
                         + (" or ".join(SAID[way] for way in fits) if fits else "; ".join(f"not {SAID[way]}: {', '.join(wrong[way][:3])}{f' and {len(wrong[way]) - 3} more' if len(wrong[way]) > 3 else ''}" for way in sys_.axis)),
                         yes(fits)))
        sys_.axis[:] = fits or sys_.axis                                                 # in place: other parts of the same run share the list
    aged = [r["old"] for r in recs if "old" in r]
    if aged:                                                                             # what stock promises for its lists: energy per bead and time, from the pairs that a new list finds; and the pressure
        ir, p = sys_.step.r, abs(np.sum([a["pressure"] for a in aged])) / len(recs)
        # The lists of the charges are planned for 2 % of the tolerance (contract, section 8.5), and the program goes to that limit. So its estimate may be off by a quarter, and by the statistical error of a few pairs
        for tag, what, n, each, part, room in (("", "lists", sys_.S["n"], "bead", 1.0, 0), ("_q", "lists of the charges", len(sys_.S["charged"]), "charge", 0.02, 1)):
            if some := [a for a in aged if "age" + tag in a]:                             # new plans on the way may be without lists of their own for the charges, or bring them in
                age, could, missing = max(a["age" + tag] for a in some), *(sum(a[k + tag] for a in some) for k in ("could", "missing"))
                last = [a for a in some if a["age" + tag] == age]
                e, se = (v / (len(last) * n * (age + 1) * sys_.step.dt) for v in (sum(a["energy" + tag] for a in last), math.sqrt(sum(a["square" + tag] for a in last))))
                tol = part * (ir.verletbuf_tol if ir.verletbuf_tol > 0 else 0.005)
                add(what + " up to their full age", f"{age} steps; {missing} of {could} pairs are missing that were outside of the list when it was made; {e:.1e}({se:.0e}) kJ/mol per {each} and ps"
                    + (f", {100 * e / tol:.0f} % of what they are planned for" if tag else f", {p:.1e} bar"), e / tol, 1 + room * (0.25 + 4 * se / tol), "energy, share of the tolerance",
                    **({} if tag else {"pressure": (p / (ir.verletbuf_pressure_tol if ir.verletbuf_pressure_tol > 0 else 0.1), 1)}))
    whole = "x" in recs[0]                                                               # else single frames: nothing follows from one to the next
    if whole and max(r["v_held"] for r in recs) > 0:
        w = max(recs, key=lambda r: r["v_held"] / r["v_limit"])
        add("velocities of beads in constraints", f"largest error {w['v_held']:.2e} nm/ps (limit {w['v_limit']:.1e}), rms {max(r['v_held_rms'] for r in recs):.1e}", most(r["v_held"] / r["v_limit"] for r in recs))
    if whole:
        w = max(recs, key=lambda r: r["x_share"])
        add("positions", f"largest error {max(r['x'] for r in recs):.2e} nm more than the velocities explain, "
            f"{100 * w['x_share']:.0f} % of the limit (step {w['step']}); rms {max(r['x_rms'] for r in recs):.2f} units in the last place", most(r["x_share"] for r in recs))
    if "site" in recs[0]:
        w = max(recs, key=lambda r: r["site_share"])
        add("virtual sites", f"largest error {max(r['site'] for r in recs):.2e} nm, {100 * w['site_share']:.0f} % of the limit (step {w['step']})", most(r["site_share"] for r in recs))
        if fast := [r for r in recs if "site_speed" in r]:
            w = max(fast, key=lambda r: r["site_speed_share"])
            add("velocities of virtual sites", f"largest error {max(r['site_speed'] for r in fast):.2e} nm/ps, {100 * w['site_speed_share']:.0f} % of the limit (step {w['step']})", most(r["site_speed_share"] for r in fast))
        f = [r["site_force"] for r in recs if "site_force" in r]
        if f:
            add("no force left on a site", f"largest {max(f):.1e} kJ/mol/nm", most(f), 0, "kJ/mol/nm")
    if "frozen" in recs[0]:
        a, b = (most(r["frozen"][k] for r in recs) for k in (0, 1))
        add("frozen beads", f"largest velocity {a:.1e} nm/ps, largest move {b:.1f} units in the last place", a, 0, "nm/ps", moved=(b, 2))
    if held := [r for r in recs if "bonds" in r]:
        ux = float(ulp(np.max(sys_.S["box"]) * 0.999))
        add("constraints", f"rms deviation {max(r['bonds'][0] for r in held):.1e}, of the same LINCS in FP64 {max(r['bonds'][1] for r in held):.1e}; largest difference {max(r['bonds'][2] for r in held):.1e}",
            most(r["bonds"][0] / (1.1 * r["bonds"][1] + 6 * ux / sys_.step.lincs.d.min()) for r in held))
    if first := [r["shaken"] for r in recs if "shaken" in r]:
        add("constraints of the first frame", f"made by GROMACS's SHAKE, off by up to {100 * max(first):.0f} % of what shake-tol allows", max(first))
    known = [r for r in recs if whole and not r["missing_history"]]
    if known:
        lam = [abs(e) for r in known for e in r["lambda_error"]]
        add("thermostat", f"{sum(r['scaled'] for r in recs)} couplings of {sys_.step.ngt} groups, error of the factor {max(lam):.1e}", max(most(r["lambda_over"] for r in known), 0.0), LAMBDA, "beyond 6 standard errors")
    if far := [r["fitted"] for r in recs if whole and r["missing_history"]]:
        add("thermostat in a first step whose past no frame tells", f"factor fitted to the velocities; its distance from the one of the frame is {100 * most(far):.0f} % of what the step before can have changed",
            most(far), 1)
    fixed = [r for r in recs if whole and not r["box_guess"]]
    if fixed:
        add("box", f"{sum(r['moved'] > 0 for r in fixed)} changes, largest error {max(abs(d) for r in fixed for d in r['box']):.1f} units in the last place"
            + (f"; {len(recs) - len(fixed)} without known history" if len(fixed) < len(recs) else ""), most(r["box_share"] for r in fixed))
    ee = [r for r in recs if "energy" in r]
    if ee:
        bad = [f"step {r['step']}: {t}" for r in ee for t in r["energy"]["bad"]]
        worst = {}
        for r in ee:
            for k, (d, share) in r["energy"]["terms"].items():
                if abs(share) > abs(worst.get(k, (0, 0, 0))[1]):
                    worst[k] = (d, share, r["step"])
        top = sorted(worst.items(), key=lambda t: -abs(t[1][1]))[:4]
        split = "" if sys_.split is None else f"Ewald sum split at {sys_.split:.4f}/nm, cutoff {sys_.split_rc:.3f} nm; "
        add("energies and pressure", f"{len(ee)} records of {len(worst)} terms; {split}" + (f"{len(bad)} bad, first: {'; '.join(bad[:3])}" if bad else
            "closest to the limit: " + ", ".join(f"{k} {d:+.2g} ({100 * abs(s):.0f} %)" for k, (d, s, _) in top)), most(abs(s) for _, s, _ in worst.values()), wrong=(len(bad), 0))
        tolE = max(sys_.limits(1.0)[0], 1e-12)
        off, last = [], None
        for r in ee:                                                                     # the conserved energy books heat and work of the steps in between
            if last is not None and r["step"] == last["step"] + 1 and r["energy"]["conserved"] is not None and last["energy"]["conserved"] is not None and not r["missing_history"] and not r["box_guess"]:
                a, b = last["energy"], r["energy"]
                off.append((abs(b["conserved"] - a["conserved"] - (b["now"] - a["now"] - b["heat"] + b["work"])), r["step"], 4 * float(ulp(b["conserved"])) + a["room"] + b["room"]))
            last = r
        if off:
            w = max(off, key=lambda t: t[0] - t[2])
            add("conserved energy", f"{len(off)} changes, largest error {w[0]:.3g} kJ/mol at step {w[1]} (limit {2 * tolE + w[2]:.2g})", most(d / (2 * tolE + u) for d, _, u in off))
    return out


def report(sys_, recs, title, cycle=10, only="", extra=()):
    """The result of a run. only: the checks whose names begin like this. extra: more checks."""
    far = max((k["far"] for k in recs), default=0.0) if sys_.P["kind"] == "ewald" else 0.0
    apart = f", excluded charges up to {far:.2f} nm apart: they see each other beyond {sys_.P['ex_reach']:g} nm" if far > sys_.P["ex_reach"] else ""
    return Result(title, f"{len(recs)} steps, {sys_.S['n']} beads{apart}", [c for c in verdict(sys_, recs, cycle) if c.name.startswith(only)] + list(extra))
