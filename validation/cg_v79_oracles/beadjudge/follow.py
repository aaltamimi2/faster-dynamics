"""Whole stretches of a run between two frames, the way production runs (graphs of many steps, nothing written in between), against FP64.

Rounding errors grow along a trajectory, so the yardstick are twins: the same FP64 steps with state and forces rounded to single precision after every step (fake.py).
A run passes if it is at most three times as far from the FP64 path as the farthest twin, in the rms and in the largest distance of positions and of velocities. Two runs of the same input may be
3 sqrt(2) times as far from each other.
Its box has to be where one of these paths has it, FP64 or a twin. The barostat's factors are close to one, where single precision has steps of 6e-8 or 1.2e-7, up to two units in the last place of an
edge, and all programs that round them, as GROMACS does, make the same error as long as their pressures agree: after ten couplings such boxes lie several units away from FP64, but next to each other. The
same holds for the box itself, which every program rounds after each coupling. So the box is held against the nearest path, and the distance of the twins from FP64 doesn't widen its limit, only the
distance of twins from each other that round in the same way. V79 keeps the factors in double precision; the twins take turns, the first one rounds them. The boxes of two runs of the same input are held
against each other in the same way.
There are up to ten twins, but more than one only if one isn't enough. The largest distance often belongs to a single pair of beads that just met, whose error grows along one direction;
then one twin would fail a perfect program in 20 % of all cases, ten twins fail it in 0.03 %.
Where the force jumps at the cutoff, rounding decides whether a pair that sits on it (within EDGE) counts in that step. Its beads may be as much farther away as one such step makes. If that isn't enough, the
FP64 path is calculated twice more, with the cutoff EDGE farther out and EDGE farther in, so that each of these pairs is decided the other way: a bead that got such a push hands it on to its neighbours, and
every bead and the box may be as much farther away as half more than these paths are apart there.
A program that uses its pair lists for some steps may lack pairs that were farther apart than the radius of the list when it was made. If there are any, the FP64 path is calculated once more without
them, and every bead and the box may be as much farther away as half more than the two paths are apart there. All other pairs have to be in the lists.
The first FP64 step starts from a rounded frame and corrects what rounding has left in the lengths of the constraints. Its pressure is off by that (System.held_pressure), and so is the box if that
step couples it. A path with that much more pressure in its first step says what it does to beads and box. The pressure, within that limit, which fits the box best is taken out; everything else has to
be right as usual. For molecules with a few constraints it is less than one rounding."""
import math

import numpy as np

from .bonded import PhysicsError, near, rows, volume
from .fake import Engine
from .judge import SAID, Check, box_ulp, most, plans, ulp
from .plumed import PlumedError
from .pull import Pull
from . import forces as fo

FACTOR, TWINS, EDGE = 3.0, 10, 4e-6                                                         # EDGE in nm: twice as far as a bead gets from FP64 in a usual stretch
NAMES = ("x rms", "x max", "v rms", "v max")


PULL, HELD, APART = "pull groups are further apart than 0.49 of the box", "a constraint can't be held", "a position, force or energy is no number"           # the program's own words for three reasons to end a run


def end(sys_, state, most_steps):
    """FP64 from a state that a program has written (step, x, v, box): the first step in which it can't go on, and why. (None, "") if it can for that many steps. A constraint can't be held: it is
    10 % off after LINCS; where a molecule bursts that comes within a step or two of every other limit. The system comes apart: a number isn't finite, or a bead moves by more than half of the box in one step;
    no list of a program can follow that, and forces that do it are beyond its fixed-point numbers."""
    q, S = sys_.step, sys_.S
    x, v, L, ek = state["x"].astype(float), state["v"].astype(float), np.asarray(state["box"], float), None
    pull = next((k for k in q.extras if isinstance(k, Pull)), None)
    for s in range(state["step"], state["step"] + most_steps):
        with np.errstate(all="ignore"):
            try:
                r = q.forces(s, x, L)
                if pull is not None and max(pull.reach, default=0.0) > 1:
                    return s, PULL
                o = q.advance(s, x, v, L, ek, r, energies=False)
            except (PhysicsError, PlumedError):
                return s, APART
        v, L, ek = o["v"], np.asarray(o["L"], float), o["ek"]
        x = S["sites"].place(o["x"], L)
        if q.lincs is not None and np.isfinite(x).all() and np.abs(np.linalg.norm(near(x[q.lincs.j] - x[q.lincs.i], L), axis=1) / q.lincs.d - 1).max() > 0.1:
            return s, HELD
        if not (np.isfinite(x).all() and np.isfinite(v).all() and np.abs(v[q.has]).max() * q.dt < 0.5 * np.diag(rows(L)).min()):
            return s, APART
    return None, ""


def late(sys_, state):
    """Should a program have stopped before it wrote this state as its last good one? The reason, or "". The constraints of the state have to be held, and one step before it (x - dt v) the pull groups may not have
    been too far apart. In the state itself they may be: blocks of steps end every 50 steps or so, and if the groups pass the limit just then, the first step after the state is the one that can't be made."""
    q, S = sys_.step, sys_.S
    x, v, L = state["x"].astype(float), state["v"].astype(float), np.asarray(state["box"], float)
    if q.lincs is not None and np.abs(np.linalg.norm(near(x[q.lincs.j] - x[q.lincs.i], L), axis=1) / q.lincs.d - 1).max() > 0.1:
        return HELD
    pull = next((k for k in q.extras if isinstance(k, Pull)), None)
    if pull is not None:
        q.forces(state["step"] - 1, S["sites"].place(x - q.dt * v, L), L)
        if max(pull.reach, default=0.0) > 1:
            return PULL
    return ""


class Stretch:
    """The FP64 path and its twins from one frame to a later step. lists: judge.Lists, or judge.Plans if the program has planned anew on the way. way: what the program does with dihedrals that have an end on
    their axis (judge.AXIS). made: the frames at which the lists were made that it uses at the start, for Lennard-Jones and for the charges, if they aren't new there."""

    def __init__(self, sys_, start, end, lists=None, way=None, made=None):
        q, S, self.aged = sys_.step, sys_.S, made
        self.way = way or sys_.axis[0]
        self.soft = lambda s: sys_.soft(s, self.way)
        self.sys, self.start, self.end, self.twins, self.plans, self.lost, self.first, self.widened = sys_, start["step"], end, 0, plans(lists), 0, start, False
        self.cpt = {"x": start["x"], "v": start["v"], "L": start["box"], "s": start["step"], "booked": 0.0, "ek": None, "bv": q.bv, "pprev": q.pprev, "ratio": q.ratio,
                    "pull": [dict(p.seen) for p in q.extras]}
        least = np.full(sys_.nb, np.inf)                                                # smallest mass of each body: constraints hand a push on to the others in it
        np.minimum.at(least, sys_.body[q.has], q.m[q.has])
        self.least, self.met = least, 0                                                 # met: steps with a dihedral that has an end on its axis
        self.room = np.zeros((2, S["n"]))                                               # nm and nm/ps, for the pairs on the cutoff
        self.pulls = {}                                                                 # what the pulling does in each step of the FP64 path: columns and forces
        self.exact = self.path(start, least)
        self.spare = np.zeros_like(self.exact[2])                                       # nm, the same for the box
        if self.lost:
            x, v, L = self.again(start, least, without=True)
            self.room[0] += 1.5 * np.linalg.norm(x, axis=1)
            self.room[1] += 1.5 * np.linalg.norm(v, axis=1)
            self.spare = 1.5 * np.abs(L)
        self.slip = sys_.held_pressure(volume(start["box"])) if q.p_stored(self.start) else 0.0          # bar: what the first step leaves open in the pressure
        self.pushed = self.again(start, least, slip=self.slip) if self.slip > 1e-3 and self.moves_the_box() else None
        self.two, self.boxes = (0.0,) * 4, [self.exact[2]]                              # boxes: where these paths have the box, FP64 first
        self.another()

    def again(self, start, least, **how):
        """The FP64 path once more, with a difference: how far it ends from the first one."""
        q = self.sys.step
        later = q.bv, q.pprev, q.ratio, [dict(p.seen) for p in q.extras]
        q.bv, q.pprev, q.ratio = (self.cpt[k] for k in ("bv", "pprev", "ratio"))
        for p, a in zip(q.extras, self.cpt["pull"]):
            p.seen = dict(a)
        x, v, L = self.path(start, least, **how)
        q.bv, q.pprev, q.ratio = later[:3]
        for p, a in zip(q.extras, later[3]):
            p.seen = a
        return near(x - self.exact[0], self.exact[2]), v - self.exact[1], L - self.exact[2]

    def fitting(self, box, place=None):
        """The end of the FP64 path with that pressure in its first step, within the limit, that fits the box of the frame best: one number for each part of the box that is coupled by itself. place: another
        box to start from than the one of the FP64 path, that of a twin."""
        x, v, L = *self.exact[:2], self.exact[2] if place is None else place
        if self.pushed is None:
            return (x, v, L), None
        dx, dv, dL = self.pushed
        d, off = np.diag(rows(L + dL) - rows(L)), np.diag(rows(np.asarray(box, float)) - rows(L))
        t = np.zeros(3)
        for k in {0: [[0, 1, 2]], 1: [[0, 1], [2]], 3: [[0, 1], [2]]}.get(self.sys.step.r.epct, [[0], [1], [2]]):
            if (d[k] ** 2).sum() > 0:
                t[k] = np.clip((off[k] * d[k]).sum() / (d[k] ** 2).sum(), -1, 1)
        return (x + t * dx, v + t * dv, L + t * dL), t * self.slip

    def moves_the_box(self):
        """Would that error of the pressure be seen in the box at all?"""
        r = self.sys.step.r
        if self.sys.step.epc == "parrinello-rahman":
            return True
        change = float(np.abs(np.asarray(r.compress)).max()) * r.nstpcouple * self.sys.step.dt / r.tau_p / 3 * self.slip
        return change > 0.1 * float(ulp(np.float32(1.0)))

    def widen(self):
        """Room for what follows if every pair on the cutoff is decided the other way."""
        q, P, self.widened = self.sys.step, self.sys.step.P, True
        for d in (EDGE, -EDGE):
            q.P = {**P, **{k: P[k] + d for k in ("rc", "rq", "ex_reach")}}                    # only where the forces end; the numbers of the potential shift stay
            x, v, L = self.again(self.first, self.least, count=False)
            self.room += 1.5 * np.stack([np.linalg.norm(x, axis=1), np.linalg.norm(v, axis=1)])
            self.spare = self.spare + 1.5 * np.abs(L)
        q.P = P

    def path(self, start, least, without=False, slip=0.0, count=True):
        """FP64 from the frame to the end. without: leaves out the pairs that a list may lack, else it only counts them. slip: added to the pressure of the first step. count: False if it's only one more path."""
        count = count and not without and not slip
        q, S, dt, new, made, search = self.sys.step, self.sys.S, self.sys.step.dt, [[], []], [None, None], []
        x, v, L, ek = start["x"].astype(float), start["v"].astype(float), np.asarray(start["box"], float), None
        for s in range(self.start, self.end):
            q.soft = self.soft
            r = q.forces(s, x, L, edge=EDGE)
            q.soft = None
            self.met += count and r["met"] > 0
            if count and q.extras:
                self.pulls[s] = list(q.extras[0].columns), list(q.extras[0].scalars)
            if r["edge"].any() and count:
                push = (self.sys.sum(r["edge"]) * dt / least)[self.sys.body]
                self.room += push * np.array([[(self.end - s) * dt], [1.0]])
            lists, due = self.plans.at(s), self.plans.due(s)
            if lists is not None:
                for k in (0, 1):                                                        # those for Lennard-Jones and those of the charges
                    if s == self.start and self.aged and not due[k]:
                        new[k], made[k] = [(self.aged[k]["x"], self.aged[k]["box"])], self.aged[k]
                    elif s <= self.start + (not self.aged) or due[k]:                   # new lists for a frame, and perhaps again for the graphs that follow it: both are possible then
                        new[k] = [(r["x"], L)] if s != self.start + 1 or due[k] else [*new[k], (r["x"], L)]
                        made[k] = {"step": s, "x": r["x"], "box": L}
                if lists.outer and (s == self.start or s % lists.search == 0):
                    search, just = [(r["x"], L)], True
                else:
                    just = False
                k, _ = fo.old_pairs(S, r["x"], L, self.sys.P, lists, *([] if d or (s == self.start and not self.aged) else w for w, d in zip(new, due)), [] if just else search)
                if len(k) and without:
                    fo.without(S, r, L, k)
                elif len(k) and count:
                    self.lost += len(k)
            q.slip = slip if s == self.start else 0.0
            o = q.advance(s, x, v, L, ek, r, energies=False)
            v, L, ek = o["v"], np.asarray(o["L"], float), o["ek"]
            x = S["sites"].place(o["x"], L)
            r = o = None
        q.slip = 0.0
        self.made = made if count else self.made
        return x, v, L

    def another(self):
        """One more twin. Every second one keeps the barostat's factors in double precision."""
        self.twins += 1
        e = Engine(self.sys, seed=self.twins, cpt=self.cpt, plumed=(lambda *_: self.sys.step.plumed) if self.sys.step.plumed else None)       # only a plumed.Heard comes here
        e.q.soft = self.soft
        if self.twins % 2 == 0:
            e.q.rounded = lambda x, single=e.q.rounded: x if x.shape == (3, 3) else single(x)
        for _ in range(self.start, self.end):
            e.step()
            e.frames, e.before, e.o = [], None, None                                     # only its last state counts; two million beads have no room for all of its steps
        self.two = tuple(map(max, self.two, self.distance((e.x.astype(float), e.v.astype(float)), self.exact)))
        self.boxes.append(e.L.astype(float))

    def distance(self, a, b):
        m = self.sys.step.has
        d = np.linalg.norm(near(a[0] - b[0], self.exact[2]), axis=1), np.linalg.norm(a[1] - b[1], axis=1)[m]
        d = np.maximum(d[0] - self.room[0], 0.0), np.maximum(d[1] - self.room[1][m], 0.0)
        return tuple(float(f(k)) for k in d for f in (lambda y: np.sqrt((y ** 2).mean()), np.max))

    def compare(self, run, factor, what, frame):
        """run: a function that gives the four distances. The frame itself is one more rounding, and beads outside of the box have been rounded more coarsely than those of the twin."""
        u = float(ulp(max(np.abs(frame["x"]).max(), np.abs(frame["box"]).max())))
        dt = self.sys.step.dt
        slack = (0.5 * u, 2.5 * u, 0.5 * u / (10 * dt), 2.5 * u / (10 * dt))
        now = run()
        far = lambda: [i for i in range(4) if not now[i] <= factor * self.two[i] + slack[i]]
        while far() and self.twins < TWINS and np.isfinite(now).all():
            self.another()
        if far() and not self.widened and np.isfinite(now).all():
            self.widen()
            now = run()
        run = now
        bad = [f"{NAMES[i]} {run[i]:.1e}, {self.twins} twins {self.two[i]:.1e}" for i in far()]
        worst = max(run[i] / (self.two[i] + slack[i] / factor) for i in range(4))
        return Check(f"steps {self.start} to {self.end}", f"{what} {run[0]:.1e} nm, {run[2]:.1e} nm/ps; at most {worst:.1f} times the {'twin' if self.twins == 1 else f'farthest of {self.twins} twins'}"
                     + (f"; room for {self.lost} pairs that were outside of an old list" if self.lost else "") + ("; room for pairs on the cutoff that rounding may decide" if self.widened else "") + ("; TOO FAR: " + "; ".join(bad) if bad else ""), {n: (run[i], factor * self.two[i] + slack[i]) for i, n in enumerate(NAMES)})

    def every_way(self, look, one_run=True):
        """The check look(self). If dihedrals came close to their axis (bonded.SOFT), also for each other way in which this run may have treated them. One of them has to fit, and the others are out of the
        question from then on, for the rest of the run as well. one_run: False if two runs are compared, which says nothing about their common way."""
        c = look(self)
        if not self.met or (c.ok and not one_run):
            return c
        q, found = self.sys.step, {self.way: c}
        for way in self.sys.axis:
            if way not in found:
                later = q.bv, q.pprev, q.ratio, [dict(p.seen) for p in q.extras]
                q.bv, q.pprev, q.ratio = (self.cpt[k] for k in ("bv", "pprev", "ratio"))
                for p, a in zip(q.extras, self.cpt["pull"]):
                    p.seen = dict(a)
                found[way] = look(Stretch(self.sys, self.first, self.end, self.plans, way, self.aged))
                q.bv, q.pprev, q.ratio = later[:3]
                for p, a in zip(q.extras, later[3]):
                    p.seen = a
        fits = [way for way in self.sys.axis if found[way].ok]
        if one_run and fits:
            self.sys.axis[:] = fits
        c = found[fits[0]] if fits else c
        return c._replace(text=c.text + f"; dihedrals with an end on their axis in {self.met} steps, " + (" or ".join(SAID[way] for way in fits) if fits else "in no way that is possible"))

    def check(self, b):
        """A run against FP64: b is its frame at the end."""
        return self.every_way(lambda s: s.own_check(b))

    def own_check(self, b):
        exact, open_ = self.fitting(b["box"])
        c = self.compare(lambda: self.distance((b["x"], b["v"]), exact), FACTOR, "from FP64 by", b)
        share, k = self.box_fits(b["box"], self.boxes)
        off = [np.abs(np.asarray(b["box"], float) - self.fitting(b["box"], self.boxes[n])[0][2]) / ulp(np.maximum(np.abs(self.exact[2]), 1.0)) for n in (0, k)]
        most_open = 0.0 if open_ is None else float(open_[np.abs(open_).argmax()])
        return c._replace(text=c.text + (f"; pressure of the first step {most_open:+.2f} bar (rounding of the constraints leaves {self.slip:.2f} open)" if abs(most_open) > 0.005 else "") + f"; box {off[0].max():.1f} units in the last place from FP64" + (f", {off[1].max():.1f} from a twin" if k else "") + ("" if share <= 1 else " TOO FAR"),
                          numbers={**c.numbers, "box, share of the limit": (share, 1)})

    def box_fits(self, box, places, room=1):
        """How much of its limit does the distance of this box from the nearest of these places take: three units in the last place, and as far more as two twins of one kind are from each other at most? And the
        number of that place. room: how many times what pairs at the end of a list or on the cutoff may do."""
        box = np.asarray(box, float)
        while True:
            apart = np.max([np.ptp(k, axis=0) for k in (self.boxes[1::2], self.boxes[2::2]) if k], axis=0)
            limit = 1.5 * box_ulp(self.exact[2]) + apart + room * self.spare
            share = [most((np.abs(box - self.fitting(box, k)[0][2]) / limit).ravel()) for k in places]
            k = int(np.argmin(share))
            if share[k] <= 1 or self.twins == TWINS or not np.isfinite(box).all():
                return share[k], k
            self.another()                                                             # places may be self.boxes, which gets longer then

    def pair(self, b, c):
        """Two runs of the same input against each other."""
        return self.every_way(lambda s: s.own_pair(b, c), one_run=False)

    def own_pair(self, b, c):
        k = self.compare(lambda: self.distance((b["x"], b["v"]), (c["x"], c["v"])), FACTOR * math.sqrt(2.0), "apart by", b)
        share, off = self.box_fits(b["box"], [np.asarray(c["box"], float)], room=2)[0], np.abs(np.asarray(b["box"], float) - c["box"]) / ulp(np.maximum(np.abs(self.exact[2]), 1.0))
        return k._replace(text=k.text + (f"; boxes {off.max():.1f} units in the last place apart" if off.max() > 0 else "") + ("" if share <= 1 else " TOO FAR"), numbers={**k.numbers, "boxes, share of the limit": (share, 1)})
