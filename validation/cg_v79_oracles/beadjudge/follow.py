"""Whole stretches of a run between two frames, the way production runs (graphs of many steps, nothing written in between), against FP64.

Rounding errors grow along a trajectory, so the yardstick are twins: the same FP64 steps with state and forces rounded to single precision after every step (fake.py).
A run passes if it is at most three times as far from the FP64 path as the farthest twin, in the rms and in the largest distance of positions and of velocities, and if its box is where
the FP64 path has it. Two runs of the same input may be 3 sqrt(2) times as far from each other.
There are up to ten twins, but more than one only if one isn't enough. The largest distance often belongs to a single pair of beads that just met, whose error grows along one direction;
then one twin would fail a perfect program in 20 % of all cases, ten twins fail it in 0.03 %.
Where the force jumps at the cutoff, rounding decides whether a pair that sits on it (within EDGE) counts in that step. Its beads may be as much farther away as one such step makes.
A program that uses its pair lists for some steps may lack pairs that were farther apart than the radius of the list when it was made. If there are any, the FP64 path is calculated once more without
them, and every bead and the box may be as much farther away as half more than the two paths are apart there. All other pairs have to be in the lists."""
import math

import numpy as np

from .bonded import near
from .fake import Engine
from .judge import Check, box_ulp, most, ulp
from . import forces as fo

FACTOR, TWINS, EDGE = 3.0, 10, 4e-6                                                         # EDGE in nm: twice as far as a bead gets from FP64 in a usual stretch
NAMES = ("x rms", "x max", "v rms", "v max")


class Stretch:
    """The FP64 path and its twins from one frame to a later step."""

    def __init__(self, sys_, start, end, lists=None):
        q, S = sys_.step, sys_.S
        self.sys, self.start, self.end, self.twins, self.lists, self.lost = sys_, start["step"], end, 0, lists, 0
        self.cpt = {"x": start["x"], "v": start["v"], "L": start["box"], "s": start["step"], "booked": 0.0, "ek": None, "bv": q.bv, "pprev": q.pprev, "ratio": q.ratio,
                    "pull": [dict(p.seen) for p in q.extras]}
        least = np.full(sys_.nb, np.inf)                                                # smallest mass of each body: constraints hand a push on to the others in it
        np.minimum.at(least, sys_.body[q.has], q.m[q.has])
        self.room = np.zeros((2, S["n"]))                                               # nm and nm/ps, for the pairs on the cutoff
        self.exact = self.path(start, least)
        self.spare = np.zeros_like(self.exact[2])                                       # nm, the same for the box
        if self.lost:
            later = q.bv, q.pprev, q.ratio, [dict(p.seen) for p in q.extras]
            q.bv, q.pprev, q.ratio = (self.cpt[k] for k in ("bv", "pprev", "ratio"))
            for p, a in zip(q.extras, self.cpt["pull"]):
                p.seen = dict(a)
            other = self.path(start, least, without=True)
            self.room[0] += 1.5 * np.linalg.norm(near(other[0] - self.exact[0], self.exact[2]), axis=1)
            self.room[1] += 1.5 * np.linalg.norm(other[1] - self.exact[1], axis=1)
            self.spare = 1.5 * np.abs(other[2] - self.exact[2])
            q.bv, q.pprev, q.ratio = later[:3]
            for p, a in zip(q.extras, later[3]):
                p.seen = a
        self.two, self.box = (0.0,) * 4, np.zeros_like(self.exact[2])
        self.another()

    def path(self, start, least, without=False):
        """FP64 from the frame to the end. without: leaves out the pairs that a list may lack, else it only counts them."""
        q, S, dt, new, made = self.sys.step, self.sys.S, self.sys.step.dt, [[], []], [None, None]
        x, v, L, ek = start["x"].astype(float), start["v"].astype(float), np.asarray(start["box"], float), None
        for s in range(self.start, self.end):
            r = q.forces(s, x, L, edge=EDGE)
            if r["edge"].any() and not without:
                push = (self.sys.sum(r["edge"]) * dt / least)[self.sys.body]
                self.room += push * np.array([[(self.end - s) * dt], [1.0]])
            if self.lists is not None:
                for k, every in enumerate(self.lists.periods):                          # those for Lennard-Jones and those of the charges
                    if s <= self.start + 1 or s % every == 0:                           # new lists for a frame, and perhaps again for the graphs that follow it: both are possible then
                        new[k] = [(r["x"], L)] if s != self.start + 1 or s % every == 0 else [*new[k], (r["x"], L)]
                        made[k] = {"step": s, "x": r["x"], "box": L}
                k, _ = fo.old_pairs(S, r["x"], L, self.sys.P, self.lists, *(w if s > self.start and s % every else [] for w, every in zip(new, self.lists.periods)))
                if len(k) and without:
                    fo.without(S, r, L, k)
                elif len(k):
                    self.lost += len(k)
            o = q.advance(s, x, v, L, ek, r, energies=False)
            v, L, ek = o["v"], np.asarray(o["L"], float), o["ek"]
            x = S["sites"].place(o["x"], L)
        self.made = self.made if without else made
        return x, v, L

    def another(self):
        """One more twin."""
        self.twins += 1
        e = Engine(self.sys, seed=self.twins, cpt=self.cpt)
        for _ in range(self.start, self.end):
            e.step()
        self.two = tuple(map(max, self.two, self.distance((e.x.astype(float), e.v.astype(float)), self.exact)))
        self.box = np.maximum(self.box, np.abs(e.L.astype(float) - self.exact[2]))

    def distance(self, a, b):
        m = self.sys.step.has
        d = np.linalg.norm(near(a[0] - b[0], self.exact[2]), axis=1), np.linalg.norm(a[1] - b[1], axis=1)[m]
        d = np.maximum(d[0] - self.room[0], 0.0), np.maximum(d[1] - self.room[1][m], 0.0)
        return tuple(float(f(k)) for k in d for f in (lambda y: np.sqrt((y ** 2).mean()), np.max))

    def compare(self, run, factor, what, frame):
        """The frame itself is one more rounding, and beads outside of the box have been rounded more coarsely than those of the twin."""
        u = float(ulp(max(np.abs(frame["x"]).max(), np.abs(frame["box"]).max())))
        dt = self.sys.step.dt
        slack = (0.5 * u, 2.5 * u, 0.5 * u / (10 * dt), 2.5 * u / (10 * dt))
        far = lambda: [i for i in range(4) if not run[i] <= factor * self.two[i] + slack[i]]
        while far() and self.twins < TWINS and np.isfinite(run).all():
            self.another()
        bad = [f"{NAMES[i]} {run[i]:.1e}, {self.twins} twins {self.two[i]:.1e}" for i in far()]
        worst = max(run[i] / (self.two[i] + slack[i] / factor) for i in range(4))
        return Check(f"steps {self.start} to {self.end}", f"{what} {run[0]:.1e} nm, {run[2]:.1e} nm/ps; at most {worst:.1f} times the {'twin' if self.twins == 1 else f'farthest of {self.twins} twins'}"
                     + (f"; room for {self.lost} pairs that were outside of an old list" if self.lost else "") + ("; TOO FAR: " + "; ".join(bad) if bad else ""), {n: (run[i], factor * self.two[i] + slack[i]) for i, n in enumerate(NAMES)})

    def check(self, b):
        """A run against FP64: b is its frame at the end."""
        c = self.compare(self.distance((b["x"], b["v"]), self.exact), FACTOR, "from FP64 by", b)
        off = np.abs(np.asarray(b["box"], float) - self.exact[2])
        part = lambda: most((off / (1.5 * box_ulp(self.exact[2]) + FACTOR * self.box + self.spare)).ravel())
        while part() > 1 and self.twins < TWINS and np.isfinite(off).all():
            self.another()
        share = part()
        return c._replace(text=c.text + f"; box {(off / ulp(np.maximum(np.abs(self.exact[2]), 1.0))).max():.1f} units in the last place" + ("" if share <= 1 else " TOO FAR"),
                          numbers={**c.numbers, "box, share of the limit": (share, 1)})

    def pair(self, b, c):
        """Two runs of the same input against each other."""
        return self.compare(self.distance((b["x"], b["v"]), (c["x"], c["v"])), FACTOR * math.sqrt(2.0), "apart by", b)
