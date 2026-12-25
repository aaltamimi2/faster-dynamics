"""Whole stretches of a run between two frames, the way production runs (graphs of many steps, nothing written in between), against FP64.

Rounding errors grow along a trajectory, so the yardstick are twins: the same FP64 steps with state and forces rounded to single precision after every step (fake.py).
A run passes if it is at most three times as far from the FP64 path as the farthest twin, in the rms and in the largest distance of positions and of velocities, and if its box is where
the FP64 path has it. Two runs of the same input may be 3 sqrt(2) times as far from each other.
There are up to ten twins, but more than one only if one isn't enough. The largest distance often belongs to a single pair of beads that just met, whose error grows along one direction;
then one twin would fail a perfect program in 20 % of all cases, ten twins fail it in 0.03 %.
Where the force jumps at the cutoff, rounding decides whether a pair that sits on it (within EDGE) counts in that step. Its beads may be as much farther away as one such step makes."""
import math

import numpy as np

from .bonded import near
from .fake import Engine
from .judge import Check, box_ulp, most, ulp

FACTOR, TWINS, EDGE = 3.0, 10, 4e-6                                                         # EDGE in nm: twice as far as a bead gets from FP64 in a usual stretch
NAMES = ("x rms", "x max", "v rms", "v max")


class Stretch:
    """The FP64 path and its twins from one frame to a later step."""

    def __init__(self, sys_, start, end):
        q, S = sys_.step, sys_.S
        self.sys, self.start, self.end, self.twins = sys_, start["step"], end, 0
        self.cpt = {"x": start["x"], "v": start["v"], "L": start["box"], "s": start["step"], "booked": 0.0, "ek": None, "bv": q.bv, "pprev": q.pprev, "ratio": q.ratio,
                    "pull": [dict(p.seen) for p in q.extras]}
        x, v, L, ek = start["x"].astype(float), start["v"].astype(float), np.asarray(start["box"], float), None
        least = np.full(sys_.nb, np.inf)                                                # smallest mass of each body: constraints hand a push on to the others in it
        np.minimum.at(least, sys_.body[q.has], q.m[q.has])
        self.room = np.zeros((2, S["n"]))                                               # nm and nm/ps, for the pairs on the cutoff
        for s in range(start["step"], end):
            r = q.forces(s, x, L, edge=EDGE)
            if r["edge"].any():
                push = (sys_.sum(r["edge"]) * q.dt / least)[sys_.body]
                self.room += push * np.array([[(end - s) * q.dt], [1.0]])
            o = q.advance(s, x, v, L, ek, r, energies=False)
            v, L, ek = o["v"], np.asarray(o["L"], float), o["ek"]
            x = S["sites"].place(o["x"], L)
        self.exact, self.two, self.box = (x, v, L), (0.0,) * 4, np.zeros_like(L)
        self.another()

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
                     + ("; TOO FAR: " + "; ".join(bad) if bad else ""), {n: (run[i], factor * self.two[i] + slack[i]) for i, n in enumerate(NAMES)})

    def check(self, b):
        """A run against FP64: b is its frame at the end."""
        c = self.compare(self.distance((b["x"], b["v"]), self.exact), FACTOR, "from FP64 by", b)
        off = np.abs(np.asarray(b["box"], float) - self.exact[2])
        share = most((off / (1.5 * box_ulp(self.exact[2]) + FACTOR * self.box)).ravel())
        return c._replace(text=c.text + f"; box {(off / ulp(np.maximum(np.abs(self.exact[2]), 1.0))).max():.1f} units in the last place" + ("" if share <= 1 else " TOO FAR"),
                          numbers={**c.numbers, "box, share of the limit": (share, 1)})

    def pair(self, b, c):
        """Two runs of the same input against each other."""
        return self.compare(self.distance((b["x"], b["v"]), (c["x"], c["v"])), FACTOR * math.sqrt(2.0), "apart by", b)
