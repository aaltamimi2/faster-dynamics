"""Whole stretches of a run between two frames, the way production runs (graphs of many steps, nothing written in between), against FP64.

Rounding errors grow along a trajectory, so the yardstick are twins: the same FP64 steps with state and forces rounded to single precision after every step.
A run passes if it is at most three times as far from the FP64 path as the farthest twin: rms and largest distance of positions and of velocities, for the
solute and for the water. Its box has to be where the FP64 path has it. Two runs of the same input pass if they are at most 3 sqrt(2) times as far from each
other as the farthest twin is from the FP64 path.
There are up to ten twins, but more than one only if one isn't enough. The largest distance often belongs to a single atom whose error grows along one
direction, so it differs up to three times from twin to twin: one twin alone would now and then fail a perfect program."""
import math

import numpy as np

from . import files, forces as fo
from .judge import box_ulp, ulp

f32 = np.float32
FACTOR, TWINS = 3.0, 10
NAMES = ("x rms", "x max", "v rms", "v max")


def march(sys_, x, v, L, s0, s1, rounded=False, seed=1, ek=None):
    """State at step s1, from the state of step s0."""
    q, S, rng = sys_.step, sys_.S, np.random.default_rng(seed)
    x, v, L = np.asarray(x, float), np.asarray(v, float), np.asarray(L, float)
    for s in range(s0, s1):
        r = fo.evaluate(S, x, L, sys_.P, with_mesh=q.mesh_step(s), noise=rounded)
        if rounded:
            r["near"] = r["near"] + rng.normal(size=x.shape) * (r["noise"] / math.sqrt(3.0))[:, None]
        o = q.advance(s, x, v, L, ek, r, energies=False)
        x, v, L, ek = o["x"], o["v"], o["L"], o["ek"]
        if rounded:
            x, v, L = x.astype(f32).astype(float), v.astype(f32).astype(float), L.astype(f32).astype(float)
        if "VSITE3" in S:
            x = fo.place_sites(S, x, L)
    return x, v, L


class Stretch:
    """The FP64 path and its twins from one frame (a dict of files.read_trr) to a later step. Any number of runs that start there can be held against it."""

    def __init__(self, sys_, start, end):
        self.sys, self.start, self.end, self.twins = sys_, start, end, 0
        self.exact = march(sys_, start["x"], start["v"], start["box"], start["step"], end)
        w = np.zeros(sys_.S["n"], bool)
        w[sys_.step.w.ravel()] = True
        self.parts = {k: m for k, m in {"water": w, "solute": sys_.step.has & ~w}.items() if m.any()}
        self.two, self.box = dict.fromkeys(self.parts, (0.0,) * 4), np.zeros_like(self.exact[2])
        self.another()

    def another(self):
        """One more twin."""
        self.twins += 1
        a = self.start
        t = march(self.sys, a["x"], a["v"], a["box"], a["step"], self.end, rounded=True, seed=self.twins)
        far = self.distance(t[:2], self.exact[:2])
        self.two = {k: tuple(map(max, self.two[k], far[k])) for k in far}
        self.box = np.maximum(self.box, np.abs(t[2] - self.exact[2]))

    def distance(self, a, b):
        dx, dv = np.linalg.norm(fo.near(a[0] - b[0], self.exact[2]), axis=1), np.linalg.norm(a[1] - b[1], axis=1)
        return {k: tuple(float(f(d[m])) for d in (dx, dv) for f in (lambda y: np.sqrt((y ** 2).mean()), np.max)) for k, m in self.parts.items()}

    def compare(self, run, factor, what, frame):
        """The frame itself is one more rounding, and atoms outside of the box have been rounded more coarsely than those of the twin."""
        u = float(ulp(max(np.abs(frame["x"]).max(), frame["box"].max())))
        dt = self.sys.step.dt
        slack = (0.5 * u, 2.5 * u, 0.5 * u / (10 * dt), 2.5 * u / (10 * dt))
        far = lambda: [(k, i) for k in run for i in range(4) if not run[k][i] <= factor * self.two[k][i] + slack[i]]
        while far() and self.twins < TWINS and np.isfinite([v for k in run.values() for v in k]).all():
            self.another()
        bad = [f"{k}: {NAMES[i]} {run[k][i]:.1e}, {self.twins} twins {self.two[k][i]:.1e}" for k, i in far()]
        worst = max(run[k][i] / self.two[k][i] for k in run for i in range(4))
        text = f"steps {self.start['step']} to {self.end}: {what} " + ", ".join(f"{k} {run[k][0]:.1e} nm, {run[k][2]:.1e} nm/ps" for k in run) + f"; at most {worst:.1f} times the {'twin' if self.twins == 1 else f'farthest of {self.twins} twins'}"
        return not bad, text + ("; TOO FAR: " + "; ".join(bad) if bad else ""), {"run": run, "twin": self.two, "twins": self.twins, "steps": (self.start["step"], self.end)}

    def check(self, b):
        """A run against FP64: b is its frame at the end."""
        ok, text, data = self.compare(self.distance((b["x"], b["v"]), self.exact[:2]), FACTOR, "from FP64 by", b)
        off = np.abs(b["box"] - self.exact[2])
        box = bool((off <= 1.5 * box_ulp(self.exact[2]) + FACTOR * self.box).all())
        data["box"] = (off / ulp(self.exact[2])).ravel().tolist()
        return ok and box, text + f"; box {max(data['box']):.1f} units in the last place" + ("" if box else " TOO FAR"), data

    def pair(self, b, c):
        """Two runs of the same input against each other."""
        return self.compare(self.distance((b["x"], b["v"]), (c["x"], c["v"])), FACTOR * math.sqrt(2.0), "apart by", b)


def frames(trr, wanted):
    """Frames of the given steps that hold positions and velocities, as a dict."""
    out = {}
    for fr in files.read_trr(trr):
        if fr["step"] in wanted and fr["x"] is not None and fr["v"] is not None:
            out[fr["step"]] = fr
        if fr["step"] >= max(wanted):
            break
    return out
