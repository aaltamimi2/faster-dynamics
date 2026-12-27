"""A perfect engine in single precision, made of the FP64 step: state and files are rounded after every step. With planted errors (plants.py) it shows what the judge can see.

Order of one step: forces - bias - update, coupling, sites - rounding. A plant has a stage, which says where it acts:
  input    do(e)                       parameters, before anything is built from them            step     do(e)     methods of the stepper e.q, once
  force    do(e, s, x, L, r)           the result r of forces.evaluate, before the bias           bias     do(e)     the PLUMED object e.q.plumed, once
  after    do(e, s, x, v, L, o)        the new state in single precision: o["x"], o["v"], o["L"]   record   do(e, s, rec)     the energy record
  restart  do(e, cpt)                  the checkpoint; cpt["undo"]: functions to call when the next part has begun
  script   do(text) -> text            the script that the engine gives to PLUMED
A plant has random numbers of its own, so that one that changes nothing leaves every bit as it is (selftest.idle)."""
import copy
import struct

import numpy as np

from . import files, forces as fo, judge, pull
from .bonded import rows
from .step import Stepper

f32 = np.float32
SEARCH = 50                                                        # steps from one search to the next one: judge.as_seen has to know them, too


class Engine:
    """plumed: a function (S, restart) -> plumed.Plumed. cpt: goes on from a checkpoint. lists: judge.Lists or judge.Plans; it then leaves out every pair that a list of that radius doesn't hold."""

    def __init__(self, sys_, plant=None, seed=1, plumed=None, cpt=None, lists=None):
        self.lists, self.made, self.says = lists, [None, None], None                                                # says: what the program tells about its lists, if a plant changes that
        self.sys, self.S, self.P, self.plant, self.rng, self.make = sys_, dict(sys_.S), dict(sys_.P), plant, np.random.default_rng(seed), plumed
        self.told, self.deaf, self.hasty = self.S, False, False                                            # what PLUMED is told; deaf: ignores its stop flag; hasty: ends at once
        self.dice = np.random.default_rng((seed, 1))
        self.shares = (0, 0, 0)                                                                             # what its log says (judge.shares); a plant that sets it has to round its forces like that
        self.act("input")
        self.q = q = Stepper(self.S, self.P, sys_.step.order, sys_.step.iterations, extras=pull.attach(self.S), plumed=plumed(self.told, cpt is not None) if plumed else None)
        q.soft = lambda s: sys_.soft(s, "stock")                                                             # dihedrals with an end on their axis: as GROMACS on a CPU
        q.rounded = lambda x: x.astype(f32).astype(float)                                                    # before and after each pass of LINCS, as in GROMACS. The multipliers make up for it, and the velocities get that: 5e-6 nm/ps
        self.act("step")
        self.act("bias")
        S, self.ek, self.booked, self.s = self.S, None, 0.0, q.r.init_step
        self.frames, self.records, self.pulls, self.since, self.memo = [], [], ([], []), [[], []], None        # since: values and forces of the pulling, step by step since the last line in its file
        self.second, self.heard = False, {}                                                                 # second: it has gone back; heard: the bias of the steps that it may have to make again
        if cpt is None:
            x, v, L = S["x"].astype(float), np.where(q.has[:, None], S["v"], 0.0).astype(float), np.asarray(S["box"], float)
            if not q.r.continuation:
                x, v = q.prepare(x, v, L)
            self.L, self.v = L.astype(f32), v.astype(f32)
            self.x = self.placed(x.astype(f32), self.L)
        else:
            self.resume(cpt)
        self.first, self.before, self.begin = (self.x.astype(float), self.L.astype(float)), None, self.s

    def resume(self, cpt):
        q = self.q
        self.x, self.v, self.L, self.s, self.booked = cpt["x"], cpt["v"], cpt["L"], cpt["s"], cpt["booked"]
        self.ek, q.bv, q.pprev, q.ratio = (None if cpt[k] is None else cpt[k].astype(float) for k in ("ek", "bv", "pprev", "ratio"))
        for p, a in zip(q.extras, cpt["pull"]):
            p.seen = a
        self.since = copy.deepcopy(cpt.get("since", [[], []]))

    def go_back(self, cpt):
        """In the step that is due a list is full: the engine makes the steps since its last search (cpt: the state there) once more, with the lists of the new plan (judge.Plans). Frames that stand in the file stay
        as they are, the energies are collected anew. PLUMED sees no step twice: its bias comes from the first time."""
        self.twice = set()                                                                                 # what a plant lets it do wrongly: "lines", "means"
        self.act("restart", cpt)
        since = self.since
        self.resume(cpt)
        self.second, self.records = True, [r for r in self.records if r["step"] < self.s]
        if "means" in self.twice:
            self.since = since
        if self.q.extras and "lines" not in self.twice:
            p = self.q.extras[0]
            for lines in self.pulls:
                lines[:] = [k for k in lines if k[0] < p.t0 + (self.s - 0.5) * self.q.dt]

    def act(self, stage, *more):
        if self.plant is not None and self.plant.stage == stage:
            mine, self.rng = self.rng, self.dice
            try:
                return self.plant.do(self, *more)
            finally:
                self.rng = mine

    def own_input(self):
        """Run parameters that may be changed without the judge knowing."""
        self.S["tpr"] = t = copy.copy(self.S["tpr"])
        t.ir = copy.copy(t.ir)
        return t.ir

    def placed(self, x, L):
        st = self.S["sites"]
        return st.place(x.astype(float), L.astype(float)).astype(f32) if st.any else x

    def into_box(self):
        """All beads into the box, as V79 does it at a search step before PLUMED sees them: in single precision through the fraction of the edge, which rounds the beads that move once more. Where a
        part ends, the state is read out in another way (go), so that some beads have other last digits there than PLUMED has seen (on a V100 22 of 3,506 beads, by 1e-6 nm at most)."""
        x, H = self.x.copy(), rows(self.L).astype(f32)
        for k in (2, 1, 0):
            f = x[:, k] / H[k, k]
            n = np.floor(f)
            m = n != 0
            x[m, k] = (f[m] - n[m]) * H[k, k]
            for j in range(k):
                x[m, j] -= n[m] * H[k, j]
        self.x = x

    def step(self):
        if self.q.plumed is not None and self.s > self.begin and self.s % SEARCH == 0:
            self.into_box()
        q, s, x, v, L = self.q, self.s, self.x.astype(float), self.v.astype(float), self.L.astype(float)
        moved = x + self.rng.uniform(-0.5, 0.5, x.shape) * float(np.spacing(f32(max(np.max(L), np.abs(x).max()))))          # rounding of the positions inside of the kernels
        bias, q.plumed = q.plumed, None
        r = q.forces(s, moved, L)
        lists = judge.plans(self.lists)
        plan = lists.now(s) if self.second else lists.written(s)                                             # they only differ in steps that are made twice
        if plan[1] is not None:
            old = [[], []]
            for k, due in enumerate(lists.due(s, plan)):
                if self.made[k] is None or due:
                    self.made[k] = r["x"], L
                else:
                    old[k] = [self.made[k]]
            if plan[1].outer and (s == self.begin or s % plan[1].search == 0):
                self.found, now = [(r["x"], L)], True                                                     # V78's loop: the list from which the others are cut
            else:
                now = False
            gone, _ = fo.old_pairs(self.S, r["x"], L, self.P, plan[1], *old, [] if now or not plan[1].outer else self.found)
            if len(gone):
                fo.without(self.S, r, L, gone)
        self.act("force", s, x, L, r)
        q.plumed = bias
        if bias is not None:
            if s in self.heard:
                bias.last = self.heard[s]
            bias.finish(s, x, L, r, lambda: fo.gromacs_terms(r["E"])["Potential"])
            if s < lists.again():
                self.heard[s] = bias.last
        self.o = o = q.advance(s, x, v, L, self.ek, r)
        self.booked += o["work"] - o["heat"]
        rec = judge.energy_terms(q, o, r, L)
        rec["Conserved En."] = rec["Total Energy"] + o["box_energy"] + self.booked
        rec.update(step=s, t=q.r.init_t + s * q.dt)
        self.act("record", s, rec)
        self.records.append(rec)
        if not self.frames or s > self.frames[-1]["step"]:
            self.frames.append({"step": s, "t": q.r.init_t + s * q.dt, "box": self.L.copy(), "x": self.x.copy(), "v": self.v.copy(), "f": (r["near"] + r["mesh"]).astype(f32)})
        if q.extras:
            p = q.extras[0]
            for k, now in ((0, p.columns), (1, p.scalars)):
                self.since[k].append(list(now))
                nst, mean = ((p.p.nstxout, p.p.xout_average), (p.p.nstfout, p.p.fout_average))[k]
                if nst and s % nst == 0:
                    self.act("line", k)
                    self.pulls[k].append((p.t0 + s * q.dt, *(np.mean(self.since[k], axis=0) if mean else now)))
                    self.since[k] = []
        L1 = np.asarray(o["L"]).astype(f32)
        o.update(L=L1, v=o["v"].astype(f32), x=self.placed(o["x"].astype(f32), L1))
        if self.S["sites"].any:
            o["v"] = self.S["sites"].speeds(o["x"].astype(float), o["v"].astype(float), L1.astype(float)).astype(f32)
        self.act("after", s, x, v, L, o)
        self.before = (x, L, r)
        self.x, self.v, self.L, self.ek, self.s = o["x"].astype(f32), o["v"].astype(f32), o["L"].astype(f32), o["ek"], s + 1

    def checkpoint(self):
        q, r = self.q, lambda a: None if a is None else np.asarray(a).astype(f32)
        return {"x": self.x, "v": self.v, "L": self.L, "s": self.s, "booked": self.booked, "ek": r(self.ek), "bv": r(q.bv), "pprev": r(q.pprev), "ratio": q.ratio,
                "pull": [copy.deepcopy(p.seen) for p in q.extras], "since": copy.deepcopy(self.since)}

    def go(self, steps):
        """Steps from the current one to the one that many later, that one included, as mdrun does, or to the first one after PLUMED has asked for the end. Returns the checkpoint of the last one.
        With PLUMED the last frame and the checkpoint have all beads in the box, as with V79, though PLUMED has seen them where they were."""
        for _ in range(steps + 1):
            end = self.q.plumed is not None and self.q.plumed.stop and not self.deaf
            cpt = self.checkpoint()
            self.step()
            if end or (self.hasty and self.q.plumed.stop):
                break
        if self.q.plumed is not None:
            self.q.plumed.close()
            x, L = cpt["x"].astype(float), rows(cpt["L"].astype(float))
            for k in (2, 1, 0):
                x -= np.floor(x[:, k : k + 1] / L[k, k]) * L[k]
            cpt["x"] = self.frames[-1]["x"] = x.astype(f32)
        self.act("restart", cpt)
        return cpt

    def write(self, out):
        """out.trr with every step, out.edr with those that the input asks for and the last one, and for pulling out_pullx.xvg and out_pullf.xvg."""
        files.write_trr(f"{out}.trr", self.frames)
        n = self.q.r.out.get("nstenergy", 0)
        due = [r for r in self.records if r is self.records[-1] or (n > 0 and r["step"] % n == 0)]
        files.write_edr(f"{out}.edr", [k for k in due[0] if k not in ("step", "t")], [{k: v if k in ("step", "t") else float(f32(v)) for k, v in r.items()} for r in due])
        for lines, name in zip(self.pulls, ("pullx", "pullf")) if self.q.extras else ():
            files.write_xvg(f"{out}_{name}.xvg", [str(i) for i in range(1, len(lines[0]) if lines else 1)], lines)


def write_cpt(path, step, state, centres=None):
    """A checkpoint of GROMACS, version 23, with the box, the positions and velocities of a frame, or with everything that Engine.checkpoint() gives: box velocity, stored pressure and the kinetic energies of the groups,
    too. centres: those of the pull groups one step earlier. files.read_state has to find its way in it."""
    i, text = lambda *a: struct.pack(f">{len(a)}i", *a), lambda t: struct.pack(">i", len(t) + 1) + t.encode().ljust((len(t) + 4) // 4 * 4, b"\0")
    have, heat = {1: (1, rows(state["box"] if "box" in state else state["L"])), 7: (1, state["x"]), 8: (1, state["v"]), **({28: (2, centres)} if centres is not None else {})}, state.get("ek")
    have.update({k: (1, state[w]) for k, w in ((3, "bv"), (4, "pprev")) if state.get(w) is not None})
    head = i(171817) + b"".join(map(text, ("made", "by", "a", "test", "of", "the judge"))) + i(23, 0) + text("no computer") + i(len(state["x"]), 1, 0, 0, 0, 0, 1) + struct.pack(">qd", step, 0.02 * step)
    body = b"".join(i(np.size(a), kind) + np.asarray(a).astype({1: ">f4", 2: ">f8"}[kind]).tobytes() for _, (kind, a) in sorted(have.items()))
    if heat is not None:                                                                    # the number of the groups, and once more in front of their tensors
        body += i(1, 0, len(heat), len(heat), np.size(heat), 1) + np.asarray(heat).astype(">f4").tobytes()
    with open(path, "wb") as f:
        f.write(head + i(*[0] * 5, sum(1 << k for k in have), 3 * (heat is not None), *[0] * 7) + body + i(171819))


def pair_force(S, P, i, j, x, L):
    """Force of the pairs i, j within the cutoff on j."""
    from .bonded import near
    d = near(x[j] - x[i], L)
    r = np.sqrt((d * d).sum(-1))
    qq = P["fel"] * S["charge"][i] * S["charge"][j]
    if P["kind"] == "ewald":
        b = P["beta"]
        g = qq * (np.vectorize(fo.math.erfc)(b * r) / r + 2 * b / np.sqrt(np.pi) * np.exp(-(b * r) ** 2)) / r ** 2
    else:
        g = qq * (1.0 / r ** 3 - 2.0 * P["krf"])
    c6, c12 = S["c6"][S["type"][i], S["type"][j]], S["c12"][S["type"][i], S["type"][j]]
    (A6, B6, _), (A12, B12, _), t = P["d6"], P["d12"], np.maximum(r - P["rsw"], 0.0)
    g = g + (c12 * (12 / r ** 13 + A12 * t ** 2 + B12 * t ** 3) - c6 * (6 / r ** 7 + A6 * t ** 2 + B6 * t ** 3)) / r
    return g[..., None] * d


def pairs_between(S, x, L, lo, hi):
    """Pairs of beads that aren't excluded, at distances between lo and hi."""
    from scipy.spatial import cKDTree

    from .bonded import near
    if np.ndim(L) == 1:
        y = np.mod(x, L)
        y[y >= L] = 0.0
        pr = cKDTree(y, boxsize=L).query_pairs(hi, output_type="ndarray")
    else:                                                                              # the beads of the block, and one of every two opposite images of them
        y = x.copy()
        for k in (2, 1, 0):
            y -= np.floor(y[:, k : k + 1] / L[k, k]) * L[k]
        home = cKDTree(y)
        found = [home.query_pairs(hi, output_type="ndarray")]
        for k in ((a, b, c) for a in range(-2, 3) for b in range(-1, 2) for c in range(2) if (c, b, a) > (0, 0, 0)):
            z = y + np.array(k) @ L
            close = np.flatnonzero(((z > -hi) & (z < np.diag(L) + hi)).all(1))
            if len(close):
                m = home.sparse_distance_matrix(cKDTree(z[close]), hi, output_type="coo_matrix")
                found.append(np.c_[m.row, close[m.col]])
        pr = np.concatenate(found)
    r = np.linalg.norm(near(x[pr[:, 0]] - x[pr[:, 1]], L), axis=1)
    pr = np.sort(pr[r > lo], axis=1)
    e, n = np.sort(S["excl"], axis=1), S["n"]
    return pr[~np.isin(pr[:, 0].astype(np.int64) * n + pr[:, 1], e[:, 0].astype(np.int64) * n + e[:, 1])]
