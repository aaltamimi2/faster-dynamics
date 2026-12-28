#!/usr/bin/env python3
"""Does the judge pass a perfect engine, and does it find every planted error?

    BEAD_PLUMED=.../libplumed.so python3 -B selftest.py FOLDER [perfect|plants] [PART/PARTS] [NAME ...] [--json FILE] [--seed N]        FOLDER as systems.py wrote it (with run.tpr)

perfect: a perfect engine in single precision on every system, also stopped and started again; must PASS. plants: plants.py; each run must FAIL. Both also with a run that has to stop (suite.STOPS) and with
the plan in a real checkpoint (files.read_plan), and diagnose.py has to name the step and the bead of a wrong force.
Takes about 10 s for each run; PART/PARTS (1/2, 2/2) splits the work. NAME: only systems, or planted errors with this text in their name. --json: planted errors for the release gate.
--seed: other random numbers for the rounding in every engine. With several of them, perfect shows how often a right run fails by chance (straight: 1 of 40 until 26 December 2026)."""
import contextlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import fake, files, follow, forces as fo, judge, plumed as pl, tpr  # noqa: E402
from beadjudge.bonded import PhysicsError, near, rows  # noqa: E402
from beadjudge.fake import SEARCH, pair_force, pairs_between, write_cpt  # noqa: E402
from plants import ALLOWED, PLANTS, Plant, _bias, _pull, bias_not_on_sites  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import suite  # noqa: E402

BIG = 5000                                                         # beads; larger systems get two steps
NO_ANSWER = dict.fromkeys(("not_whole", "ten_beads"), "degrees of freedom: below three")          # systems that GROMACS refuses, and what the judge has to say about them
BACK, FULL = 8, 22
QUIET = 20                                                         # steps without output
STIFF = 1e-7                                                       # nm: about what the rounding of the positions does to the first number of bias_stiff, the radius of a rigid ring (measured: 3e-7 to 6e-7 with what two runs are apart after 20 steps)


def idle(e, d, plant):
    """Has a variant that a program may choose changed nothing at all in the run of the engine e? Then its verdict says nothing. d: the folder, or what the variant had to change before and after."""
    if isinstance(d, tuple):
        return d[0] == d[1]
    twin = Engine(judge.System(d), None, 1, lists=e.lists)
    twin.go(len(e.frames) - 1)
    return all(np.array_equal(a[k], b[k]) for a, b in zip(e.frames, twin.frames) for k in ("x", "v", "f", "box")) and all(np.array_equal(a.get(k, 0), b[k]) for a, b in zip(e.records, twin.records) for k in b)


NOTHING = judge.Check("the variant", "it changes nothing in this run", judge.yes(False))


OTHER = [0]                                                       # --seed


def Engine(sys_, plant=None, seed=1, *more, **named):
    return fake.Engine(sys_, plant, seed + 1000 * OTHER[0], *more, **named)


def trial(d, tag, plant=None, steps=12, stop=0, seed=1):
    """Runs the engine on the system in d and judges it. stop: ends there and starts again; -1: judged from frames 20 steps apart, each by itself and one from the other.
    -11: stops after step 11 and starts again, and only the second part is judged: its first step couples the temperature right after one that moved the box, and no frame tells what the thermostat has seen.
    The judge's PLUMED starts from the files as they were at the stop, as in suite.one_run.
    -2, -3: like 0 and -1, but the engine has pair lists that end 0.1 nm behind the cutoff and are made every ten steps, and says so. More than 384 charges have lists of their own then, made every 20 steps.
    -12: like -2, but it stops after step 11, and the second part has a plan of its own: lists that end 0.08 nm behind the cutoff and are made every seven steps. V79 plans anew if the second part has another run input.
    -22, -23: like -2 and -3, but the engine makes such a plan on the way, in step 13, and says so. With -23 its lists are new every five steps, because on a card each step that writes a frame has new ones.
    -24: like -22, but the reason for the new plan is a full list in step FULL: the engine goes back to step BACK, and the frames between them, which are in the file already, stay as they are."""
    source = Path(d) / "run.tpr"
    if plant and plant.every:
        source = Path(d) / f"trial_{tag}.tpr"
        try:
            judge.tpr.edit(Path(d) / "run.tpr", source, {"nstenergy": plant.every, "nstcalcenergy": plant.every, "nstlog": 0})
            return run(Path(d), source, tag, plant, steps, stop, seed)
        finally:
            source.unlink(missing_ok=True)
    return run(Path(d), source, tag, plant, steps, stop, seed)


def run(d, source, tag, plant, steps, stop, seed):
    lists, later, alone, anew, twice, stop = None, None, stop == -11, {-22: 7, -23: 5, -24: 7}.get(stop), stop == -24, abs(stop) if stop == -11 else -2 if stop == -24 else stop + 20 if stop < -20 else stop
    if stop < -1:
        s, other, stop = judge.System(source), stop == -12, 11 if stop == -12 else stop + 2
        own = (s.P["rq"] + 0.1, 20, s.P["rq"], s.P["beta"]) if len(s.S["charged"]) > 384 else None
        lists = judge.Lists(max(s.P["rc"], s.P["rq"] if s.P["kind"] == "field" and not own else 0.0) + 0.1, 10, own)
        later = lists._replace(radius=lists.radius - 0.02, every=7) if other else None
        if anew:
            lists = judge.Plans(lists, SEARCH, [(BACK if twice else 13, lists._replace(radius=lists.radius - 0.02, every=anew, charges=own and (own[0] - 0.02, 2 * anew, *own[2:])), SEARCH, (0, 0), *[FULL] * twice)])
    demand = lambda s: s.axis.__setitem__(slice(None), [plant.way]) if plant and plant.way else None         # the way that this run has to go with its dihedrals
    if stop == -1:
        s = judge.System(source)
        demand(s)
        e = Engine(s, plant, seed, lists=lists)
        e.go(40)
        far = [follow.Stretch(s, a, b["step"], lists).check(b) for a, b in zip(e.frames[:-20:20], e.frames[20::20])]
        axis, s, book = s.axis, judge.System(source), {k["step"]: k for k in e.records}
        s.axis, s.step.shares = axis, lambda k: e.shares            # one run: what the stretches have shown holds for its frames, too
        far += [NOTHING] if plant in ALLOWED and idle(e, source, plant) else []
        return judge.Result(Path(d).name, "two stretches of 20 steps", far + judge.verdict(s, [judge.frame(s, f, energies=book[f["step"]]) for f in e.frames[::20]]))
    d, source, biased = d.resolve(), source.resolve(), (d / "plumed.dat").exists()
    work = d / f"trial_{tag}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    folders = {}
    for k in ("engine", "judge") if biased else ():
        folders[k] = d / f"trial_{tag}_{k}"                         # PLUMED's script looks for its files one folder up
        shutil.rmtree(folders[k], ignore_errors=True)
        shutil.copytree(d / "plumed_start", folders[k])
    changed = None                                                 # for variants of PLUMED's files: what stood there before and what stands there now
    try:
        s = judge.System(source)
        script = d / "plumed.dat"
        if biased and plant and plant.stage == "script":            # the engine's PLUMED gets a script of its own
            script = folders["engine"] / "engine.dat"
            changed = (d / "plumed.dat").read_text(), plant.do((d / "plumed.dat").read_text())
            script.write_text(changed[1])
        make = (lambda S, again: pl.Plumed(S, script, folders["engine"], restart=again, real=4)) if biased else None
        e = Engine(s, plant, seed, make, lists=lists)
        if twice:
            for _ in range(BACK):
                e.step()
            keep = e.checkpoint()
            for _ in range(BACK, FULL):
                e.step()
            e.go_back(keep)
        cpt = e.go(stop or steps - BACK * twice)
        e.write(work / "a")
        if alone and biased:
            shutil.rmtree(folders["judge"])
            shutil.copytree(folders["engine"], folders["judge"], ignore=shutil.ignore_patterns("engine.dat"))
        parts = [work / "a"]
        if stop:
            e = Engine(s, plant if plant and plant.stage != "restart" else None, seed + 1, make, cpt, later)
            for undo in cpt.get("undo", ()):                        # what a restart has read wrongly stands rightly in its file
                undo()
            e.go(steps)
            e.write(work / "b")
            parts.append(work / "b")
        lists = [lists, later] if later else e.says or (judge.Plans(lists, shares=e.shares) if any(e.shares) else lists)
        parts = parts[1:] if alone else parts
        s = judge.System(source, plumed=(lambda S: pl.Plumed(S, d / "plumed.dat", folders["judge"], restart=alone, shadow=judge.energy_limit(S["tpr"].ir), program=folders["engine"])) if biased else None)
        demand(s)
        extra = [] if alone else [judge.start(s, next(files.read_trr(f"{parts[0]}.trr")))]
        try:
            recs = list(judge.steps(s, [f"{p}.trr" for p in parts], [f"{p}.edr" for p in parts], lists=lists, search=SEARCH))
        except judge.JudgeError as err:
            return judge.Result(d.name, "", [judge.Check("files", str(err), judge.yes(False))])
        extra.append(judge.length(s, recs, steps if alone else steps + stop))
        if twice:
            extra += suite.done_again(s, source, [f"{p}.trr" for p in parts], [judge.plans(lists)], recs)
        if biased:
            if plant and plant.stage in ("files", "card"):          # what PLUMED has written with other numbers from the engine; card: the engine says that it adds up on the card
                look = lambda: [p.read_bytes() for p in sorted(folders["engine"].iterdir()) if p.is_file()]
                before = look()
                plant.do(folders["engine"])
                changed = before, look()
            extra += judge.plumed_files(folders["judge"], folders["engine"], s.ends, card=pl.CARD if plant and plant.stage == "card" else 0.0)
        if recs[0].get("pull"):
            extra += judge.pull_files(recs, *([p.with_name(f"{p.name}_{k}.xvg") for p in parts] for k in ("pullx", "pullf")), s.t.ir.pull, s.t.box, s.t.ir.init_step)
        if plant in ALLOWED and idle(e, changed or source, plant):
            extra.append(NOTHING)
        return judge.report(s, recs, d.name, extra=extra)
    finally:
        for k in (work, *folders.values()):
            shutil.rmtree(k)
        shutil.rmtree(d / f"trial_{tag}_judge_shadow", ignore_errors=True)


def said(a, b):
    def do(d):
        text = (d / "out.txt").read_text()
        assert re.search(a, text), a
        (d / "out.txt").write_text(re.sub(a, b, text))
    return do


def left(**to):
    """Another last state in run_stop.trr."""
    def do(d):
        end = list(files.read_trr(d / "run_stop.trr"))
        end[0].update({k: f(end[0][k]) for k, f in to.items()})
        files.write_trr(d / "run_stop.trr", end)
    return do


STOPPED = (                                                        # what is wrong with a run that has to stop, how, and its exit code
    ("it ends with exit code 0", None, 0), ("it crashes", None, 139), ("it doesn't write its last good state", lambda d: (d / "run_stop.trr").unlink(), 1),
    ("it leaves no frames", lambda d: (d / "run.trr").unlink(), 1), ("it stops 30 steps too early", said(r"in step (\d+)", lambda m: f"in step {int(m[1]) - 30}"), 1),
    ("it stops 30 steps too late", said(r"in step (\d+)", lambda m: f"in step {int(m[1]) + 30}"), 1), ("it gives another reason", said("pull groups are", "a constraint is"), 1), ("it gives no reason", said("go on:", "go home:"), 1),
    ("it sets another flag", said("=0x4", "=0x200"), 1), ("it sets one flag more", said("=0x4", "=0x204"), 1), ("its last state is 40 steps older than it says", left(step=lambda k: k - 40), 1),
    ("its last state isn't finite", left(v=lambda v: np.where(np.arange(len(v))[:, None] == 5, np.float32(np.nan), v)), 1), ("its last state has no velocities", left(v=lambda v: 0 * v), 1),
    ("a force in its files is wrong by 1 kJ/(mol nm)", lambda d: files.write_trr(d / "run.trr", [dict(f, f=f["f"] + np.float32(1) * (np.arange(len(f["f"])) == 7)[:, None]) for f in files.read_trr(d / "run.trr")]), 1))


def energies_of(do):
    """Other records in run.edr."""
    def change(d):
        r = do([dict(k) for k in files.read_edr(d / "run.edr")])
        files.write_edr(d / "run.edr", [k for k in r[0] if k not in ("step", "t")], r)
    return change


UNFORESEEN = (                                                     # what else is wrong with a long run that stops although its input could have been simulated to the end
    ("a frame is missing", lambda d: files.write_trr(d / "run.trr", [f for i, f in enumerate(files.read_trr(d / "run.trr")) if i != 1]), 1),
    ("its last two frames are missing", lambda d: files.write_trr(d / "run.trr", list(files.read_trr(d / "run.trr"))[:-2]), 1),
    ("the energies of a frame are missing", energies_of(lambda r: r[:1] + r[2:]), 1), ("there are no energies", lambda d: (d / "run.edr").unlink(), 1),
    ("an energy is wrong by 5 kJ/mol", energies_of(lambda r: r[:1] + [dict(r[1], Potential=r[1]["Potential"] + 5.0)] + r[2:]), 1))


def unforeseen(d, perfect, plants):
    """As stops, for an input that isn't in suite.STOPS: a pulled system that is too far apart on one card only (suite.ends_early). Then a frame or an energy may not be missing until then, either."""
    for what, fits, r in stops(d, perfect, plants, "unforeseen", UNFORESEEN):
        if not what.startswith("cut: "):
            yield what, fits, r


def shake_begins(d, perfect, plants):
    """The first frame of a run whose constraints GROMACS's own SHAKE has made: as good as shake-tol. All later frames are LINCS's work and have to be as good as that. Frames 0 and 20, each by itself."""
    s = judge.System(d / "run.tpr")
    e, tol = Engine(s, None, 1), s.step.shake.tol
    e.go(24)
    book, l = {k["step"]: k for k in e.records}, s.step.lincs

    def off(k, by):
        """Frame k with one constraint longer by this share, of a molecule that has no other one if there is any."""
        f, x = e.frames[k], e.frames[k]["x"].astype(float)
        n = np.bincount(np.concatenate([l.i, l.j]), minlength=len(x))
        c = int(np.argmin(n[l.i] + n[l.j]))
        r = near(x[l.i[c]] - x[l.j[c]], np.asarray(f["box"], float))
        x[l.i[c]] += r / np.linalg.norm(r) * (l.d[c] * (1 + by) - np.linalg.norm(r))
        return dict(f, x=x.astype(np.float32))

    def loose(k):
        """Frame k with all lengths off by up to shake-tol, as SHAKE would leave them: no single one, but their rms is what the check of the later frames looks at."""
        f, x, rng = e.frames[k], e.frames[k]["x"].astype(float), np.random.default_rng(5)
        r = near(x[l.i] - x[l.j], np.asarray(f["box"], float))
        np.add.at(x, l.i, r * rng.uniform(-tol, tol, len(r))[:, None])
        return dict(f, x=x.astype(np.float32))
    for what, fits, a, b in [("a perfect engine", True, e.frames[0], e.frames[20]), ("a length of the first frame that is off by 0.8 of shake-tol", True, off(0, 0.8 * tol), e.frames[20])] * perfect + [
            ("a length of the first frame that is off by twice shake-tol", False, off(0, 2 * tol), e.frames[20]), ("the same, too short", False, off(0, -2 * tol), e.frames[20]),
            ("a later frame whose lengths are only as good as shake-tol", False, e.frames[0], loose(20)), ("a length of the first frame that is off by 1 %", False, off(0, 0.01), e.frames[20])] * plants:
        # only the lengths: what such a shift does to forces and energies is found by other checks, which would hide whether these ones work
        t = judge.System(d / "run.tpr")
        r = judge.verdict(t, [judge.frame(t, f, energies=book[f["step"]]) for f in (a, b)])
        yield what, fits, suite.Result(f"{d.name} later", "", [c for c in r if c.name.startswith("constraints")])


def stops(d, perfect, plants, called=None, wrong=()):
    """A run that can't come to its end: the engine pulls two molecules apart until they are too far apart, and writes what V79 writes then, with the last state 1 to 99 steps before the stop.
    Then the same with the state of the very step that can't be made, and with one that is three steps later. Yields (what, has to pass?, result) for these and for copies with an error."""
    name, work = called or d.name, d / f"trial_stop_{called or ''}{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        for k in ("kit/cases", "good", "bad"):
            (work / k / name).mkdir(parents=True)
        judge.tpr.edit(d / "run.tpr", work / "kit/cases" / name / "later.tpr", {"nstxout": 100})
        e = Engine(judge.System(d / "run.tpr"))
        e.step()
        while max(e.q.extras[0].reach) <= 1 and e.s < 1000:
            e.step()
        last, good = e.s - 1, work / "good" / name / "later"
        good.mkdir()
        files.write_trr(good / "run.trr", e.frames[:last:100])
        files.write_edr(good / "run.edr", [k for k in e.records[0] if k not in ("step", "t")], [{k: v if k in ("step", "t") else float(np.float32(v)) for k, v in e.records[s].items()} for s in range(0, last, 100)])
        early = max(k for k in range(0, last, 10) if last - k > 80 and max(np.ravel(suite.reach_of(d / "run.tpr", e.frames[k]))) < 0.98)          # a state that is good for many more steps
        files.write_trr(good / "run_stop.trr", [e.frames[last // 100 * 100]])
        (good / "out.txt").write_text(f"GMX5X_V79 STOP step={last // 100 * 100} failure_flags=0x4\nFatal error:\nThe run can't go on: a virtual site has no defined position, {follow.PULL}, or a FENE bond is\n"
                                      f"longer than it can be in step {last} (after step {last // 100 * 100})\n")
        for _ in range(3):
            e.step()

        def at(k):
            def do(d):
                files.write_trr(d / "run_stop.trr", [e.frames[k]])
                (d / "out.txt").write_text((good / "out.txt").read_text().replace(f"STOP step={last // 100 * 100} ", f"STOP step={k} ").replace(f"in step {last} (after step {last // 100 * 100})", f"in step {k} (after step {k})"))
            return do
        for what, fits, do, code in ([("a perfect engine", True, None, 1), ("a perfect engine, in the first step after its last state", True, at(last), 1)] if perfect else []) + \
                ([(w, False, do, code) for w, do, code in (*STOPPED, *wrong, ("it stops 3 steps too late, and its last state is the one of that step", at(last + 3), 1),
                                                   ("it stops though the pull groups are near enough", at(early), 1))] if plants else []):
            shutil.rmtree(work / "bad" / name / "later", ignore_errors=True)
            shutil.copytree(good, work / "bad" / name / "later")
            if do:
                do(work / "bad" / name / "later")
            if called and fits and not suite.ends_early(work / "bad" / name, "later", [code]):
                yield what, fits, suite.Result(f"{name} later", "", [suite.Check("a stop that can be judged", "no", suite.yes(False))])
                continue
            yield what, fits, suite.stopped(name, work / "kit", work / "bad" / name, "later", [code])
        # the same in the mode cut: the run that went through and the one that was killed on the way both end there (suite.both_stopped)
        shutil.copyfile(d / "run.tpr", work / "kit/cases" / name / "cut.tpr")
        cut, blocks = work / "bad" / name / "cut", [(s, {"Potential": e.records[s]["Potential"]}) for s in range(0, last, 100)]

        def leave(k, s, why=follow.PULL, more=0.0):
            k.mkdir(parents=True, exist_ok=True)
            files.write_trr(k / "run_stop.trr", [{**e.frames[s], "x": e.frames[s]["x"] + np.float32(more)}])
            (k / "out.txt").write_text(f"GMX5X_V79 STOP step={s} failure_flags=0x4\nThe run can't go on: {why} in step {{}} (after step {s})\n")
        for what, fits, do in [("both runs end where they have to", True, {})] * perfect + [
                ("the one that was killed goes on for three more steps", False, {"step": 3}), ("the one that was killed leaves another last state", False, {"more": 1e-6}), ("only the one that was killed stops", False, {"alone": True}),
                ("both stop 150 steps too early", False, {"early": 150}), ("both go on for 3 steps too many", False, {"early": -3}), ("both give another reason", False, {"why": "a constraint can't be held"}),
                ("a block of energies is missing in the log", False, {"block": 1}), ("their logs end with averages, as after a whole run", False, {"end": True})] * plants:
            shutil.rmtree(cut, ignore_errors=True)
            stop, good_ = last - do.get("early", 0), min(last - do.get("early", 0), last // 100 * 100)
            good_ = good_ if do.get("early", 0) >= 0 else stop
            for k, late_, more in ((cut / "through", 0, 0.0), (cut, do.get("step", 0), do.get("more", 0.0))):
                leave(k, good_, do.get("why", follow.PULL), more)
                (k / "out.txt").write_text((k / "out.txt").read_text().format(stop + late_))
            if do.get("alone"):
                (cut / "through/out.txt").write_text("GMX5X_SUMMARY steps=5001 failure_flags=0x0\n")
            first = [k for k in blocks if k[0] <= good_] + [(good_ + 1, 3, {})] * do.get("end", False)
            ends = [suite.gave_up(k) for k in (cut / "through", cut)]
            early = suite.ends_early(work / "bad" / name, "cut", [1, 0, 1])
            yield f"cut: {what}", fits, suite.Result(f"{name} cut", "", suite.both_stopped(name, work / "kit", work / "bad" / name, cut, ends, (first, first[do.get("block", 0) :])) if early and all(ends) else [suite.Check("ends early", "no", suite.yes(False))])
    finally:
        shutil.rmtree(work)


def own_files(name, frames, records, more, to):
    """What mdrun leaves behind if every kind of output has an interval of its own (suite.OWN): the last arguments of suite.own_intervals. more: words that an error changes, see WRONG."""
    o, at, X = {**suite.OWN, "prec": 10000, **more}, {f["step"]: f for f in frames}, {r["step"]: r for r in records}
    first, last, names = min(at), min(at) + o["nsteps"], [k for k in records[0] if k not in ("step", "t")]
    due = lambda key: [s for s in range(first, last + 1) if s % o[key] == 0]
    was = lambda key, s, a: a.get(s - o.get(key, 0), a[s])         # an error: the numbers of an earlier step
    want = {s: {k: (was(k, s, at)[k] if s in due(n) or s == o.get(f"{k} too") else None) for k, n in (("x", "nstxout"), ("v", "nstvout"), ("f", "nstfout"))} for s in at if s <= last}
    write = [{**at[s], **w, "t": at[s]["t"] - o.get("tinit", 0.0)} for s, w in want.items() if any(a is not None for a in w.values()) and s != o.get("no frame")]
    files.write_trr(to / "run.trr", write)
    beads = o["beads"]
    write = [{"step": s, "t": at[s]["t"], "box": was("box", s, at)["box"], "x": was("compressed", s, at)["x"][beads], "v": None, "f": None} for s in due("nstxout-compressed") if s != o.get("no compressed")]
    files.write_trr(to / "part.trr", write)
    subprocess.run([os.environ["GMX"], "-quiet", "trjconv", "-f", str(to / "part.trr"), "-o", str(to / "run.xtc"), "-ndec", str(len(str(o["prec"])) - 1)], check=True, capture_output=True)
    (to / "part.trr").unlink()

    def total(steps):
        T = {k: np.array([X[s][k] for s in steps]) for k in names}
        return {k: (v.sum(), ((v - (v[-1] if o.get("from the last") else v.mean())) ** 2).sum()) for k, v in T.items()}
    rows, sums, before = [], [], first - 1
    for s in sorted({*due("nstenergy"), last}):
        if s == o.get("no record"):
            continue
        rows.append({**was("record", s, X), "step": s, "t": X[s]["t"]})
        S = [k for k in range(before + 1, s + 1) if k % o["nstcalcenergy"] == 0 or k == o.get("sum too")]
        S = [k for k in S if k != o.get("not in the sums") and not (o.get("frames end sums") and any(k <= b < s for b in due("nstxout")))]
        sums.append((s, len(S) if len(S) > 1 else 0, s - before, total(S) if len(S) > 1 else None))
        before = s
    files.write_edr(to / "run.edr", names, rows, sums)
    if "cpt" in o:                                                 # the checkpoint of the last step
        write_cpt(to / "run.cpt", o["cpt"]["s"], o["cpt"])

    def block(r):
        shown = [k for k in names if k in ("Bond", "LJ (SR)", "Coulomb (SR)", "Potential", "Kinetic En.", "Total Energy", "Conserved En.", "Temperature", "Pressure")]
        rows = [shown[k : k + 5] for k in range(0, len(shown), 5)]
        return "   Energies (kJ/mol)\n" + "".join("".join(f"{'Pressure (bar)' if k == 'Pressure' else k:>15}" for k in w) + "\n" + "".join(f"{r[k]:15.5e}" for k in w) + "\n" for w in rows) + "\n"
    text = "GMX5X_PATH loop=universal pairs=table32\n" + "".join(f"\n           Step           Time\n{s:>15}{X[s]['t']:15.5f}\n\n{block(was('log', s, X))}" for s in sorted({first, *due("nstlog"), last}))
    S = due(o.get("averages", "nstcalcenergy"))
    (to / "run.log").write_text(f"{text}\n\tStatistics over {last - first + 1} steps using {len(S)} frames\n\n{block({k: v[0] / len(S) for k, v in total(S).items()})}")
    f, v = was("structure", last, at), was("structure v", last, at)["v"]
    (to / "run.gro").write_text(f"{name}\n{len(v):5d}\n" + "".join(f"{1:5d}{'A':<5}{'B':>5}{1:5d}{a[0]:8.3f}{a[1]:8.3f}{a[2]:8.3f}{b[0]:8.4f}{b[1]:8.4f}{b[2]:8.4f}\n" for a, b in zip(f["x"], v))
                                + "".join(f"{k:10.5f}" for k in f["box"]) + "\n")


# what is wrong with these files, and how. The run goes over step 2^31, S is its first step; its box changes at S + 1, + 9 and + 17, and the last step, S + 23, belongs to nstxout, nstvout and nstlog
WRONG = lambda S: (
    ("a frame holds the positions of the step before", {"x": 1}), ("a frame holds the velocities of the step before", {"v": 1}), ("a frame holds the forces of the step before", {"f": 1}),
    ("a frame is missing", {"no frame": S + 13}), ("a frame holds forces that nobody has asked for", {"f too": S + 13}), ("the times of the trajectory begin at 0 instead of tinit", {"tinit": 500.0}),
    ("velocities as often as positions", {"nstvout": 10}), ("a compressed frame holds the positions of the step before", {"compressed": 1}), ("a compressed frame is missing", {"no compressed": S + 6}),
    ("the compressed frames hold other beads", {"beads": slice(0, 50)}), ("the compressed frames hold all beads", {"beads": slice(None)}), ("the compressed frames are ten times as coarse as asked for", {"prec": 1000}),
    ("the compressed frames have the box of three steps before", {"box": 3}), ("a record holds the energies of the step before", {"record": 1}), ("a record is missing", {"no record": S + 5}),
    ("the sums hold every step", {"nstcalcenergy": 1}), ("the sums leave one step out", {"not in the sums": S + 9}), ("the sums begin anew after a frame of the trajectory", {"frames end sums": True}),
    ("the sums hold the last step, too", {"sum too": S + 23}), ("the deviations are those from the last value", {"from the last": True}), ("a block in the log holds the energies of the step before", {"log": 1}),
    ("the averages in the log hold only the steps of its blocks", {"averages": "nstlog"}), ("the last structure is the one of the step before", {"structure": 1}),
    ("the last structure has the velocities of the step before", {"structure v": 1}))


def own(d, perfect, plants):
    """The files of a run in which every kind of output has an interval of its own, as a perfect engine writes them, and with errors in them. The run beside it rounds differently. Yields as stops does."""
    name, work = d.name, d / f"trial_own_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        for k in ("kit/cases", "out"):
            (work / k / name).mkdir(parents=True)
        every = {"nstxout": 1, "nstvout": 1, "nstfout": 1, "nstxout-compressed": 0, "nsteps": 24, "nstenergy": 1, "nstcalcenergy": 1, "tinit": 500.0}
        judge.tpr.edit(d / "run.tpr", work / "kit/cases" / name / "energies.tpr", every)
        t = judge.tpr.edit(d / "run.tpr", work / "kit/cases" / name / "files.tpr", {**suite.OWN, "tinit": 500.0})
        run = [Engine(judge.System(work / "kit/cases" / name / "energies.tpr"), None, seed) for seed in (1, 2)]
        for e in run:
            e.go(25)
        (work / "out" / name / "energies").mkdir()
        run[0].write(work / "out" / name / "energies/run")
        (work / "out" / name / "energies/run.log").write_text("GMX5X_PATH loop=universal pairs=table32\n")
        for what, more in [("a perfect engine", {})] * perfect + list(WRONG(t.ir.init_step)) * plants:
            to = work / "out" / name / "files"
            shutil.rmtree(to, ignore_errors=True)
            to.mkdir()
            own_files(name, run[1].frames, run[1].records, {"beads": np.flatnonzero(t.group["xtc"] == 0), **more}, to)
            yield what, not more, suite.own_intervals(name, work / "kit", work / "out" / name)
    finally:
        shutil.rmtree(work)


def as_told(d, perfect, plants):
    """LINCS as fine as the line GMX5X_PATH says (lincs=ORDER/ITERATIONS, since version 79.2). The judge calculates with these numbers, so it also has to look whether they are fine enough. Yields as stops does."""
    name, work = d.name, d / f"trial_told_{perfect:d}{plants:d}"
    case, out = work / "kit/cases" / name, work / "out" / name
    shutil.rmtree(work, ignore_errors=True)
    try:
        case.mkdir(parents=True)
        judge.tpr.edit(d / "run.tpr", case / "energies.tpr", {"nstxout": 1, "nstvout": 1, "nstfout": 1, "nsteps": 8, "nstenergy": 1, "nstcalcenergy": 1})
        (case / "half").write_text("0\n")
        q = judge.System(case / "energies.tpr").step
        asked, least, more = (q.r.lincs_order, q.r.lincs_iter), q.least, (q.least[0] + 4, q.least[1] + 1)
        seen = q.lincs is not None                                 # rigid triangles are compared with the exact solution, whatever the line says

        def judged(does, says):
            shutil.rmtree(out, ignore_errors=True)
            (out / "energies").mkdir(parents=True)
            e = Engine(judge.System(case / "energies.tpr", order=does[0], iterations=does[1]))
            e.go(8)
            e.write(out / "energies/run")
            said = f" lincs={says[0]}/{says[1]}" if says else ""
            (out / "energies/run.log").write_text(f"GMX5X_PATH loop=universal pairs=all chargebricks=none ewald=none update=some constraints{said} epoch=100\nGMX5X_PATH_END loop=universal flags=0x0 searches=1 new_plans=0 new_boxes=0 fallbacks=0 card_faults=0 constraint_warnings=0\n")
            return suite.one_run(name, work / "kit", out, "energies")
        word = lambda k: f"{k[0]}/{k[1]}"
        if perfect:
            yield f"{word(least)}, as it has to be, and the program says so", True, judged(least, least)
            yield f"{word(more)}, finer than it has to be, and the program says so", True, judged(more, more)
        if plants:
            if least != asked:
                yield f"{word(asked)} from the input, though {word(least)} is needed, and the program says so", False, judged(asked, asked)
            if seen and least != asked:
                yield f"{word(asked)}, but the program says {word(least)}", False, judged(asked, least)
            if seen and least == asked:
                yield f"{word(more)}, but the program says nothing about it", False, judged(more, None)
                yield f"{word(more)}, but the program says {word(least)}", False, judged(more, least)
                yield f"{word(least)}, but the program says {word(more)}", False, judged(least, more)
            coarse = (least[0], least[1] - 1) if least[1] > 1 else (least[0] - 1, least[1])
            yield f"{word(coarse)}, a little too coarse, and the program says so", False, judged(coarse, coarse)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def coupled(d, perfect, plants):
    """A barostat that acts in every step, over 100 steps without output. A program that rounds its factors, as GROMACS does, has a box ten units in the last place away from FP64 then, next to the twins; one
    that keeps them in double precision, as V79 does, has it next to FP64. Up to version 16 the twins didn't round them, and the first of these runs failed. Yields as stops does."""
    p = d / f"trial_coupled_{perfect:d}{plants:d}.tpr"
    judge.tpr.edit(d / "run.tpr", p, {"tau-p": 8.0})

    def run(exact=False, more=0.0):
        e = Engine(judge.System(p))
        if exact:
            e.q.rounded = lambda x, old=e.q.rounded: x if x.shape == (3, 3) else old(x)
        e.q.mu = lambda s, pressure, *a, old=e.q.mu: old(s, pressure + more * np.eye(3), *a)
        e.go(100)
        w = follow.Stretch(judge.System(p), e.frames[0], 100)
        c = [w.check(e.frames[100])]
        if not exact and not more and not OTHER[0]:                # it says something only if FP64 is farther away than the limit
            far = float((np.abs(e.frames[100]["box"].astype(float) - w.exact[2]) / judge.ulp(w.exact[2])).max())
            c.append(judge.Check("this test", f"the box is {far:.1f} units in the last place from FP64", judge.yes(far > 6)))
        return judge.Result(d.name, "one stretch of 100 steps", c)
    try:
        if perfect:
            yield "factors in single precision, as in GROMACS", True, run()
            yield "factors in double precision, as in V79", True, run(exact=True)
        if plants:
            yield "it reads a pressure that is 0.1 bar too high", False, run(more=0.1)
    finally:
        p.unlink(missing_ok=True)


def alone(work, name, same):
    """The verdict on a run that was killed, as if nothing had been judged before it. Up to version 16 the steps of far_ahead were negative numbers then: they begin at 2^31 - 1."""
    files.FIRST = 0
    suite.first_step.cache_clear()                                 # the self-test writes other run inputs with the same name
    return suite.by_mode(name, work / "kit", work / "out" / name, "cut", same, None)


def cuts(d, perfect, plants):
    """The logs of a run that was killed after its step 10 and has gone on from there, as they have to be, and with errors in them. Yields as stops does."""
    name, work = d.name, d / f"trial_cut_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        for k in ("kit/cases", "out"):
            (work / k / name).mkdir(parents=True)
        t = judge.tpr.edit(d / "run.tpr", work / "kit/cases" / name / "cut.tpr", suite.OWN)
        e, r, S = Engine(judge.System(work / "kit/cases" / name / "cut.tpr")), work / "out" / name / "cut", t.ir.init_step
        cpt = e.go(23)
        e.step()
        (r / "through").mkdir(parents=True)
        own_files(name, e.frames, e.records, {"beads": slice(0, 5)}, r / "through")
        whole = (r / "through/run.log").read_text()
        at = [m.start() for m in re.finditer(r"\n +Step +Time\n", whole)]                     # the blocks of the steps S, S + 8, S + 17 and S + 23; after them the averages
        stop = lambda s: f"Writing checkpoint, step {s} at Sat\n\n\n" + "Restarting from checkpoint, appending to previous log file.\n\n\n"
        good, wrong = whole[: at[2]] + stop(S + 10) + whole[at[2] :], whole.replace("using ", "using 1")
        write_cpt(r / "run.cpt", S + 23, cpt)
        shutil.copy(r / "through/run.edr", r / "run.edr")
        tries = [("a perfect engine", True, good, "same")] * perfect + [
            ("it was over before it was killed", False, whole[: at[3]] + stop(S + 23) + whole[at[3] :], "same"), ("it has begun anew instead of going on", False, whole, "same"),
            ("a block stands in the log twice", False, good[: good.index("Writing")] + whole[at[1] : at[2]] + good[good.index("Writing") :], "same"),
            ("the averages hold other steps", False, wrong[: at[2]] + stop(S + 10) + wrong[at[2] :], "same"), ("the averages are missing", False, good[: good.index("\tStatistics")], "same"),
            ("the energy file has other bytes", False, good, "other"), ("started again after its end, it writes its last frame once more", False, good, "same", "run.trr\n"),
            ("nobody has started it again after its end", False, good, "same", None)] * plants
        for what, fits, log, bits, *ended in tries:
            (r / "ended.txt").unlink(missing_ok=True)
            if ended != [None]:
                (r / "ended.txt").write_text(ended[0] if ended else "")
            (r / "run.log").write_text(log)
            (r / "other.txt").write_text("edr\n")
            yield what, fits, alone(work, name, bits)
        # the same with V78's loop, whose bits may part: the run that was killed rounds in another way
        (work / "kit/cases" / name / "takeover").write_text("universal\n")
        e2 = Engine(judge.System(work / "kit/cases" / name / "cut.tpr"), None, 2)
        cpt2 = e2.go(23)
        e2.step()
        more = [("V78's loop, a perfect engine", True, {})] * perfect + [
            ("V78's loop, a compressed frame is missing", False, {"no compressed": S + 13}), ("V78's loop, a record is missing", False, {"no record": S + 17}),
            ("V78's loop, the sums don't hold what stood in the checkpoint", False, {"not in the sums": S + 9}), ("V78's loop, the 300 kJ/mol that the thermostat has taken are forgotten", False, {"jump": -300.0}),
            ("V78's loop, V79's loop has gone on", False, {"loop": "loop=universal "}),
            ("V78's loop, the last checkpoint holds the velocities of the step before", False, {"cpt": {**cpt2, "v": e2.frames[-3]["v"]}})] * plants
        for what, fits, w in more:
            records = [{**k, "Conserved En.": k["Conserved En."] + w.get("jump", 0.0) * (k["step"] > S + 10)} for k in e2.records]
            own_files(name, e2.frames, records, {"beads": slice(0, 5), "cpt": cpt2, **w}, r)
            log = (r / "run.log").read_text().replace("loop=universal ", w.get("loop", ""))
            k = [m.start() for m in re.finditer(r"\n +Step +Time\n", log)]
            (r / "run.log").write_text(log[: k[2]] + stop(S + 10) + log[k[2] :])
            yield what, fits, alone(work, name, "other")
        # a checkpoint of step S + 4, before the first step whose energies count, S + 5: it holds no history of the energies, so the number of steps begins anew (suite.counted_anew)
        (work / "kit/cases" / name / "takeover").unlink()
        rare = {"nstcalcenergy": 12, "beads": slice(0, 5)}
        for what, fits, often, back, change, less in [("a checkpoint before the first step with energies", True, rare, 4, lambda E, K: None, 4)] * perfect + [
                ("a checkpoint before the first step with energies, and one step too many is forgotten", False, rare, 4, lambda E, K: K[0].__setitem__(2, K[0][2] - 1), 4),
                ("a checkpoint before the first step with energies, and an energy after it is another one", False, rare, 4, lambda E, K: E[1].update({"Potential": E[1]["Potential"] + 0.01}), 4),
                ("a checkpoint before the first step with energies, and the averages hold another number of steps", False, rare, 4, lambda E, K: None, 3),
                ("the sums of the energies are lost at the stop", False, {"beads": slice(0, 5)}, 4, lambda E, K: None, 4)] * plants:
            judge.tpr.edit(d / "run.tpr", work / "kit/cases" / name / "cut.tpr", {**suite.OWN, "nstcalcenergy": often.get("nstcalcenergy", suite.OWN["nstcalcenergy"])})
            for k in (r / "through", r):
                own_files(name, e.frames, e.records, {**often, "cpt": cpt}, k)
            K = []
            E, log = files.read_edr(r / "run.edr", K), (r / "run.log").read_text()
            K = [list(k) for k in K]
            K[0][2] -= back
            change(E, K)
            files.write_edr(r / "run.edr", [k for k in E[0] if k not in ("step", "t")], E, [tuple(k) for k in K])
            k = [m.start() for m in re.finditer(r"\n +Step +Time\n", log)]
            (r / "run.log").write_text((log[: k[1]] + stop(S + back) + log[k[1] :]).replace("Statistics over 24 steps", f"Statistics over {24 - less} steps"))
            (r / "ended.txt").write_text("")
            (r / "other.txt").write_text("edr\n")
            yield what, fits, alone(work, name, "other")
    finally:
        shutil.rmtree(work)


def others(d, perfect, plants):
    """A run at changing box that was killed has made new plans in other steps than the one that went through, since these also depend on the steps with checkpoints (suite.other_plans): from there on it rounds in another
    way. The steps lie beyond 2^31, where .trr and .xtc begin again with negative numbers, but not the log. Yields as stops does."""
    name, work, own_ = d.name, d / f"trial_plans_{perfect:d}{plants:d}", {**suite.OWN, "init-step": 852177 * 2520}          # a multiple of all intervals
    shutil.rmtree(work, ignore_errors=True)
    try:
        r, case = work / "out" / name / "cut", work / "kit/cases" / name
        (r / "through").mkdir(parents=True)
        case.mkdir(parents=True)
        ir = judge.tpr.edit(d / "run.tpr", case / "cut.tpr", own_).ir
        e, S = Engine(judge.System(case / "cut.tpr")), ir.init_step
        cpt = e.go(12)
        e.go(11)
        on = Engine(judge.System(case / "cut.tpr"), None, 2, None, cpt)
        end = on.go(11)
        on.step()
        mixed = [w[:12] + z for w, z in ((e.frames, on.frames), (e.records, on.records))]             # from step 12 on other bits, but for the positions, velocities and box of that step
        for what, fits, A, B, same, more in [("new plans in other steps", True, (12,), (17,), False, {}), ("new plans only in one of the runs", True, (3, 12), (3,), False, {})] * perfect + [
                ("new plans in the same steps, and other bits", False, (12,), (12,), False, {}), ("other bits before the first step with other plans", False, (20,), (22,), False, {}),
                ("new plans in other steps, and a frame is missing", False, (12,), (17,), False, {"no frame": S + 20}), ("new plans in other steps, and a record is missing", False, (12,), (17,), False, {"no record": S + 12}),
                ("new plans in other steps, and the 300 kJ/mol that the thermostat has taken are forgotten", False, (12,), (17,), False, {"jump": -300.0}),
                ("other plans in a box that doesn't change", False, (12,), (17,), True, {})] * plants:
            judge.tpr.edit(d / "run.tpr", case / "cut.tpr", {**own_, **({"pcoupl": 0} if same else {})})
            own_files(name, e.frames, e.records, {"beads": slice(0, 5)}, r / "through")
            own_files(name, mixed[0], [{**k, "Conserved En.": k["Conserved En."] + more.get("jump", 0.0) * (k["step"] > S + 10)} for k in mixed[1]], {"beads": slice(0, 5), "cpt": end, **more}, r)
            for k, steps in ((r / "through", A), (r, B)):
                log = (k / "run.log").read_text()
                at = [m.start() for m in re.finditer(r"\n +Step +Time\n", log)]
                log = log[: at[1]] + "".join(f"GMX5X_V79 step {S + n}: new plans for a box of 7.1 7.1 8.2 nm\n" for n in steps) + log[at[1] :]
                at = [m.start() for m in re.finditer(r"\n +Step +Time\n", log)]
                (k / "run.log").write_text(log if k != r else log[: at[2]] + f"Writing checkpoint, step {S + 10} at Sat\n\n\nRestarting from checkpoint, appending to previous log file.\n\n\n" + log[at[2] :])
            (r / "ended.txt").write_text("")
            (r / "other.txt").write_text("trr edr xtc gro\n")
            yield what, fits, alone(work, name, "other")
    finally:
        shutil.rmtree(work)


def goes_on(d, perfect, plants):
    """A run with pull-pbc-ref-prev-step-com that goes on from its checkpoint. A wide group has drifted around the box, so the images of its beads next to the centre of the step before aren't those next to pbcatom any
    more, and only the checkpoint knows the centre (suite.remembered). The engine gets such a centre at its start. Yields as stops does."""
    name, work = d.name, d / f"trial_centres_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        s = judge.System(d / "run.tpr")
        x, L, S, p = s.S["x"].astype(float), np.asarray(s.S["box"], float), s.step.r.init_step, s.step.extras[0]
        here = p.centres(S, x, L)                                  # next to pbcatom
        away = {g: c for g, c in enumerate(here) if c is not None}
        for g in range(1, len(here)):
            i, w = p.p.groups[g].atoms, p.w[g] / p.w[g].sum()
            for k in range(3) if len(i) > 100 else ():             # another point that is the centre of the images next to it: some beads go up by an edge, and they have to be all those half an edge below that point
                u = np.sort(near(x[i] - here[g], L)[:, k])
                c = L[k] * np.cumsum(w[np.argsort(near(x[i] - here[g], L)[:, k])])[:-1]
                room = np.minimum(c - L[k] / 2 - u[:-1], u[1:] - c + L[k] / 2)
                if room.max() > 0.05:
                    away[g] = here[g] + c[np.argmax(room)] * np.eye(3)[k]
        assert any(np.abs(away[g] - here[g]).max() > 0.1 for g in away), "no group has another centre"
        (work / "kit/cases" / name).mkdir(parents=True)
        shutil.copy(d / "run.tpr", work / "kit/cases" / name / "cut.tpr")
        e = Engine(s)
        e.q.extras[0].seen = {S - 1: dict(away)}
        early, cpt = e.go(2), e.go(9)
        table = lambda c: np.array([np.zeros(3) if c(g) is None else np.asarray(c(g)) for g in range(len(here))])          # noqa: E731
        right, early, end = table(cpt["pull"][0][S + 11].get), table(early["pull"][0][S + 1].get), e.frames[-1]
        beside = table(judge.System(d / "run.tpr").step.extras[0].centres(S, *(e.frames[-2][k].astype(float) for k in ("x", "box"))).__getitem__)
        for what, fits, held, change in [("a perfect engine", True, right, None)] * perfect + [
                ("it goes on with the centres next to pbcatom", False, right, lambda k: k["pull"][0].clear()), ("its checkpoint holds the centres next to pbcatom", False, beside, None),
                ("its checkpoint holds the centres of ten steps before", False, early, None), ("a centre in its checkpoint is off by 0.01 nm", False, right + 0.01 * (np.arange(len(right)) == 1)[:, None], None),
                ("its checkpoint holds the centres of the groups in another order", False, right[[0, 2, 1, *range(3, len(right))]], None)] * plants:
            k = {**cpt, "pull": [dict(a) for a in cpt["pull"]]}
            if change:
                change(k)
            on = Engine(judge.System(d / "run.tpr"), None, 2, None, k)
            stop = on.go(12)
            on.write(work / "run.part0002")
            write_cpt(work / "run_prev.cpt", S + 12, end, held)
            write_cpt(work / "run.cpt", S + 24, on.frames[-1], right)
            s, parts = judge.System(d / "run.tpr"), [work / "run.part0002.trr"]
            extra = suite.remembered(s, work, next(files.read_trr(parts[0])))
            recs = list(judge.steps(s, parts, [work / "run.part0002.edr"]))
            if fits:                                               # the last checkpoint and the last record belong together only with these centres
                shutil.copy(work / "run.part0002.edr", work / "run.edr")
                write_cpt(work / "run.cpt", S + 24, stop, table(stop["pull"][0][S + 23].get))
                extra += suite.last_step(name, work / "kit", work)
            yield what, fits, judge.report(s, recs, name, extra=[*extra, judge.length(s, recs, 12), suite.Check("the checkpoint tells the centres", f"{len(extra)} files", suite.yes(extra))])
    finally:
        shutil.rmtree(work)


def last(d, perfect, plants):
    """The last step of a run with thousands of them, from its last checkpoint and its last record (suite.last_step). Yields as stops does."""
    name, work = d.name, d / f"trial_last_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    (work / "kit/cases" / name).mkdir(parents=True)
    try:
        shutil.copy(d / "run.tpr", work / "kit/cases" / name / "cut.tpr")

        def run(do=None):
            e = Engine(judge.System(d / "run.tpr"), do and Plant("", name, 12, "force", do))
            return e.go(12), e.records[-2:], e.frames

        def missing(one):                                          # pairs that the engine doesn't see in the last step: a single one that attracts strongly, or all that were beyond the cutoff in the first step
            def do(e, s, x, L, r):
                if s == e.begin + 12:
                    then = e.first
                    if one:
                        then = r["x"].copy(), L
                        then[0][free] += 0.5 * np.diag(rows(L))
                    k = fo.aged_pairs(e.S, r["x"], L, e.P, [then], e.P["rc"])
                    fo.without(e.S, r, L, k[[np.argmin(k[:, 6])]] if one else k)
            return do
        q = judge.System(d / "run.tpr").step
        S = q.S
        moved = lambda a, i, by: np.asarray(a) + by * (np.arange(len(a)) == i)[:, None] * np.eye(3, dtype=np.float32)[0]          # noqa: E731
        free = int(np.argmax(S["mass"] > 0))
        cpt, (old, rec), frames = run()
        tries = [("a perfect engine", True, cpt, rec)] * perfect + [
            ("it is of the step before", False, {**cpt, "s": cpt["s"] - 1}, rec), ("it holds the positions of the step before", False, {**cpt, "x": frames[-2]["x"]}, rec),
            ("it holds the velocities of the step before", False, {**cpt, "v": frames[-2]["v"]}, rec), ("a bead in it is off by 0.01 nm", False, {**cpt, "x": moved(cpt["x"], free, 0.01)}, rec),
            ("the last record has the energies of the step before", False, cpt, {**old, "step": rec["step"], "t": rec["t"]}), ("the last record has a potential that is 1 kJ/mol too high", False, cpt, {**rec, "Potential": rec["Potential"] + 1.0}),
            ("there is none", False, None, rec), ("a pair is missing in the last step", False, *run(missing(True))[:2]),
            ("the pair list is still the one of the first step, without a buffer", False, *run(missing(False))[:2]),
            *[("its box velocity is ten times too high", False, {**cpt, "bv": 10 * cpt["bv"]}, rec)] * (q.epc == "parrinello-rahman" and q.p_step(cpt["s"])),
            *[("its kinetic energies are zero", False, {**cpt, "ek": 0 * cpt["ek"]}, rec)] * q.t_step(cpt["s"])] * plants
        for what, fits, c, e in tries:
            for k in ("run.cpt", "run.edr"):
                (work / k).unlink(missing_ok=True)
            e = e[-1] if isinstance(e, list) else e
            if c:
                write_cpt(work / "run.cpt", c["s"], c)
            files.write_edr(work / "run.edr", [k for k in e if k not in ("step", "t")], [{k: v if k in ("step", "t") else float(np.float32(v)) for k, v in e.items()}])
            yield what, fits, suite.Result(name, "the last step", suite.last_step(name, work / "kit", work))
    finally:
        shutil.rmtree(work)


def on_the_edge(d, perfect, plants):
    """V79 looks at every pair from both sides, and at a distance that is the cutoff but for rounding one of its beads may feel the force and the other one not (cv_45 on a V100). In steps that take out the motion of the
    whole that reaches all beads (judge.one). The fewer beads there are, the more each of them gets of it: with one chain alone in its box a judge without this rule finds an error. Yields as stops does."""
    s = judge.System(d / "run.tpr")
    S, P, L, single = s.S, s.P, np.asarray(s.S["box"], float), np.bincount(s.body)[s.body] == 1
    x = np.asarray(S["x"], np.float32)
    source = d / f"trial_edge_{perfect:d}{plants:d}.tpr"
    assert s.step.com_step(s.step.r.init_step), "no motion of the whole is taken out in the first step"
    pr = pairs_between(S, x.astype(float), L, P["rc"] - 0.05, P["rc"] + 0.05)
    pr = pr[single[pr].all(1)]
    i, j = pr[np.argmin(np.abs(np.linalg.norm(near(x[pr[:, 0]].astype(float) - x[pr[:, 1]], L), axis=1) - P["rc"]))]          # it has to move least
    try:
        for what, fits, beyond in [("a pair 2e-8 nm beyond the cutoff acts on one of its beads", True, 2e-8)] * perfect + [("a pair 2e-5 nm beyond the cutoff acts on one of its beads", False, 2e-5)] * plants:
            y, n = x.copy(), np.arange(-200, 201)
            apart = near((x[j] - x[i]).astype(float), L)
            along, r = np.argsort(-np.abs(apart)), np.linalg.norm(apart)          # first to the right distance in one go, then in steps of the last place along the two coordinates that count most
            there = (x[j] + apart / r * (P["rc"] + beyond - r)).astype(np.float32)
            grid = np.repeat(there[None], n.size ** 2, axis=0)
            grid[:, along[0]] += np.repeat(n, n.size).astype(np.float32) * np.spacing(there[along[0]])
            grid[:, along[1]] += np.tile(n, n.size).astype(np.float32) * np.spacing(there[along[1]])
            y[j] = grid[np.argmin(np.abs(np.linalg.norm(near(grid.astype(float) - x[i], L), axis=1) - P["rc"] - beyond))]
            assert abs(np.linalg.norm(near(y[j].astype(float) - y[i], L)) - P["rc"] - beyond) < 0.2 * beyond, "no such place for the bead"
            judge.tpr.edit(d / "run.tpr", source, {}, x=y)

            def half(e, s, x, L, r):
                if s == e.begin:
                    r["near"][j] += pair_force(e.S, e.P, np.array([i]), np.array([j]), x, np.asarray(L, float))[0]
            yield what, fits, run(d, source, f"edge_{perfect:d}{plants:d}", Plant(what, d.name, 3, "force", half), 3, 0, 5)
    finally:
        source.unlink(missing_ok=True)


def close_by(d, perfect, plants):
    """With a force switch there are pairs close to the cutoff whose force is as small as what the interpolation on the program's own mesh does to a charge, and by chance this error looks like the force of such a pair
    (mix_109 on a V100). FP64 knows that error, so the judge can tell the two apart if the program says which mesh it has (judge.judge_forces). Here the system is moved through a mesh a little coarser than V79 makes it,
    until the error pushes the beads of one pair clearly along it, and the cutoff is put where the force of this pair is just as large. And beyond the cutoff only a force that is there can be a mistake, not one that is
    missing. Yields as stops does."""
    source, rsw, rc = d / f"trial_close_{perfect:d}{plants:d}.tpr", 0.9, 1.2
    said = lambda K: judge.Plans.read("loop=universal pairs=all chargebricks=none ewald=mesh({}x{}x{},planes) rcoulomb={:.3f} beta={:.5f}".format(*K, rc, 3.42 / rc))
    own = lambda plan, x, L: fo.mesh_error(s.S, x, L, s.P, *plan.mesh(0))
    size = lambda a: np.linalg.norm(a, axis=1)

    def with_cutoff(rvdw, y=None):
        judge.tpr.edit(d / "run.tpr", source, {"vdw-modifier": 5, "rvdw-switch": rsw, "rvdw": rvdw}, x=y)
        s = judge.System(source)
        return s, s.step.forces(s.step.r.init_step, np.asarray(s.S["x"], float), np.asarray(s.S["box"], float), noise=True)
    try:
        s, r = with_cutoff(1.1)
        S, x, L, free = s.S, np.asarray(s.S["x"], float), np.asarray(s.S["box"], float), s.step.has & ~s.S["sites"].is_site
        K, w = [2 * math.ceil(3.42 / rc * a / 0.6) for a in size(rows(L))], 3.0 / np.maximum(r["noise"], 1e-9) ** 2      # spacing times splitting: 0.30 (V79: 0.26 to 0.285)
        i, j = pairs_between(S, x, L, 1.0, 1.08).T
        i, j = i[free[i] & free[j]], j[free[i] & free[j]]
        way = near(x[j] - x[i], L)
        far, best = size(way), (0.0,)
        for m in range(60):
            moved = m * np.array([0.031, 0.047, 0.023])
            E = own(said(K), r["x"] + moved, L)
            along = ((E[j] * w[j, None] - E[i] * w[i, None]) * way).sum(1) / far / (w[i] + w[j])                  # the force along each pair that explains the errors of both beads best
            clear = np.abs(along) * np.sqrt(w[i] + w[j])
            best = max(best, (clear.max(), int(clear.argmax()), along[clear.argmax()], m))
        _, k, push, m = best
        c6, c12, lo, hi = S["c6"][S["type"][i[k]], S["type"][j[k]]], S["c12"][S["type"][i[k]], S["type"][j[k]]], far[k], 1.1
        for _ in range(60):
            mid, t = 0.5 * (lo + hi), far[k] - rsw
            (A, B, _), (C, D, _) = fo.force_switch(6, rsw, mid), fo.force_switch(12, rsw, mid)
            force = c12 * (12 / far[k] ** 13 + C * t ** 2 + D * t ** 3) - c6 * (6 / far[k] ** 7 + A * t ** 2 + B * t ** 3)
            lo, hi = (mid, hi) if abs(force) < abs(push) else (lo, mid)
        s, r = with_cutoff(mid, (S["x"] + m * np.array([0.031, 0.047, 0.023])).astype(np.float32))
        S, P, x = s.S, s.P, np.asarray(s.S["x"], float)
        look = lambda err: fo.lost_pairs(S, x, L, P, np.arange(S["n"]), err, r["noise"] ** 2 / 3, judge.shells(P["rc"]), what="lj")[3:]
        if not any({int(a), int(b)} == {i[k], j[k]} for a, b, *_ in look(own(said(K), r["x"], L))[1]):
            raise ValueError(f"the error of the mesh doesn't look like a pair, at most {best[0]:.1f} standard errors")
        pr = pairs_between(S, x, L, P["rc"] - 0.06, P["rc"] + 0.06)
        pr = pr[((S["charge"][pr] != 0).sum(1) == 1) & free[pr].all(1)]                                          # one charge: only Lennard-Jones acts between the two, and the error of the mesh on one of them
        f, beyond = pair_force(S, P, pr[:, 0], pr[:, 1], x, L), size(near(x[pr[:, 0]] - x[pr[:, 1]], L)) > P["rc"]
        clear = size(f) * np.sqrt((3.0 / r["noise"][pr] ** 2).sum(1))                                             # how many standard errors the force of this pair makes
        one = {q: (at := np.flatnonzero(beyond == q))[np.argmin(np.abs(clear[at] - 25))] for q in (False, True)}

        def engine(K, tells=True, pair=None, sign=0):
            def do(e, s, x, L, r):
                plan = said(K)
                e.says = plan if tells else None
                r["mesh"] += own(plan, r["x"], L)
                if pair is not None and s == e.begin:
                    i, j = pr[one[pair]]
                    g = sign * pair_force(e.S, e.P, np.array([i]), np.array([j]), x, np.asarray(L, float))[0]
                    r["near"][j] += g
                    r["near"][i] -= g
            return do
        judged = lambda what, do: run(d, source, f"close_{perfect:d}{plants:d}", Plant(what, d.name, 3, "force", do), 3, 0, 5)
        pairs = lambda res: [c for c in res.checks if "single lost pairs" in c.name]
        if perfect:
            what = f"a mesh of {'x'.join(map(str, K))} points, whose error looks like a pair"
            yield what, True, judged(what, engine(K))
            res = pairs(judged(what, engine(K, tells=False)))
            yield what + ", and without the numbers of the mesh the judge would take it for one", True, suite.Result(d.name, "", [suite.Check("counted as lost", "; ".join(c.text for c in res), suite.yes(not all(c.ok for c in res)))])
            got = {}
            for name, q, sign in (("missing inside", False, -1), ("twice inside", False, 1), ("there beyond", True, 1), ("the other way round beyond", True, -1)):
                err, (a, b) = np.zeros((S["n"], 3)), pr[one[q]]
                err[b], err[a] = sign * f[one[q]], -sign * f[one[q]]
                got[name] = look(err)[0]
            yield "what counts as a mistake", True, suite.Result(d.name, "", [suite.Check("pairs found", str(got), suite.yes([n > 0 for n in got.values()] == [True, True, True, False]))])
        if plants:
            for what, q, sign in (("one pair close to the cutoff is lost", False, -1), ("one pair just beyond the cutoff acts", True, 1)):
                yield "a mesh of its own, and " + what, False, suite.Result(d.name, "", pairs(judged(what, engine(K, True, q, sign))))
            half = [k // 4 * 2 for k in K]
            what = f"a mesh of {'x'.join(map(str, half))} points, half as fine as V79 makes it"
            yield what, False, judged(what, engine(half))
    finally:
        source.unlink(missing_ok=True)


def comes_apart(d, perfect, plants):
    """A system that comes apart on the way (suite.ends_early, suite.came_apart): one bead flies at a neighbour fifty times as fast as it should. The program stops with the last good state. Yields as stops does."""
    name, work = d.name, (d / f"trial_apart_{perfect:d}{plants:d}").resolve()
    case, out = work / "kit/cases" / name, work / "out" / name
    shutil.rmtree(work, ignore_errors=True)
    try:
        for k in (case, out):
            k.mkdir(parents=True)
            shutil.copyfile(d / "index.ndx", k / "index.ndx")
        shutil.copyfile(d / "plumed.dat", case / "plumed.dat")
        shutil.copytree(d / "plumed_start", case / "plumed_start")
        (case / "half").write_text("50\n")
        s = judge.System(d / "run.tpr")
        x, v, L = s.S["x"].astype(float), np.array(s.S["v"], np.float32), np.asarray(s.S["box"], float)
        single = np.flatnonzero(np.bincount(s.body)[s.body] == 1)
        far = np.linalg.norm(near(x[single[1:]] - x[single[0]], L), axis=1)
        k = single[1:][np.argmin(far)]
        v[single[0]] = near(x[k] - x[single[0]], L) / far.min() * 12.0
        steps, normal = case / "steps.tpr", case / "calm.tpr"
        judge.tpr.edit(d / "run.tpr", normal, {"nsteps": 60})
        for k in (steps, case / "silent.tpr"):
            judge.tpr.edit(d / "run.tpr", k, {"nsteps": 60}, v=v)

        def run_(mode, plant=None, seed=1, source=steps, most=60, frames=True):
            to = out / mode
            shutil.rmtree(to, ignore_errors=True)
            shutil.copytree(case / "plumed_start", to)
            e = Engine(judge.System(source), plant, seed, lambda S, again: pl.Plumed(S, case / "plumed.dat", to, restart=again, real=4))
            with np.errstate(all="ignore"), contextlib.suppress(PhysicsError, pl.PlumedError):
                for _ in range(most):
                    e.step()
                    if not (np.isfinite(e.x).all() and np.isfinite(e.v).all() and np.abs(e.v).max() * e.q.dt < 0.5 * L.min()):
                        break
            with contextlib.suppress(pl.PlumedError):
                e.q.plumed.close()
            last = e.frames[-1]["step"]
            (to / "out.txt").write_text(f"GMX5X_PATH loop=universal pairs=table32\nGMX5X_V79 STOP step={last} failure_flags=0x1\nThe run can't go on: {follow.APART} in step {last + 1} (after step {last})\n")
            if frames:
                files.write_trr(to / "run.trr", e.frames)
                files.write_trr(to / "run_stop.trr", [e.frames[-1]])
                (to / "run.log").write_text("GMX5X_PATH loop=universal pairs=table32\n")
            return e

        def judged(mode, codes=(1,), same="same"):
            stop = suite.ends_early(out, mode, list(codes))
            return suite.came_apart(name, work / "kit", out, mode, same, stop) if stop else suite.Result(f"{name} {mode}", "", [suite.Check("a stop that can be judged", "no", suite.yes(False))])

        def copy_(mode, change=lambda d: None):
            shutil.rmtree(out / mode, ignore_errors=True)
            shutil.copytree(out / "steps", out / mode)
            change(out / mode)

        def again(k, w):
            text = (k / "out.txt").read_text()
            (k / "out.txt").write_text(re.sub(r"(STOP step=|in step |after step )(\d+)", lambda m: f"{m[1]}{int(m[2]) + w}", text))

        def colvar(k):
            w = (k / "COLVAR").read_text().split("\n")
            n = [i for i, a in enumerate(w) if a.strip() and a[0] != "#"][2]
            a = w[n].split()
            w[n] = " ".join([a[0], f"{float(a[1]) + 1e-3:.8f}", *a[2:]])
            (k / "COLVAR").write_text("\n".join(w))

        def moved(k):
            f = list(files.read_trr(out / "steps/run_stop.trr"))[0]
            y = f["x"].copy()
            y[7] += np.float32(0.01)
            files.write_trr(k / "run_stop.trr", [{**f, "x": y}])

        def push(e, s, x, L, r):
            if s == e.begin + 2:
                r["near"][single[5]] += np.array([3e7, 0.0, 0.0])
        e = run_("steps")
        n = e.frames[-1]["step"] - e.begin
        assert 2 < n < 50, f"comes apart after {n} steps"
        if perfect:
            yield "steps", True, judged("steps")
            for mode in ("restart", "repeat"):
                copy_(mode)
                yield mode, True, judged(mode)
            run_("silent", seed=2, frames=False)
            yield "silent, stopped before its first output", True, judged("silent", (0, 1))
            f = run_("silent", seed=2, frames=False)
            files.write_trr(out / "silent/run_stop.trr", [f.frames[-1]])
            yield "silent, with its last good state", True, judged("silent", (0, 1))
        if plants:
            yield "it ends with exit code 0", False, judged("steps", (0,))
            yield "it crashes", False, judged("steps", (139,))
            for what, mode, change in (("restart: its last state is the one of the step before", "restart", lambda k: files.write_trr(k / "run_stop.trr", [e.frames[-2]])), ("restart: no last good state", "restart", lambda k: (k / "run_stop.trr").unlink()),
                                       ("restart: a number of PLUMED is wrong before the stop", "restart", colvar), ("restart: it sets the flag of the pulling", "restart", said("flags=0x1", "flags=0x4")),
                                       ("repeat: another last state", "repeat", moved), ("repeat: stops a step later", "repeat", lambda k: again(k, 1)), ("repeat: PLUMED writes another number", "repeat", colvar)):
                copy_(mode, change)                                # restart is judged by itself, from its frames
                yield what, False, judged(mode)
            for what, change in (("silent: goes on for 15 more steps", lambda k: again(k, 15)), ("silent: leaves a log, but no last state", lambda k: (k / "run.log").write_text("GMX5X_PATH loop=universal\n")),
                                 ("silent: a bead of its last state is off by 0.01 nm", moved), ("silent: a number of PLUMED is wrong before the stop", colvar)):
                run_("silent", seed=2, frames=False)
                change(out / "silent")
                yield what, False, judged("silent", (0, 1))
            run_("steps", Plant("a force of its own makes the system come apart", name, 0, "force", push), source=normal)
            shutil.copyfile(normal, steps)
            yield "steps: a wrong force of the program is the reason", False, judged("steps")
            run_("steps", source=normal, most=6)
            yield "steps: stops though nothing is wrong", False, judged("steps")
    finally:
        shutil.rmtree(work)


def digits(d, perfect, plants):
    """Files of PLUMED line by line (plumed.compare_files): double precision has other last digits on another computer, and PLUMED writes the head of a file only with its first line. Yields as stops does."""
    work = d / f"trial_numbers_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    head, line = "#! FIELDS time a b\n", lambda t, f=1.0, k=0: f" {t:.6f} {(61.234567890123 + t) * (f if k == 0 else 1.0):.15g} {(0.012345678901234 - 0.001 * t) * (f if k == 1 else 1.0):.15g}\n"
    whole = head + "".join(map(line, (0.0, 0.1, 0.2, 0.3)))
    try:
        for what, fits, mine, theirs, until in [("the same numbers from another computer", True, whole, whole.replace(line(0.2), line(0.2, 1 + 7e-14)), None), ("the first line of a file came after the stop", True, head + line(0.3), "", 0.25)] * perfect + [
                ("a large number is off by 1e-11 of itself", False, whole, whole.replace(line(0.2), line(0.2, 1 + 1e-11)), None), ("a small number is off by 3e-10 of itself", False, whole, whole.replace(line(0.2), line(0.2, 1 + 3e-10, 1)), None),
                ("the first line of a file came before the stop, and it is missing", False, head + line(0.2), "", 0.25), ("a file begins anew before the stop, and that part is missing", False, whole + head + line(0.2), whole, 0.25),
                ("a line in front of the stop is missing", False, whole, whole.replace(line(0.2), ""), 0.25)] * plants:
            for k, text in (("mine", mine), ("theirs", theirs)):
                (work / k).write_text(text)
            n, bad = pl.compare_files(work / "mine", work / "theirs", until=until)
            yield what, fits, suite.Result(d.name, "", [suite.Check("numbers of PLUMED", f"{n} lines" + (f", first: {bad[0]}" if bad else " agree"), suite.yes(not bad))])
    finally:
        shutil.rmtree(work)


def pulled(d, perfect, plants):
    """The files of the pulling after the launcher has started a run again (suite.appended): the first part has ended with a checkpoint in step S + 43, the second one in S + 97. Yields as stops does."""
    ir, work = judge.tpr.read(d / "run.tpr").ir, d / f"trial_files_{perfect:d}{plants:d}"
    S, stop, end = ir.init_step, ir.init_step + 43, ir.init_step + 97
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    write = lambda k, steps, t0=0.0: (work / f"run_{k}.xvg").write_text("# made by a test\n@    title \"Pull\"\n" + "".join(f"{ir.init_t + (s - (t0 if s > stop else 0)) * ir.dt:.4f}\t2.2\n" for s in steps))
    due = lambda every: [s for s in range(S, end + 1) if s % every == 0]
    wrong = (("the second part has begun the file anew", lambda w: [s for s in w if s > stop], 0), ("the second part has written nothing", lambda w: [s for s in w if s <= stop], 0),
             ("a line stands there twice", lambda w: w[:4] + w[3:], 0), ("a line is missing", lambda w: w[:6] + w[7:], 0), ("the times of the second part begin at 0", lambda w: w, stop), ("there is no such file", None, 0))
    try:
        for what, do, t0 in [("a perfect engine", lambda w: w, 0)] * perfect + list(wrong) * plants:
            write("pullx", due(ir.pull.nstxout))
            if do:
                write("pullf", do(due(ir.pull.nstfout)), t0)
            else:
                (work / "run_pullf.xvg").unlink()
            yield what, what == "a perfect engine", suite.Result(f"{d.name} signal", "", suite.appended(work, ir, end))
    finally:
        shutil.rmtree(work)


def unseen(d, perfect, plants):
    """The mode silent (suite.silent_part, judge.without_frames): steps that write nothing, in which a program may take another way than in the others. V79.1 lets the launch that moves the beads apply the forces of
    simple pulling and those of PLUMED on centres. Planted: errors that only such steps have, so that no force in a file shows them, and wrong lines of the pulling and of PLUMED. Yields as stops does."""
    source, script, tag, folders = (d / "run.tpr").resolve(), (d / "plumed.dat").resolve(), f"trial_unseen_{perfect:d}{plants:d}", []

    def run_(plant, seed, after=None):
        """The state after QUIET steps, with the files of the run in a folder of its own. The first run, with which all others are compared, goes some steps further without a stop; the others go on from their
        checkpoint if a line of the pulling is a mean, because the first one of these begins before the stop."""
        folders.append(d.resolve() / f"{tag}_{len(folders)}")
        shutil.rmtree(folders[-1], ignore_errors=True)
        shutil.copytree(d / "plumed_start", folders[-1]) if script.exists() else folders[-1].mkdir()
        e = Engine(judge.System(source), plant, seed, (lambda S, again, to=folders[-1]: pl.Plumed(S, script, to, restart=again, real=4)) if script.exists() else None)
        cpt = e.go(QUIET + (len(folders) == 1 and more))
        if after:
            after(e, folders[-1])
        e.write(folders[-1] / "run")
        if more and len(folders) > 1:
            on = Engine(judge.System(source), None, seed + 50, None, cpt)
            on.go(more)
            on.write(folders[-1] / "run.part0002")
        return next(f for f in e.frames if f["step"] == e.begin + QUIET)

    def lost(e, p, s, x, L, F, V, W):
        F[:] = 0.0
        return V, W

    def late(e, p, s, x, L, F, V, W):
        old, e.memo = e.memo, F.copy()
        F[:] = 0.0 if old is None else old
        return V, W

    def not_on_sites(e, p, s, x, L, F, V, W):
        F[e.S["sites"].is_site] = 0.0
        return V, W

    def not_both(e, s, f, w):
        p, f = e.q.extras[0].p, f.copy()
        f[np.concatenate([p.groups[k].atoms for c in p.coords for k in c.group if k])] = 0.0
        return f, w

    def older(k):
        def do(e, folder):
            e.pulls[k][:] = [(b[0], *a[1:]) for a, b in zip(e.pulls[k][:1] + e.pulls[k], e.pulls[k])]
        return do

    def one_less(e, folder):
        del e.pulls[1][3]

    def last_line(change):
        def do(e, folder):
            w = (folder / "COLVAR").read_text().split("\n")
            k = max(k for k, line in enumerate(w) if line.strip() and line[:1] != "#")
            w[k] = change(w[k - 1].split(), w[k].split())
            (folder / "COLVAR").write_text("\n".join(w))
        return do

    def laid_out():
        """The first and the last run as suite.prepare and run.sh lay out the runs called steps and silent: the folders of the kit and of the case."""
        kit, out = work / "kit", work / "out" / d.name
        shutil.rmtree(work, ignore_errors=True)
        for to in (case := kit / "cases" / d.name, out):
            to.mkdir(parents=True)
            for p in d.resolve().iterdir():
                if p.suffix in (".ndx", ".ptc", ".dat") or p.name == "plumed_start":
                    (to / p.name).symlink_to(p)
        for name in ("steps", "silent"):
            (case / f"{name}.tpr").symlink_to(source)
        (case / "half").write_text(f"{QUIET}\n")
        (out / "steps").symlink_to(folders[0])
        shutil.copytree(folders[-1], out / "silent")
        if biased:
            shutil.copytree(folders[-1], out / "silent" / "at_stop")
        return kit, out

    s, biased, work = judge.System(source), script.exists(), d.resolve() / f"{tag}_suite"
    tugs = s.t.ir.pull
    more = 4 if not biased and (tugs.xout_average or tugs.fout_average) else 0
    st, groups = s.S["sites"], tugs.groups if tugs else ()
    held = {k for c in tugs.coords for k in c.group if k} if tugs else ()
    wrong = [] if not tugs else [("the forces of the pulling are missing", "step", _pull(lost), None), ("the forces of the pulling are those of the step before", "step", _pull(late), None),
             ("the coordinates in the pull file are those of the line before", "", None, older(0)), ("the forces in the pull file are those of the line before", "", None, older(1)),
             ("a line of the pull file is missing", "", None, one_less)]
    wrong += [("the virial of the pulling doesn't reach the barostat", "step", _pull(lambda e, p, s, x, L, F, V, W: (V, 0 * W)), None)] * bool(tugs and s.step.epc != "no")
    wrong += [("the first mean after the stop begins at the stop", "restart", lambda e, cpt: cpt.update(since=[[], []]), None)] * bool(more)
    wrong += [("forces of the pulling on virtual sites get lost", "step", _pull(not_on_sites), None)] * any(st.any and st.is_site[groups[k].atoms].all() for k in held)
    if biased and not tugs:                                        # bias_stiff: its first number hardly changes, and what it changes is rounding (plumed.loose)
        wrong += [("the forces of PLUMED are missing", "bias", _bias(lambda e, s, f, w: (0 * f, 0 * w)), None),
                  ("a number that hardly changes is off by twenty times its rounding", "", None, last_line(lambda a, b: " ".join([b[0], f"{float(b[1]) + 20 * STIFF:.9f}", *b[2:]])))]
    if biased:
        wrong += [("beads that are pulled get no force from PLUMED", "bias", _bias(not_both), None)] * bool(tugs) + [("a line of COLVAR holds the numbers of the step before", "", None, last_line(lambda a, b: " ".join([b[0], *a[1:]]))),
                  ("a line of COLVAR is missing", "", None, last_line(lambda a, b: ""))]
        wrong += [("forces of PLUMED on virtual sites get lost", "bias", bias_not_on_sites, None)] * ("sites" in d.name)
    try:
        run_(None, 1)
        whole, zero = folders[0], next(files.read_trr(folders[0] / "run.trr"))
        kinds = suite.columns(source, zero) if tugs else None
        for seed, (what, stage, do, after) in enumerate([("a perfect engine with other roundings", "", None, None)] * perfect + wrong * plants, 2):
            end = run_(do and Plant(what, d.name, QUIET, stage, do), seed, after)
            state, room, apart = suite.silent_part(s, source, whole / "run.trr", end, None, biased)
            lines = judge.without_frames(s.t, kinds, whole, folders[-1], folders[-1] if biased else None, end["step"], room, loose=suite.shaken(d.resolve(), "run.tpr", whole, end["step"], apart) if biased else None)
            yield what, do is None and after is None, suite.Result(f"{d.name} silent", "", [state, *lines])
        for what, after in [("the same bits as with frames", None)] * perfect + [("the same bits as with frames, but a line is missing", one_less if tugs else last_line(lambda a, b: ""))] * plants:
            run_(None, 1, after)                                    # the same roundings as in the first run; the whole way through the suite
            yield what, after is None, suite.by_mode(d.name, *laid_out(), "silent", "same", None)
    finally:
        for k in (*folders, work):
            shutil.rmtree(k, ignore_errors=True)


def other_loop(d, perfect, plants):
    """The mode silent if V78's loop has done the steps without output (V79.1 gives it such runs) and the universal loop those with frames. The bits are others by right then. The engine lacks the pairs that V78's two
    lists lack, the outer one made at each search and the inner one cut out of it, with radii close enough to the cutoff that they matter within a few steps. Yields as stops does."""
    source, work = (d / "run.tpr").resolve(), d.resolve() / f"trial_loop_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    rc, on = judge.System(source).P["rc"], 4
    case, out = work / "kit/cases" / d.name, work / "out" / d.name
    v78 = f"GMX5X_PATH lj=v74 charge=rf bonded=none update=bulk bricks=0 sms=80 inner={rc + 0.08:.9g} outer={rc + 0.16:.9g} renew=5 search=15 graph_nodes=0 mode=graph serial=1 strips=0x0"
    log, end = "GMX5X_PATH loop=universal pairs=all chargebricks=none ewald=none epoch=100\n", "GMX5X_PATH_END loop=universal flags=0x0 searches=1 new_plans=0 new_boxes=0 fallbacks=0 card_faults=0 constraint_warnings=0\n"

    def run_(lists, plant=None, said=v78):
        """A silent run: V78's loop up to step QUIET, then the universal one, which writes every step. said: what the first loop writes about itself."""
        to = out / "silent"
        shutil.rmtree(to, ignore_errors=True)
        to.mkdir()
        a = Engine(judge.System(source), plant, 7, lists=lists)       # the plant acts on the checkpoint that go() gives back
        cpt = a.go(QUIET)
        a.write(to / "run")
        (to / "run.trr").unlink()
        b = Engine(judge.System(source), None, 8, None, cpt)
        b.go(on)
        b.write(to / "run.part0002")
        f = b.frames[-1]
        (to / "run.part0002.gro").write_text(f"made by a test\n{len(f['x'])}\n" + "".join("    1A        B    1" + "".join(f"{w:8.3f}" for w in x) + "".join(f"{w:8.4f}" for w in v) + "\n" for x, v in zip(f["x"], f["v"]))
                                             + "".join(f"{w:10.5f}" for w in np.diag(rows(np.asarray(f["box"], float)))) + "\n")
        (to / "out.txt").write_text(said + "\n")
        (to / "run.log").write_text("" if said == v78 else said + "\n")
        (to / "run.part0002.log").write_text(log + end)
        return suite.by_mode(d.name, work / "kit", out, "silent", "other", None)

    own = judge.Lists.read(v78)
    try:
        case.mkdir(parents=True)
        (out / "steps").mkdir(parents=True)
        for name in ("steps", "silent"):
            judge.tpr.edit(source, case / f"{name}.tpr", {"nsteps": QUIET + on})
        (case / "half").write_text(f"{QUIET}\n")
        whole = Engine(judge.System(source), None, 1)
        whole.go(QUIET + on)
        whole.write(out / "steps/run")
        less = lambda what, **k: (what, own._replace(**k), None, v78)
        for what, lists, plant, said_ in [("a perfect engine", own, None, v78)] * perfect + [
                less("the outer list ends 0.04 nm earlier than the program says", outer=own.outer - 0.04), less("the inner list ends 0.04 nm earlier than the program says", radius=own.radius - 0.04),
                less("the inner list is never cut out anew between two searches", every=15), less("no search on the way", search=1000),
                ("the universal loop has done this part, and the bits are others", None, None, log.strip()),
                ("the conserved energy begins anew with the second loop", own, Plant("", d.name, QUIET, "restart", lambda e, cpt: cpt.update(booked=cpt["booked"] + 2.0)), v78)] * plants:
            yield what, what == "a perfect engine", run_(lists, plant, said_)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def repeated(d, perfect, plants):
    """What V79 writes about steps that it has repeated after a flag (suite.no_fault). A flag that has come again is none of the card's faults. Yields as stops does."""
    work = d / f"trial_faults_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    end, first = "GMX5X_PATH_END loop=universal flags=0x0 fallbacks=0 constraint_warnings=0 card_faults={}\n", "GMX5X_V79 step 95: {}; the same steps once more, to see whether it comes again\n"
    gone = "GMX5X_V79 step 95: \"{}\" didn't come again. It came up when step 97 had begun in a box that the plans weren't made for. That step begins again now, and this says nothing about the card\n"
    order = "the order of the beads or charges on the card is damaged, or constraints have let go of a pair of charges, or the random numbers of the coupling belong to another step"
    full, waited = "the Lennard-Jones lists are full (rows of a group 33 of 32)", "a block has waited in vain for others of the same launch"
    try:
        for what, fits, said in [("a list was full, that has come again, and the run has gone on with new plans", True, first.format(full) + f"GMX5X_V79 step 95: it has come again in step 97: {full}; the same steps with all "
                                  f"tables copied to the card anew\nGMX5X_V79 step 95: in step 97 {full}; back to this step with new plans\n" + end.format(0)),
                                 ("the flag of the box, from a step that was given up because of its box", True, first.format(suite.BOX_FLAG) + gone.format(suite.BOX_FLAG) + end.format(0))] * perfect + [
                ("another flag from a step that was given up because of its box, which the program doesn't count", False, first.format(order) + gone.format(order) + end.format(0)),
                ("the same together with the flag of the box", False, first.format(suite.BOX_FLAG + "; " + order) + gone.format(suite.BOX_FLAG + "; " + order) + end.format(0)),
                ("a flag didn't come again, the card has made a short error", False, first.format(full) + end.format(1)),
                ("a flag didn't come again beside large forces, which the program doesn't count", False, first.format(full) + 'GMX5X_V79 step 95: "the Lennard-Jones lists are full" didn\'t come again when the '
                 "same steps were repeated, but there are forces of up to 9000 kJ/(mol nm). Steps with such forces can't be repeated exactly, so this says nothing about the card. The run goes on\n" + end.format(0)),
                ("a launch has waited for itself in vain, which the program doesn't count", False, f"GMX5X_V79 step 95: {waited}. This card or driver may start them in another order than all others so far. "
                 "The same steps again, and the mesh gets separate launches from here on\n" + end.format(0))] * plants:
            (work / "run.log").write_text(said)
            yield what, fits, suite.Result(f"{d.name} energies", "", suite.no_fault(work))
    finally:
        shutil.rmtree(work)


def parts_ways(d, perfect, plants):
    """The run single (quiet once more) with other bits than quiet (suite.order_of_threads): 20 steps with a frame every ten. The strong force stands only in the file of the run called steps, where the judge
    looks for it; the engine's own forces are small. Yields as stops does."""
    source, work = (d / "run.tpr").resolve(), d.resolve() / f"trial_single_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    case, out = work / "kit/cases" / d.name, work / "out" / d.name
    log = "GMX5X_PATH loop=universal pairs=all chargebricks=none ewald=none epoch=100\nGMX5X_PATH_END loop=universal flags=0x0 searches=1 new_plans=0 new_boxes=0 fallbacks=0 card_faults=0 constraint_warnings=0\n"

    def put(name, frames):
        (out / name).mkdir(parents=True, exist_ok=True)
        files.write_trr(out / name / "run.trr", frames)
        (out / name / "run.log").write_text(log)

    def second(at, push=0.0):
        """The run single: the same roundings as the first run up to step at, others from there on. push: nm/ps, what one bead's velocity is off by at step at."""
        a = Engine(judge.System(source), None, 1)
        cpt = a.go(at)
        cpt["v"] = cpt["v"].copy()
        cpt["v"][7, 1] += np.float32(push)
        b = Engine(judge.System(source), None, 2, None, cpt)
        b.go(20 - at)                                           # so many steps more
        return [*a.frames[:at + 1], *[f for f in b.frames if f["step"] > at]][::10]

    def strong(frames, force, *steps):
        new = [dict(f) for f in frames]
        for k in steps:
            new[k]["f"] = new[k]["f"].copy()
            new[k]["f"][11, 2] = -force
        return new
    try:
        case.mkdir(parents=True)
        for name in ("steps", "quiet"):
            judge.tpr.edit(source, case / f"{name}.tpr", {"nsteps": 20})
        whole = Engine(judge.System(source), None, 1)
        whole.go(20)
        whole, late, early, wrong = whole.frames, second(12), second(4), second(12, 0.01)
        put("quiet", whole[::10])
        other = [{**f, "v": f["v"] * np.float32(1.001)} for f in whole]
        for what, fits, steps, single in [("other last bits after a force over 8,192 kJ/mol/nm", True, strong(whole, 9000, 12), late)] * perfect + [
                ("other bits, and no force is over 8,192", False, strong(whole, 8191, 12), late), ("the strong force comes before the last frame with the same bits only", False, strong(whole, 9000, 3, 9), late),
                ("the strong force comes with the frame that differs, not before it", False, strong(whole, 9000, 20), late), ("no frame after the start has the same bits", False, strong(whole, 9000, 3, 12), early),
                ("a strong force, but the velocity of one bead is off by 0.01 nm/ps", False, strong(whole, 9000, 12), wrong), ("the run called steps has another start", False, strong(other, 9000, 12), late),
                ("the same bits, but the last frame is missing", False, strong(whole, 9000, 12), whole[:11:10]), ("a strong force, other bits, and the last frame is missing", False, strong(whole, 9000, 3), early[:2])] * plants:
            put("steps", steps)
            put("single", single)
            yield what, fits, suite.by_mode(d.name, work / "kit", out, "single", "other", None)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def added_up(d, perfect, plants):
    """Two runs whose forces part in the last bit (suite.too_strong). One bead or two are put so close to bead i, along x, that the Lennard-Jones force on it gets as strong as the case needs. Yields as stops does."""
    s = judge.System(d / "run.tpr")
    S, L = s.S, np.asarray(s.S["box"], float)
    ex = lambda i: S["ex_j"][S["ex_start"][i] : S["ex_start"][i + 1]]
    i = next(k for k in np.r_[np.flatnonzero(S["charge"] != 0), np.arange(S["n"])] if len(ex(k)))
    a, b = [k for k in range(S["n"] - 1, 0, -1) if k != i and k not in ex(i) and S["c12"][S["type"][i], S["type"][k]] > 0 and S["charge"][k] == 0][:2]

    def frame(whole, *forces):
        """forces: what the beads a and b push bead i with, along x; whole: the force on bead i in the file, or None for the right one."""
        x = S["x"].astype(float).copy()
        for k, want in zip((a, b), forces):
            lo, hi = 0.15, 0.6
            for _ in range(60):
                r = (lo + hi) / 2
                x[k] = x[i] - [math.copysign(r, want), 0, 0]
                lo, hi = (r, hi) if abs(pair_force(S, {**s.P, "fel": 0.0}, np.array([k]), np.array([i]), x, L)[0, 0]) > abs(want) else (lo, r)
        f = {"step": 3, "x": x.astype(np.float32), "v": S["v"].astype(np.float32), "f": np.zeros((S["n"], 3), np.float32), "box": np.asarray(L, np.float32)}
        f["f"][i] = whole
        return f

    def other(f, axis=0, by=2.0**-10, bead=i, **more):
        g = {**f, "f": f["f"].copy(), **more}
        g["f"][bead, axis] += np.float32(by)
        return g
    part, strong, weak = frame((7600.0, 3000.0, -2000.0), 10500.0), frame((9000.0, 3000.0, -2000.0), 9000.0), frame((3000.0, 300.0, -200.0), 3000.0)
    split = frame((3000.0, 300.0, -200.0), 11000.0, -8000.0)
    against = frame((4000.0, 3000.0, -2000.0), -5000.0)                                  # Lennard-Jones pulls the other way than the rest: 9,000 only without it
    lj, most, n = next(suite.partial_sums(s, split, [i]))
    if not (abs(lj[0]) < 6000 and most[0] < 8192):
        raise RuntimeError(f"the two pairs don't cancel as they should: {lj}, {most}")
    _, most, n = next(suite.partial_sums(s, part, [i]))
    may = n * float(np.spacing(np.float32(most[0])))
    moved, fast = part["x"].copy(), part["v"].copy()
    moved[0, 0], fast[0, 0] = np.nextafter(moved[0, 0], np.float32(99)), fast[0, 0] + np.float32(1e-3)
    for what, fits, f, g, *how in [("only the Lennard-Jones part of the force passes 8,192, and its last bit differs", True, part, other(part)), ("the whole force passes 8,192, and its last bit differs", True, strong, other(strong)),
                             ("a difference as large as rounding can make it", True, part, other(part, by=may)),
                             ("the shares without Lennard-Jones pass 8,192, and Lennard-Jones comes at any time (together)", True, against, other(against, by=2.0**-11), True)] * perfect + [
            ("the shares without Lennard-Jones pass 8,192, but Lennard-Jones is there first", False, against, other(against, by=2.0**-11)),
            ("only Lennard-Jones pairs taken one by one pass 8,192, not their sum", False, split, other(split)), ("a difference ten times as large as rounding can make it", False, part, other(part, by=10 * may)),
            ("a difference just larger than rounding can make it", False, part, other(part, by=may + 2.0**-9)),
            ("only the Lennard-Jones part passes 8,192, but another component differs", False, part, other(part, 1)), ("the whole force passes 8,192, but another component differs", False, strong, other(strong, 2)),
            ("no sum can pass 8,192", False, weak, other(weak)), ("another bead differs as well, without such a force", False, part, other(other(part), bead=ex(i)[0])),
            ("a position differs as well", False, part, other(part, x=moved)), ("a velocity differs as well", False, part, other(part, v=fast)),
            ("the forces of all beads differ", False, part, {**part, "f": part["f"] + np.float32(2.0**-10)})] * plants:
        w = suite.too_strong(s, [f], [g], *how)
        yield what, fits, suite.Result(d.name, "", [judge.Check("other bits because of the order of the threads", str(w), judge.yes(w is not None))])


def filed(d, perfect, plants):
    """Do the right rows stand in the right place of the receipt? Yields as stops does."""
    work = d / f"trial_receipt_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    row = lambda name, ok, **more: json.dumps({"name": name, "ok": ok, "tpr_sha256": "ab" * 32, "bits": "cd", "checks": {"a question": {"wrong": {"value": float(not ok), "limit": 0.0}}}, "text": "words", **more})
    other = {"beads_that_differ": 36, "of_beads": 90238, "largest_difference_nm_per_ps": 9.5e-7}
    try:
        (work / "program.txt").write_text(f"program {'1' * 64}\nlibgromacs {'2' * 64}\nimage {'3' * 64}\ncard a card, 1.2\n")
        (work / "verdicts.jsonl").write_text("\n".join([row("a-steps", True, path_end="flags=0x0"), row("stops b-later", True), row("stops c-silent", False), row("a-single", True, path_end="flags=0x0", other_bits=other),
                                                        row("stops d-later", False), row("stops d-later", True), row("refused e", True)]) + "\n")
        suite.receipt(work, "card.a", work / "to")
        j, r = (json.loads((work / "to" / k / "card.a.lyra.json").read_text()) for k in ("judge", "refusals"))
        for what, right in [("a run that stopped as it had to stands in the list stopped, with its input and its checks", set(j["stopped"]) == {"b-later", "d-later"} and all(set(v) == {"tpr_sha256", "verdict", "checks"} and v["verdict"] == "PASS"
                             for v in j["stopped"].values())), ("one that shouldn't have stopped stays among the cases and fails", j["cases"]["stops c-silent"]["verdict"] == "FAIL" and "c-silent" not in j["stopped"]),
                            ("the other cases are all there", set(j["cases"]) == {"a-steps", "a-single", "stops c-silent"} and j["cases"]["a-steps"]["verdict"] == "PASS"),
                            ("how far apart two lawful runs are can be seen", j["cases"]["a-single"].get("other_bits") == other and "other_bits" not in j["cases"]["a-steps"]),
                            ("the refusals have no such list", "stopped" not in r and set(r["cases"]) == {"e"})] * perfect:
            yield what, True, suite.Result(d.name, "", [judge.Check(what, "yes" if right else "no", judge.yes(right))])
    finally:
        shutil.rmtree(work)


def numbers(at, new, tag=b"l"):
    """Another number in the list of a plan (at: its place), as it stands in the file."""
    def do(b):
        k = 24 + 12 * at
        return b[: k + 3] + tag + (struct.pack(">d", new) if isinstance(new, float) else struct.pack(">q", new)) + b[k + 12 :]
    return do


KEPT = (                                                           # what is wrong with the plan that a checkpoint holds
    ("it is the one of another step", numbers(1, 13)), ("it is for a box that is 0.00002 nm higher", numbers(4, 21.733123)), ("the list of its numbers is cut off", lambda b: b[:300]),
    ("one of its numbers has another type", numbers(30, 1, b"d")), ("all numbers behind the box stand one place farther", lambda b: b[:20] + struct.pack(">I", struct.unpack(">I", b[20:24])[0] + 1) + b[24:84] + b"\0\0\0l" + bytes(8) + b[84:]))


def kept(work, perfect, plants):
    """RC1 doesn't say in its log which lists a new plan has; the judge takes them from the checkpoint. data/plan_rc1.dat: this part of the checkpoint of a real run (no_M_17156 on an RTX A4500, 25 December 2026), whose
    box had become 1 % smaller in step 14. Yields (what, right?, text)."""
    real, path = (suite.HERE / "data/plan_rc1.dat").read_bytes(), "GMX5X_PATH loop=universal pairs=table32 bricks=168(6x6),r=1.308,every=10 search=50 charges=17156,field chargebricks=56(4x4),r=1.269,every=10 mesh=none"
    want = judge.Lists(1.229 - 5.1e-4, 7, (1.2 - 5.1e-4, 7, 0.0, 0.0), 49)
    for what, do in ([(None, None)] if perfect else []) + (list(KEPT) if plants else []):
        d = work / f"trial_plan_{perfect:d}{plants:d}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        (d / "run.log").write_text(f"{path}\nGMX5X_V79 step 14: new plans for a box of 21.733103 x 21.733103 x 21.733103 nm\n")
        (d / "run.cpt").write_bytes(bytes(1000) + (do(real) if do else real) + bytes(100))
        try:
            p = suite.pair_lists(d)
            good = p.at(13).radius == 1.308 - 5.1e-4 and p.at(14) == want and p.due(14) == p.due(21) == (True, True) and p.due(20) == (False, False) and p.search(14) == 49
            yield what, good, "" if good else f"the judge goes on with the plan before it: {suite.told(d, [d / 'run.log'])[0].text}"
        except files.FileError as err:
            yield what, False, str(err)
        shutil.rmtree(d)


def gone_back(work):
    """After an overflow V79.1 goes back to an older step, so a line about a new plan can name an earlier step than the line before. It holds from there on: the plan of step 400 here has never made a step. Returns (right?, text).
    What stood in the files before the list was full stays there (judge.told_plans): frames 300 to 351 here are from the plan of step 150, frames 352 to 360 from the first pass with the plan of step 300.
    The same lines say into how many rounded shares the force of a charge falls (judge.shares), and in which steps PLUMED sees the beads after they have been put into the box.
    With GMX5X_SEARCH the lists don't get as old as planned (search=). Only the line GMX5X_PATH names the switch, and it holds for later plans as well, rounded up to whole lives of their inner lists (every=)."""
    line = "loop=universal pairs=table32 bricks=76(4x4),r={:.3f},every=10 search=50 charges=3000,ewald chargebricks=76(4x4),r=1.350,every=10 ewald={} rcoulomb=2.9 beta=1.2"
    waves, planes = "direct(columns=169,inside={}x4x2)", "mesh(96x100x100,planes{})"
    lists = "bricks=76(4x4),r=1.270,every=10,slots=3920/2336,rows=32 search=50 charges=3200,ewald chargebricks=66(4x4),r=2.309,every=50,slots=3920/3920,rows=48,threads=512,excluded-with-terms"
    d, said = work / "trial_plan_back", ((0, 1.40, waves.format(55)), (150, 1.41, waves.format(60)), (400, 1.42, waves.format(70)), (300, 1.43, planes.format(",inside")), (350, 1.44, planes.format(",inside+join")))
    full = "GMX5X_V79 step {0}: {1}the Lennard-Jones lists are full (rows of a group 33 of 32); {2}\n"
    again = {n: full.format(n, "", "the same steps once more, to see whether it comes again") + full.format(n, f"it has come again in step {at}: ", "the same steps with all tables copied to the card anew")
             + full.format(n, f"in step {at} ", "back to this step with new plans") for n, at in ((150, 150), (300, 352), (350, 361))}
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir()
    (d / "run.log").write_text("".join(again.get(n, "") + f"GMX5X_{f'PLANS step={n}' if n else 'PATH'} {line.format(r, w)}\n" for n, r, w in said))
    p = suite.pair_lists(d)
    shutil.rmtree(d)
    got = [round(p.at(n).radius + 5.1e-4, 6) for n in (0, 149, 150, 299, 300, 349, 350, 400, 1000)], [(round(p.written(n)[1].radius + 5.1e-4, 6), p.shares(n)) for n in (0, 149, 150, 300, 351, 352, 360, 361, 1000)]
    forms = [judge.shares(w) for w in ("ewald=direct(columns=169)", f"ewald={planes.format('')}", "charges=154,field chargebricks=none", "charges=154,field chargebricks=none,with-terms", "ewald=mesh(64x64x64,beams=4x4)",
                                      f"charges=700,ewald chargebricks=none,split=4 ewald={waves.format(55)}", f"chargebricks=none split=8 ewald={planes.format(',inside+join')}", f"{lists} ewald={planes.format(',inside')} rcoulomb=2.200 beta=1.55455",
                                      "chargebricks=none,split=4 ewald=direct(columns=335,inside=56x8x1,virial=74x6x2)", "ewald=direct(columns=335,inside=56x8x1,virial=old)",
                                      "charges=154,field chargebricks=none,together mesh=none", "charges=154,ewald chargebricks=none split=3,together ewald=direct(columns=130,inside=47x3x4,virial=71x2x4)",
                                      "charges=30,ewald chargebricks=none,together ewald=direct(columns=130,inside=47x3x4,virial=71x2x4)",
                                      "charges=154,ewald chargebricks=none split=19 ewald=direct(columns=130,pieces=65,inside=47x3x4,virial=pieces)")]
    ends = judge.Lists.read(f"loop=universal {lists} ewald={planes.format(',inside')} rcoulomb=2.200 beta=1.55455")
    got += ([p.mesh(n) for n in (0, 351, 352, 1000)], judge.own_mesh("charges=700,ewald ewald=direct(columns=335,inside=56x8x1,virial=74x6x2) rcoulomb=2.200 beta=1.55455"))
    want = [1.40, 1.40, 1.41, 1.41, 1.43, 1.43, 1.44, 1.44, 1.44], [*2 * [(1.40, (55, 0, 0))], *3 * [(1.41, (60, 0, 0))], *2 * [(1.43, (6, 0, 0))], *2 * [(1.44, (0, 0, 0))]], [None, None, *2 * [((96, 100, 100), 1.2, 2.9)]], None
    first = line.format(1.40, waves.format(55))
    often = [judge.Lists.read(w).search for w in (first, f"{first} GMX5X_SEARCH=20 epoch=100")]
    often += [judge.Lists.read(judge.told_plans(f"GMX5X_PATH {first} GMX5X_SEARCH={n} epoch=100\nGMX5X_V79 GMX5X_PLANS step=100 {first.replace('every=10 search=50', w)}\n")[100]).search
              for n, w in ((20, "every=10 search=50"), (20, "every=18 search=90"), (40, "every=15 search=30"))]
    return (got == want and p.again() == 361 and forms == [(0, 0, 0), (0, 0, 0), (0, 0, 0), (31, 31, 31), (0, 0, 0), (58, 3, 3), (7, 7, 7), (6, 0, 0), (59, 77, 77), (56, 0, 0), (31, 31, 31), (49, 73, 73), (47, 71, 71), (83, 18, 83)] and ends.charges[:2] == (2.309 - 5.1e-4, 50) and often == [50, 20, 20, 36, 30],
            str((got, forms, ends, often)))


def crowds(d):
    """What the program says about a full list (suite.crowded): the most partners within the old radius, now and when the old plans were made. Counted here in another way. Yields (what is wrong or None, right?, text)."""
    work, s, r = d / "trial_crowds", judge.System(d / "run.tpr"), 2.309
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        e = Engine(s, None)
        e.go(6)
        e.write(work / "run")
        most = {}
        for f in e.frames:
            L = np.diag(judge.rows(f["box"])).astype(float)
            x = f["x"][s.S["charge"] != 0].astype(float) % L
            tree = cKDTree(np.where(x >= L, 0.0, x), boxsize=L)
            most[f["step"]] = int(tree.query_ball_point(tree.data, r, return_length=True).max()) - 1
        line = "GMX5X_V79 GMX5X_PLANS step={0} pairs=table32\nGMX5X_V79 GMX5X_NEW_PLAN step={0} full=charge_rows used=57 old=48 radius_old={1:.3f} partners={2} partners_old={3}\n"
        for wrong, text in ((None, line.format(2, r, most[2], most[0]) + line.format(5, r, most[5], most[2])), ("the partners of now are 2 % too many", line.format(2, r, round(1.02 * most[2]), most[0])),
                            ("those of the old plans are from a list that is 0.03 nm shorter", line.format(2, r, most[2], round(most[0] * (1 - 0.03 / r) ** 3)))):
            (work / "run.log").write_text("GMX5X_PATH loop=universal pairs=table32\n" + text)
            c = suite.crowded(s, [work / "run.trr"])
            if len(c) != (2 if wrong else 4):
                raise ValueError(f"{len(c)} numbers were checked")
            yield wrong, all(k.ok for k in c), "; ".join(k.text for k in c if not k.ok) or f"{len(c)} numbers"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def asked(have, work):
    """The random switches of suite.py: the same seed always gives the same line, every word is one assignment, each switch occurs somewhere; and run.sh sets them for all runs of their system and for no other.
    Switches from outside don't count, and run.sh says so. A program that refuses to run is right if a switch asks for a way that this system can't go. Without such a switch it is an error."""
    lines, word = {}, re.compile(r"(?:GMX5X|EMU|CUDA_ON_CPU)_[A-Z_]+=[A-Za-z0-9.]+$")
    for name, d in have.items():
        s = tpr.read(d / "run.tpr")
        lines[name] = suite.switches(name, s, 1)
        if lines[name] != suite.switches(name, s, 1):
            return False, f"{name}: another line the second time"
        words = lines[name].split()
        if not all(word.match(w) for w in words) or len({w.split("=")[0] for w in words}) != len(words):
            return False, f"{name}: {lines[name]}"
    seen = {w.split("=")[0] for k in lines.values() for w in k.split()}
    known = set(re.findall(r"((?:GMX5X|EMU|CUDA_ON_CPU)_[A-Z_]+)=", inspect.getsource(suite.switches) + " ".join(suite.CARDS)))
    if len(have) > 60 and seen != known:
        return False, f"never asked for in {len(have)} systems: {sorted(known - seen)}"
    work = work / "trial_switches"
    shutil.rmtree(work, ignore_errors=True)
    for k in ("one", "two"):
        (work / "in" / k).mkdir(parents=True)
        shutil.copyfile(have["plain"] / "run.tpr", work / "in" / k / "run.tpr")
    (work / "in/one/env").write_text("GMX5X_SEARCH=10 GMX5X_EWALD=mesh\n")
    (work / "md").write_text('#!/bin/bash\necho "search ${GMX5X_SEARCH-none}, ${GMX5X_EWALD-none}"\n')
    (work / "md").chmod(0o755)
    try:
        with contextlib.redirect_stdout(None):
            suite.prepare(work / "kit", work / "in", ["one", "two"])
        said = subprocess.run(["bash", str(work / "kit/run.sh"), str(work / "md"), "one", "two"], env={**os.environ, "O": str(work / "out"), "GMX5X_SEARCH": "77"}, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              text=True, check=True).stderr
        if said.count("GMX5X_SEARCH=77 from outside doesn't count") != 1:
            return False, f"nothing about a switch from outside: {said}"
        got = {k: sorted({p.read_text() for p in (work / "out" / k).glob("*/out.txt")}) for k in ("one", "two")}
        if got != {"one": ["search 10, mesh\n"], "two": ["search none, none\n"]}:
            return False, str(got)
        (work / "md").write_text('#!/bin/bash\necho "GMX5X_START_REFUSED before any output: room: no plan for this box and card"\nexit 1\n')
        run = {**os.environ, "O": str(work / "refused"), "RUNS": "energies steps"}
        subprocess.run(["bash", str(work / "kit/run.sh"), str(work / "md"), "one", "two"], env=run, stdout=subprocess.DEVNULL, check=False)
        said = subprocess.run([sys.executable, "-B", str(Path(suite.__file__).resolve()), "judge", str(work / "refused"), str(work / "kit"), "one", "two"], env=run, capture_output=True, text=True)
        lines = [w for w in said.stdout.split("\n") if w[:4] in ("one ", "two ")]
        return ([w.split(",")[0] for w in lines] == ["one energies: not possible", "one steps: not possible", "two energies: FAIL", "two steps: FAIL"] and said.returncode == 1,
                f"{len(seen)} switches; a program that refuses: {lines}, exit code {said.returncode}")
    finally:
        shutil.rmtree(work)


def native_only(have, work):
    """From V79.2 on the launcher hands an input that V79 refuses to GROMACS's own code, unless GMX5X_REQUIRE_NATIVE=1. run.sh has to set that for the launcher, whatever somebody has set outside."""
    work = work / "trial_native"
    shutil.rmtree(work, ignore_errors=True)
    (work / "in/one").mkdir(parents=True)
    shutil.copyfile(have["plain"] / "run.tpr", work / "in/one/run.tpr")
    (work / "gmx").write_text('#!/bin/bash\n[ "$1" = --version ] && echo "GPU support: disabled"\nexit 1\n')
    (work / "launcher.sh").write_text('#!/bin/bash\necho "$1 require=${GMX5X_REQUIRE_NATIVE-none}"\necho "GMX5X_PATH " >> run.log\ntrap "exit 99" TERM\nfor i in $(seq 100); do sleep 0.1; done\n')
    try:
        with contextlib.redirect_stdout(None):
            suite.prepare(work / "kit", work / "in", ["one"])
        for k in ("long", "after"):
            shutil.copyfile(have["plain"] / "run.tpr", work / f"kit/cases/one/{k}.tpr")
        for outside in ({}, {"GMX5X_REQUIRE_NATIVE": "0"}):
            env = {**{k: v for k, v in os.environ.items() if k not in ("RUNS", "GMX5X_REQUIRE_NATIVE")}, **outside, "O": str(work / "out"), "LAUNCHER": str(work / "launcher.sh"), "S": "0"}
            subprocess.run(["bash", str(work / "kit/run.sh"), str(work / "gmx"), "one"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            said = [(work / "out/one/signal" / k / "out.txt").read_text().split("\n")[-2 if k else 0] for k in ("", "again")]
            ends = [w for w in (work / "out/runs.txt").read_text().split("\n") if " signal-1 " in w or " signal-again " in w][-2:]
            if said != ["mdrun require=1"] * 2 or not all(w.endswith("exit 99 want 99") for w in ends):
                return False, f"with {outside or 'nothing'} from outside: {said}, {ends}"
        return True, "the launcher gets GMX5X_REQUIRE_NATIVE=1"
    finally:
        shutil.rmtree(work)


def turned_away(work):
    """Runs with an input that has to be refused: which ones does suite.refusal() take for a refusal? Yields (what is wrong or None, taken?, text)."""
    reason, path = "GMX5X_START_REFUSED before any output: interaction: molecule A has Morse bonds (3)\n", "Reading file /kit/refused/one.tpr, VERSION 2028.0-dev (single precision)\n"
    for wrong, code, said, left in ((None, 1, path + "Fatal error:\n" + reason, ()), (None, 3, "refused: integrator: the integrator has to be md\n", ()), ("GROMACS itself breaks off, and only the name of the file says refused", 1, path + "Fatal error:\nToo few atoms in the group\n", ()),
                                    ("no reason", 1, path, ()), ("it has run", 0, path + reason, ()), ("a crash", 139, path + reason, ()), ("a trajectory is there", 1, path + reason, ("run.trr",))):
        d = Path(work) / "trial_refused"
        shutil.rmtree(d, ignore_errors=True)
        (d / "refused/one").mkdir(parents=True)
        for k in left:
            (d / "refused/one" / k).write_bytes(b"x")
        (d / "refused/one/out.txt").write_text(said)
        (d / "runs.txt").write_text(f"refused one exit {code} files\n")
        ok, text = suite.refusal(d, "one")[:2]
        shutil.rmtree(d)
        yield wrong, ok, text


def looked_up(d):
    """diagnose.py on a run with one wrong force and with new plans on the way: does it name the step, the bead and the plans?"""
    d = d.resolve()                                                 # diagnose.py runs in another folder
    work, bead, step = d / "trial_diagnose", 100, 4
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()

    def do(e, s, x, L, r):
        if s == step:
            r["near"][bead] += 5.0
    try:
        e = Engine(judge.System(d / "run.tpr"), Plant("a wrong force", d.name, 6, "force", do))
        e.go(6)
        e.write(work / "run")
        (work / "run.log").write_text("GMX5X_PATH loop=universal bricks=76(4x4),r=1.400,every=10 search=50\nGMX5X_PLANS step=3 bricks=76(4x4),r=1.380,every=7 search=50\n")
        r = subprocess.run([sys.executable, "-B", str(HERE / "diagnose.py"), str(d / "run.tpr"), str(work / "run.trr"), str(work / "run.log")], capture_output=True, text=True, cwd=HERE)
        want = (f"The first wrong step is {step}:", f"\nbead {bead}: ", "radius 1.400 nm, new ones every 10 steps", "radius 1.380 nm, new ones every 7 steps; from step 3 on")
        return all(k in r.stdout for k in want), "; ".join(k.strip() for k in want if k not in r.stdout) + " is missing\n" + (r.stdout + r.stderr)[-1500:]
    finally:
        shutil.rmtree(work)


def main():
    a, book, found = sys.argv[1:], None, {}
    if "--json" in a:
        book = Path(a.pop(a.index("--json") + 1))
        a.remove("--json")
    seed = OTHER[0] = int(a.pop(a.index("--seed") + 1)) if "--seed" in a else 0
    a = [k for k in a if k != "--seed"]
    if not a or a[0].startswith("-"):
        raise SystemExit(__doc__)
    what = [k for k in a[1:] if k in ("perfect", "plants")] or ["perfect", "plants"]
    part = next((k for k in a[1:] if k.replace("/", "").isdigit() and "/" in k), "1/1")
    names, (i, n) = [k for k in a[1:] if k not in what and k != part], map(int, part.split("/"))
    have, jobs = {p.parent.name: p.parent for p in sorted(Path(a[0]).glob("*/run.tpr"))}, []
    if "perfect" in what:
        jobs += [(k, None, 0) for k in have if not names or k in names]                 # any parts, and perfect beside plants, may run at the same time: their folders have names of their own
        jobs += [(k, None, 11) for k in ("pr_semi", "sites_mesh", "bias_metad", "bias_walkers", "bias_opes", "bias_contacts", "pull_plate", "pull_prints", "groups") if k in have and (not names or k in names)]
        jobs += [(k, None, 50) for k in ("bias_contacts",) if k in have and (not names or k in names)]          # a search step, as in the runs on the cards: PLUMED sees the beads in the box, and the last frame has other last digits
        jobs += [(k, None, -11) for k in ("sites_mesh", "slab", "groups", "pull_prints", "pr_always", "bias_metad", "bias_learned", "bias_energy", "bias_opes") if k in have and (not names or k in names)]
        jobs += [(k, None, -1) for k in ("chains", "sites_mesh", "pr_semi", "pr_aniso", "groups", "intervals", "octahedron", "pull_plate", "long_cable", "cables", "frozen", "skew", "straight", "every_step") if k in have and (not names or k in names)]
        jobs += [(k, None, j) for k in ("plain", "salts", "sites_mesh", "prism", "pr_aniso", "types512", "held_charges", "melt_2") for j in (-2, -3) if k in have and (not names or k in names)]
        jobs += [(k, None, -12) for k in ("plain", "salts") if k in have and (not names or k in names)]
        jobs += [(k, None, j) for k in ("plain", "salts", "melt_2") for j in (-22, -23) if k in have and (not names or k in names)]
        jobs += [(k, None, -24) for k in ("plain", "salts", "melt_2", "sites_mesh", "pr_aniso", "bias_metad", "bias_energy", "pull_prints", "tug") if k in have and (not names or k in names)]
        jobs += [(p.system, p, p.stop) for p in ALLOWED if not names or p.system in names]
    if "plants" in what:
        jobs += [(p.system, p, p.stop) for p in PLANTS if not names or any(k in p.name or k == p.system for k in names)]
    good = bad = 0
    for k, (name, p, stop) in enumerate(jobs):
        if k % n != i - 1:
            continue
        files.room()
        t = time.time()
        title = p.name if p else "a perfect engine" + {-1: ", judged from frames 20 steps apart", -2: " with pair lists for ten steps", -11: ", only its second part", -12: ", stopped after 11 steps, with other pair lists after that",
                                                       -3: " with pair lists for ten steps, judged from frames 20 steps apart", -22: " that makes new plans for its lists on the way",
                                                       -23: " that makes new plans for its lists on the way, judged from frames 20 steps apart",
                                                       -24: f" whose lists are full in step {FULL}, so that it goes back to step {BACK} with new plans"}.get(stop, f", stopped after {stop} steps" if stop else "")
        if name not in have:
            print(f"??   {name}: {title}: no such system", flush=True)
            bad += 1
            continue
        try:
            large = judge.tpr.read(have[name] / "run.tpr").natoms > BIG
            res = trial(have[name], f"{'s' if p is None else 'v' if p in ALLOWED else 'p'}{k}" + f"_{seed}" * bool(seed), p, 2 if large else p.steps if p else 30 if stop in (-2, -22, -24) else 12, stop)
            ok, text = res.ok, res.text
        except Exception as err:                                   # noqa: BLE001
            ok, text = None, traceback.format_exc()
            if name in NO_ANSWER and isinstance(err, PhysicsError) and NO_ANSWER[name] in str(err):
                print(f"ok   {name}: {title}: there is none, and the judge says so: {err} ({time.time() - t:.0f} s)", flush=True)
                good += 1
                continue
        right = name not in NO_ANSWER and ok is not None and ok == (p is None or p in ALLOWED)
        good, bad = good + right, bad + (not right)
        lines = text.split("\n")
        fails = [w.strip()[5:] for w in lines if w.startswith("  FAIL")]
        if p and p not in ALLOWED:
            found[f"{name}: {title}"] = {"detected": ok is False, "by": [c.name for c in res.checks if not c.ok] if ok is False else []}
        print(f"{'ok  ' if right else 'BAD '} {name}: {title}: " + ("PASS" if ok else "ERROR" if ok is None else f"found by {len(fails)} checks: " + " | ".join(f[:110] for f in fails[:3])) + f" ({time.time() - t:.0f} s)", flush=True)
        if not right:
            print("     " + "\n     ".join(lines[-12:] if ok is None else lines), flush=True)
    for k, (name, what_, tries) in enumerate((("pull_prints", "a run that has to stop", stops), ("pull_prints", "a long run that stops on this card only", unforeseen), ("shaken", "a run that GROMACS's SHAKE begins", shake_begins), ("far_ahead", "every kind of output at an interval of its own", own), ("far_ahead", "killed on the way", cuts),
                              ("umbrella", "started again by the launcher", pulled), ("chains", "steps that were repeated", repeated), ("chains", "quiet once more", parts_ways), ("chains", "the receipt", filed), ("chains", "forces that part in the last bit", added_up), ("umbrella", "forces that part in the last bit", added_up), ("tug", "steps without output", unseen),
                              ("tug_bias", "steps without output", unseen), ("tug_sites", "steps without output", unseen), ("bias_stiff", "steps without output", unseen), ("neutral", "steps without output, by V78's loop", other_loop),
                              ("pr_semi", "killed on the way, other plans", others), ("pr_always", "the last step, from the last checkpoint", last), ("every_bath", "the last step, from the last checkpoint", last), ("pull_origin", "goes on from its checkpoint", goes_on), ("bias_card", "a system that comes apart", comes_apart),
                              ("lone_chain", "a pair on the cutoff", on_the_edge), ("waves_1300", "pairs close to the cutoff", close_by), ("plain", "PLUMED's files", digits),
                              ("rods", "LINCS as the program tells it", as_told), ("shaken", "LINCS as the program tells it", as_told), ("triangles", "LINCS as the program tells it", as_told), ("every_step", "a barostat that acts in every step", coupled))):
        if k % n != i - 1 or name not in have or (names and name not in names):
            continue
        t = time.time()
        for how, fits, res in tries(have[name], "perfect" in what, "plants" in what):
            title, right = f"{what_}: {how}", res.ok == fits
            good, bad = good + right, bad + (not right)
            fails = [c for c in res.checks if not c.ok]
            if not fits:
                found[f"{name}: {title}"] = {"detected": not res.ok, "by": [c.name for c in fails]}
            print(f"{'ok  ' if right else 'BAD '} {name}: {title}: " + ("PASS" if res.ok else f"found by {len(fails)} checks: " + " | ".join(f"{c.name}: {c.text}"[:110] for c in fails[:3])) + f" ({time.time() - t:.0f} s)", flush=True)
            t = time.time()
    if i == 1 and not names and "perfect" in what and not seed:
        right, text = gone_back(Path(a[0]))
        good, bad = good + right, bad + (not right)
        print(f"{'ok  ' if right else 'BAD '} plans of a run that has gone back to an older step: " + ("PASS" if right else text), flush=True)
        if "plain" in have:
            right, text = asked(have, Path(a[0]))
            good, bad = good + right, bad + (not right)
            print(f"{'ok  ' if right else 'BAD '} random switches for a system, and for no other: " + ("PASS" if right else text), flush=True)
            right, text = native_only(have, Path(a[0]))
            good, bad = good + right, bad + (not right)
            print(f"{'ok  ' if right else 'BAD '} the launcher may not hand a run to GROMACS's own code: " + ("PASS" if right else text), flush=True)
            for wrong, fine, text in turned_away(a[0]):
                right = fine == (wrong is None)
                good, bad = good + right, bad + (not right)
                print(f"{'ok  ' if right else 'BAD '} an input that has to be refused: {wrong or 'refused with a reason'}: " + ("PASS" if fine else f"found: {text}"), flush=True)
            right, text = looked_up(have["plain"])
            good, bad = good + right, bad + (not right)
            print(f"{'ok  ' if right else 'BAD '} diagnose.py names the step and the bead of a wrong force: " + ("PASS" if right else text), flush=True)
    if i == 1 and "gather_waves" in have and (not names or "gather_waves" in names) and not seed:
        for wrong, fine, text in crowds(have["gather_waves"]):
            if (wrong is None and "perfect" in what) or (wrong and "plants" in what):
                title, right = f"a full list, as the program tells it: {wrong or 'the right numbers'}", fine == (wrong is None)
                good, bad = good + right, bad + (not right)
                if wrong:
                    found[title] = {"detected": not fine, "by": [text]}
                print(f"{'ok  ' if right else 'BAD '} {title}: " + (f"PASS ({text})" if fine else f"found: {text}"), flush=True)
    if i == 1 and not names and not seed:
        for wrong, fine, text in kept(Path(a[0]), "perfect" in what, "plants" in what):
            title, right = f"the plan in a checkpoint: {wrong or 'as the engine has written it'}", fine == (wrong is None)
            good, bad = good + right, bad + (not right)
            if wrong:
                found[title] = {"detected": not fine, "by": [text]}
            print(f"{'ok  ' if right else 'BAD '} {title}: " + ("PASS" if fine else f"found: {text}"), flush=True)
    print(f"{good} of {good + bad} right", flush=True)
    if book:
        book.write_text(json.dumps(found, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
