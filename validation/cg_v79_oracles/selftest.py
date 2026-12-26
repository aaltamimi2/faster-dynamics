#!/usr/bin/env python3
"""Does the judge pass a perfect engine, and does it find every planted error?

    BEAD_PLUMED=.../libplumed.so python3 -B selftest.py FOLDER [perfect|plants] [PART/PARTS] [NAME ...] [--json FILE]        FOLDER as systems.py wrote it (with run.tpr)

perfect: a perfect engine in single precision on every system, also stopped and started again; must PASS. plants: plants.py; each run must FAIL. Both also with a run that has to stop (suite.STOPS) and with
the plan in a real checkpoint (files.read_plan), and diagnose.py has to name the step and the bead of a wrong force.
Takes about 10 s for each run; PART/PARTS (1/2, 2/2) splits the work. NAME: only systems, or planted errors with this text in their name. --json: planted errors for the release gate."""
import contextlib
import inspect
import json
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
from beadjudge import files, follow, judge, plumed as pl, tpr  # noqa: E402
from beadjudge.fake import SEARCH, Engine  # noqa: E402
from plants import ALLOWED, PLANTS, Plant  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
import suite  # noqa: E402

BIG = 5000                                                         # beads; larger systems get two steps
BACK, FULL = 8, 22


def idle(e, d, plant):
    """Has a variant that a program may choose changed nothing at all in the run of the engine e? Then its verdict says nothing. d: the folder, or what the variant had to change before and after."""
    if isinstance(d, tuple):
        return d[0] == d[1]
    twin = Engine(judge.System(d), None, 1, lists=e.lists)
    twin.go(len(e.frames) - 1)
    return all(np.array_equal(a[k], b[k]) for a, b in zip(e.frames, twin.frames) for k in ("x", "v", "f", "box")) and all(np.array_equal(a.get(k, 0), b[k]) for a, b in zip(e.records, twin.records) for k in b)


NOTHING = judge.Check("the variant", "it changes nothing in this run", judge.yes(False))


def trial(d, tag, plant=None, steps=12, stop=0, seed=1):
    """Runs the engine on the system in d and judges it. stop: ends there and starts again; -1: judged from frames 20 steps apart, each by itself and one from the other.
    -11: stops after step 11 and starts again, and only the second part is judged: its first step couples the temperature right after one that moved the box, and no frame tells what the thermostat has seen.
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
        s = judge.System(source, plumed=(lambda S: pl.Plumed(S, d / "plumed.dat", folders["judge"], shadow=judge.energy_limit(S["tpr"].ir), program=folders["engine"])) if biased else None)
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


def stops(d, perfect, plants):
    """A run that can't come to its end: the engine pulls two molecules apart until they are too far apart, and writes what V79 writes then, with the last state 1 to 99 steps before the stop.
    Then the same with the state of the very step that can't be made, and with one that is three steps later. Yields (what, has to pass?, result) for these and for copies with an error."""
    name, work = d.name, d / f"trial_stop_{perfect:d}{plants:d}"
    shutil.rmtree(work, ignore_errors=True)
    try:
        for k in ("kit/cases", "good", "bad"):
            (work / k / name).mkdir(parents=True)
        shutil.copyfile(d / "run.tpr", work / "kit/cases" / name / "later.tpr")
        e = Engine(judge.System(d / "run.tpr"))
        e.step()
        while max(e.q.extras[0].reach) <= 1 and e.s < 1000:
            e.step()
        last, good = e.s - 1, work / "good" / name / "later"
        good.mkdir()
        files.write_trr(good / "run.trr", e.frames[:last:100])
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
                ([(w, False, do, code) for w, do, code in (*STOPPED, ("it stops 3 steps too late, and its last state is the one of that step", at(last + 3), 1))] if plants else []):
            shutil.rmtree(work / "bad" / name / "later", ignore_errors=True)
            shutil.copytree(good, work / "bad" / name / "later")
            if do:
                do(work / "bad" / name / "later")
            yield what, fits, suite.stopped(name, work / "kit", work / "bad" / name, "later", [code])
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
                                      "chargebricks=none,split=4 ewald=direct(columns=335,inside=56x8x1,virial=74x6x2)", "ewald=direct(columns=335,inside=56x8x1,virial=old)")]
    ends = judge.Lists.read(f"loop=universal {lists} ewald={planes.format(',inside')} rcoulomb=2.200 beta=1.55455")
    want = [1.40, 1.40, 1.41, 1.41, 1.43, 1.43, 1.44, 1.44, 1.44], [*2 * [(1.40, (55, 0))], *3 * [(1.41, (60, 0))], *2 * [(1.43, (6, 0))], *2 * [(1.44, (0, 0))]]
    first = line.format(1.40, waves.format(55))
    often = [judge.Lists.read(w).search for w in (first, f"{first} GMX5X_SEARCH=20 epoch=100")]
    often += [judge.Lists.read(judge.told_plans(f"GMX5X_PATH {first} GMX5X_SEARCH={n} epoch=100\nGMX5X_V79 GMX5X_PLANS step=100 {first.replace('every=10 search=50', w)}\n")[100]).search
              for n, w in ((20, "every=10 search=50"), (20, "every=18 search=90"), (40, "every=15 search=30"))]
    return (got == want and p.again() == 361 and forms == [(0, 0), (0, 0), (0, 0), (31, 31), (0, 0), (58, 3), (7, 7), (6, 0), (59, 77), (56, 0)] and ends.charges[:2] == (2.309 - 5.1e-4, 50) and often == [50, 20, 20, 36, 30],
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


def looked_up(d):
    """diagnose.py on a run with one wrong force and with new plans on the way: does it name the step, the bead and the plans?"""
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
        jobs += [(k, None, -11) for k in ("sites_mesh", "slab", "groups", "pull_prints", "pr_always") if k in have and (not names or k in names)]
        jobs += [(k, None, -1) for k in ("chains", "sites_mesh", "pr_semi", "pr_aniso", "groups", "intervals", "octahedron", "pull_plate", "long_cable", "cables", "frozen", "skew", "straight", "every_step") if k in have and (not names or k in names)]
        jobs += [(k, None, j) for k in ("plain", "salts", "sites_mesh", "prism", "pr_aniso", "types512", "held_charges", "melt_2") for j in (-2, -3) if k in have and (not names or k in names)]
        jobs += [(k, None, -12) for k in ("plain", "salts") if k in have and (not names or k in names)]
        jobs += [(k, None, j) for k in ("plain", "salts", "melt_2") for j in (-22, -23) if k in have and (not names or k in names)]
        jobs += [(k, None, -24) for k in ("plain", "salts", "melt_2", "sites_mesh", "pr_aniso", "bias_metad", "bias_energy") if k in have and (not names or k in names)]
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
            res = trial(have[name], f"{'s' if p is None else 'v' if p in ALLOWED else 'p'}{k}", p, 2 if large else p.steps if p else 30 if stop in (-2, -22, -24) else 12, stop)
            ok, text = res.ok, res.text
        except Exception:                                          # noqa: BLE001
            ok, text = None, traceback.format_exc()
        right = ok is not None and ok == (p is None or p in ALLOWED)
        good, bad = good + right, bad + (not right)
        lines = text.split("\n")
        fails = [w.strip()[5:] for w in lines if w.startswith("  FAIL")]
        if p and p not in ALLOWED:
            found[f"{name}: {title}"] = {"detected": ok is False, "by": [c.name for c in res.checks if not c.ok] if ok is False else []}
        print(f"{'ok  ' if right else 'BAD '} {name}: {title}: " + ("PASS" if ok else "ERROR" if ok is None else f"found by {len(fails)} checks: " + " | ".join(f[:110] for f in fails[:3])) + f" ({time.time() - t:.0f} s)", flush=True)
        if not right:
            print("     " + "\n     ".join(lines[-12:] if ok is None else lines), flush=True)
    if i == 1 and "pull_prints" in have and (not names or "pull_prints" in names):
        t = time.time()
        for how, fits, res in stops(have["pull_prints"], "perfect" in what, "plants" in what):
            title, right = f"a run that has to stop: {how}", res.ok == fits
            good, bad = good + right, bad + (not right)
            fails = [c for c in res.checks if not c.ok]
            if not fits:
                found[f"pull_prints: {title}"] = {"detected": not res.ok, "by": [c.name for c in fails]}
            print(f"{'ok  ' if right else 'BAD '} pull_prints: {title}: " + ("PASS" if res.ok else f"found by {len(fails)} checks: " + " | ".join(f"{c.name}: {c.text}"[:110] for c in fails[:3])) + f" ({time.time() - t:.0f} s)", flush=True)
            t = time.time()
    if i == 1 and not names and "perfect" in what:
        right, text = gone_back(Path(a[0]))
        good, bad = good + right, bad + (not right)
        print(f"{'ok  ' if right else 'BAD '} plans of a run that has gone back to an older step: " + ("PASS" if right else text), flush=True)
        if "plain" in have:
            right, text = asked(have, Path(a[0]))
            good, bad = good + right, bad + (not right)
            print(f"{'ok  ' if right else 'BAD '} random switches for a system, and for no other: " + ("PASS" if right else text), flush=True)
            right, text = looked_up(have["plain"])
            good, bad = good + right, bad + (not right)
            print(f"{'ok  ' if right else 'BAD '} diagnose.py names the step and the bead of a wrong force: " + ("PASS" if right else text), flush=True)
    if i == 1 and "gather_waves" in have and (not names or "gather_waves" in names):
        for wrong, fine, text in crowds(have["gather_waves"]):
            if (wrong is None and "perfect" in what) or (wrong and "plants" in what):
                title, right = f"a full list, as the program tells it: {wrong or 'the right numbers'}", fine == (wrong is None)
                good, bad = good + right, bad + (not right)
                if wrong:
                    found[title] = {"detected": not fine, "by": [text]}
                print(f"{'ok  ' if right else 'BAD '} {title}: " + (f"PASS ({text})" if fine else f"found: {text}"), flush=True)
    if i == 1 and not names:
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
