#!/usr/bin/env python3
"""Does the judge pass a perfect engine, and does it find every planted error?

    BEAD_PLUMED=.../libplumed.so python3 -B selftest.py FOLDER [perfect|plants] [PART/PARTS] [NAME ...] [--json FILE]        FOLDER as systems.py wrote it (with run.tpr)

perfect: a perfect engine in single precision on every system, also stopped and started again; must PASS. plants: plants.py; each run must FAIL.
Takes about 10 s for each run; PART/PARTS (1/2, 2/2) splits the work. NAME: only systems, or planted errors with this text in their name. --json: planted errors for the release gate."""
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import files, follow, judge, plumed as pl  # noqa: E402
from beadjudge.fake import Engine  # noqa: E402
from plants import ALLOWED, PLANTS  # noqa: E402

BIG = 5000                                                         # beads; larger systems get two steps


def trial(d, tag, plant=None, steps=12, stop=0, seed=1):
    """Runs the engine on the system in d and judges it. stop: ends there and starts again; -1: judged from spot dumps; -2: from frames 20 steps apart."""
    if stop == -2:
        s = judge.System(Path(d) / "run.tpr")
        e = Engine(s, plant, seed)
        e.go(40)
        return judge.Result(Path(d).name, "two stretches of 20 steps", [follow.Stretch(s, a, b["step"]).check(b) for a, b in zip(e.frames[:-20:20], e.frames[20::20])])
    d, biased, dumps, stop = Path(d).resolve(), (Path(d) / "plumed.dat").exists(), stop < 0, max(stop, 0)
    work = d / f"trial_{tag}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    folders = {}
    for k in ("engine", "judge") if biased else ():
        folders[k] = d / f"trial_{tag}_{k}"                         # PLUMED's script looks for its files one folder up
        shutil.rmtree(folders[k], ignore_errors=True)
        shutil.copytree(d / "plumed_start", folders[k])
    try:
        s = judge.System(d / "run.tpr")
        make = (lambda S, again: pl.Plumed(S, d / "plumed.dat", folders["engine"], restart=again)) if biased else None
        e = Engine(s, plant, seed, make)
        cpt = e.go(stop or steps)
        e.write(work / "a")
        parts = [work / "a"]
        if stop:
            e = Engine(s, plant if plant and plant.stage != "restart" else None, seed + 1, make, cpt)
            e.go(steps)
            e.write(work / "b")
            parts.append(work / "b")
        s = judge.System(d / "run.tpr", plumed=(lambda S: pl.Plumed(S, d / "plumed.dat", folders["judge"], shadow=judge.energy_limit(S["tpr"].ir))) if biased else None)
        extra = [judge.start(s, next(files.read_trr(f"{parts[0]}.trr")))]
        try:
            if dumps:
                (work / "dumps").mkdir()
                files.write_spots(work / "dumps", e.frames)
            recs = list(judge.steps(s, work / "dumps" if dumps else [f"{p}.trr" for p in parts], [f"{p}.edr" for p in parts]))
        except judge.JudgeError as err:
            return judge.Result(d.name, "", [judge.Check("files", str(err), judge.yes(False))])
        extra.append(judge.length(s, recs, steps + stop))
        if biased:
            extra += judge.plumed_files(folders["judge"], folders["engine"])
        if recs[0].get("pull"):
            n = parts[0].name
            extra += judge.pull_files(recs[: stop or None], work / f"{n}_pullx.xvg", work / f"{n}_pullf.xvg")
        return judge.report(s, recs, d.name, extra=extra)
    finally:
        for k in (work, *folders.values()):
            shutil.rmtree(k)
        shutil.rmtree(d / f"trial_{tag}_judge_shadow", ignore_errors=True)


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
        jobs += [(k, None, 0) for k in have if not names or k in names]
        jobs += [(k, None, 11) for k in ("pr_semi", "sites_mesh", "bias_metad", "bias_walkers", "bias_opes", "pull_plate", "groups") if k in have and (not names or k in names)]
        jobs += [(k, None, -1) for k in ("prism", "sites_mesh") if k in have and (not names or k in names)]
        jobs += [(k, None, -2) for k in ("chains", "sites_mesh", "pr_semi", "pr_aniso", "groups", "intervals", "octahedron", "pull_plate") if k in have and (not names or k in names)]
        jobs += [(p.system, p, p.stop) for p in ALLOWED if not names or p.system in names]
    if "plants" in what:
        jobs += [(p.system, p, p.stop) for p in PLANTS if not names or any(k in p.name or k == p.system for k in names)]
    good = bad = 0
    for k, (name, p, stop) in enumerate(jobs):
        if k % n != i - 1:
            continue
        files.room()
        t = time.time()
        title = p.name if p else "a perfect engine" + (", judged from spot dumps" if stop == -1 else ", judged from frames 20 steps apart" if stop < 0 else f", stopped after {stop} steps" if stop else "")
        if name not in have:
            print(f"??   {name}: {title}: no such system", flush=True)
            bad += 1
            continue
        try:
            large = judge.tpr.read(have[name] / "run.tpr").natoms > BIG
            res = trial(have[name], f"{'p' if p else 's'}{k}", p, 2 if large else p.steps if p else 12, stop)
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
    print(f"{good} of {good + bad} right", flush=True)
    if book:
        book.write_text(json.dumps(found, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
