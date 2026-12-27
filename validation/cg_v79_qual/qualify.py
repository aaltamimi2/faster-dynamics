#!/usr/bin/env python3
"""Whole workflows on one card: the boxes of archetypes.py run as a user runs them, and stock's tools read what comes out.

    qualify.py run STOCK OUT [NAME ...]                  needs the card
    qualify.py check STOCK OUT CARD.json [NAME ...]      receipt workflow/CARD.json for the gate
    qualify.py selftest FOLDER OUT                       planted errors; FOLDER has md.{tpr,edr,xtc,cpt,log} of any finished run

STOCK/NAME/run.{tpr,edr}: input and energies of stock's own 10 ns, as the package of package.py brings them back.
A finished box isn't repeated; one that was cut off by a time limit starts again, and what it had written stays as NAME.cut1.
The launcher of the release gets the same command again and again, as from a queue:
    start     stock's run input; SIGTERM, FIRST seconds after the first frame, has to give a checkpoint and exit code 99
    resume    goes on from the checkpoint until the 10 ns (UNTIL: some boxes run longer) are complete: 99 after each further SIGTERM (every SLICE seconds), 0 at the end
    extend    200 ps more with gmx convert-tpr -extend: exit code 0
    each      nothing_repeated: the universal loop had no flag that was gone when it repeated the steps (card_faults: a short fault of the card, or a race between our own kernels; also those that V79.1 only notes in the log, plumed_kit.uncounted())
    read      stock's gmx dump and gmx check read the files: no frame missing or twice, all numbers finite, no warnings, the same averages as stock

Averages: a difference counts if it is larger than TOLERANCE and stands out from the noise with 20, 10 and 5 blocks per run (Welch's t-test, one false alarm in 100 receipts).
Coulomb is the sum of the direct and the mesh part, because each program divides the charges' energy in its own way. The error of stock's coarse mesh (MESH_ERROR) is taken out of stock's sum.

Environment: LAUNCHER = command of the release (".../gmx5x_hpc_run.sh" or "apptainer run --nv IMAGE.sif"), GMX = stock's gmx, ENGINE = more settings, IMAGE_SHA256,
             FIRST (default 2: a fast card needs only 5 s for the smaller boxes) and SLICE (40) seconds, LOCK = file that stays locked during every start."""
import collections
import fcntl
import json
import math
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census  # noqa: E402
from cg_v79_release_qual_gate import older_lists  # noqa: E402
from plumed_kit import NATIVE, closing, repeats, step_of  # noqa: E402

EXTRA = 200                                            # ps of the extension
UNTIL = {"TINY_1": 200000, "TINY_2": 200000}           # ps instead of stock's 10 ns: in a box this small V78 stopped at one list in about 80,000, which a short run rarely shows
SMALL = ("TINY_2",)                              # V78 takes this input, but its bricks can overflow in a box of 5.4 nm: the program has to avoid them by itself, with V79's own loop or with V78's older lists
TOLERANCE = {"Temperature": 0.3, "Pressure": 1.0}      # K, bar
SHARE = 0.002                                          # of stock's value, for energies, density and box
NAMES = ["Bond", "Angle", "LJ (SR)", "Coulomb", "Potential", "Temperature", "Pressure", "Density", "Box-X", "Box-Y", "Box-Z"]
# kJ/mol, stock's sum with the mesh it had chosen minus the sum with a fine one (0.08 nm, order 10, cutoff 1.6 nm, ewald-rtol 1e-7): mean over the six frames of stock's own 10 ns, unmodified GROMACS on a CPU
# (mdrun -rerun). Standard errors 0.1 to 0.4, ION_1 1.8. The mesh that V79 chooses is off by 0.2 to 1.2 there, in ION_1 by 32.
MESH_ERROR = {"BRANCH_1": -72.6, "FILM_1": -11.0, "ION_1": -884.1, "NET_1": -18.9, "PELY_1": -89.7, "SLAB_1": -61.3, "TINY_1": -2.9, "TINY_2": -2.9}
Energies = collections.namedtuple("Energies", "steps names value mean")


def gmx(*args):
    return subprocess.run([os.environ.get("GMX", "gmx"), "-quiet", *map(str, args)], capture_output=True, text=True)


# ------------------------------------------------------------------------------------------------ running

def start(w, tpr, seconds, first):
    """One start of the launcher, with SIGTERM after some seconds, counted from the first frame of a new run: exit code, whether it was stopped, the lines of closing()."""
    n = len(list(w.glob("out.*")))
    env = {**os.environ, "GMX_MAXBACKUP": "-1", **dict(q.split("=", 1) for q in os.environ.get("ENGINE", "").split()), **NATIVE}
    env.pop("GMX", None)
    with open(os.environ.get("LOCK", w / "lock"), "a") as lock, open(w / f"out.{n:02d}", "w") as log:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = subprocess.Popen([*shlex.split(os.environ["LAUNCHER"]), "mdrun", "--cpt-file", "run.cpt", "-s", tpr, "-deffnm", "run", "-pin", "off"], cwd=w, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stopped, frames, limit = False, w / "run.xtc", time.monotonic() + 600
        while first and p.poll() is None and time.monotonic() < limit and not (frames.exists() and frames.stat().st_size):
            time.sleep(0.05)
        try:
            p.wait(seconds)
        except subprocess.TimeoutExpired:
            stopped = True
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:          # a run that ignores SIGTERM
                os.killpg(p.pid, 9)
                p.wait()
    return p.returncode, stopped, *closing(w / f"out.{n:02d}", w / "run.log")


def no_bricks(route):
    return " loop=universal" in route or older_lists(route)


def run(stock, out, name):
    w = out / name
    if (w / "stages.json").exists():
        print(f"{name}: there already")
        return 0
    if w.exists():                                     # the time limit of a queue came in the middle of this box: it starts again, what it had written stays for a look
        w.rename(out / f"{name}.cut{len(list(out.glob(f'{name}.cut*'))) + 1}")
        print(f"{name}: was cut off, starts again", flush=True)
    w.mkdir(parents=True)
    first, slice_ = float(os.environ.get("FIRST", 2)), float(os.environ.get("SLICE", 40))
    stages, done, tpr = [], 0, (stock / name / "run.tpr").resolve()
    longer = w / "longer.tpr"
    if name in UNTIL:
        given, tpr = tpr, (w / "given.tpr").resolve()
        if (p := gmx("convert-tpr", "-s", given, "-until", UNTIL[name], "-o", tpr)).returncode:
            sys.exit(f"{name}: gmx convert-tpr failed:\n{p.stderr[-800:]}")
    if (p := gmx("convert-tpr", "-s", tpr, "-extend", EXTRA, "-o", longer)).returncode:
        sys.exit(f"{name}: gmx convert-tpr failed:\n{p.stderr[-800:]}")
    for stage, file in ("start", tpr), ("resume", tpr), ("extend", longer.resolve()):
        while True:
            code, stopped, path, route = start(w, file, first if stage == "start" else slice_, stage == "start")
            step = step_of(w / "run.cpt") if (w / "run.cpt").exists() else 0
            stages.append({"name": stage, "exit_code": code, "expected_exit_code": 99 if stopped or stage == "start" else 0, "steps": step - done, "path_end": path, "route": route,
                           "facts": {"nothing_repeated": repeats(path) == 0, **({"no_bricks": no_bricks(route)} if name in SMALL else {})}})
            print(f"{name:9s}{stage:7s} exit code {code}, step {done:,d} to {step:,d}", flush=True)
            done = step
            if stage == "start" or code != 99 or len(stages) > 60:
                break
        if code != stages[-1]["expected_exit_code"]:
            break
    (w / "stages.part").write_text(json.dumps(stages, indent=1))
    (w / "stages.part").replace(w / "stages.json")     # it says that the box is finished, so it's there as a whole or not at all
    return int(any(q["exit_code"] != q["expected_exit_code"] for q in stages))


# ------------------------------------------------------------------------------------------------ reading

def energies(edr):
    """All frames of an energy file: the values, and the averages since the frame before."""
    return table(gmx("dump", "-e", edr).stdout)


def table(text):
    steps, sums, rows, names, row = [], [], [], [], None
    for line in text.splitlines():
        if m := re.search(r"time:.*step:\s+(\d+)", line):
            steps.append(int(m.group(1)))
            row = {}
            rows.append(row)
        elif m := re.search(r"sum steps:\s+(\d+)", line):
            sums.append(int(m.group(1)))
        elif row is not None and (m := re.match(r"\s*(\S.*?)\s\s+([-+.\deEnaif]+)(?:\s+([-+.\deEnaif]+)\s+([-+.\deEnaif]+))?$", line)) and m.group(1) != "Component":
            row[m.group(1)] = (float(m.group(2)), float(m.group(4)) if m.group(4) else None)
    if len(rows) != len(sums):
        raise ValueError(f"{len(rows)} energy frames, but {len(sums)} counts of steps")
    for r in rows:
        parts = [r[n] for n in ("Coulomb (SR)", "Coul. recip.") if n in r]
        if parts:
            r["Coulomb"] = sum(p[0] for p in parts), None if None in [p[1] for p in parts] else sum(p[1] for p in parts)
    names = [n for n in NAMES if n in rows[0]] if rows else []
    value = np.array([[r[n][0] for n in names] for r in rows])
    mean = np.array([[r[n][1] / k if k and r[n][1] is not None else r[n][0] for n in names] for r, k in zip(rows, sums)])
    return Energies(np.array(steps), names, value, mean)


def critical(alpha, dof):
    """|t| that chance exceeds with probability alpha (Hill's expansion, better than 2 % from 8 degrees of freedom on)."""
    z = -statistics.NormalDist().inv_cdf(alpha / 2)
    return z + (z ** 3 + z) / (4 * dof) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * dof ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * dof ** 3)


def compare(stock, engine, comparisons, mesh_error=0.0):
    """{name: [stock, engine, standard error, how far beyond chance]}; beyond 1 at all block lengths and out of tolerance = a difference, and so is a quantity that the engine didn't write."""
    out, wrong = {}, [n for n in stock.names if n not in engine.names]
    for name in [n for n in stock.names if n in engine.names]:
        a, b = (e.mean[1:, e.names.index(name)] for e in (stock, engine))
        a = a - mesh_error if name == "Coulomb" else a
        beyond, errors = [], []
        for blocks in 20, 10, 5:
            (ma, va), (mb, vb) = ((m.mean(), m.var(ddof=1) / blocks) for m in (np.array([q.mean() for q in np.array_split(x, blocks)]) for x in (a, b)))
            error = math.sqrt(va + vb)
            dof = (va + vb) ** 2 / ((va ** 2 + vb ** 2) / (blocks - 1)) if error else 1
            errors.append(error)
            beyond.append(abs(mb - ma) / error / critical(0.01 / comparisons, dof) if error else (0.0 if ma == mb else math.inf))
        out[name] = [round(float(q), 6) for q in (a.mean(), b.mean(), max(errors), min(beyond))]
        if not min(beyond) <= 1 and not abs(b.mean() - a.mean()) <= TOLERANCE.get(name, SHARE * abs(a.mean())):
            wrong.append(name)
    return out, wrong


def read(stock, w, comparisons, mesh_error=0.0, stem="run"):
    """The facts about the files of one finished run."""
    ir, end = census.Census(w / "longer.tpr").ir, last_step(w / "longer.tpr")
    every, frames = int(ir["nstenergy"]), int(ir["nstxout-compressed"])
    e = energies(w / f"{stem}.edr")
    text = gmx("check", "-f", w / f"{stem}.xtc").stderr
    coords = re.search(r"^Coords\s+(\d+)(?:\s+([\d.]+))?", text, re.M)
    log = "".join(open(f, errors="replace").read() for f in [w / f"{stem}.log", *w.glob("out.*")])
    n = len(stock.steps)
    ten = Energies(e.steps[:n], e.names, e.value[:n], e.mean[:n])           # as long as stock's run
    averages, wrong = compare(stock, ten, comparisons, mesh_error) if len(ten.steps) > 20 and np.isfinite(ten.mean).all() else ({}, ["too few numbers"])
    return {"steps_reached": step_of(w / f"{stem}.cpt") == end,
            "energies_complete": e.steps.tolist() == list(range(0, end + 1, every)),
            "energies_finite": bool(np.isfinite(e.value).all() and np.isfinite(e.mean).all()),
            "trajectory_complete": bool(coords) and int(coords.group(1)) == end // frames + 1 and "don't match" not in text,
            "no_lincs_warnings": "LINCS WARNING" not in log, "no_pressure_warnings": "Pressure scaling more than" not in log,
            "averages_like_stock": not wrong}, averages, wrong


def last_step(tpr):
    ir = census.Census(tpr).ir
    return int(ir["nsteps"]) + int(ir["init-step"])


def progress(stages, last):
    """Every start has to go on from its checkpoint. If SIGTERM comes just as the run ends, the launcher still answers 99, and the next start of the queue finds nothing left to do and ends with 0."""
    done = 0
    for s in stages:
        s["facts"]["checkpoint_goes_on"] = s["steps"] > 0 or (s["name"], s["exit_code"], done) == ("resume", 0, last)
        done += s["steps"]


def check(stock, out, receipt, wanted):
    cases, bad = {}, 0
    comparisons = len(NAMES) * len(wanted)
    for name in wanted:
        w = out / name
        stages = json.load(open(w / "stages.json"))
        progress(stages, last_step(w / "given.tpr" if name in UNTIL else stock / name / "run.tpr"))
        complete = stages[-1]["name"] == "extend" and stages[-1]["exit_code"] == 0
        facts, averages, wrong = read(energies(stock / name / "run.edr"), w, comparisons, MESH_ERROR.get(name, 0.0)) if complete else ({"all_stages_done": False}, {}, [])
        stages.append({"name": "read", "engine": False, "exit_code": 0, "facts": facts})
        false = [s["name"] + ": " + k for s in stages for k, v in s["facts"].items() if not v] + [f"{s['name']}: exit code {s['exit_code']}" for s in stages if s["exit_code"] != s.get("expected_exit_code", 0)]
        ok = not false
        bad += not ok
        cases[name] = {"tpr_sha256": census.census(stock / name / "run.tpr")["sha256"], "stages": stages, "averages": averages}
        top = max(averages, key=lambda k: averages[k][3], default=None)
        print(f"{name:9s}{'PASS' if ok else 'FAIL'}  {sum(s.get('steps', 0) for s in stages):,d} steps in {len(stages) - 1} starts" + (f", largest difference {top}: {averages[top][0]:g} against {averages[top][1]:g}, {averages[top][3]:.2f} of the limit" if top else "")
              + ("" if ok else f", not true: {', '.join(false)} {', '.join(wrong)}"), flush=True)
    json.dump({"card": pathlib.Path(receipt).stem, "image_sha256": os.environ.get("IMAGE_SHA256", ""), "cases": cases}, open(receipt, "w"), indent=1)
    return bad


# ------------------------------------------------------------------------------------------------ self-test

def selftest(folder, out):
    """Two halves of a finished run have to agree, planted errors have to be found, and chance alone may not raise an alarm."""
    e, wrong = energies(folder / "md.edr"), 0
    n = (len(e.steps) - 1) // 2
    part = lambda a, z, f=lambda m: m: Energies(e.steps[a:z], e.names, f(e.value[a:z].copy()), f(e.mean[a:z].copy()))
    first = part(0, n + 1)

    def tell(ok, text):
        nonlocal wrong
        wrong += not ok
        print(f"{'ok    ' if ok else 'WRONG '} {text}")

    def shift(name, by, factor=1.0):
        def f(m):
            m[:, e.names.index(name)] = m[:, e.names.index(name)] * factor + by
            return m
        return f

    tell(not compare(first, part(n, 2 * n + 1), 143)[1], "two halves of one run agree")
    for name, by, factor in ("Temperature", 1.0, 1), ("Density", 0, 0.996), ("LJ (SR)", 0, 1.004), ("Coulomb", 20, 1), ("Pressure", 30, 1), ("Box-Z", 0, 1.003):
        tell(compare(first, part(n, 2 * n + 1, shift(name, by, factor)), 143)[1] == [name], f"found: {name} {by:+g}" if by else f"found: {name} x {factor}")
    rng, false, trials = np.random.default_rng(3), 0, 400
    for _ in range(trials):                                                                 # slow noise: correlated over a tenth of a block
        a, b = (np.convolve(rng.normal(size=2100), np.ones(10) / 10, "valid")[:2001, None] * 0.01 + 1 for _ in range(2))
        q = [Energies(None, ["Density"], x, x) for x in (a, b)]
        false += compare(*q, 1)[0]["Density"][3] > 1
    tell(false <= 0.03 * trials, f"noise alone: {false} of {trials} beyond the limit of a single comparison (1 % allowed for)")

    text = gmx("dump", "-e", folder / "md.edr").stdout                                      # the charges: another division into direct and mesh part, and a file without them

    def divided(direct, mesh):
        lines, k = [], 0
        for line in text.splitlines():
            k = int(m.group(1)) if (m := re.search(r"sum steps:\s+(\d+)", line)) else k
            if m := re.match(r"\s*(Coulomb \(SR\)|Coul\. recip\.)\s+(\S+)(?:\s+(\S+)\s+(\S+))?$", line):
                by = direct if m.group(1) == "Coulomb (SR)" else mesh
                line = f"  {m.group(1)}  {float(m.group(2)) + by:.9e}" + (f"  {m.group(3)}  {float(m.group(4)) + k * by:.9e}" if m.group(4) else "")
            lines.append(line)
        return table("\n".join(lines))

    apart, whole = divided(-600, 600), e.names.index("Coulomb")
    both = [sum(float(q) for q in re.findall(rf"^\s*{n}\s+(\S+)", text, re.M)[:1]) for n in (r"Coulomb \(SR\)", r"Coul\. recip\.")]
    tell(all(both) and abs(e.value[0, whole] - sum(both)) < 1e-3, f"Coulomb is the sum of both parts: {both[0]:g} and {both[1]:g}")
    tell(np.allclose(apart.mean, e.mean, rtol=0, atol=2e-3) and not compare(e, apart, 143)[1], "passed: another division into direct and mesh part")
    tell(compare(e, divided(-600, 620), 143)[1] == ["Coulomb"], "found: only one of the parts wrong")
    rest = [i for i in range(len(e.names)) if i != whole]
    tell(compare(e, Energies(e.steps, [e.names[i] for i in rest], e.value[:, rest], e.mean[:, rest]), 143)[1] == ["Coulomb"], "found: a file without the charges' energy")
    x, y = (rng.normal(size=(501, 1)) * 20 - 2500 for _ in range(2))
    charges = lambda m, more=0.0: Energies(None, ["LJ (SR)", "Coulomb", "Density"], *[np.column_stack([m[::-1] * 40, m + more, m[::-1] / 3])] * 2)
    for text, a, b, error, want in (("stock's mesh error of 1 % taken out", charges(x, -25), charges(y), -25, []), ("stock's mesh error forgotten", charges(x, -25), charges(y), 0, ["Coulomb"]),
                                    ("an engine with stock's mesh error", charges(x, -25), charges(y, -25), -25, ["Coulomb"])):
        tell(compare(a, b, 143, error)[1] == want, f"{'found' if want else 'passed'}: {text}")
    for text, steps, want in (("stopped, resumed, extended", [("start", 99, 100), ("resume", 99, 500), ("resume", 0, 400), ("extend", 0, 10)], []),
                              ("SIGTERM just as the run ended", [("start", 99, 100), ("resume", 99, 900), ("resume", 0, 0), ("extend", 0, 10)], []),
                              ("a start that did nothing before the end", [("start", 99, 100), ("resume", 99, 0), ("resume", 0, 900), ("extend", 0, 10)], [1]),
                              ("a run that ended too soon", [("start", 99, 100), ("resume", 99, 800), ("resume", 0, 0), ("extend", 0, 10)], [2]),
                              ("an extension without a step", [("start", 99, 100), ("resume", 0, 900), ("extend", 0, 0)], [2])):
        stages = [{"name": a, "exit_code": b, "steps": c, "facts": {}} for a, b, c in steps]
        progress(stages, 1000)
        tell([i for i, s in enumerate(stages) if not s["facts"]["checkpoint_goes_on"]] == want, f"{'found' if want else 'passed'}: {text}")

    # the whole way with a launcher that only copies files: SIGTERM, start again, extend; then broken files
    fake = out / "launcher.sh"
    out.mkdir(parents=True)
    begin = "GMX5X_ROUTE asked=auto loop=universal code=input\n"
    a, b, old, new = out / "a.out", out / "a.log", begin + "GMX5X_PATH loop=universal\nGMX5X_PATH_END loop=universal flags=0x0\n", begin + "GMX5X_PATH loop=universal\n"
    for text, log, want in (("GMX5X_PATH_END flags=0x4\n", "x\n", "0x4"), ("", "x\n" + old, "0x0"), ("", "x\n" + old + new, ""), ("", "x\n" + old + begin, ""), ("", "x\n" + old + new + "GMX5X_PATH_END flags=0x2\n", "0x2"), ("", "x\n", "")):
        a.write_text(text), b.write_text(log)
        got, route = closing(a, b)
        tell((got.endswith("flags=" + want) if want else got == "") and ("loop=universal" in route) == ("ROUTE" in log), f"last line of the engine: {want or 'none'}")
    for line, want in (("flags=0x0 fallbacks=0", 0), ("loop=universal flags=0x0 card_faults=0", 0), ("loop=universal flags=0x0 card_faults=2 card_MB=62", 2), ("loop=universal flags=0x0", math.inf),
                       ("loop=universal flags=0x0 card_faults=1 uncounted_repeats=2", 3)):
        tell(repeats("GMX5X_PATH_END " + line) == want, f"repeated steps in '{line}': {want}")
    tell(repeats("") == math.inf, "repeated steps without a last line: not known")
    a.write_text("")
    for note, want in (("\"a constraint isn't held\" didn't come again when the same steps were repeated, but there are forces of up to 9e+03 kJ/(mol nm)", 1), ("a constraint isn't held; the same steps once more, to see whether it comes again", 0),
                       ("a block has waited in vain for others of the same launch. This card or driver may start them in another order than all others so far. The same steps again, and the mesh gets separate launches from here on", 1)):
        b.write_text(f"x\n{begin}GMX5X_PATH loop=universal\nGMX5X_V79 step 40: {note}. The run goes on\nGMX5X_PATH_END loop=universal flags=0x0 card_faults=0\n")
        tell(repeats(closing(a, b)[0]) == want, f"steps repeated, only noted in the log: {want}")
    say = "GMX5X_ROUTE asked=auto loop="
    for route, want in ((say + "universal code=box-height 5.35 nm now", True), (say + "universal code=checkpoint the run began on this loop", True), (say + "classic code=low-box GMX5X_NB=i16, 5.35 nm now", True),
                        (say + "classic", False), (say + "classic code=low-box GMX5X_NB=shd, 5.35 nm now", False), ("GMX5X_ROUTE asked=classic loop=classic", False), ("", False)):
        tell(no_bricks(route) == want, f"{'without' if want else 'maybe with'} V78's bricks: {route[12:70] or 'no line'}")
    fake.write_text(f"""#!/bin/bash
[ "$GMX5X_REQUIRE_NATIVE" = 1 ] || {{ echo "NOTICE: GROMACS's own code runs it now"; echo > run.xtc; exit 0; }}
[ -e {shlex.quote(str(out / "refuse"))} ] && {{ echo "GMX5X_V79 REFUSE code=test"; exit 1; }}
n=$(ls out.* | wc -l); f={shlex.quote(str(folder.resolve()))}
[ "$n" = 1 ] && {{ echo > run.xtc; trap 'cp "$f/eq.cpt" run.cpt; echo GMX5X_PATH_END flags=0x0; exit 99' TERM; for i in $(seq 100); do sleep 0.1; done; }}
for q in edr xtc cpt log; do cp "$f/md.$q" run.$q; done; echo "GMX5X_PATH_END flags=0x0"
""")
    fake.chmod(0o755)
    os.environ.update(LAUNCHER=str(fake), FIRST="1", SLICE="20", ENGINE="GMX5X_REQUIRE_NATIVE=0")       # from outside nobody can allow GROMACS's own code
    stock = out / "stock"
    (stock / "BOX").mkdir(parents=True)
    for q in "tpr", "edr":
        (stock / "BOX" / f"run.{q}").write_bytes((folder / f"md.{q}").read_bytes())
    for i in 1, 2:                                                                          # cut off twice, both times with a first output that the launcher would count
        (out / "BOX").mkdir()
        (out / "BOX" / "out.00").write_text(f"cut {i}")
        if i == 1:
            (out / "BOX").rename(out / "BOX.cut1")
    code = run(stock, out, "BOX")
    tell([(out / f"BOX.cut{i}" / "out.00").read_text() for i in (1, 2)] == ["cut 1", "cut 2"] and "cut" not in (out / "BOX" / "out.00").read_text(), "a box that was cut off starts again, and its old files stay")
    before = (out / "BOX" / "stages.json").read_bytes()
    tell(run(stock, out, "BOX") == 0 and (out / "BOX" / "stages.json").read_bytes() == before and not (out / "BOX.cut3").exists(), "a finished box isn't repeated")
    stages = json.load(open(out / "BOX" / "stages.json"))
    tell(code == 0 and [(s["name"], s["exit_code"]) for s in stages] == [("start", 99), ("resume", 0), ("extend", 0)], "stopped, resumed, extended")
    (out / "refuse").touch()
    (stock / "REFUSED").mkdir()
    (stock / "REFUSED" / "run.tpr").write_bytes((folder / "md.tpr").read_bytes())
    code = run(stock, out, "REFUSED")
    tell(code == 1 and [(s["exit_code"], s["path_end"]) for s in json.load(open(out / "REFUSED" / "stages.json"))] == [(1, "")], "found: a box that the engine refuses, after one start and without GROMACS's own code")
    (out / "refuse").unlink()
    base = energies(stock / "BOX" / "run.edr")
    facts = lambda: {k for k, v in read(base, out / "BOX", 11)[0].items() if not v}
    tell(facts() == {"steps_reached", "energies_complete"} | ({"trajectory_complete"} if EXTRA >= 20 else set()), "found: the extension wrote nothing")
    (out / "BOX" / "longer.tpr").write_bytes((folder / "md.tpr").read_bytes())             # from here on as if there were no extension
    tell(not facts(), "files of a finished run are complete")
    log = out / "BOX" / "run.log"
    log.write_text(log.read_text(errors="replace") + "\nStep 5, time 0.1 (ps)  LINCS WARNING\n")
    tell(facts() == {"no_lincs_warnings"}, "found: a LINCS warning")
    return wrong


def main():
    a = sys.argv[1:]
    if len(a) > 2 and a[0] == "run":
        stock, out = pathlib.Path(a[1]), pathlib.Path(a[2])
        return sum(run(stock, out, n) for n in a[3:] or sorted(q.parent.name for q in stock.glob("*/run.tpr")))
    if len(a) > 3 and a[0] == "check":
        stock, out = pathlib.Path(a[1]), pathlib.Path(a[2])
        return check(stock, out, a[3], a[4:] or sorted(q.parent.name for q in out.glob("*/stages.json")))
    if len(a) == 3 and a[0] == "selftest":
        return selftest(pathlib.Path(a[1]), pathlib.Path(a[2]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
