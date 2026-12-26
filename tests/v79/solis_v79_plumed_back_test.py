#!/usr/bin/env python3
"""CG-V79, PL-8: PLUMED's forces on centres and contacts go back in one launch, with the pairs of the sums, or as before (GMX5X_PLUMED_BACK=apart). Every bit has to be the same (SOLIS)

  solis_v79_plumed_back_test.py PROGRAM OUT [variables] [changing]

PROGRAM         tests/v79/orion_v79_md.cu, built with -DWITH_PLUMED tests/v79/orion_v79_plumed.cpp
PLUMED_KERNEL   a PLUMED with our patch for the card
variables  each variable of orion_v79_plumed_card_test.py by itself under a force, a few steps, both ways
changing   120 steps with new lists, new orders and forces that come and go: a wall that is touched now and then, a restraint in every third step, hills.
           Both ways, threads in a random order, steps by themselves (-nograph), a list of the engine that is full, a short fault, a restart
"""
import concurrent.futures as cf, os, pathlib, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_plumed_card_test as card
import orion_v79_plumed_test as base
from orion_v79_stock_parity import ENV, SEMI, read_trr
import subprocess

FILES = ("md.trr", "md.edr", "COLVAR", "HILLS")
LONG = {**SEMI, "nsteps": "120", "nstlist": "10", "nsttcouple": "10", "nstpcouple": "10", "nstcomm": "10", "nstcalcenergy": "10", "nstenergy": "20", "nstxout": "20", "nstvout": "20", "nstfout": "20"}
SCRIPT = card.GROUPS + card.CENTRES + """d: DISTANCE ATOMS=a,b COMPONENTS
g: GYRATION ATOMS=A
k: COORDINATION GROUPA=A GROUPB=B R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=10
l: COORDINATION GROUPA=C R_0=0.6 NN=8 MM=16 NLIST NL_CUTOFF=1.3 NL_STRIDE=7
o: COORDINATION GROUPA=A GROUPB=B D_0=0.1 R_0=0.5 NN=5 MM=9 NLIST NL_CUTOFF=1.5 NL_STRIDE=10
i: COORDINATION GROUPA=C GROUPB=C R_0=0.55 NLIST NL_CUTOFF=1.2 NL_STRIDE=10
m: METAD ARG=d.z,k PACE=7 HEIGHT=2 SIGMA=0.3,4.0 GRID_MIN=-9,-50 GRID_MAX=9,3000 GRID_BIN=200,900 FILE=HILLS
u: UPPER_WALLS ARG=l AT=@WALL@ KAPPA=0.02 EXP=2
r: RESTRAINT ARG=g,o AT=0,0 SLOPE=900,30 STRIDE=3
PRINT ARG=* STRIDE=2 FILE=COLVAR FMT=%.12g
"""


def go(program, out, part, env=None, options=(), tpr="../md.tpr"):
    d = out / part
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        f.unlink()
    (d / "plumed.dat").write_text((out / "script").read_text())
    r = subprocess.run([str(program), "-s", tpr, "-deffnm", "md", "-plumed", "plumed.dat", *options], cwd=d, env={**ENV, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, timeout=900)
    (d / "log.txt").write_text(r.stdout)
    n = re.search(r"PLUMED's forces go back in (.*), (\d+) forces on contacts with the pairs of the sums, (\d+) with", r.stdout)
    return r.returncode, r.stdout, (n.group(1), int(n.group(2)), int(n.group(3))) if n else ("", 0, 0)


def different(out, a, b):
    """files with other bytes; the clock in the last column of HILLS doesn't count"""
    def read(p):
        return p.read_bytes() if p.exists() else b""
    bad = [f for f in FILES if read(out / a / f) != read(out / b / f)]
    return bad if read(out / a / "md.trr") else ["nothing written"]


def variables(program, root):
    def one(item):
        name, (lines, args, slopes, taken) = item
        n = len(args.split(","))
        script = card.GROUPS + lines + f"r: RESTRAINT ARG={args} AT={','.join(['0'] * n)} SLOPE={slopes}\nPRINT ARG=* FILE=COLVAR FMT=%.12g\n"
        out = base.prepare(root, "v_" + name, script, "cube", {**SEMI, "nsteps": "4", "nstxout": "1", "nstfout": "1", "nstvout": "1"})
        (out / "script").write_text(script)
        a, b = go(program, out, "one"), go(program, out, "apart", {"GMX5X_PLUMED_BACK": "apart"})
        bad = different(out, "one", "apart")
        contact = "COORDINATION" in lines
        right = a[2] == ("one launch", 4 if contact else 0, 1 if contact else 0) and b[2][0].startswith("launches of their own") and b[2][1:] == (0, 5 if contact else 0)
        return a[0] == b[0] == 0 and not bad and right, name, f"exit {a[0]} {b[0]}, {a[2]}, {b[2]}" + (f", other bytes: {' '.join(bad)}" if bad else ", the same bytes")
    with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
        yield from pool.map(one, card.VARIABLES.items())


def changing(program, root):
    out = base.prepare(root, "changing", "", "cube", LONG)
    # the wall stands where the variable is: a run without it tells
    (out / "script").write_text(SCRIPT.replace("@WALL@", "1e6"))
    code, text, _ = go(program, out, "free")
    if code:
        yield False, "changing: a run without the wall", text.strip()[-300:]
        return
    column = (out / "free/COLVAR").read_text().splitlines()[0].split()[2:].index("l")
    values = [float(line.split()[column]) for line in (out / "free/COLVAR").read_text().splitlines() if line[0] != "#"]
    turns = lambda v, at: sum((a > at) != (b > at) for a, b in zip(v, v[1:]))
    wall = round(max(values, key=lambda at: turns(values, at - 0.001)) - 0.001, 3)  # weak, and where the variable passes most often
    (out / "script").write_text(SCRIPT.replace("@WALL@", f"{wall:.3f}"))
    apart = {"GMX5X_PLUMED_BACK": "apart"}
    runs = {"one": ({}, ()), "apart": (apart, ()), "random": ({"CUDA_ON_CPU_SCATTER": "3"}, ()), "single": ({}, ("-nograph",)),
            "full": ({}, ("-fail", "50", "8")), "full_apart": (apart, ("-fail", "50", "8")), "fault": ({}, ("-fault", "40", "8", "1", "100", "0"))}
    with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
        done = dict(zip(runs, pool.map(lambda r: go(program, out, r, *runs[r]), runs)))
    code, text, n = done["one"]
    values = [float(line.split()[column]) for line in (out / "one/COLVAR").read_text().splitlines() if line[0] != "#"] if (out / "one/COLVAR").exists() else []
    yield (code == 0 and n[1] > 100 and n[2] > 20 and turns(values, wall) >= 6, "120 steps with forces that come and go",
           f"exit {code}, {n}, the wall is touched in {sum(v > wall for v in values)} of {len(values)} printed steps, {turns(values, wall)} changes" + ("" if code == 0 else ": " + text.strip()[-200:]))
    for run, (code, text, n) in done.items():
        if run == "one":
            continue
        other = "full" if run == "full_apart" else "one"
        bad = different(out, run, other)
        if run in ("full",):  # new plans with more room: the pairs of the engine's own forces are summed in another order then
            yield code == 0 and "back to this step" in text, f"{run}: goes back", f"exit {code}, {n}, {text.count('back to this step')} times back"
        else:
            yield code == 0 and not bad and (n[1] == 0) == ("apart" in run), f"{run} against {other}", f"exit {code}, {n}" + (f", other bytes: {' '.join(bad)}" if bad else ", the same bytes") + ("" if code == 0 else ": " + text.strip()[-200:])
        if run == "fault":
            yield text.count("CARD FAULT") == 1, f"{run}: it really was one", " ".join(l for l in text.splitlines() if "CARD FAULT" in l)[:160]
    # a restart: only without hills, the second run would read them all. At step 70, where PLUMED makes both kinds of lists anew: it always does so after a restart, and pairs just
    # beyond NL_CUTOFF count or not. In any other step the bits are others with GMX5X_PLUMED_CARD=0, too
    (out / "script").write_text("".join(l + "\n" for l in SCRIPT.replace("@WALL@", f"{wall:.3f}").splitlines() if not l.startswith("m: ")))
    for back, env in (("one", {}), ("apart", apart)):
        code, text, n = go(program, out, "restart_" + back, env, ("-restart", "70"))
        yield code == 0 and "same bits" in text, f"restart at step 70, {back}", f"exit {code}, {n}, " + " ".join(l for l in text.splitlines() if "restart at" in l)[:120]
    bad = different(out, "restart_one", "restart_apart")
    yield not bad, "restart, one against apart", "the same bytes" if not bad else " ".join(bad)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    failed = count = 0
    for name in sys.argv[3:] or ["variables", "changing"]:
        for good, what, more in {"variables": variables, "changing": changing}[name](program, root):
            print("ok  " if good else "FAIL", f"{what:44s} {more}", flush=True)
            failed, count = failed + (not good), count + 1
    print(f"{'FAIL' if failed else 'PASS'}: {count - failed} of {count}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
