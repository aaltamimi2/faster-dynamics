#!/usr/bin/env python3
"""CG-V79: several runs with PLUMED on one card take turns (ORION; orion_v79_turns.hpp)

  orion_v79_turns_test.py PROGRAM OUT

Three runs of 60 steps with hills in every step, first one after the other, then at the same time with turns. Every file has to be the same byte by byte, and every run has to have waited.
Turns must change nothing but the time when a run has the card. For tests/cuda_on_cpu; what they gain, only a real card can tell.
"""
import os, pathlib, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orion_v79_plumed_test import ENV, SCRIPTS, prepare

RUNS = int(os.environ.get("RUNS", 3))


def start(program, out, folder, name):
    at = out / folder
    at.mkdir(exist_ok=True)
    for old in at.iterdir():
        old.unlink()
    (at / "plumed.dat").write_text((out / "us" / "plumed.dat").read_text())
    env = {**ENV, "GMX5X_TURNS": name, "GMX5X_NATIVE": "graph"}
    return subprocess.Popen([program, "-s", str(out / "md.tpr"), "-deffnm", "md", "-plumed", "plumed.dat"], cwd=at, env=env, stdout=open(at / "out.txt", "w"), stderr=subprocess.STDOUT)


def main():
    program, root = str(pathlib.Path(sys.argv[1]).resolve()), pathlib.Path(sys.argv[2]).resolve()
    shape, settings, script = SCRIPTS["metad"]
    out = prepare(root, "turns", script, shape, {**settings, "nsteps": 60, "nstxout": 20, "nstvout": 20, "nstfout": 0, "nstenergy": 20})
    failed = 0

    def say(good, what, found=""):
        nonlocal failed
        failed += not good
        print(f"{'ok  ' if good else 'FAIL'} {what:70s} {found}", flush=True)

    alone = start(program, out, "alone", "0")
    say(alone.wait(600) == 0, "one run alone", (out / "alone/out.txt").read_text().strip().splitlines()[-1][:120])
    name = f"test-{os.getpid()}"
    runs = [start(program, out, f"run{i}", name) for i in range(RUNS)]
    codes = [r.wait(900) for r in runs]
    say(codes == [0] * RUNS, f"{RUNS} runs at the same time", f"exit codes {codes}")
    files = sorted(f.name for f in (out / "alone").iterdir() if f.name not in ("out.txt", "plumed.dat") and not f.name.endswith(".log"))
    for i in range(RUNS):
        at = out / f"run{i}"
        other = [f for f in files if not (at / f).exists() or (at / f).read_bytes() != (out / "alone" / f).read_bytes()]
        m = re.search(r"(\d+) turns taken over from other runs on this card, ([\d.]+) s", (at / "out.txt").read_text())
        say(not other and files != [], f"run {i}: the same files as alone", ", ".join(other) if other else " ".join(files))
        say(bool(m) and int(m[1]) >= 5, f"run {i}: it has waited for its turns", f"{m[1]} turns, {m[2]} s" if m else "none")
    print(f"{'FAIL' if failed else 'PASS'}: {failed} failed")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
