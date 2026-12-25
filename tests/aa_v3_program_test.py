#!/usr/bin/env python3
"""What the program aa_v3_md does by itself (ORION): restarts, a random seed, what it writes when, a box that shrinks, lists that overflow.

aa_v3_program_test.py PROGRAM SYSTEMS PARITY OUT [CASE ...]
  SYSTEMS, PARITY: the systems and the output of tests/aa_v3_stock_parity.py, whose text files are used here

  seed      ld-seed = -1, in two parts and in one: the same trajectory; a checkpoint is refused when the settings have changed
  records   the .edr has the steps of nstenergy and the last one, the .log those of nstlog, as in stock; also after a restart in between
  squeezed  a box that loses about 3 % of its edges under 5000 bar: the program plans new lists on its way, and the trajectory stays the one of a run without them
  overflow  the same under 20,000 bar and without new plans, until the box is too small for its lists: the run goes on from its last checkpoint and gets to the end
"""
import re
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aa_v3_stock_parity as parity  # noqa: E402

oracle = parity.oracle


def settings(source, target, **change):
    text = source.read_text()
    for key, value in change.items():
        key = key.replace("_", "-")
        text, n = re.subn(rf"^{key} *=.*$", f"{key} = {value}", text, flags=re.M)
        if n != 1:
            raise SystemExit(f"{source}: {key} is there {n} times")
    target.write_text(text)
    return target


class Case:
    def __init__(self, program, systems, results, out, system, of):
        self.program, self.out = program, out
        self.system, self.of = systems / system, results / of
        out.mkdir(parents=True, exist_ok=True)

    def run(self, mdp, name, *more, fresh=True):
        for old in self.out.glob(f"{name}.*") if fresh else ():
            old.unlink()
        command = [self.program, "-f", mdp, "-c", self.of / "st.gro", "-p", self.system / "topol.top", "-deffnm", self.out / name, *more]
        done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=600)
        (self.out / f"{name}.txt").write_text(done.stdout + done.stderr)
        return done.returncode, done.stdout + done.stderr

    def log(self, name):
        return (self.out / f"{name}.log").read_text()


def seed(new):
    c, bad = new("c27", "charmm"), []
    random = settings(c.of / "text.mdp", c.out / "random.mdp", ld_seed=-1)
    c.run(random, "two", "-nsteps", 3)
    c.run(random, "two", "-nsteps", 7, "-cpi", fresh=False)
    seeds = set(re.findall(r"ld-seed = (\d+)", c.log("two")))
    if len(seeds) != 1:
        return [f"seeds in the log: {sorted(seeds)}"]
    fixed = settings(c.of / "text.mdp", c.out / "fixed.mdp", ld_seed=seeds.pop())
    c.run(fixed, "one", "-nsteps", 7)
    # the same bytes up to the checkpoint, then the noise of FP32: a new part sorts the water anew
    bad += parity.differences(c.out / "one.trr", c.out / "two.trr", 2e-6, 1e-3, 2e-4)
    other = settings(random, c.out / "other.mdp", ref_p=2)
    code, text = c.run(other, "two", "-nsteps", 9, "-cpi", fresh=False)
    if code != 1 or "other run settings" not in text:
        bad.append(f"a checkpoint with other settings was taken (exit {code})")
    return bad


def records(new):
    c, bad = new("opc", "water-opc"), []
    mdp = settings(c.of / "text.mdp", c.out / "records.mdp", nstenergy=4, nstlog=3, nstcalcenergy=1, nstxout=5, nstvout=5, nstfout=0)
    frame = struct.pack(">dii", -2e10, -7777777, 5)
    for name, parts, log in (("one", (10,), [0, 3, 6, 9, 10]), ("two", (6, 10), None)):
        for k, last in enumerate(parts):
            code, text = c.run(mdp, name, "-nsteps", last, *(("-cpi",) if k else ()), fresh=not k)
            if code:
                return [f"exit {code}: {text.strip().splitlines()[-1]}"]
        edr = [struct.unpack(">q", part[8:16])[0] for part in (c.out / f"{name}.edr").read_bytes().split(frame)[1:]]
        if edr != [0, 4, 8, 10]:  # a new part cuts the last step of the one before off, because it repeats it
            bad.append(f"{name}.edr has the steps {edr}")
        have = [int(v) for v in re.findall(r"^ *(\d+) +\d+\.\d{3} +-?\d", c.log(name), re.M)]
        if log and have != log:
            bad.append(f"{name}.log has the steps {have}, not {log}")
    return bad


SQUEEZE = dict(rcoulomb=0.9, rvdw=0.9, fourier_nx=40, fourier_ny=40, fourier_nz=40, nstcomm=10, nstxout=20, nstvout=20, nstfout=0, nstenergy=20, nstcalcenergy=20, nstlog=20,
               nsttcouple=10, nstpcouple=10)


def squeezed(new):
    c, bad = new("opc", "water-opc"), []
    mdp = settings(c.of / "text.mdp", c.out / "squeezed.mdp", ref_p=5000, tau_p=0.25, **SQUEEZE)
    codes = c.run(mdp, "follow", "-nsteps", 120)[0], c.run(mdp, "keep", "-nsteps", 120, "-keepplan")[0]
    if codes != (0, 0):
        return [f"exit codes {codes}"]
    first, last = (f["box"][0][0] for f in (oracle.read_trr(c.out / "follow.trr")[i] for i in (0, -1)))
    plans = c.log("follow").count("new pair lists at step"), c.log("keep").count("new pair lists at step")
    print(f"  squeezed: the box goes from {first:.4f} to {last:.4f} nm, new lists {plans[0]} and {plans[1]} times")
    if not (plans[0] >= 1 and plans[1] == 0):
        bad.append(f"new lists {plans[0]} and {plans[1]} times")
    return bad + parity.differences(c.out / "follow.trr", c.out / "keep.trr", 2e-3, 2e-1, 1e9)


def overflow(new):
    c, bad = new("opc", "water-opc"), []
    mdp = settings(c.of / "text.mdp", c.out / "overflow.mdp", ref_p=20000, tau_p=0.3, **{**SQUEEZE, "rcoulomb": 1.0, "rvdw": 1.0})  # soon too small for its bricks
    code, text = c.run(mdp, "over", "-nsteps", 160, "-keepplan", "-cpt", 0.02)
    log = c.log("over")
    again = log.count("Going on from the last checkpoint with new pair lists")
    steps = [int(f["step"]) for f in oracle.read_trr(c.out / "over.trr")]
    print(f"  overflow: exit {code}, went on from a checkpoint {again} times; frames {steps}")
    if code != 0 or "Complete." not in log:
        bad.append(f"exit {code}: {text.strip().splitlines()[-1] if text.strip() else ''}")
    if again < 1:
        bad.append("the lists lasted, so nothing is tested")
    if steps != list(range(0, 161, 20)):
        bad.append(f"frames of the steps {steps}")
    return bad


def main():
    program, systems, results, out = (Path(a).resolve() for a in sys.argv[1:5])
    cases = {f.__name__: f for f in (seed, records, squeezed, overflow)}
    failed = 0
    for name in sys.argv[5:] or cases:
        bad = cases[name](lambda system, of: Case(program, systems, results, out / name, system, of))
        failed += bool(bad)
        print(f"{name:10} {'FAIL' if bad else 'PASS'}", *(f"\n      {b}" for b in bad), flush=True)
    print("FAIL" if failed else "PASS")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
