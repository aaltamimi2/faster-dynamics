#!/usr/bin/env python3
"""What the program aa_v3_md does by itself (ORION): restarts, a random seed, what it writes when, a box that shrinks, lists that overflow, a whole equilibration.

aa_v3_program_test.py PROGRAM SYSTEMS PARITY OUT [CASE ...]
  SYSTEMS, PARITY: the systems and the output of tests/aa_v3_stock_parity.py, whose text files are used here

  seed      ld-seed = -1, in two parts and in one: the same trajectory; a checkpoint is refused when the settings have changed
  backups   files of an older run are kept, and GMX_MAXBACKUP means what it means in stock
  records   the .edr has the steps of nstenergy and the last one, the .log those of nstlog, as in stock; also after a restart in between
  squeezed  a box that loses about 3 % of its edges under 5000 bar: the program plans new lists on its way, and the trajectory stays the one of a run without them
  overflow  the same under 20,000 bar and without new plans, until the box is too small for its lists: the run goes on from its last checkpoint and gets to the end
  small     boxes that get smaller faster than their lists can be planned anew: the next attempt gets more room, or the message says why there is none
  broken    a water that lies on another one: the message says what is wrong, and no broken frame is in the files
  crowded   pair lists with half the room they need: the program gives them more by itself, and the trajectory stays the one of a run with the usual room
  charmm_gui  the seven runs of a membrane from CHARMM-GUI (6.1 to 6.6 and 7), 20 steps each, every one from the .gro of the one before and only from text files
"""
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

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

    def run(self, mdp, name, *more, fresh=True, backups=None):
        for old in self.out.glob(f"{name}.*") if fresh else ():
            old.unlink()
        command = [self.program, "-f", mdp, "-c", self.of / "st.gro", "-p", self.system / "topol.top", "-deffnm", self.out / name, *more]
        env = {k: v for k, v in os.environ.items() if k != "GMX_MAXBACKUP"} | ({} if backups is None else {"GMX_MAXBACKUP": str(backups)})
        done = subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=600, env=env)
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


def backups(new):
    c, bad = new("opc", "water-opc"), []
    for old in c.out.glob("#old.*#"):
        old.unlink()
    there = lambda: sorted(f.name for f in c.out.glob("#old.*#"))  # noqa: E731
    # setting, exit code, backups per file after it
    for setting, code, count in ((None, 0, 0), (1, 0, 1), (1, 1, 1), (0, 1, 1), (-1, 0, 1), (None, 0, 2)):
        got, text = c.run(c.of / "text.mdp", "old", "-nsteps", 0, fresh=False, backups=setting)
        want = sorted(f"#old.{e}.{n}#" for e in ("aacpt", "edr", "gro", "log", "trr") for n in range(1, count + 1))
        if got != code or there() != want or (code and "GMX_MAXBACKUP" not in text):
            bad.append(f"GMX_MAXBACKUP = {setting}: exit {got}, backups {there()}, {text.strip().splitlines()[-1] if text.strip() else ''}")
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


def small(new):
    """The cutoff decides how much smaller this box may get before its lists no longer fit. It loses about 1 % of its edges in the 40 steps from a change to the new plan."""
    c, bad = new("opc", "water-opc"), []
    # room for 3 %, for 1.5 %, for 0.5 %: the exit code, the number of attempts, and what the program has to say
    for name, cutoff, code, attempts, words in (("room", 1.1, 0, 2, "Complete."), ("less", 1.245, 1, 2, "leaves room for lists that last until it is 1.5 % shorter, not more"),
                                                ("none", 1.28, 1, 1, "leaves hardly any room for the pair lists")):
        mdp = settings(c.of / "text.mdp", c.out / f"small_{name}.mdp", ref_p=5000, tau_p=0.25, **{**SQUEEZE, "rcoulomb": cutoff, "rvdw": cutoff})
        got, text = c.run(mdp, name, "-nsteps", 120)
        begun, last = 1 + text.count("Beginning again with lists for a smaller box"), text.strip().splitlines()[-1]
        print(f"  small: cutoff {cutoff} nm: exit {got} after {begun} attempts, new lists {text.count('new pair lists at step')} times; {last[:220]}")
        if (got, begun) != (code, attempts):
            bad.append(f"cutoff {cutoff}: exit {got} after {begun} attempts instead of {code} after {attempts}")
        if words not in (text if code == 0 else last):
            bad.append(f"cutoff {cutoff}: the end doesn't say '{words}'")
    return bad


def broken(new):
    c, bad = new("opc", "water-opc"), []
    mdp = settings(c.of / "text.mdp", c.out / "broken.mdp", nstxout=1, nstvout=1, nstfout=0, nstenergy=100, nstlog=100, nstcalcenergy=100, gen_vel="no")
    mdp.write_text(mdp.read_text() + "nstxout-compressed = 1\n")
    lines = (c.of / "st.gro").read_text().splitlines()
    for k in range(4):  # the last water gets the places of the first one, each atom 0.001 nm away
        a, b = lines[2 + k], len(lines) - 5 + k
        lines[b] = lines[b][:20] + f"{float(a[20:28]) + 0.001:8.3f}" + a[28:]
    (c.out / "st.gro").write_text("\n".join(lines) + "\n")
    c.of = c.out
    code, text = c.run(mdp, "hit", "-nsteps", 40)
    said, frames = text.strip().splitlines()[-1], oracle.read_trr(c.out / "hit.trr")
    steps = [int(f["step"]) for f in frames]
    wild = [n for n, f in zip(steps, frames) if not all(np.isfinite(f[k]).all() and np.abs(f[k]).max() < 1e4 for k in "xv")]
    print(f"  broken: exit {code}, frames of the steps {steps} in the .trr; {said[:200]}")
    if code != 1 or "is not finite" not in said:
        bad.append(f"exit {code}, and the message doesn't name the reason")
    if steps != [0] or wild:
        bad.append(f"the .trr should have the start and nothing else; broken are the frames of the steps {wild}")
    return bad


def crowded(new):
    c, bad = new("c27", "charmm"), []
    usual, tight = (c.run(c.of / "text.mdp", name, "-nsteps", 12, *more)[0] for name, more in (("usual", ()), ("tight", ("-listroom", 0.4))))
    if (usual, tight) != (0, 0):
        return [f"exit codes {usual} and {tight}"]
    told = re.search(r"a pair list was full right after planning; all of them have ([\d.]+) times", c.log("tight"))
    print(f"  crowded: {told[1] if told else 'no'} times the room of -listroom 0.4 were needed")
    if not told:
        bad.append("no list was full, so nothing is tested")
    return bad + parity.differences(c.out / "usual.trr", c.out / "tight.trr", 2e-6, 1e-3, 2e-4)


# The settings that CHARMM-GUI's membrane builder writes: run, dt, force constants of backbone, side chains, lipids and dihedrals
STAGES = [("6.1", 0.001, 4000, 2000, 1000, 1000), ("6.2", 0.001, 2000, 1000, 400, 400), ("6.3", 0.001, 1000, 500, 400, 200), ("6.4", 0.002, 500, 200, 200, 200),
          ("6.5", 0.002, 200, 50, 40, 100), ("6.6", 0.002, 50, 0, 0, 0), ("7", 0.002, None, None, None, None)]
COMMON = """integrator              = md
nstxout-compressed      = 10
nstxout                 = 10
nstvout                 = 10
nstfout                 = 10
nstcalcenergy           = 10
nstenergy               = 10
nstlog                  = 10
;
cutoff-scheme           = Verlet
nstlist                 = 20
rlist                   = 1.2
vdwtype                 = Cut-off
vdw-modifier            = Force-switch
rvdw_switch             = 1.0
rvdw                    = 1.2
coulombtype             = PME
rcoulomb                = 1.2
;
tcoupl                  = v-rescale
tc_grps                 = SOLU MEMB SOLV
tau_t                   = 1.0 1.0 1.0
ref_t                   = 303.15 303.15 303.15
;
constraints             = h-bonds
constraint_algorithm    = LINCS
;
nstcomm                 = 100
comm_mode               = linear
comm_grps               = SOLU_MEMB SOLV
"""
PRESSURE = """;
pcoupl                  = C-rescale
pcoupltype              = semiisotropic
tau_p                   = 5.0
compressibility         = 4.5e-5  4.5e-5
ref_p                   = 1.0     1.0
"""


def charmm_gui(new):
    """Here 14 peptides play the protein and the lipids. The restraints get their force constants from the .mdp, as there."""
    c, bad = new("mixr", "several-centres"), []
    top = (c.system / "topol.top").read_text()
    rows = [r.split() for r in top[top.index("[ atoms ]"):top.index("[ bonds ]")].splitlines()[1:]]
    atoms = [(int(r[0]), r[4]) for r in rows if r and r[0].isdigit()]
    kinds = lambda i, name: "POSRES_FC_BB " * 3 if name in ("N", "CA", "C", "O") else "0.0 0.0 POSRES_FC_LIPID" if i % 5 == 0 else "POSRES_FC_SC " * 3  # noqa: E731
    (c.out / "posre.itp").write_text("[ position_restraints ]\n" + "".join(f"{i:5d} 1 {kinds(i, name)}\n" for i, name in atoms if name[0] != "H"))
    head, section = top.split("#ifdef DIHRES\n", 1)
    section, tail = section.split("#endif", 1)
    # restrain.py puts phi0 far from the structure on purpose, in this order. Here it belongs near it, or the start has 300,000 kJ/mol too much.
    lines, away = section.splitlines(), (25, -25, 10, 7, 170, -170)
    for n, row in enumerate(k for k, line in enumerate(lines) if line[0] not in "[;"):
        f = lines[row].split()
        # The hydroxyl group of the serine points somewhere else in every copy, up to 99 degrees from one common target: 1,500 kJ/mol in one torsion, and some runs blew up.
        wide = "120" if dict(atoms)[int(f[2])] == "OG" else ("2.5", "0.0")[n % 2]
        lines[row] = " ".join([*f[:5], f"{(float(f[5]) - away[n % 6] + 180) % 360 - 180:.1f}", wide, "DIHRES_FC"])
    section = "\n".join(lines)
    (c.out / "topol.top").write_text(f"{head}#ifdef DIHRES\n{section}\n#endif{tail}")
    copies, size, total = 14, atoms[-1][0], int((c.system / "em.gro").read_text().splitlines()[1])
    groups = {"SOLU": (0, 7 * size), "MEMB": (7 * size, copies * size), "SOLV": (copies * size, total), "SOLU_MEMB": (0, copies * size), "SYSTEM": (0, total)}
    (c.out / "index.ndx").write_text("".join(f"[ {k} ]\n" + "\n".join(str(i + 1) for i in range(a, b)) + "\n" for k, (a, b) in groups.items()))

    def go(name, *start):
        for old in c.out.glob(f"{name}.*"):
            old.unlink() if old.suffix != ".mdp" else None
        done = subprocess.run([str(v) for v in (c.program, *start, "-deffnm", c.out / name, "-nsteps", 20)], capture_output=True, text=True, timeout=600)
        return done.returncode, (done.stdout + done.stderr).strip()

    before = c.system / "em.gro"
    for run, dt, bb, sc, lipid, dihedral in STAGES:
        name, npt = f"step{run}", run >= "6.3"
        define = f"define = -DPOSRES -DPOSRES_FC_BB={bb:.1f} -DPOSRES_FC_SC={sc:.1f} -DPOSRES_FC_LIPID={lipid:.1f} -DDIHRES -DDIHRES_FC={dihedral:.1f}\n" if bb is not None else ""
        velocities = "gen-vel = yes\ngen-temp = 303.15\ngen-seed = -1\n" if run == "6.1" else "continuation = yes\n"
        text = f"{define}dt = {dt}\nnsteps = 125000\n{COMMON}{PRESSURE * npt}{'refcoord_scaling = com' * (npt and bb is not None)}\n;\n{velocities}"
        twice = run == "6.3" and parity.NEW.exists()
        text += "ld-seed = 2026\n" * twice  # the files of CHARMM-GUI leave it out, then every run has its own
        (c.out / f"{name}.mdp").write_text(text)
        files = ["-f", c.out / f"{name}.mdp", "-c", before, "-p", c.out / "topol.top", "-n", c.out / "index.ndx", "-r", c.system / "ref.gro"]
        code, said = go(name, *files)
        if code:
            return bad + [f"{name}: exit {code}: {said.splitlines()[-1]}"]
        terms = open(c.out / f"{name}.edr", "rb").read()
        if ((b"Position Rest." in terms), (b"Dih. Rest." in terms)) != (bb is not None,) * 2:  # both columns are there as long as the input has such restraints, also with force constants of 0
            bad.append(f"{name}: wrong terms in the .edr")
        boxes = [[float(f["box"][d][d]) for d in range(3)] for f in oracle.read_trr(c.out / f"{name}.trr")]
        if (boxes[0] != boxes[-1]) != npt or boxes[-1][0] != boxes[-1][1]:
            bad.append(f"{name}: the box goes from {boxes[0]} to {boxes[-1]}")
        hot = re.findall(r"^ *20 +\d+\.\d+ .*$", c.log(name), re.M)
        print(f"  {name:8} {hot[-1].strip() if hot else said.splitlines()[-1]}")
        if twice:  # the same from a .tpr of a recent grompp, which has a centre for each of the two groups
            files[1] = c.out / f"{name}.mdp"
            parity.run(c.out, "grompp", parity.NEW, "-quiet", "-nobackup", "grompp", *files, "-maxwarn", "5", "-o", "tpr.tpr", "-po", "out.mdp")
            code, said = go("tpr_run", "-s", c.out / "tpr.tpr")
            bad += [f"{name} from a .tpr: {said.splitlines()[-1]}"] if code else [f"{name} from a .tpr: {b}" for b in parity.differences(c.out / "tpr_run.trr", c.out / f"{name}.trr", 2e-5, 2e-2, 1e-2)]
        before = c.out / f"{name}.gro"
    return bad


def main():
    program, systems, results, out = (Path(a).resolve() for a in sys.argv[1:5])
    cases = {f.__name__: f for f in (seed, backups, records, squeezed, overflow, small, broken, crowded, charmm_gui)}
    failed = 0
    for name in sys.argv[5:] or cases:
        bad = cases[name](lambda system, of: Case(program, systems, results, out / name, system, of))
        failed += bool(bad)
        print(f"{name:10} {'FAIL' if bad else 'PASS'}", *(f"\n      {b}" for b in bad), flush=True)
    print("FAIL" if failed else "PASS")
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
