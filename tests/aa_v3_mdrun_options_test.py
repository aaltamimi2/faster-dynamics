#!/usr/bin/env python3
"""AA-v3: `aa_v3_md mdrun ...` takes the command line of gmx mdrun and does the same run as with the program's own options (ORION).

  aa_v3_mdrun_options_test.py PROGRAM OUT INPUT.tpr REFUSED.tpr [GROMACS.cpt]

INPUT      an all-atom input, a small box
REFUSED    an input that this program can't run, a coarse-grained one for example
GROMACS    a checkpoint of gmx mdrun. Runs of a few steps only: about a minute on the CPU emulator
"""
import os, pathlib, re, shutil, signal, subprocess, sys, time

PROGRAM, OUT, INPUT, REFUSED = (pathlib.Path(a).resolve() for a in sys.argv[1:5])
CPT = pathlib.Path(sys.argv[5]).resolve() if len(sys.argv) > 5 else None
OWN = {"state.cpt": "md.aacpt", "traj.trr": "md.trr", "traj_comp.xtc": "md.xtc", "ener.edr": "md.edr", "confout.gro": "md.gro"}
bad = count = 0


def check(good, what, more=""):
    global bad, count
    count, bad = count + 1, bad + (not good)
    print(f"{'ok  ' if good else 'FAIL'}  {what}{': ' + more if more and not good else ''}", flush=True)


def folder(name):
    d = OUT / name
    if d.exists():
        d.rename(d.with_name(f"{name}.old{time.time_ns()}"))
    d.mkdir(parents=True)
    return d


def run(d, *args, code=0, env=None, stop=None):
    """stop: seconds until a SIGTERM"""
    p = subprocess.Popen([str(PROGRAM), *map(str, args)], cwd=d, env={**os.environ, **(env or {})}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if stop:
        end = time.time() + 60  # the signal has to come while steps are calculated, not while the input is read
        while time.time() < end and not any((d / n).exists() and b"steps " in (d / n).read_bytes() for n in ("md.log",)):
            time.sleep(0.05)
        time.sleep(stop)
        p.send_signal(signal.SIGTERM)
    text = p.communicate(timeout=600)[0].decode(errors="replace")
    with open(d / "screen.txt", "a") as f:
        f.write(text)
    return p.returncode, text


def names(d):
    return sorted(f.name for f in d.iterdir() if f.name != "screen.txt" and not f.name.endswith(".lock"))


def same(a, b, pairs):
    return [x for x, y in pairs if (a / x).exists() != (b / y).exists() or ((a / x).exists() and (a / x).read_bytes() != (b / y).read_bytes())]


own, like = folder("own"), folder("like")
a, b = run(own, "-s", INPUT, "-deffnm", "md", "-nsteps", 4), run(like, "mdrun", "-s", INPUT, "-nsteps", 4, "-ntmpi", 1, "-ntomp", 1, "-nb", "gpu", "-pme", "cpu", "-notunepme")
check(a[0] == 0 and b[0] == 0, "both ways run to the end", f"exit codes {a[0]} and {b[0]}")
check(not same(like, own, OWN.items()), "the same bits in all files", " ".join(same(like, own, OWN.items())))
check([n for n in names(like) if n not in OWN] == ["md.log"], "files have GROMACS's names", " ".join(names(like)))
last = re.search(r"Performance: +(\S+) +(\S+)\nFinished mdrun on rank 0 \w{3} \w{3} +\d", (like / "md.log").read_text())
check(last and abs(float(last[1]) * float(last[2]) / 24 - 1) < 0.02 and "Finished mdrun" not in (own / "md.log").read_text(), "the log ends with GROMACS's lines on the speed", (like / "md.log").read_text()[-300:])
check("without meaning here, where everything runs on one card: -ntmpi -ntomp -pme -notunepme" in (like / "md.log").read_text(), "the log names the options that mean nothing")
run(like, "mdrun", "-s", INPUT, "-nsteps", 0)
check(all((like / f"#{n}.1#").exists() for n in ("traj.trr", "ener.edr", "md.log", "confout.gro", "state.cpt")), "a new run keeps the files of the old one as backups", " ".join(names(like)))

d = folder("maxh")
a = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-nsteps", 4, "-maxh", "1e-7", "-cpo", "state.cpt")
check(a[0] == 0 and (d / "state.cpt").exists() and not (d / "md.gro").exists() and "Stopped in front of step 0" in a[1], "-maxh: stops with a checkpoint, exit code 0 as in GROMACS", f"exit code {a[0]}, {names(d)}")
b = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-nsteps", 4, "-cpi", "state.cpt", "-cpo", "state.cpt", "-append")
check(b[0] == 0 and not same(d, own, (("md.trr", "md.trr"), ("md.edr", "md.edr"), ("md.gro", "md.gro"), ("state.cpt", "md.aacpt"))), "goes on: -nsteps counts from the checkpoint, and the end has the same bits", f"exit code {b[0]}")
b = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-nsteps", 2, "-cpi", "state.cpt", "-cpo", "state.cpt", "-append")
check(b[0] == 0 and "steps 4 to 6, from a checkpoint" in b[1], "  and once more", f"exit code {b[0]}")

d = folder("signal")
a = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-nsteps", 1000, stop=1.0)
check(a[0] == 99 and (d / "md.cpt").exists(), "SIGTERM: a checkpoint and exit code 99", f"exit code {a[0]}, {names(d)}")

d = folder("noconfout")
a = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-nsteps", 1, "-noconfout")
check(a[0] == 0 and not (d / "md.gro").exists(), "-noconfout: no last structure", f"exit code {a[0]}, {names(d)}")

for env, code in ({}, 1), ({"GMX5X_REFUSE_EXIT": "85"}, 85), ({"GMX5X_REFUSE_EXIT": "1000"}, 1):
    d = folder("refused")
    a = run(d, "mdrun", "-s", REFUSED, "-deffnm", "md", env=env)
    check(a[0] == code and "AA-v3 can't run this: " in a[1] and not names(d), f"an input that it can't run, {env or 'nobody asks'}: exit code {code} and no file", f"exit code {a[0]}, {names(d)}, {a[1][-200:]}")
ask = {"GMX5X_REFUSE_EXIT": "85"}
d = folder("mistakes")
for what, args, code in (("-plumed", ("-s", INPUT, "-plumed", "plumed.dat"), 85), ("-noappend", ("-s", INPUT, "-noappend"), 85), ("a run input that isn't there", ("-s", "gone.tpr"), 1), ("a wrong number", ("-s", INPUT, "-maxh", "1h"), 1)):
    a = run(d, "mdrun", *args, env=ask)
    check(a[0] == code and not names(d), f"{what}: exit code {code} and no file", f"exit code {a[0]}, {names(d)}")
if CPT:
    d = folder("foreign")
    shutil.copyfile(CPT, d / "md.cpt")
    a = run(d, "mdrun", "-s", INPUT, "-deffnm", "md", "-cpi", "-append", env=ask)
    check(a[0] == 85 and names(d) == ["md.cpt"] and (d / "md.cpt").read_bytes() == CPT.read_bytes(), "a checkpoint of GROMACS: exit code 85, and the file stays as it is", f"exit code {a[0]}, {names(d)}, {a[1][-200:]}")
print(f"{'FAIL' if bad else 'PASS'}: {count - bad} of {count}")
sys.exit(bad != 0)
