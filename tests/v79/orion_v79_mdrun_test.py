#!/usr/bin/env python3
"""CG-V79: gmx mdrun around the universal loop (ORION)

  orion_v79_mdrun_test.py GMX OUT [PART ...]      parts: parity between plumed plumedends restart restartpull signal pull lists stock files groups refusals route, all of them if none is given
  orion_v79_mdrun_test.py --as-program ARGS       one run of the program in GMX5X_GMX, with the options, words and exit codes of orion_v79_md.cu

GMX       a gmx with the loop, for a card or for the CPU (orion_v79_cpu_gmx.sh)
parity    the cases of orion_v79_stock_parity.py: positions, velocities, forces, energies, pressures against stock, and what is refused
plumed    the same for orion_v79_plumed_test.py; plumedends: PLUMED wants to stop, and PLUMED fails in the middle of the run
restart   a run in one go and one that stops and goes on have the same bits in .trr, .xtc, .edr and .cpt; also with hills; restartpull: with pulling
signal    SIGTERM: exit code 1 as in stock (the release's launcher makes 99 of it), a checkpoint, and the rest of the run as if nothing had happened
pull      pullx and pullf against stock, also their averages; a stop keeps the rows
lists     frames from old lists, a switch for tests
stock     minimisation and -rerun with GMX5X_NATIVE set: nothing but stock
files     names and lines that other scripts look for, -noappend, -nsteps, -c
groups    energygrps: the run is the one without them, bit for bit, and says so; a rerun gives the energies between the groups
refusals  exit code, code word, and not a single file
route     which loop GMX5X_LOOP=auto takes, and that a run stays there; V79_SUITE, V79_STRESS, V79_HELD: folders with VERA's boxes, the stress suite, and the boxes of orion_v79_held.py
"""
import os, pathlib, re, shutil, signal, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_stock_parity as sp
from orion_v79_stock_parity import ENV, GMX, NEW, REPEATED, SEMI, grompp, make_system, read_trr, read_xvg, run

HERE = pathlib.Path(__file__).resolve()
RUN = {"nsteps": "300", "nstlist": "10", "nsttcouple": "10", "nstpcouple": "10", "nstcomm": "10", "nstcalcenergy": "10", "nstenergy": "50", "nstlog": "100", "nstxout": "70", "nstvout": "70",
       "nstfout": "140", "nstxout-compressed": "25", "tc-grps": "NET_1 POLY_1 ION_1 ION_2", "tau-t": "0.5 0.2 1 2", "ref-t": "300 300 300 300"}
SYSTEMS = {
    "bulk": ("cube", {}),
    "rahman": ("skewed", {**SEMI, "pcoupl": "Parrinello-Rahman", "tau-p": "5", "nstcomm": "20"}),
    "nose": ("cube", {"pcoupl": "Berendsen", "tcoupl": "no", "nstcomm": "20"}),
}
PULL = {"pull": "yes", "pull-ngroups": "3", "pull-ncoords": "2", "pull-group1-name": "LUMP_1", "pull-group2-name": "LUMP_2", "pull-group3-name": "LUMP_3", "pull-coord1-type": "umbrella",
        "pull-coord1-geometry": "distance", "pull-coord1-dim": "Y Y Y", "pull-coord1-groups": "1 3", "pull-coord1-k": "500", "pull-coord1-rate": "0.01", "pull-coord1-start": "yes",
        "pull-coord2-type": "umbrella", "pull-coord2-geometry": "direction", "pull-coord2-vec": "0 0 1", "pull-coord2-groups": "0 2", "pull-coord2-k": "200", "pull-coord2-start": "yes",
        "pull-coord2-origin": "0 0 0", "pull-print-com": "yes", "pull-print-components": "yes", "pull-print-ref-value": "yes", "pull-nstxout": "10", "pull-nstfout": "10"}
METAD = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
c1: COM ATOMS=1-30
c2: COM ATOMS=31-230
d: DISTANCE ATOMS=c1,c2 COMPONENTS
m: METAD ARG=d.z PACE=7 HEIGHT=5 SIGMA=0.3 BIASFACTOR=70 TEMP=300 GRID_MIN=-9 GRID_MAX=9 GRID_BIN=1800 FILE=HILLS FMT=%20.13g
PRINT STRIDE=5 ARG=d.z,m.bias FILE=COLVAR FMT=%.9g
"""


def as_program(args):
    """What the tests of the program without GROMACS call, translated for gmx mdrun"""
    env = {**os.environ, "GMX5X_NATIVE": "graph", "GMX5X_LOOP": "universal"}
    r = subprocess.run([os.environ["GMX5X_GMX"], "-quiet", "-nobackup", "mdrun", "-ntmpi", "1", "-ntomp", "1", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(r.stdout)
    said = re.search(r"GMX5X_V79 REFUSE code=(\S+)", r.stdout)
    name = args[args.index("-deffnm") + 1] + ".log"
    if os.path.exists(name):
        print("\n".join(line for line in open(name) if line.startswith("GMX5X")))
    if said:
        print(f"refused: {said.group(1)}:")
    return 3 if said else r.returncode


RELEASE = ("-nb", "gpu", "-pme", "cpu", "-bonded", "cpu", "-update", "cpu", "-notunepme", "-ntmpi", "1")  # the launcher's options, which the loop of V78 needs

def mdrun(gmx, out, name, *options, env=None, ok=True, native=True):
    old = dict(ENV)
    if not native:  # nothing of ours, whatever the shell has exported
        for k in [k for k in ENV if k.startswith("GMX5X_")]:
            del ENV[k]
    ENV.update({"GMX5X_NATIVE": "graph", "GMX5X_LOOP": "universal", **(env or {})} if native else (env or {}))
    try:
        code, text = run(out, name, gmx, "-quiet", "-nobackup", "mdrun", *options, ok=ok), (out / f"{name}.txt").read_text()
    finally:
        ENV.clear(), ENV.update(old)
    for log in out.glob((options[options.index("-deffnm") + 1] if "-deffnm" in options else "md") + "*.log"):
        again = [line for line in log.read_text(errors="replace").splitlines() if REPEATED in line]
        if again and "GMX5X_V79 STOP" not in text:
            raise RuntimeError(f"{log} had to repeat steps: {again[0][:300]}")
    return code, text


def fresh(root, *names):
    """A new, empty folder; what an earlier run of this test has left there is moved aside"""
    out = root.joinpath(*names)
    if out.exists():
        out.rename(out.with_name(f"{out.name}.old{time.time_ns()}"))
    out.mkdir(parents=True)
    return out


def lumps(out):
    """Three groups of 15 beads around three points, for pulling: appended to index.ndx. Gives back the settings that name their middle beads"""
    lines = (out / "start.gro").read_text().splitlines()
    x, edge = np.array([[float(line[20 + 12 * k:32 + 12 * k]) for k in range(3)] for line in lines[2:-1]]), np.array([float(w) for w in lines[-1].split()[:3]])
    left, change = np.ones(len(x), bool), {}
    with open(out / "index.ndx", "a") as f:
        for k, point in enumerate(((0.25, 0.3, 0.3), (0.65, 0.4, 0.35), (0.35, 0.55, 0.6)), 1):
            d = (x - np.array(point) * edge + edge / 2) % edge - edge / 2
            near = np.argsort((d * d).sum(1) + np.where(left, 0, 1e9), kind="stable")[:15]
            left[near] = False
            f.write(f"[ LUMP_{k} ]\n" + "\n".join(str(i + 1) for i in sorted(near)) + "\n")
            change[f"pull-group{k}-pbcatom"] = str(near[0] + 1)
    return change


def system(root, name, shape="cube", change=None, stock=GMX, pull=False):
    out = fresh(root, name)
    make_system(out, shape, True)
    grompp(out, {**RUN, **(lumps(out) if pull else {}), **(change or {})}, stock=stock)
    return out


def same_files(a, b, names):
    def content(path):
        return path.read_bytes() if path.suffix != ".xvg" else [line for line in path.read_bytes().splitlines() if line[:1] != b"#"]  # comments: time, folder, command
    return [n for n in names if content(a / n) != content(b / n)]


def table(path):
    rows = {}
    for line in path.read_text().splitlines():
        if line and line[0] not in "#@":
            v = [float(w) for w in line.split()]
            rows[v[0]] = v
    return np.array([rows[k] for k in sorted(rows)])


def cpt_numbers(gmx, path):
    r = subprocess.run([str(gmx), "-quiet", "dump", "-cp", str(path)], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return [line for line in r.stdout.splitlines() if re.match(r"\s*(x|v|box|box-v|thermostat|baros|pres_prev|ekin|step|t |natoms|nhpres|therm|energy|pull)", line)]


FILES = ("md.trr", "md.xtc", "md.edr")


def part_restart(gmx, root):
    for name, (shape, change) in SYSTEMS.items():
        out = system(root, f"restart_{name}", shape, {**change, "nsteps": "700"}) # an epoch has 100 steps here
        whole, parts = fresh(out, "whole"), fresh(out, "parts")
        common = ("-s", "../md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1")
        mdrun(gmx, whole, "log", *common, "-cpnum")
        steps = sorted(int(re.search(r"step(\d+)", f.name).group(1)) for f in whole.glob("md_step*.cpt"))
        yield len(steps) > 3 and all(s % 10 == 0 for s in steps), f"{name}: a checkpoint at every place where one is possible", f"steps {steps[:4]} ... {steps[-1]}"
        stops = 0
        for k in range(200):
            _, text = mdrun(gmx, parts, f"log{k}", *common, *(("-maxh", "1e-7") if k < 4 else ()), *(("-cpi", "md.cpt", "-append") if k else ()))
            if "GMX5X_SUMMARY" not in text:
                yield False, f"{name}: no end of part {k}", text[-200:]
                return
            stops += k < 4
            if k == 4:
                break
        other = same_files(whole, parts, FILES)
        yield not other, f"{name}: stopped {stops} times by -maxh and gone on: same .trr, .xtc, .edr", " ".join(other)
        a, b = cpt_numbers(NEW, whole / f"md_step{steps[-1]}.cpt"), cpt_numbers(NEW, parts / "md.cpt")
        yield len(a) > 1000 and a == b, f"{name}: same last checkpoint", f"{len(a)} lines, {sum(x != y for x, y in zip(a, b))} differ"
        once = fresh(out, "once")
        mdrun(gmx, once, "log", "-s", "../md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1", "-cpi", f"../whole/md_step{steps[2]}.cpt", "-noappend")
        want = [f for f in read_trr(whole / "md.trr") if f["step"] >= steps[2]]
        have = read_trr(once / "md.part0002.trr") if (once / "md.part0002.trr").exists() else []
        good = len(want) == len(have) and all(np.array_equal(f[c], g[c]) for f, g in zip(want, have) for c in ("x", "v", "f") if c in f)
        yield good, f"{name}: one part from step {steps[2]} on, -noappend: same frames", f"{len(have)} of {len(want)}"
        said = "goes on with the plans of step"
        kept = [(f / "md.log").read_text().count(said) for f in (whole, parts)]
        yield kept == [0, 4], f"{name}: every restart takes the plans of its checkpoint", f"{kept[1]} of 4"
        if name != "bulk":
            continue
        longer, hotter = fresh(out, "longer"), fresh(out, "hotter")
        run(longer, "convert", GMX, "-quiet", "convert-tpr", "-s", "../md.tpr", "-nsteps", "900", "-o", "md.tpr")  # by the program of grompp: another precision rounds all numbers
        for f in ("start.gro", "topol.top", "index.ndx"):
            shutil.copy(out / f, hotter / f)
        grompp(hotter, {**RUN, **change, "nsteps": "700", "ref-t": "330 330 330 330"})
        for f, want, what in ((longer, 1, "more steps: the plans stay"), (hotter, 0, "another temperature: new plans")):
            mdrun(gmx, f, "log", "-s", "md.tpr", "-deffnm", "md", "-ntomp", "1", "-cpi", f"../whole/md_step{steps[2]}.cpt", "-noappend")
            have = "".join(p.read_text() for p in f.glob("md.part*.log")).count(said)
            yield have == want, f"{name}: a restart with {what}", ""

    out = system(root, "restart_hills")
    whole, parts = fresh(out, "whole"), fresh(out, "parts")
    for f in (whole, parts):
        (f / "plumed.dat").write_text(METAD)
    common = ("-s", "../md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1", "-plumed", "plumed.dat")
    mdrun(gmx, whole, "log", *common)
    for k in range(4):
        mdrun(gmx, parts, f"log{k}", *common, *(("-maxh", "1e-7") if k < 3 else ()), *(("-cpi", "md.cpt", "-append") if k else ()))
    for f in ("HILLS", "COLVAR"):
        a, b = table(whole / f), table(parts / f)
        lines = sum(1 for line in (parts / f).read_text().splitlines() if line and line[0] != "#")
        good = a.shape == b.shape and abs(a - b).max() < 1e-4 * abs(a).max() and (f != "HILLS" or lines == len(b))
        yield good, f"hills: {f} of a run in 4 parts as in one go" + (", no hill twice" if f == "HILLS" else ""), f"{len(b)} times, {abs(a - b).max() if a.shape == b.shape else -1:.1e}"
    d = max(abs(f["x"] - g["x"]).max() for f, g in zip(read_trr(whole / "md.trr"), read_trr(parts / "md.trr")))
    yield d < 1e-3, "hills: same positions, up to the digits in HILLS", f"{d:.1e} nm"



def part_restartpull(gmx, root):
    out = system(root, "restart_pull", change={**PULL, "pull-xout-average": "yes", "pull-fout-average": "yes", "pull-pbc-ref-prev-step-com": "yes", "pcoupl": "no"}, pull=True, stock=NEW)
    whole, parts = fresh(out, "whole"), fresh(out, "parts")
    common = ("-s", "../md.tpr", "-deffnm", "md", "-px", "md_pullx.xvg", "-pf", "md_pullf.xvg", "-cpt", "0", "-ntomp", "1")  # stock's own limit: -deffnm alone can't append to these two
    mdrun(gmx, whole, "log", *common)
    for k in range(4):
        mdrun(gmx, parts, f"log{k}", *common, *(("-maxh", "1e-7") if k < 3 else ()), *(("-cpi", "md.cpt", "-append") if k else ()))
    other = same_files(whole, parts, (*FILES, "md_pullx.xvg", "md_pullf.xvg"))
    yield not other, "pulling with averages in 4 parts: same .trr, .xtc, .edr, pullx, pullf", " ".join(other)


def part_plumedends(gmx, root):
    out = system(root, "plumed_ends", change={"nsteps": "-1"})
    stop, leave = fresh(out, "stop"), fresh(out, "leave")
    (stop / "plumed.dat").write_text("now: TIME\nCOMMITTOR ARG=now BASIN_LL1=0.99 BASIN_UL1=1e6 FILE=BASIN\nPRINT ARG=now FILE=COLVAR\n")
    (leave / "plumed.dat").write_text("now: TIME\nm: METAD ARG=now SIGMA=0.1 HEIGHT=1 PACE=10 GRID_MIN=0 GRID_MAX=1.99 GRID_BIN=199 FILE=HILLS\nPRINT ARG=now FILE=COLVAR\n")
    common = ("-s", "../md.tpr", "-deffnm", "md", "-ntomp", "1", "-plumed", "plumed.dat")
    code, text = mdrun(gmx, stop, "log", *common, ok=False)
    title = (stop / "md.gro").read_text().splitlines()[0] if (stop / "md.gro").exists() else ""
    said = "step 51 is the last one" in text + (stop / "md.log").read_text() and "GMX5X_SUMMARY steps=52 " in text  # it counts step 0, too
    yield code == 0 and said and title == "bulk", "PLUMED's stop flag in step 50: step 51 is the last one, with md.gro", f"exit {code}; {title}"
    yield "step= 51" in "".join(cpt_numbers(NEW, stop / "md.cpt")).replace("step = ", "step= "), "PLUMED's stop flag: checkpoint of the last step", ""
    code, text = mdrun(gmx, leave, "log", *common, ok=False)
    frames = [f["step"] for f in read_trr(leave / "md.trr")]
    yield code == 1 and "The run can't go on: PLUMED:" in text and "outside the grid" in text and frames == [0, 70], "PLUMED fails in step 100: exit 1, its own words, good files", f"exit {code}; frames {frames}"


def part_signal(gmx, root):
    common = ["-s", "../md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1"]
    for steps in (3000, 100000):  # a card needs less than a second for the first ones
        out = system(root, f"signal_{steps}", change={"nsteps": str(steps), "nstxout": str(steps // 6), "nstvout": str(steps // 6), "nstfout": "0"})
        whole, parts, start = fresh(out, "whole"), fresh(out, "parts"), time.time()
        mdrun(gmx, whole, "log", *common)
        if time.time() - start > 5:
            break
    with open(parts / "log0.txt", "w") as log:
        p = subprocess.Popen([str(gmx), "-quiet", "-nobackup", "mdrun", *common], cwd=parts, env={**ENV, "GMX5X_NATIVE": "graph", "GMX5X_LOOP": "universal"}, stdout=log, stderr=subprocess.STDOUT)
        while p.poll() is None and not (parts / "md.cpt").exists():
            time.sleep(0.05)
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        code = p.wait(timeout=300)
    text = (parts / "log0.txt").read_text()
    done = re.search(r"GMX5X_SUMMARY steps=(\d+)", text)
    yield code == 1 and "Received the TERM signal" in text and done and int(done.group(1)) < steps, "SIGTERM: a clean end before the last step", f"exit {code}, {done.group(1) if done else '?'} of {steps} steps"
    mdrun(gmx, parts, "log1", *common, "-cpi", "md.cpt", "-append")
    other = same_files(whole, parts, FILES)
    yield not other, "SIGTERM: the rest as if nothing had happened, same .trr, .xtc, .edr", " ".join(other)


def part_pull(gmx, root):
    for name, change in {"plain": {}, "average": {"pull-xout-average": "yes", "pull-fout-average": "yes", "pull-nstxout": "2", "pull-nstfout": "2"},
                         "cylinder": {"pull-ncoords": "1", "pull-coord1-geometry": "cylinder", "pull-coord1-groups": "1 2", "pull-coord1-vec": "0 0 1", "pull-cylinder-r": "1.2",
                                      "pull-group1-name": "NET_1", "pull-group1-pbcatom": "1"}}.items():
        out = system(root, f"pull_{name}", change={**sp.MDP, **PULL, "nsteps": "2", "pcoupl": "no", "pull-nstxout": "1", "pull-nstfout": "1", **change}, pull=True, stock=NEW)
        run(out, "stock", NEW, "-quiet", "-nobackup", "mdrun", "-s", "md.tpr", "-deffnm", "st", "-ntmpi", "1", "-ntomp", "1")
        mdrun(gmx, out, "ours", "-s", "md.tpr", "-deffnm", "us")
        for f in ("pullx", "pullf"):
            a, b = table(out / f"us_{f}.xvg"), table(out / f"st_{f}.xvg")
            d = abs(a - b).max() if a.shape == b.shape else np.inf
            yield d < (2e-5 if f == "pullx" else 2e-2), f"pull {name}: {f} as in stock", f"{a.shape[0]} lines with {a.shape[1]} numbers, {d:.1e}"
    # a constant force drives two groups apart until their distance passes 0.49 of the box
    out = system(root, "pull_stop", change={**PULL, "nsteps": "4000", "pcoupl": "no", "pull-ncoords": "1", "pull-coord1-type": "constant-force", "pull-coord1-k": "-150",
                                            "pull-coord1-start": "no", "pull-coord1-rate": "0", "nstxout": "0", "nstvout": "0", "nstfout": "0", "nstxout-compressed": "0"}, pull=True, stock=NEW)
    code, text = mdrun(gmx, out, "log", "-s", "md.tpr", "-deffnm", "md", "-ntomp", "1", ok=False)
    stop = re.search(r"GMX5X_V79 STOP step=(\d+) failure_flags=0x4\n", text)
    x, last = table(out / "md_pullx.xvg"), int(stop.group(1)) if stop else -1
    yield code == 1 and last >= 100 and len(x) == (last + 9) // 10 and x[-1][1] > x[0][1], "a stop: the rows of all good steps are in the file", \
          f"exit {code}, good up to step {last}, {len(x)} rows" + (f", {x[0][1]:.2f} to {x[-1][1]:.2f} nm" if len(x) else "")
    # what the message tells the user to do
    kept, said = read_trr(out / "md_stop.trr") if (out / "md_stop.trr").exists() else [], "md_stop.trr has the positions and velocities of step" in text
    if said and len(kept) == 1:
        (out / "why.mdp").write_text(re.sub(r"(?m)^(nsteps|nstxout|gen-vel) = .*", lambda m: f"{m.group(1)} = " + {"nsteps": "100", "nstxout": "1", "gen-vel": "no"}[m.group(1)], (out / "md.mdp").read_text()))
        run(out, "grompp_why", NEW, "-quiet", "-nobackup", "grompp", "-f", "why.mdp", "-c", "start.gro", "-t", "md_stop.trr", "-p", "topol.top", "-n", "index.ndx", "-o", "why.tpr", "-po", "out.mdp", "-maxwarn", "9")
        code, text = mdrun(gmx, out, "why", "-s", "why.tpr", "-deffnm", "why", "-ntomp", "1", ok=False)
        frames = read_trr(out / "why.trr")
    good = said and len(kept) == 1 and kept[0]["step"] == last and code == 1 and "failure_flags=0x4" in text and 1 < len(frames) <= 100
    yield good, "a stop: a short run from the state that it leaves shows it again, with a frame in every step", f"state of step {last}, {len(frames)} frames to the stop" if good else text.strip()[-300:]


def part_lists(gmx, root):
    ends = {}
    for name, often in (("all", "1"), ("end", "120")):
        out = system(root, f"lists_{name}", change={"nsteps": "120", "nstxout": often, "nstvout": often, "nstfout": often, "nstxout-compressed": "0"})
        for mode, env in (("keep", {"GMX5X_OUTPUT_KEEPS_LISTS": "1"}), ("new", {})):
            mdrun(gmx, out, f"log_{mode}", "-s", "md.tpr", "-deffnm", mode, "-ntomp", "1", env=env)
            ends[name, mode] = read_trr(out / f"{mode}.trr")[-1]
    same = {m: ends["all", m]["step"] == ends["end", m]["step"] == 120 and all(np.array_equal(ends["all", m][k], ends["end", m][k]) for k in ("box", "x", "v")) for m in ("keep", "new")}
    yield same["keep"], "GMX5X_OUTPUT_KEEPS_LISTS=1: a run that writes every step ends with the same bits as one that writes nothing", f"without it: {'the same' if same['new'] else 'other'} bits"


def part_stock(gmx, root):
    out = system(root, "stock", change={"nsteps": "20", "nstxout": "10"})
    grompp_em = {**RUN, "integrator": "steep", "nsteps": "20", "nstxout": "1", "tcoupl": "no", "pcoupl": "no", "gen-vel": "no", "tc-grps": "System", "tau-t": "0.5", "ref-t": "300"}
    em = fresh(out, "em")
    make_system(em, "cube", True)
    grompp(em, grompp_em)
    for how, native in (("ours", True), ("theirs", False)):
        mdrun(gmx, em, how, "-s", "md.tpr", "-deffnm", how, "-ntomp", "1", "-nb", "cpu", "-ntmpi", "1", native=native)
    yield (em / "ours.trr").read_bytes() == (em / "theirs.trr").read_bytes(), "minimisation with GMX5X_NATIVE: same bits as without", f"{len(read_trr(em / 'ours.trr'))} frames"
    mdrun(gmx, out, "ours", "-s", "md.tpr", "-deffnm", "us", "-ntomp", "1")
    for how, native in (("again", True), ("theirs", False)):
        mdrun(gmx, out, how, "-s", "md.tpr", "-rerun", "us.trr", "-deffnm", how, "-ntomp", "1", "-nb", "cpu", "-ntmpi", "1", native=native)
    yield (out / "again.edr").read_bytes() == (out / "theirs.edr").read_bytes(), "-rerun with GMX5X_NATIVE: same energies as without", ""


def part_files(gmx, root):
    out = system(root, "files", change={"nsteps": "120"})
    _, text = mdrun(gmx, out, "log", "-s", "md.tpr", "-deffnm", "md", "-v")
    log = (out / "md.log").read_text()
    end = re.search(r"^GMX5X_PATH_END .*", log, re.M)
    pairs = dict(w.split("=", 1) for w in end.group(0).split() if "=" in w) if end else {}
    yield bool(re.search(r"^GMX5X_PATH loop=universal \S", log, re.M)), "log: GMX5X_PATH", ""
    good = pairs.get("flags") == "0x0" and pairs.get("fallbacks") == pairs.get("card_faults") == "0" and pairs.get("all_serial") == "1" and int(pairs.get("graph_edges", -2)) + 1 == int(pairs.get("graph_nodes", 0))
    yield good, "log: GMX5X_PATH_END as the release gate wants it", end.group(0)[15:140] if end else "missing"
    yield "GMX5X_NATIVE complete steps=121" in log and "GMX5X_SUMMARY steps=121 failure_flags=0x0" in text, "lines at the end: steps done", ""
    yield "Performance:" in log and "A V E R A G E S" in log, "log: averages and performance", ""
    last = [line for line in (out / "md.gro").read_text().splitlines()][2:-1]
    x, want = np.array([[float(line[20 + 8 * k:28 + 8 * k]) for k in range(3)] for line in last]), read_trr(out / "md.trr")
    yield len(last) == len(want[0]["x"]), "-c: the last positions", f"{len(last)} beads, up to {x.max():.3f} nm"
    code, _ = mdrun(gmx, fresh(out, "zero"), "log", "-s", "../md.tpr", "-deffnm", "md", "-nsteps", "0", ok=False)
    yield code == 0 and len(read_trr(out / "zero/md.trr")) == 1, "-nsteps 0: one frame", f"exit {code}"
    code, text = mdrun(gmx, fresh(out, "auto"), "log", "-s", "../md.tpr", "-deffnm", "md", env={"GMX5X_LOOP": "auto"}, ok=False)
    yield code == 0 and "loop=universal" in (out / "auto/md.log").read_text(), "GMX5X_LOOP=auto: an input that V78 doesn't take goes to the universal loop", f"exit {code}"
    # Two beads almost in the same place: the run stops before its first output. The log with the reason has to stay, and the file that the message names (LYRA)
    bad = fresh(root, "files_bad")
    make_system(bad, "cube", True)
    lines = (bad / "start.gro").read_text().splitlines()
    x, y, z = map(float, lines[2][20:].split()[:3])
    lines[3] = lines[3][:20] + f"{x + 0.2:12.7f}{y:12.7f}{z:12.7f}"
    (bad / "start.gro").write_text("\n".join(lines) + "\n")
    grompp(bad, {**RUN, **{k: "0" for k in ("nstxout", "nstvout", "nstfout", "nstxout-compressed")}})
    code, text = mdrun(gmx, bad, "log", "-s", "md.tpr", "-deffnm", "md", ok=False)
    log, kept = (bad / "md.log").read_text() if (bad / "md.log").exists() else "", read_trr(bad / "md_stop.trr") if (bad / "md_stop.trr").exists() else []
    stop, said = re.search(r"GMX5X_V79 STOP step=(\d+)", text), "md_stop.trr has the positions and velocities of step" in text
    yield code == 1 and stop and said and len(kept) == 1 and "GMX5X_V79 STOP step=" in log and "GMX5X_PATH loop=universal" in log, "a stop before the first output: the log and the last good state stay", \
          f"exit {code}, stop after step {stop.group(1) if stop else '?'}, {len(log.splitlines())} lines in the log, {len(kept)} frame of the last good state"


def part_groups(gmx, root):
    one, many = (system(root, f"groups_{n}", change={"nsteps": "60", **more}) for n, more in (("one", {}), ("many", {"energygrps": "NET_1 POLY_1 ION_1 ION_2"})))
    for out in one, many:
        mdrun(gmx, out, "log", "-s", "md.tpr", "-deffnm", "md", "-ntomp", "1")
    other = same_files(one, many, ["md.trr", "md.edr", "md.xtc", "md.gro"])
    note = "GMX5X_V79 energygrps: "
    yield not other and note in (many / "md.log").read_text() and note not in (one / "md.log").read_text(), "energygrps: the same files as without, and a line in the log", f"different: {other}" if other else ""
    # The launcher always passes -nb gpu. GROMACS ends a run with several energy groups there, before our loop sees it. Only a program with CUDA can show that; one without refused -nb gpu in any case until RC1
    asked = fresh(root, "groups_launcher")
    code, text = mdrun(gmx, asked, "log", "-s", "../groups_many/md.tpr", "-deffnm", "md", "-ntomp", "1", *RELEASE, ok=False)
    other = same_files(one, asked, ["md.trr", "md.edr", "md.xtc", "md.gro"]) if code == 0 else ["all"]
    yield code == 0 and not other, "energygrps with the options of the launcher (-nb gpu): the same files", f"exit {code}, different: {other}"
    halves = fresh(root, "groups_halves")
    common = ("-s", "../groups_many/md.tpr", "-deffnm", "md", "-ntomp", "1", "-cpt", "0")
    mdrun(gmx, halves, "first", *common, "-maxh", "1e-7")
    mdrun(gmx, halves, "second", *common, "-cpi", "md.cpt", "-append")
    names = lambda f: sp.run(f.parent, f"terms_{f.stem}", NEW, "-quiet", "energy", "-f", f.name, "-o", "none.xvg", stdin=b"0\n", ok=False) and None or (f.parent / f"terms_{f.stem}.txt").read_text()
    last = lambda text: re.findall(r"LJ-SR:|LJ-\(SR\)", text)
    yield last(names(halves / "md.edr")) == ["LJ-(SR)"] == last(names(many / "md.edr")), "  no columns for the groups, also after a restart that appends", ""
    mdrun(gmx, many, "rerun", "-s", "md.tpr", "-rerun", "md.trr", "-deffnm", "again", "-ntomp", "1", "-nb", "cpu", "-ntmpi", "1")
    yield names(many / "again.edr").count("LJ-SR:") == 10, "  -rerun gives the energies between the four groups", f"{names(many / 'again.edr').count('LJ-SR:')} pairs of groups"


def part_refusals(gmx, root):
    out = system(root, "refused", change={"tcoupl": "berendsen"})
    verlet = system(root, "refused_verlet", change={"integrator": "md-vv", "pcoupl": "no"})  # refused elsewhere, after stock has made its buffers on the card; RC1's first patches aborted there with 134
    for word, folder, env in ("tcoupl", out, {}), ("loop", out, {"GMX5X_LOOP": "fast"}), ("integrator", verlet, {}):
        there = fresh(folder, word)
        code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", env=env, ok=False)
        files = sorted(f.name for f in there.iterdir() if f.name != "log.txt")
        yield code == 1 and f"GMX5X_V79 REFUSE code={word} " in text and not files, f"refused: {word}", f"exit {code}, files {files}"
    # Refused in simulatorbuilder.cpp, not by our loop: until RC1 the exit code was 1 whatever the launcher asked for, so it stopped instead of handing the input to GROMACS
    there = fresh(verlet, "own_code")
    code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", env={"GMX5X_REFUSE_EXIT": "85"}, ok=False)
    files = sorted(f.name for f in there.iterdir() if f.name != "log.txt")
    yield code == 85 and "GMX5X_V79 REFUSE code=integrator " in text and "Fatal error" not in text and not files, "md-vv, refused with the exit code that the launcher asks for", f"exit {code}, files {files}"
    # For a launcher that goes on with GROMACS itself: an exit code that nothing else has, and a folder in which GROMACS can begin
    there = fresh(out, "own_code")
    code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", env={"GMX5X_REFUSE_EXIT": "85"}, ok=False)
    files = sorted(f.name for f in there.iterdir() if f.name != "log.txt")
    yield code == 85 and "GMX5X_V79 REFUSE code=tcoupl " in text and "Fatal error" not in text and not files, "refused with the exit code that the launcher asks for (GMX5X_REFUSE_EXIT=85)", f"exit {code}, files {files}"
    code, text = mdrun(gmx, there, "stock", "-s", "../md.tpr", "-deffnm", "md", "-nsteps", "2", native=False, ok=False)
    log = (there / "md.log").read_text() if (there / "md.log").exists() else ""
    yield code == 0 and "Finished mdrun" in log and "GMX5X_" not in log, "  and then GROMACS runs in the same folder, with the same program", f"exit {code}"
    for what, env in ("a loop that doesn't exist", {"GMX5X_LOOP": "fast"}), ("a wrong switch", {"GMX5X_EWALD": "fast"}):
        there = fresh(system(root, "refused_switch", change={"coulombtype": "PME"}), "own_code")
        code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", env={"GMX5X_REFUSE_EXIT": "85", **env}, ok=False)
        yield code == 1 and "GMX5X_V79 REFUSE code=" in text, f"  {what}: exit code 1 all the same", f"exit {code}"
    # An all-atom input (light particles, most of them charged) belongs to another program, if the launcher has it
    light = fresh(root, "refused_all_atom")
    make_system(light, "cube", True)
    top = (light / "topol.top").read_text()
    count = {name: int(n) for name, n in re.findall(r"(?m)^(NET_1|POLY_1) (\d{2,})$", top)}
    for name, old, new in ("NET_1", "0.0 72.0", "0.1 1.0"), ("POLY_1", "0.0 54.0", f"{-0.1 * count['NET_1'] / count['POLY_1']:.6f} 12.0"):
        top = re.sub(rf"(?m)^(1 [AB] 1 {name[:5]} B 1) {re.escape(old)}$", rf"\1 {new}", top)
    (light / "topol.top").write_text(top)
    grompp(light, {**RUN, "dt": "0.0005", "coulombtype": "PME", "epsilon-r": "15", "nsteps": "2"})
    auto = {"GMX5X_LOOP": "auto"}  # mdrun() above asks for the universal loop, and a loop that somebody asks for is never left
    ask, usual = {"GMX5X_ALL_ATOM_EXIT": "86", "GMX5X_REFUSE_EXIT": "85", **auto}, system(root, "not_all_atom")
    for what, folder, env, want in ("the launcher asks", light, ask, 86), ("nobody asks", light, auto, 0), ("GMX5X_LOOP=universal", light, {**ask, "GMX5X_LOOP": "universal"}, 0), ("an ordinary input", usual, ask, 0):
        there = fresh(folder, "asked")
        code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", "-nsteps", "2", env=env, ok=False)
        files = sorted(f.name for f in there.iterdir() if f.name != "log.txt")
        yield code == want and ("GMX5X_V79 REFUSE code=all-atom " in text) == (want == 86) and bool(files) == (want == 0), f"an all-atom input, {what}: {'handed over' if want else 'runs here'}", f"exit {code}, files {files}"
    code, text = mdrun(gmx, light / "asked", "again", "-s", "../md.tpr", "-deffnm", "md", "-cpi", "md.cpt", "-nsteps", "2", env=ask, ok=False)
    yield code == 0 and "code=all-atom" not in text, "  a run that has begun here stays here", f"exit {code}"
    # One bead with a thermostat of its own has not quite 3 degrees of freedom. GROMACS stops there, so the exit code is 1 in any case; the loop of V78 would round the number, and the
    # bead gets too warm
    few = fresh(root, "refused_few")
    make_system(few, "cube", True)
    beads = len((few / "start.gro").read_text().splitlines()) - 3
    with open(few / "index.ndx", "a") as f:
        f.write("[ ONE ]\n1\n[ REST ]\n" + "\n".join(map(str, range(2, beads + 1))) + "\n")
    grompp(few, {**RUN, "tc-grps": "ONE REST", "tau-t": "1.0 1.0", "ref-t": "300 300"})
    loops = ["auto", "universal", "classic"]
    for loop in loops:
        there = fresh(few, loop)
        code, text = mdrun(gmx, there, "log", "-s", "../md.tpr", "-deffnm", "md", *(RELEASE if loop == "classic" else ()), env={"GMX5X_LOOP": loop, "GMX5X_REFUSE_EXIT": "85"}, ok=False)
        if loop == "auto" and "code=program " in text:
            loops.remove("classic")  # this program doesn't have the loop of V78
        files = sorted(f.name for f in there.iterdir() if f.name != "log.txt")
        said = re.search(r"GMX5X_V79 REFUSE code=tc-grps .*temperature group 1 has 2\.9\d* degrees of freedom", text)
        yield code == 1 and bool(said) and not files, f"refused: one bead with a thermostat of its own, GMX5X_LOOP={loop}", f"exit {code}, files {files}"
    good = system(root, "refused_restart")
    mdrun(gmx, good, "first", "-s", "md.tpr", "-deffnm", "md", "-cpt", "0", "-maxh", "1e-7")
    before = {f.name: f.read_bytes() for f in good.iterdir() if f.name.startswith("md.")}
    code, text = mdrun(gmx, good, "second", "-s", "md.tpr", "-deffnm", "md", "-cpi", "md.cpt", "-append", env={"GMX5X_LOOP": "fast"}, ok=False)
    same = all((good / k).read_bytes() == v for k, v in before.items())
    yield code == 1 and same, "a refused restart leaves the files of the run alone", f"exit {code}, {len(before)} files"
    code, text = mdrun(gmx, good, "third", "-s", "md.tpr", "-deffnm", "md", "-cpi", "gone.cpt", ok=False)
    yield code != 0 and all((good / k).read_bytes() == v for k, v in before.items()), "a checkpoint that isn't there: refused", f"exit {code}"


def part_route(gmx, root):
    out = system(root, "route", change={"nsteps": "60"})
    routes = lambda path: re.findall(r"^GMX5X_ROUTE .*", path.read_text(), re.M)
    common = ("-s", "md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1")
    mdrun(gmx, out, "first", *common, "-maxh", "1e-7", env={"GMX5X_LOOP": "auto"})
    said = routes(out / "md.log")
    yield len(said) == 1 and bool(re.match(r"GMX5X_ROUTE asked=auto loop=universal code=(input|program) \S", said[0])), "auto: one line in the log with the loop and the reason", " ".join(said)[:110]
    classic = "code=program" not in said[0]  # this program has the loop of V78 as well
    r = subprocess.run([str(NEW), "-quiet", "dump", "-cp", str(out / "md.cpt")], env=ENV, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    yield r.returncode == 0 and bool(re.search(r"gmx5x-v79-loop\s*=\s*universal", r.stdout)), "the checkpoint names the loop, and stock can read it", ""
    run(fresh(out, "stock"), "log", NEW, "-quiet", "-nobackup", "mdrun", "-s", "../md.tpr", "-cpi", "../md.cpt", "-noappend", "-deffnm", "md", "-nsteps", "1", "-ntmpi", "1", "-ntomp", "1")
    yield "Finished mdrun" in next((out / "stock").glob("md*.log")).read_text(), "stock goes on from it for a step", ""
    before = {f.name: f.read_bytes() for f in out.iterdir() if f.name.startswith("md.")}
    code, text = mdrun(gmx, out, "back", *common, *(RELEASE if classic else ()), "-cpi", "md.cpt", "-append", env={"GMX5X_LOOP": "classic"}, ok=False)
    yield code == 1 and "REFUSE code=loop " in text and all((out / k).read_bytes() == v for k, v in before.items()), "GMX5X_LOOP=classic can't go on from it, no file has changed", f"exit {code}"
    mdrun(gmx, out, "second", *common, "-cpi", "md.cpt", "-append", env={"GMX5X_LOOP": "auto"})
    said = routes(out / "md.log")
    yield len(said) == 2 and "loop=universal code=checkpoint " in said[1], "auto: the second part stays on the loop", said[-1][:110]

    suite = pathlib.Path(os.environ.get("V79_SUITE", "/mnt/r/gmx5x-lab/cg_v79_scratch/vera/suite"))
    stress = pathlib.Path(os.environ.get("V79_STRESS", "/mnt/r/gmx5x-lab/cg_v79_scratch/stress_suite_cases"))
    held = pathlib.Path(os.environ.get("V79_HELD", "/mnt/r/gmx5x-lab/cg_v79_scratch/orion/held"))
    options = RELEASE if classic else ()
    tiny, void, big = suite / "TINY_2.tpr", stress / "T22_void_half_box/tpr/nvt_rf.tpr", suite / "VES_1.tpr"
    lists, direct = {"GMX5X_EWALD_TIER": "spme"}, {"GMX5X_EWALD_TIER": "direct"}
    for name, tpr, loop, word, more_env in (("TINY_2", tiny, "classic", "code=low-box ", {}), ("TINY_2_shd, bricks asked for", tiny, "universal", "code=box-height ", {"GMX5X_NB": "shd"}),
                                            ("T22, half empty", void, "(universal|classic)", "code=(empty-part|low-box) ", {}), ("VES_1", big, "classic", "", {}),
                                            ("HELD_15, excluded charges on a constraint", held / "HELD_15.tpr", "universal", "code=held-charges ", lists),
                                            ("HELD_15_direct, no lists of charges", held / "HELD_15.tpr", "classic", "", direct),
                                            ("PLAIN_15, no excluded charges", held / "PLAIN_15.tpr", "classic", "", lists)) if classic else (("TINY_2", tiny, "universal", "code=program ", {}),):
        there = fresh(out, name.split(",")[0])
        for k, more in enumerate((("-maxh", "1e-7"), ("-cpi", "md.cpt", "-append"))):
            mdrun(gmx, there, f"log{k}", "-s", str(tpr), "-deffnm", "md", "-cpt", "0", "-nsteps", "2000" if classic else "200", *options, *more, env={"GMX5X_LOOP": "auto", **more_env})
        said = routes(there / "md.log")
        went = [re.search(rf"loop={loop}(?= |$)", s) for s in said]  # a run stays on its loop; the new one says "checkpoint" when it goes on, V78's says the same as at the start
        good = len(said) == 2 and all(went) and went[0].group() == went[1].group() and bool(re.search(word, said[0])) and ("code=" in said[0]) == ("code=" in said[1]) == bool(word) \
            and (not word or bool(re.search("code=checkpoint " if "loop=universal" in said[0] else word, said[1])))
        yield good, f"{name}, which V78 takes: loop={loop}, also after a restart", " ".join(said)[:200]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--as-program":
        return as_program(sys.argv[2:])
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    gmx, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    parts, failed, count = sys.argv[3:] or ["parity", "between", "plumed", "plumedends", "restart", "restartpull", "signal", "pull", "lists", "stock", "files", "groups", "refusals", "route"], 0, 0
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PLUMED_KERNEL", str(pathlib.Path.home() / "plumed/lib/libplumedKernel.so"))
    ENV.update({"PLUMED_KERNEL": os.environ["PLUMED_KERNEL"], "PLUMED_NUM_THREADS": "1", "GMX5X_GMX": str(gmx)})
    program = root / "as_program.sh"
    program.write_text(f'#!/bin/sh\nexec {sys.executable} -B {HERE} --as-program "$@"\n')
    program.chmod(0o755)
    for part in parts:
        if part in ("parity", "between", "plumed"):
            script = {"parity": "orion_v79_stock_parity.py", "between": "orion_v79_between_test.py", "plumed": "orion_v79_plumed_test.py"}[part]
            cases = {"parity": [], "between": ["between", "between-brick", "periodic", "periodic-hexagonal", "periodic-constraints", "shake", "shake-skewed", "shake-start", "state-b", "p3m", "refused"],
                     "plumed": ["walls", "tilted", "skewed", "metad", "walkers", "opes", "pytorch", "distances", "volume", "time", "stride"]}[part]
            r = subprocess.run([sys.executable, "-B", str(HERE.with_name(script)), str(program), str(root / part), *cases], env=ENV)
            failed, count = failed + (r.returncode != 0), count + 1
            continue
        try:
            for good, what, more in globals()[f"part_{part}"](gmx, root):
                print("ok  " if good else "FAIL", f"{what:92s} {more}", flush=True)
                failed, count = failed + (not good), count + 1
        except Exception as e:  # noqa: BLE001: a part that can't run is a failed part
            print("FAIL", part, str(e)[:600], flush=True)
            failed += 1
    print(f"{'FAIL' if failed else 'PASS'}: {failed} failed, {count} checks")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
