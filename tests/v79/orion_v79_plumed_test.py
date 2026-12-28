#!/usr/bin/env python3
"""CG-V79: PLUMED on the universal loop (ORION; contract section 9)

  orion_v79_plumed_test.py PROGRAM OUT [CASE ...]

PROGRAM   tests/v79/orion_v79_md.cu, built with -DWITH_PLUMED tests/v79/orion_v79_plumed.cpp
PLUMED_KERNEL   the library, for the program and for stock; GMX_NEW: stock of our line with -plumed
Part 1    two steps with stock and with the program: positions, velocities, forces, pressure, and every number that PLUMED writes
Part 2    the program alone: a bias on the potential energy (stock 2026 doesn't hand it over), hills when the loop has to go back, PLUMED's stop flag; `kept`: plans that stay although the box has left their range
"""
import math, os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orion_v79_stock_parity import ENV, GMX, MIXED, NEW, SEMI, grompp, make_system, read_trr, read_xvg, run

os.environ.setdefault("PLUMED_KERNEL", str(pathlib.Path.home() / "plumed/lib/libplumedKernel.so"))
ENV["PLUMED_KERNEL"], ENV["PLUMED_NUM_THREADS"] = os.environ["PLUMED_KERNEL"], "1"
MODEL = pathlib.Path(os.environ.get("MODEL", pathlib.Path(__file__).resolve().parents[2] / "validation/cg_v79_qual/model.ptc"))  # three inputs, one output

# Beads 1 to 30 play the chain, 31 to 230 the slab, the others the solvent. All of them move freely.
HEAD = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0=1-30
c1: COM ATOMS=1-30
c2: COM ATOMS=31-230
d: DISTANCE ATOMS=c1,c2 COMPONENTS
rg: GYRATION TYPE=RADIUS ATOMS=1-30
cn: COORDINATION GROUPA=1-30 GROUPB=31-230 R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=10
"""
WALLS = "up: UPPER_WALLS ARG=rg AT=0.5 KAPPA=1000 EXP=2\nlow: LOWER_WALLS ARG=d.x AT=5 KAPPA=300 EXP=2\n"
GRID = "GRID_MIN=-9 GRID_MAX=9 GRID_BIN=1800"
SCRIPTS = {  # name: (box, settings, script)
    "walls": ("cube", {}, HEAD + WALLS + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "tilted": ("dodecahedron", {"pcoupl": "Berendsen"}, HEAD + WALLS + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "skewed": ("skewed", {**SEMI, "pcoupl": "Berendsen"}, HEAD + "r: RESTRAINT ARG=d.x,d.y,d.z,cn AT=0,0,0,0 SLOPE=300,-200,500,20\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "metad": ("cube", {}, HEAD + "m: METAD ARG=d.z,cn PACE=1 HEIGHT=5 SIGMA=0.3,2.0 GRID_MIN=-9,-5 GRID_MAX=9,900 GRID_BIN=200,900 CALC_RCT FILE=HILLS\nPRINT ARG=d.z,cn,m.bias,m.rct FILE=COLVAR FMT=%.9g\n"),
    "walkers": ("cube", {}, HEAD + WALLS + f"m: METAD ARG=d.z PACE=1 HEIGHT=5 SIGMA=0.3 BIASFACTOR=70 TEMP=300 {GRID} WALKERS_N=2 WALKERS_ID=0 WALKERS_DIR=. WALKERS_RSTRIDE=1 FILE=HILLS\n"
                "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "opes": ("cube", {}, HEAD + "o: OPES_METAD ARG=d.z,rg PACE=1 BARRIER=40 TEMP=300 SIGMA=0.02,0.01 FILE=HILLS\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "pytorch": ("cube", {}, HEAD + "net: PYTORCH_MODEL FILE=model.ptc ARG=d.z,cn,rg\nm: METAD ARG=net.node-0 PACE=1 HEIGHT=5 SIGMA=0.05 FILE=HILLS\nw: UPPER_WALLS ARG=net.node-0 AT=-5 KAPPA=50000\n"
                "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "distances": ("cube", {}, "UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\nz: ZDISTANCES ATOMS1=1,461 ATOMS2=20,480 ATOMS3=40,500 MEAN LESS_THAN={RATIONAL R_0=2.0}\na: DISTANCE ATOMS=3,700 NOPBC\n"
                  "r: RESTRAINT ARG=z.mean,a AT=0,0 SLOPE=400,-300\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "volume": ("cube", {}, "v: VOLUME\nr: RESTRAINT ARG=v AT=90 KAPPA=2\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"),
    "time": ("cube", {}, "t: TIME\nd: DISTANCE ATOMS=1,400\nPRINT ARG=t FILE=TIMES\nPRINT ARG=d STRIDE=2 FILE=COLVAR FMT=%.9g\n"),
    "stride": ("cube", {}, HEAD.replace("WHOLEMOLECULES ENTITY0=1-30\n", "") + "r: RESTRAINT ARG=d.z,rg AT=0,0 SLOPE=500,900 STRIDE=2\nPRINT ARG=d.z,r.bias STRIDE=2 FILE=COLVAR FMT=%.9g\n"),
}
FILES = ("COLVAR", "HILLS", "HILLS.0", "TIMES")
LIMIT = {**MIXED, "plumed": 2e-5}


def table(path):
    return np.array([[float(w) for w in line.split() if w.replace(".", "").replace("-", "").replace("+", "").replace("e", "").isdigit()] for line in path.read_text().splitlines() if line and line[0] != "#"])


def written(folder):
    return {f: table(folder / f) for f in FILES if (folder / f).exists()}


def prepare(root, name, script, shape, settings, stock=NEW):
    out = root / name
    for part in ("st", "us"):
        (out / part).mkdir(parents=True, exist_ok=True)
        for old in (out / part).iterdir():
            if old.name.split(".")[0] in ("COLVAR", "HILLS", "TIMES", "KERNELS", "STATE", "bck"):
                old.replace(out / part / ("old_" + old.name))
        (out / part / "plumed.dat").write_text(script)
        if "PYTORCH" in script:
            (out / part / "model.ptc").write_bytes(MODEL.read_bytes())
    make_system(out, shape, True)
    grompp(out, settings, stock=stock)
    return out


def against_stock(program, root, name):
    shape, settings, script = SCRIPTS[name]
    out = prepare(root, name, script, shape, settings)
    run(out / "st", "stock", NEW, "-quiet", "-nobackup", "mdrun", "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu")
    run(out / "us", "log", program, "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat")
    run(out, "free", program, "-s", "md.tpr", "-deffnm", "free")
    worst, notes = {k: 0.0 for k in LIMIT}, []

    def take(kind, value, what):
        worst[kind] = max(worst[kind], float(value))
        if not value <= LIMIT[kind]:
            notes.append(f"{what}: {value:.2e}")

    ours, stock, free = read_trr(out / "us/md.trr"), read_trr(out / "st/md.trr"), read_trr(out / "free.trr")
    if [f["step"] for f in ours] != [f["step"] for f in stock]:
        notes.append("other steps in the .trr")
    for f, g in zip(ours, stock):
        take("box", abs(f["box"] - g["box"]).max(), f"box, step {g['step']}")
        d = f["x"] - g["x"]
        for k in (2, 1, 0):
            d -= np.rint(d[:, k] / g["box"][k, k])[:, None] * g["box"][k]
        take("x", abs(d).max(), f"x, step {g['step']}")
        take("v", abs(f["v"] - g["v"]).max(), f"v, step {g['step']}")
        rms = math.sqrt((g["f"] ** 2).sum(1).mean())
        take("f0" if g["step"] == 0 else "f", np.linalg.norm(f["f"] - g["f"], axis=1).max() / rms, f"f, step {g['step']}")
    bias = max(np.linalg.norm(f["f"] - g["f"], axis=1).max() for f, g in zip(ours, free))  # what the bias does to a force, at most
    e, s = energies(out / "us"), energies(out / "st")
    for k, (a, b) in enumerate(zip(e, s)):
        for key in b:
            if key.startswith("Pres") and key in a:
                take("p", abs(a[key] - b[key]), f"{key}, frame {k}")
    a, b = written(out / "us"), written(out / "st")
    if sorted(a) != sorted(b) or not b:
        notes.append(f"files {sorted(a)} instead of {sorted(b)}")
    numbers = 0
    for f in sorted(set(a) & set(b)):
        if a[f].shape != b[f].shape:
            notes.append(f"{f}: {a[f].shape} numbers instead of {b[f].shape}")
            continue
        numbers += b[f].size
        take("plumed", (abs(a[f] - b[f]).max(axis=0) / np.maximum(abs(b[f]).max(axis=0), 1e-3)).max(), f)
    if name not in ("volume", "time") and bias < 1.0:
        notes.append(f"the bias does nothing: {bias:.2e}")
    return worst, notes, f"{numbers:4d} numbers, bias up to {bias:.0f}"


def energies(folder):
    run(folder, "energy", GMX, "-quiet", "-nobackup", "energy", "-f", "md.edr", "-o", "md.xvg", "-dp", stdin=b" ".join(b"%d" % n for n in range(1, 90)))
    return read_xvg(folder / "md.xvg")


# ------------------------------------------------------------------------------------------------------------------ part 2
LONG = {"nsteps": "120", "nstlist": "10", "nsttcouple": "10", "nstpcouple": "10", "nstcomm": "10", "nstcalcenergy": "10", "nstenergy": "40", "nstlog": "40", "nstxout": "60", "nstvout": "60", "nstfout": "60"}
HILLS = HEAD + f"m: METAD ARG=d.z PACE=7 HEIGHT=5 SIGMA=0.3 BIASFACTOR=70 TEMP=300 {GRID} FILE=HILLS\nPRINT STRIDE=5 ARG=d.z,m.bias FILE=COLVAR FMT=%.9g\n"
RARE = "d: DISTANCE ATOMS=1,400\nt: TIME\nr: RESTRAINT ARG=d AT=0 SLOPE=300 STRIDE=25\nPRINT STRIDE=50 ARG=d,r.bias FILE=COLVAR FMT=%.9g\nPRINT STRIDE=30 ARG=t FILE=TIMES\n"
TORN = "d: DISTANCE ATOMS=1,400 COMPONENTS\nr: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 KAPPA=-9000,-9000,-9000\nPRINT STRIDE=5 ARG=d.z FILE=COLVAR FMT=%.9g\n"  # the further, the stronger
STOP = HEAD + WALLS + "now: TIME\nCOMMITTOR ARG=now BASIN_LL1=0.95 BASIN_UL1=1e6 FILE=basin\nPRINT STRIDE=5 ARG=d.z FILE=COLVAR FMT=%.9g\n"


def alone(program, root):
    # -fail counts in steps with new rows only. After it the box must stay in the range of the new plan (-2 % to +5 %, true from step 50 on), because one more plan
    # between two searches would change the order of the sums.
    def same(out, a, b):
        files = [f for f in FILES if (out / a / f).exists()]
        return files and all((out / a / f).read_bytes() == (out / b / f).read_bytes() for f in files + ["md.trr", "md.edr"])

    def go(name, script, settings, *runs):
        out = prepare(root, name, script, "cube", settings)
        logs = {}
        for part, options in runs:
            (out / part).mkdir(exist_ok=True)
            for f in FILES:
                if (out / part / f).exists():
                    (out / part / f).replace(out / part / f"old_{f}")
            (out / part / "plumed.dat").write_text(script)
            code = run(out / part, "log", program, "-s", "../md.tpr", "-deffnm", "md", *(["-plumed", "plumed.dat"] if script else []), *options, ok=False)
            logs[part] = (code, (out / part / "log.txt").read_text())
        return out, logs

    # Energy: a slope of 0.02 makes every force and virial 1.02 times as large
    energy    = "e: ENERGY\nr: RESTRAINT ARG=e AT=0 SLOPE=0.02\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"
    out, logs = go("energy", energy, {"nstlist": "10"}, ("us", ()))
    run(out, "free", program, "-s", "md.tpr", "-deffnm", "free")
    f, g = read_trr(out / "us/md.trr")[0]["f"], read_trr(out / "free.trr")[0]["f"]
    yield logs["us"][0] == 0 and abs(f - 1.02 * g).max() < 3e-6 * abs(g).max(), "bias on the energy: forces of step 0", f"{abs(f - 1.02 * g).max() / abs(g).max():.1e} of the largest force"
    if logs["us"][0]:
        yield False, "bias on the energy", logs["us"][1].strip().splitlines()[-1][:150]
        return
    # Here the loop reads the flags in the middle of a step, and step 70 has new rows but no search: the repeat must not end in front of the step that raises the flag
    out, logs = go("energy_full", energy, LONG, ("us", ()), ("full8", ("-fail", "70", "8")))
    code, text = logs["full8"]
    yield (logs["us"][0] == code == 0 and same(out, "us", "full8") and text.count("the same steps once more") == text.count("back to this step") == 1 and "in step 70 the Lennard-Jones lists are full" in text
           and "CARD FAULT" not in text, "bias on the energy, a list was full: same bits, no fault of the card", text.strip().splitlines()[-1][:60])

    out, logs = go("hills", HILLS, LONG, ("us", ()), ("single", ("-nograph",)), ("full8", ("-fail", "50", "8")), ("full9", ("-fail", "70", "9")), ("full11", ("-fail", "0", "11")),
                   ("fault", ("-fault", "40", "8", "1", "100", "0")), ("tables", ("-fault", "40", "8", "2", "0", "0")), ("late", ("-fault", "41", "8", "1", "100", "4")))
    hills = len(table(out / "us/HILLS"))
    yield logs["us"][0] == 0 and hills == 120 // 7, "a hill every 7 steps", f"{hills} hills, {logs['us'][1].strip().splitlines()[-1][:90]}"
    yield same(out, "us", "single"), "every launch by itself: same bits, same files of PLUMED", ""
    for part in ("full8", "full9", "full11"):
        yield same(out, "us", part) and logs[part][1].count("back to this step") == 1, f"{part}: a list was full in between, same bits, no hill twice", ""
    code, text = logs["fault"]
    yield code == 0 and same(out, "us", "fault") and text.count("CARD FAULT") == 1, "a short fault of the card, noticed at once: same bits, no hill twice", text.strip().splitlines()[-1][:60]
    code, text = logs["tables"]
    yield code == 0 and same(out, "us", "tables") and len(re.findall("CARD FAULT 1 .* one of them was damaged", text)) == 1, "it comes again, but not with new tables on the card: same bits, no hill twice", text.strip().splitlines()[-1][:60]
    code, text = logs["late"]
    yield code == 4 and "PLUMED had already used wrong positions" in text, "noticed 4 steps later: PLUMED can't take it back, the run stops", text.strip().splitlines()[-1][:60]

    ENV["GMX5X_OUTPUT_KEEPS_LISTS"] = "1"  # as LYRA's judge runs: every step is written with the lists as they are, so a flag goes back over many written steps
    out, logs = go("written", RARE, {**LONG, "tau-p": "100"}, ("us", ("-frames", "1")), ("full8", ("-frames", "1", "-fail", "40", "8")), ("fault", ("-frames", "1", "-fault", "45", "8", "1", "100", "0")))
    del ENV["GMX5X_OUTPUT_KEEPS_LISTS"]
    code, text = logs["full8"]
    yield (logs["us"][0] == code == 0 and same(out, "us", "full8") and text.count("the same steps once more") == text.count("back to this step") == 1 and "CARD FAULT" not in text,
           "every step written, a list was full: same bits, no fault of the card", text.strip().splitlines()[-1][:60])
    code, text = logs["fault"]
    yield code == 0 and same(out, "us", "fault") and text.count("the same steps once more") == text.count("CARD FAULT") == 1, "every step written, a short fault: same bits, no hill twice", text.strip().splitlines()[-1][:60]

    # The bias pulls two beads apart. Sums of such forces have other last bits in every order, so with the emulator's random order the steps don't come again as they were. That is no error of the card.
    # A real card mostly adds in the same order again, and the emulator does so on some computers: then the same flag comes up, and that is the reason
    ENV["CUDA_ON_CPU_SCATTER"] = "1"
    out, logs = go("torn", TORN, LONG, ("us", ()))
    del ENV["CUDA_ON_CPU_SCATTER"]
    code, text = logs["us"]
    reasons = ["The system comes apart, with forces", "the system has blown up in step"]
    yield code == 4 and any(r in text for r in reasons) and "short fault" not in text, "a bias that tears the system apart: the run says so", text.strip().splitlines()[-1][:120]

    out, logs = go("rare", RARE, LONG, ("us", ()), ("single", ("-nograph",)))
    graphs = int(logs["us"][1].split(" graphs")[0].split()[-1])
    yield logs["us"][0] == 0 and graphs > 0 and same(out, "us", "single"), "a bias every 25 steps: graphs between, same bits as without them", f"{graphs} graphs"
    yield len(table(out / "us/TIMES")) == 5, "steps without beads: PRINT of the time every 30 steps", f"{len(table(out / 'us/TIMES'))} lines"

    out, logs = go("stop", STOP, LONG, ("us", ()), ("full8", ("-fail", "49", "8")))
    last = read_trr(out / "us/md.trr")[-1]["step"] if logs["us"][0] == 0 else -1
    yield last == 49, "PLUMED's stop flag in step 48: step 49 is the last one", f"last frame of step {last}"
    yield same(out, "us", "full8") and logs["full8"][1].count("back to this step") == 1, "back from the last step to step 40: the same end", ""


# The box leaves the range of its plans, a step with a bias is given up behind its forces, and the plans stay. Nothing of that step may count twice: forces (LYRA), energies and virial (SOLIS).
# New plans are the reference, since they load everything anew. No output in between, because the program looks at the box behind each one
def kept(program, root):
    squeeze = {**LONG, "nstcalcenergy": "120", "nstenergy": "120", "nstlog": "120", "nstxout": "120", "nstvout": "120", "nstfout": "120", "pcoupl": "Berendsen", "tau-p": "1", "ref-p": "2500", "compressibility": "3e-4"}
    pulled  = "d: DISTANCE ATOMS=1,400\nr: RESTRAINT ARG=d AT=0 SLOPE=300 STRIDE={0}\nPRINT STRIDE={0} ARG=d FILE=COLVAR FMT=%.9g\n"
    pme, apart, joined = {"coulombtype": "PME"}, {"GMX5X_TOGETHER": "0"}, {"GMX5X_TOGETHER": "1"}
    for name, what, script, more, env in (("forces", "forces, a bias in every step", pulled.format(1), {}, joined), ("pressure", "virial, a bias in the steps of the barostat", pulled.format(10), {}, apart),
                                          ("potential", "energies, a bias on them", "e: ENERGY\nr: RESTRAINT ARG=e AT=0 SLOPE=0.02\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n", {}, apart),
                                          ("mesh", "a mesh", pulled.format(1), pme, {"GMX5X_EWALD": "mesh", **apart}), ("mesh_joined", "a mesh with all pair forces", pulled.format(1), pme, {"GMX5X_EWALD": "mesh", **joined})):
        ends = []
        for holds in ("1", "0"):
            out = prepare(root, f"kept_{name}_{holds}", script, "cube", {**squeeze, **more}) / "us"
            ENV.update(env, GMX5X_PLAN_HOLDS=holds)
            code = run(out, "log", program, "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat", ok=False)
            for key in (*env, "GMX5X_PLAN_HOLDS"):
                del ENV[key]
            text = (out / "log.txt").read_text()
            if code:
                yield False, f"plans kept for a new box, {what}", text.strip().splitlines()[-1][:150]
                return
            ends.append((read_trr(out / "md.trr")[-1], table(out / "COLVAR"), text))
        (f, a, text), (g, b, _) = ends
        times, again = (text.count(t) for t in ("the plans are right for it, too", "the same steps once more")) # twice the virial can also move the box so far that a flag comes, and the repeat blames the card
        if not times and "bricks=" not in text:
            continue  # the stand-in for the pairs can't tell, so it always makes new plans
        e = f["x"] - g["x"]
        for k in (2, 1, 0):
            e -= np.rint(e[:, k] / g["box"][k, k])[:, None] * g["box"][k]
        box, far, told = float(abs(f["box"] - g["box"]).max()), float(abs(e).max()), float((abs(a - b) / np.maximum(1.0, abs(b))).max()) if a.shape == b.shape else 9.0
        yield times > 0 and again == 0 and box < 1e-4 and far < 2e-2 and told < 1e-3, f"plans kept for a new box, {what}: nothing counts twice", f"{times} times, box {box:.1e} nm, x {far:.1e} nm, PLUMED {told:.1e}" + (", but steps were repeated because of a flag" if again else "")

    # The box grows by more than the waves of a direct sum are made for, so the forces of the step raise a flag before it is given up. The repeat ends in front of it, so the flag doesn't come again. That is no fault of the card (cv_72)
    centres = "c1: COM ATOMS=1-30\nc2: COM ATOMS=31-230\nd: DISTANCE ATOMS=c1,c2\nr: RESTRAINT ARG=d AT=0 SLOPE=300 STRIDE={0}\nPRINT STRIDE={0} ARG=d FILE=COLVAR FMT=%.9g\n"
    for name, what, script, env, planted in (("waves", "one with a bias in every step", pulled.format(1), apart, ()), ("waves_joined", "all pair forces in one launch", pulled.format(1), joined, ()),
                                                       ("waves_centres", "centres from the card", centres.format(1), apart, ()),
                                                       ("waves_fault", "a real fault long before it", pulled.format(1), apart, ("-fault", "5", "8", "1", "100", "0"))):
        out = prepare(root, "given_up_" + name, script, "cube", {**squeeze, **pme}) / "us"
        ENV.update(env, GMX5X_EWALD="direct")
        code = run(out, "log", program, "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat", *planted, ok=False)
        for key in (*env, "GMX5X_EWALD"):
            del ENV[key]
        text = (out / "log.txt").read_text()
        if code == 0 and "ewald=direct" not in text:
            continue  # the stand-in for the mesh knows no waves
        excused, faults, news = text.count("had begun in a box that the plans weren't made for"), text.count("CARD FAULT"), text.count("new plans for a box")
        yield code == 0 and excused > 0 and faults == len(planted) // 5 and news > 1, f"a step given up in a box that its waves don't fit, {what}: no fault of the card", f"{excused} times, {news} new boxes, {faults} faults" if code == 0 else text.strip().splitlines()[-1][:150]


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    names, failed = sys.argv[3:] or [*SCRIPTS, "alone", "kept"], 0
    print(f"{'case':10s} " + " ".join(f"{t:>9s}" for t in ("x (nm)", "v (nm/ps)", "f0 / rms", "f / rms", "E / Epot", "p (bar)", "box (nm)", "PLUMED")))
    print(f"{'limit':10s} " + " ".join(f"{v:9.0e}" for v in LIMIT.values()))
    for name in names:
        if name in ("alone", "kept"):
            for good, what, more in (alone if name == "alone" else kept)(program, root):
                print("ok  " if good else "FAIL", f"{what:66s} {more}", flush=True)
                failed += not good
            continue
        try:
            worst, notes, more = against_stock(program, root, name)
        except RuntimeError as e:
            worst, notes, more = {}, [str(e)], ""
        print(f"{name:10s} " + " ".join(f"{worst[k]:9.1e}" if k in worst else " " * 9 for k in LIMIT) + f"  {'FAIL' if notes else 'PASS'}  {more}", flush=True)
        for n in notes[:8]:
            print("      " + n[:300])
        failed += bool(notes)
    print(f"{'FAIL' if failed else 'PASS'}: {failed} failed")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
