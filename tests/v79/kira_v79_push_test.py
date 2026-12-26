#!/usr/bin/env python3
"""CG-V79: PLUMED's forces on centres that ride in the update against those with a launch of their own (KIRA): same bits?

  kira_v79_push_test.py PROGRAM OUT SYSTEM_FOLDER...        ONLY=name,name  RUNS=name,name  STEPS=40  PROCESSES=2  A=1-20  B=41-59 (the beads of the two groups)
                                                            EVERY=10 (nstcalcenergy of the systems)  OFTEN=none (no force may ride: tilted boxes, simple pulling, GMX5X_SITES=apart)
                                                            TERMS=apart (bonded terms in their own launch, as beside a mesh on a V100; then only beads with constraints or sites
                                                            have a place in a block, so choose A and B from these)   planted.py plants errors in all runs but "launch"

PROGRAM: tests/v79/orion_v79_md.cu built with -DWITH_PLUMED; PLUMED_KERNEL: a PLUMED with our patch for the card. SYSTEM_FOLDER has an md.tpr in a rectangular box whose first 59 beads belong to molecules (the update moves
them in blocks), whose beads 380 to 390 are virtual sites, and whose last 30 beads hang together with nothing. (In the formulas step() may never see an exact 0: PLUMED's derivative is infinite there.) For each script below: trajectory, energies and COLVAR of all runs have to be the same, byte for byte, and the forces have to ride as often as expected.
With a thermostat new plans change the last bits (run "full"). Then its reference is a second run without riding forces and with the same full list, again byte for byte."""
import concurrent.futures as cf, os, pathlib, re, subprocess, sys

UNITS = "UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\n"
TWO = "a: COM ATOMS={a}\nb: CENTER ATOMS={b}\nd: DISTANCE ATOMS=a,b COMPONENTS\n"
PULL = "r: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 SLOPE=30,-20,50\n"
PRINT = "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"
PAUSE = "PRINT ARG=* FILE=COLVAR FMT=%.9g STRIDE=3\n"
# name: (PLUMED's input, how often the forces ride: all, on every step on which bonded terms may; some; none)
SCRIPTS = {
    "two": (TWO + PULL, "all"),
    # large forces that change their sign, and like the weights of b no FP32 number holds them (masses often fit): now the last bits of both count
    "strong": ("a: COM ATOMS={a}\nb: CENTER ATOMS={b} WEIGHTS={weights}\nd: DISTANCE ATOMS=a,b COMPONENTS\n" + "t: TIME\nw: CUSTOM ARG=d.x,d.y,d.z,t VAR=x,y,z,t FUNC={strength}*(30000*x-20000*y+50000*z)*sin(300*t+1) PERIODIC=NO\nv: BIASVALUE ARG=w\n", "all"),
    "atoms": (TWO + PULL + "e: DISTANCE ATOMS={a1},{b1}\ns: RESTRAINT ARG=e AT=0 SLOPE=70\n", "all"),  # and forces on beads by themselves
    "bent": (TWO + PULL + "g: GYRATION ATOMS={a} MASS_WEIGHTED\nt: TIME\nw: CUSTOM ARG=g,t FUNC=400*x*step(sin(y*700+1)) PERIODIC=NO\nv: BIASVALUE ARG=w\n", "some"),  # now and then a force on the shape of a
    "contacts": (TWO + PULL + "c: COORDINATION GROUPA={a} GROUPB={b} R_0=0.6 NN=6 MM=12\nt: TIME\nw: CUSTOM ARG=c,t FUNC=2*x*step(sin(y*700+1)) PERIODIC=NO\nv: BIASVALUE ARG=w\n", "some"),
    "stride": (TWO + "r: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 SLOPE=30,-20,50 STRIDE=3\n", "some"),  # steps on which PLUMED only looks
    "pause": (TWO + "r: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 SLOPE=30,-20,50 STRIDE=3\n", "some"),  # and steps without PLUMED in between
    "third": (TWO + "c: COM ATOMS=21-40\nf: DISTANCE ATOMS=a,c COMPONENTS\nt: TIME\nw: CUSTOM ARG=f.x,t FUNC=60*x*step(sin(y*700+1)) PERIODIC=NO\nv: BIASVALUE ARG=w\n" + PULL, "all"),  # one of three has a force only now and then
    "shared": ("a: COM ATOMS=1-20\nb: COM ATOMS=11-59\nd: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL, "none"),  # beads in two centres
    "masses": ("a: COM ATOMS=1-20\nb: COM ATOMS=41-59,380-390\nd: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL, "all"),  # virtual sites have no mass, so they get nothing
    "sites": ("a: COM ATOMS=1-20\nb: CENTER ATOMS=41-59,380-390\nd: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL, "none"),  # but here they do, and the update takes no forces on sites
    "plain": ("a: COM ATOMS=1-20\nb: COM ATOMS={last}\nd: DISTANCE ATOMS=a,b COMPONENTS\n" + PULL, "none"),  # beads that no block of molecules moves
    "many": ("".join(f"c{k}: COM ATOMS={1 + 5 * k}-{5 + 5 * k}\n" for k in range(10)) + "".join(f"d{k}: DISTANCE ATOMS=c{k},c{k + 1} COMPONENTS\n" for k in range(0, 10, 2))
             + "t: TIME\nw: CUSTOM ARG=d8.z,t FUNC=60*x*step(sin(y*700+1)) PERIODIC=NO\nv: BIASVALUE ARG=w\nr: RESTRAINT ARG=d0.x,d2.y,d4.z,d6.x AT=0,0,0,0 SLOPE=30,-20,50,40\n", "some"),  # more centres than can ride
    "energy": (TWO + PULL + "e: ENERGY\ns: RESTRAINT ARG=e AT=0 SLOPE=0.02\n", "none"),  # PLUMED multiplies all forces
}
RUNS = {  # options, environment
    "launch": ((), {"GMX5X_PLUMED_BACK": "launch", "MUTANT": os.environ.get("MUTANT_OF_LAUNCH", "0")}), "ride": ((), {}), "apart": ((), {"GMX5X_PLUMED_BACK": "apart"}), "random": ((), {"CUDA_ON_CPU_SCATTER": "3"}), "late": ((), {"CUDA_ON_CPU_ORDER": "latest"}),
    "single": (("-nograph",), {}), "full": (("-fail", "20", "8"), {}), "fault": (("-fault", "13", "8", "1", "100", "0"), {}), "restart": (("-restart", "20"), {}), "twice": ((), {"GMX5X_TWICE": "7"}),
}
FULL_LAUNCH = {"full_launch": (RUNS["full"][0], RUNS["launch"][1])}  # the reference of "full" in boxes with a thermostat: new plans put other beads together in the sums of the kinetic energy, so the last bits change
STEPS = os.environ.get("STEPS", "40")
EVERY = int(os.environ.get("EVERY", "10"))  # nstcalcenergy of the systems


def go(program, out, tpr, script, run):
    options, env = {**RUNS, **FULL_LAUNCH}[run]
    d = out / run
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        f.unlink()
    (d / "plumed.dat").write_text(script)
    e = {**os.environ, "GMX5X_TERMS": os.environ.get("TERMS", "ride"), "PLUMED_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **env}
    r = subprocess.run([str(program), "-s", str(tpr), "-deffnm", "md", "-nsteps", STEPS, "-frames", "10", "-plumed", "plumed.dat", *options], cwd=str(d), env=e, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    (d / "log.txt").write_text(r.stdout)
    rode = re.search(r"(\d+) times forces on centres in the update", r.stdout)
    return r.returncode, r.stdout, int(rode[1]) if rode else -1


def asked(program, tpr, name):
    """The number of beads and the time step"""
    text = subprocess.run([str(program), "-s", str(tpr), "-deffnm", str(name), "-asks"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True).stdout
    return int(re.search(r"(\d+) beads", text)[1]), float(re.search(r"time step ([0-9.e-]+) ps", text)[1])


def main():
    program, root, bad, total = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), 0, 0
    only, runs = os.environ.get("ONLY", ",".join(SCRIPTS)).split(","), os.environ.get("RUNS", ",".join(RUNS)).split(",")
    for folder in sys.argv[3:]:
        tpr = pathlib.Path(folder).resolve() / "md.tpr"
        for name in only:
            lines, often = SCRIPTS[name]
            often = os.environ.get("OFTEN", often)
            out = root / tpr.parent.name / name
            first, last = 0, 0
            for key, beads in (("a", os.environ.get("A", "1-20")), ("b", os.environ.get("B", "41-59"))):
                lines = lines.replace("{" + key + "}", beads).replace("{" + key + "1}", re.match(r"\d+", beads)[0])
                if key == "b":
                    n = sum(int(r.split("-")[-1]) - int(r.split("-")[0]) + 1 for r in beads.split(","))
                    lines = lines.replace("{weights}", ",".join(f"{0.1 * (1 + (7 * k) % 5) + 0.03:.2f}" for k in range(n)))
            out.mkdir(parents=True, exist_ok=True)
            n, dt = asked(program, tpr, out / "asks")
            lines = lines.replace("{last}", f"{n - 29}-{n}").replace("{strength}", f"{min(1.0, (0.002 / dt) ** 2):.6g}")  # the same way per step with every time step
            with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
                res = dict(zip(runs, pool.map(lambda r: go(program, out, tpr, UNITS + lines + (PAUSE if name == "pause" else PRINT), r), runs)))
            notes = [f"{r}: exit {c}, {t.strip().splitlines()[-1][:150] if t.strip() else ''}" for r, (c, t, _) in res.items() if c]
            files = lambda r: [(out / r / f).read_bytes() for f in ("md.trr", "md.edr", "COLVAR")]
            told = ""
            for r in runs[1:] if not notes else []:
                if r == "restart":
                    ok = "same bits" in res[r][1]  # the program compares with its own run that didn't stop
                else:
                    ok = files(r) == files(runs[0])
                if r == "full" and not ok:
                    code, text, _ = go(program, out, tpr, UNITS + lines + (PAUSE if name == "pause" else PRINT), "full_launch")
                    ok = code == 0 and files(r) == files("full_launch")
                    told = ", full has the bits of a launch with the same fault" if ok else ""
                if not ok:
                    notes.append(f"{r}: other bits than {runs[0]}")
            count = {r: res[r][2] for r in runs}
            if "launch" in count and count["launch"] > 0:
                notes.append(f"launch: {count['launch']} times in the update")
            if "ride" in count:
                n, steps = count["ride"], sum(1 for s in range(int(STEPS)) if s % EVERY)  # steps without energies: terms and forces on centres may ride
                good = {"all": n == steps, "some": 0 < n < steps, "none": n <= 0}[often]  # -1: PLUMED has nothing on the card, as in tilted boxes
                if not good:
                    notes.append(f"{n} times in the update, expected: {often} of the {steps} steps without energies")
            bad += bool(notes)
            total += 1
            print("FAIL" if notes else "ok  ", f"{tpr.parent.name} {name}: {len(runs)} runs, forces ride {count.get('ride')} times in {STEPS} steps{told}" + "".join("\n       " + n for n in notes), flush=True)
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
