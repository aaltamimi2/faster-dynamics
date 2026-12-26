#!/usr/bin/env python3
"""CG-V79.1: gmx mdrun with sums for PLUMED on the card (ORION)

  orion_v79_plumed_card_mdrun.py GMX OUT      PLUMED_KERNEL: a library with both patches (R: orion/plumed_fast_list, orion/pl8)
  orion_v79_plumed_card_mdrun.py --compare COLVAR COLVAR      the first lines of two runs from the same start

GMX   a gmx with the loop, for a card or for the CPU (orion_v79_cpu_gmx.sh)
      The log names what the card takes; a run in four parts has the same bits as one in one go; all in PLUMED (GMX5X_PLUMED_CARD=0) gives the same run up to rounding; hills go on, too."""
import os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_mdrun_test as t

SUMS = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0=1-30 ENTITY1=31-230
c1: COM ATOMS=1-30
c2: COM ATOMS=31-230
d: DISTANCE ATOMS=c1,c2 COMPONENTS
g: GYRATION TYPE=RADIUS ATOMS=1-30
a: GYRATION TYPE=ACYLINDRICITY ATOMS=31-230
c: COORDINATION GROUPA=1-30 GROUPB=31-230 R_0=0.6 NLIST NL_CUTOFF=1.5 NL_STRIDE=10
e: COORDINATION GROUPA=1-30 GROUPB=231-729 SWITCH={RATIONAL R_0=0.55 D_MAX=0.8 NOSTRETCH} NLIST NL_CUTOFF=1.0 NL_STRIDE=10
"""
WALLS = SUMS + "r: RESTRAINT ARG=d.x,d.z,g,a,c,e AT=1,1,0.5,0.5,20,20 KAPPA=20,20,200,5,0.05,0.05\nPRINT STRIDE=5 ARG=d.x,d.y,d.z,g,a,c,e,r.bias FILE=COLVAR FMT=%20.13g\n"
HILLS = SUMS + "m: METAD ARG=c PACE=7 HEIGHT=5 SIGMA=1 BIASFACTOR=70 TEMP=300 GRID_MIN=-20 GRID_MAX=300 GRID_BIN=3200 FILE=HILLS FMT=%20.13g\nPRINT STRIDE=5 ARG=c,g,m.bias FILE=COLVAR FMT=%.9g\n"
COMMON = ("-s", "../md.tpr", "-deffnm", "md", "-cpt", "0", "-ntomp", "1", "-plumed", "plumed.dat")


def runs(gmx, out, script):
    whole, parts = t.fresh(out, "whole"), t.fresh(out, "parts")
    for f in (whole, parts):
        (f / "plumed.dat").write_text(script)
    t.mdrun(gmx, whole, "log", *COMMON)
    for k in range(4):
        t.mdrun(gmx, parts, f"log{k}", *COMMON, *(("-maxh", "1e-7") if k < 3 else ()), *(("-cpi", "md.cpt", "-append") if k else ()))
    return whole, parts


def checks(gmx, root):
    out = t.system(root, "sums")
    whole, parts = runs(gmx, out, WALLS)
    log = (whole / "md.log").read_text()
    said = re.search(r"PLUMED leaves to the card: (\d+) centres.*?, (\d+) sums over contacts", log)
    yield bool(said) and said.groups() == ("4", "2"), "the log names what the card takes", said.group(0)[:90] if said else "nothing about it"
    took = re.search(r"calculates on its card:(.*)", "".join(f.read_text(errors="replace") for f in (whole / "log.txt", whole / "PLUMED.OUT", whole / "md.log") if f.exists()))
    yield bool(took) and took.group(1).split() == ["c1", "c2", "g", "a", "c", "e"], "PLUMED's log does, too", took.group(1) if took else ""
    other = t.same_files(whole, parts, t.FILES)
    yield not other, "a run in 4 parts: same .trr, .xtc, .edr", " ".join(other)
    a, b = t.table(whole / "COLVAR"), t.table(parts / "COLVAR")
    yield np.array_equal(a, b), "... and the same COLVAR", f"{len(b)} times"
    alone = t.fresh(out, "alone")
    (alone / "plumed.dat").write_text(WALLS)
    t.mdrun(gmx, alone, "log", *COMMON, "-nsteps", "10", env={"GMX5X_PLUMED_CARD": "0"})
    said = "PLUMED calculates all its variables on the CPU: GMX5X_PLUMED_CARD=0" in (alone / "md.log").read_text()
    a, b = (t.table(f / "COLVAR") for f in (whole, alone))
    a = a[: len(b)]
    d = (abs(a - b) / np.maximum(1, abs(b))).max()
    yield said and len(b) == 3 and d < 1e-4, "all in PLUMED: the same COLVAR in the first 10 steps", f"{d:.1e}"

    out = t.system(root, "hills")
    whole, parts = runs(gmx, out, HILLS)
    for f in ("HILLS", "COLVAR"):
        a, b = t.table(whole / f), t.table(parts / f)
        lines = sum(1 for line in (parts / f).read_text().splitlines() if line and line[0] != "#")
        good = a.shape == b.shape and abs(a - b).max() < 1e-4 * abs(a).max() and (f != "HILLS" or lines == len(b))
        yield good, f"hills on contacts: {f} of a run in 4 parts as in one go" + (", no hill twice" if f == "HILLS" else ""), f"{len(b)} times, {abs(a - b).max() if a.shape == b.shape else -1:.1e}"


def compare(one, two):
    a, b = (t.table(pathlib.Path(f)) for f in (one, two))
    n = min(len(a), len(b), 6)
    d = (abs(a[:n] - b[:n]) / np.maximum(1, abs(a[:n]))).max(1)
    print("    COLVAR, sums on the card against all on the CPU, largest relative difference per line:", " ".join(f"{x:.1e}" for x in d), "(the file has 6 digits after the point; later the runs drift apart)")
    return not (n and d[0] < 2e-6)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        return compare(*sys.argv[2:])
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    gmx, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    root.mkdir(parents=True, exist_ok=True)
    t.ENV.update({"PLUMED_KERNEL": os.environ["PLUMED_KERNEL"], "PLUMED_NUM_THREADS": "1"})
    failed = count = 0
    try:
        for good, what, more in checks(gmx, root):
            print("ok  " if good else "FAIL", f"{what:80s} {more}", flush=True)
            failed, count = failed + (not good), count + 1
    except Exception as e:  # noqa: BLE001: a run that ends early is a failed test
        print("FAIL", str(e)[:900], flush=True)
        failed += 1
    print(f"{'FAIL' if failed else 'PASS'}: {failed} failed, {count} checks")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
