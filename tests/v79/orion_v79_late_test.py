#!/usr/bin/env python3
"""CG-V79: does the host ever overtake the card, or the card the host? (ORION)

  orion_v79_late_test.py PROGRAM OUT BOXES [CASE ...]

PROGRAM  tests/v79/orion_v79_md.cu for the CPU, with -DWITH_PLUMED; BOXES: a folder with the run inputs that the cases name
Each case runs twice. Once every launch and copy is done as soon as the host asks for it. Once everything waits as long as the calls of the host allow (CUDA_ON_CPU_ORDER=latest): memory that is
written before the card has read it, results that are read before they are there, and copies on the default stream that our stream doesn't wait for, all give other numbers then. Both runs have to
write the same bytes. In the two planted cases the waits for events or for the default stream do nothing (EMU_FORGET), and the test has to notice."""
import os, pathlib, re, subprocess, sys
PLUMED = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
A: GROUP ATOMS=1-30
B: GROUP ATOMS=31-230
WHOLEMOLECULES ENTITY0=1-30
a: COM ATOMS=A
b: COM ATOMS=B
d: DISTANCE ATOMS=a,b COMPONENTS
g: GYRATION TYPE=RADIUS ATOMS=A
t: GYRATION TYPE=ASPHERICITY ATOMS=A
n: COORDINATION GROUPA=A GROUPB=B R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=5
p: POSITION ATOM=300
w: LOWER_WALLS ARG=d.z AT=5 KAPPA=20
u: UPPER_WALLS ARG=g AT=0.1 KAPPA=300
m: METAD ARG=n SIGMA=0.3 HEIGHT=0.8 PACE=5 BIASFACTOR=8 TEMP=300 FILE=HILLS
r: RESTRAINT ARG=t,p.x AT=0,1 KAPPA=5,20
PRINT ARG=* STRIDE=1 FILE=COLVAR FMT=%.9g
"""
CASES = {  # name: (box, options, environment, PLUMED)
    "plain": ("plain", (), {}, False),
    "single_launches": ("salts", ("-nograph",), {}, False),
    "mesh_and_lists": ("salts", (), {"GMX5X_CHARGES": "bricks", "GMX5X_EWALD": "mesh"}, False),
    "all_pairs": ("salts", (), {"GMX5X_CHARGES": "all"}, False),
    "sites_mesh": ("sites_mesh", (), {}, False),
    "tilted": ("dodecahedron", (), {}, False),
    "network": ("triangles", (), {}, False),
    "pull": ("pull_all", (), {}, False),
    "restraints": ("held_com", (), {}, False),
    "rahman": ("pr_aniso", (), {}, False),
    "restart": ("salts", ("-restart", "30"), {}, False),
    "new_plans": ("salts", ("-fail", "20", "8"), {}, False),
    "card_fault": ("salts", ("-fault", "13", "8", "1", "100", "0"), {}, False),
    "twice": ("plain", (), {"GMX5X_TWICE": "1"}, False),
    "plan_life": ("salts", ("-restart", "30"), {"GMX5X_PLAN_LIFE": "0"}, False),
    "plumed_card": ("chains", (), {"GMX5X_PLUMED_CARD": "1"}, True),
    "plumed_checked": ("chains", (), {"GMX5X_PLUMED_CARD": "2"}, True),
    "plumed_host": ("chains", (), {"GMX5X_PLUMED_CARD": "0"}, True),
    "plumed_apart": ("chains", (), {"GMX5X_PLUMED_BACK": "apart", "GMX5X_TERMS": "apart"}, True),
    "plumed_new_plans": ("chains", ("-fail", "20", "8"), {}, True),
    "planted_events": ("chains", (), {"EMU_FORGET": "events"}, True),
    "planted_default": ("salts", (), {"EMU_FORGET": "default"}, False),
}


def go(program, d, box, options, env, plumed, late):
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        f.unlink()
    more = ()
    if plumed:
        (d / "plumed.dat").write_text(PLUMED)
        more = ("-plumed", "plumed.dat")
    e = {**os.environ, "OMP_NUM_THREADS": "1", "PLUMED_NUM_THREADS": "1", "GMX5X_SEARCH": "10", **env}
    e.pop("CUDA_ON_CPU_ORDER", None)
    if late:
        e["CUDA_ON_CPU_ORDER"] = "latest"
    r = subprocess.run([str(program), "-s", str(box), "-deffnm", "md", "-nsteps", os.environ.get("STEPS", "60"), "-frames", "20", *more, *options], cwd=d, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (d / "log.txt").write_text(r.stdout)
    return r.returncode, r.stdout


def content(f):
    data = f.read_bytes()
    return re.sub(rb"(?m)^#! .*\n|\s+\S+$", b"", data) if f.name.startswith("HILLS") else data  # the last column of HILLS is the time of day


def main():
    program, out, boxes = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve()
    bad = 0
    for name in sys.argv[4:] or CASES:
        box, options, env, plumed = CASES[name]
        res = [go(program, out / name / how, boxes / f"{box}.tpr", options, env, plumed, how == "late") for how in ("at_once", "late")]
        files = sorted(f.name for f in (out / name / "at_once").iterdir() if f.suffix in (".trr", ".edr") or f.name.startswith(("COLVAR", "HILLS")))
        other = [f for f in files if not (out / name / "late" / f).exists() or content(out / name / "at_once" / f) != content(out / name / "late" / f)]
        good = res[0][0] == 0 and res[1][0] == 0 and files and not other and "OTHER BITS" not in res[0][1] + res[1][1]
        if name.startswith("planted"):
            found = res[0][0] == 0 and not good
            bad += not found
            print(f"{'ok  ' if found else 'FAIL'} {name:18s} {box:14s} the forgotten waits {'show' if found else 'do not show'}: late exit {res[1][0]}, other bytes in {' '.join(other) or 'no file'}", flush=True)
            continue
        bad += not good
        why = "" if good else " " + "; ".join([f"exit {res[0][0]} and {res[1][0]}", f"other bytes in {' '.join(other) or 'no file'}"] + [t.strip().splitlines()[-1][:150] for c, t in res if c and t.strip()])
        print(f"{'ok  ' if good else 'FAIL'} {name:18s} {box:14s} {' '.join(files)}: the same bytes at once and as late as possible{why}", flush=True)
    print(f"{len(sys.argv[4:] or CASES) - bad} right, {bad} wrong")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
