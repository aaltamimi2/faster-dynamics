#!/usr/bin/env python3
"""Bonded terms that ride in the update while PLUMED acts on every step (KIRA): biased_riders.py PROGRAM OUT SYSTEM_FOLDER...
PROGRAM: tests/v79/orion_v79_md.cu built with -DWITH_PLUMED; PLUMED_KERNEL: the library. SYSTEM_FOLDER has an md.tpr with bonded terms in a rectangular box.
A force on two centres and a radius of gyration in every step; then one on the potential energy, too, where launch 7 multiplies the forces and nothing may ride.
In a system without coupling (its folder is called `molecules`) the last bits tell whether terms ride: others than with terms apart in the first case, the same in the second."""
import concurrent.futures as cf, os, pathlib, re, subprocess, sys
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("V79_TESTS", str(HERE)))
from orion_v79_stock_parity import read_trr
HEAD = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
a: COM ATOMS=1-20
b: CENTER ATOMS=41-90
d: DISTANCE ATOMS=a,b COMPONENTS
g: GYRATION TYPE=RADIUS ATOMS=1-20
"""
SCRIPT = {"centres": HEAD + "r: RESTRAINT ARG=d.x,d.y,d.z,g AT=0,0,0,0 SLOPE=30,-20,50,400\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n",
          "energy": HEAD + "e: ENERGY\nr: RESTRAINT ARG=d.x,d.y,d.z,g,e AT=0,0,0,0,0 SLOPE=30,-20,50,400,0.02\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"}
RUNS = {  # options, environment
    "apart": ((), {"GMX5X_TERMS": "apart"}), "ride": ((), {}), "random": ((), {"CUDA_ON_CPU_SCATTER": "3"}), "single": (("-nograph",), {}),
    "full": (("-fail", "20", "8"), {}), "fault": (("-fault", "13", "8", "1", "100", "0"), {}), "restart": (("-restart", "20"), {}),
}
STEPS = os.environ.get("STEPS", "40")

def go(program, out, tpr, script, run):
    options, env = RUNS[run]
    d = out / run; d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir(): f.unlink()
    (d / "plumed.dat").write_text(script)
    e = {**os.environ, "GMX5X_TERMS": "ride", "GMX5X_CONSTRAINT_PATCH": "512", "PLUMED_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", **env}
    r = subprocess.run([str(program), "-s", str(tpr), "-deffnm", "md", "-nsteps", STEPS, "-frames", "20", "-plumed", "plumed.dat", *options], cwd=d, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    (d / "log.txt").write_text(r.stdout)
    return r.returncode, r.stdout

def main():
    program, root, bad, total = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(), 0, 0
    def say(good, text):
        nonlocal bad, total
        bad += not good; total += 1
        print("ok  " if good else "FAIL", text, flush=True)
    for folder in sys.argv[3:]:
        tpr = pathlib.Path(folder).resolve() / "md.tpr"
        for name, script in SCRIPT.items():
            out = root / tpr.parent.name / name
            with cf.ThreadPoolExecutor(int(os.environ.get('PROCESSES', 2))) as pool: res = dict(zip(RUNS, pool.map(lambda run: go(program, out, tpr, script, run), RUNS)))
            text = f"{tpr.parent.name} {name}"
            broken = [f"{r}: exit {c}, {t.strip().splitlines()[-1][:120] if t.strip() else ''}" for r, (c, t) in res.items() if c]
            if broken:
                say(False, text + ": " + "; ".join(broken)); continue
            tied = int((re.findall(r"(\d+) bonded terms ride", res["ride"][1]) or ["0"])[0])
            taken = "The engine calculates on its card: a b g" in (out / "ride" / "md.plumed.log").read_text().replace("  ", " ") if (out / "ride/md.plumed.log").exists() else None
            a, b = read_trr(out / "apart/md.trr"), read_trr(out / "ride/md.trr")
            far = [max(abs(p[k] - q[k]).max() for p, q in zip(a, b)) for k in ("x", "v", "f")]
            same = lambda r: (out / "ride/md.trr").read_bytes() == (out / r / "md.trr").read_bytes() and (out / "ride/COLVAR").read_bytes() == (out / r / "COLVAR").read_bytes()
            rides = tpr.parent.name != "molecules" or same("apart") == (name == "energy")
            say(tied > 0 and len(a) == len(b) >= 3 and far[0] < 1e-5 and far[1] < 1e-3 and rides, f"{text}: {tied} terms ride; against terms apart x {far[0]:.1e} nm, v {far[1]:.1e}, f {far[2]:.1e} of {abs(a[-1]['f']).max():.0f}, {len(a)} frames; "
                + ("same bits as apart" if same("apart") else "other last bits than apart"))
            for run in ("random", "single", "full", "fault", "restart"):
                if run == "restart":  # its files begin at the restart
                    f = [p for p in read_trr(out / "restart/md.trr")]; g = {p["step"]: p for p in b}
                    good = len(f) > 0 and all(p["step"] in g and all((p[k] == g[p["step"]][k]).all() for k in ("x", "v", "f")) for p in f)
                    say(good, f"{text}: from a restart in step 20, frames {[p['step'] for p in f]}: same bits")
                elif run == "full" and not same(run):  # new plans with more room: the real pairs are summed in another order then, only the stand-ins of the test program give the same bits
                    c = read_trr(out / "full/md.trr")
                    far = [max(abs(p[k] - q[k]).max() for p, q in zip(c, b)) for k in ("x", "v", "f")]
                    say(len(c) == len(b) and far[0] < 1e-5 and far[1] < 1e-3 and " bricks=" in res[run][1], f"{text}: full: new plans, x {far[0]:.1e} nm, v {far[1]:.1e}, f {far[2]:.1e}, {res[run][1].count('back to this step')} times back")
                elif run == "fault": say(same(run) and res[run][1].count("CARD FAULT") == 1, f"{text}: {run}: same bits, {res[run][1].count('CARD FAULT')} fault")
                else: say(same(run), f"{text}: {run}: same bits")
    print(f"{'FAIL' if bad else 'PASS'}: {total - bad} of {total}")
    return bad != 0

if __name__ == "__main__": sys.exit(main())
