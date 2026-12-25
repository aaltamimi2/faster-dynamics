#!/usr/bin/env python3
"""CG-V79: inputs of the stress suite with a time step of 10 fs, for its long runs (ORION)

  orion_v79_stress_dt10.py SUITE OUT      writes OUT/CASE/RUN.{mdp,tpr}

The molecules in these cases have stiff proper torsions over angles that can become straight. At 20 fs such a moment can tear a chain apart, with every version of the engine and with stock
(src/screen_dihedrals.py expects 1,600 to 4,700 of them per molecule and us). At 10 fs 12 of 12 runs of 100,000 steps went through, 9 with V79 and 3 with V78; at 20 fs 13 of the 30 inputs stopped
within 50,000 steps. Only `dt` differs from the suite's input. GMX_NEW: stock of our line, which also made the suite.
"""
import json, os, pathlib, re, shutil, subprocess, sys, tempfile

CASES = ("T04", "T05", "T07", "T08", "T09", "T19", "T20", "T24")
GMX = os.environ.get("GMX_NEW", "/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build/bin/gmx")


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    suite, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    env, made = {k: v for k, v in os.environ.items() if k not in ("GMXDATA", "GMXBIN")}, 0
    for case in sorted(p for p in suite.iterdir() if p.name.startswith(CASES)):
        about = json.loads((case / "case.json").read_text())
        for run in about["runs"]:
            settings = (case / "mdp" / f"{run['name']}.mdp").read_text()
            dt = float(re.search(r"(?m)^dt\s*=\s*(\S+)", settings).group(1))
            if run["v79"] != "accept" or dt <= 0.01:
                continue
            out = root / case.name / f"{run['name']}.tpr"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".mdp").write_text(re.sub(r"(?m)^(dt\s*=\s*)\S+", r"\g<1>0.01", settings))
            frame = run["frame"] + ".gro" if run["frame"] in ("conf", "relaxed") else f"frames/{run['frame']}.gro"
            with tempfile.TemporaryDirectory(prefix="dt10_") as tmp:
                r = subprocess.run([GMX, "-quiet", "-nobackup", "grompp", "-f", str(out.with_suffix(".mdp")), "-p", "topol.top", "-c", frame, "-n", "index.ndx", "-o", f"{tmp}/x.tpr", "-po", f"{tmp}/out.mdp",
                                    "-maxwarn", str(len(run["warnings"])), *(["-r", "ref.gro"] if about["reference"] else [])], cwd=case, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if r.returncode:
                    raise SystemExit(f"{case.name}/{run['name']}: grompp failed\n{r.stdout[-1500:]}")
                shutil.copyfile(f"{tmp}/x.tpr", str(out) + ".part")
                os.replace(str(out) + ".part", out)
            made += 1
            print(f"{case.name}/{run['name']}: {dt * 1000:g} -> 10 fs", flush=True)
    print(f"{made} inputs")


if __name__ == "__main__":
    main()
