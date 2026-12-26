#!/usr/bin/env python3
"""Few charges and their excluded pairs in the launch of the bonded terms (reaction field), against launches of their own: field_test.py PROGRAM OUT SYSTEM_FOLDER...

PROGRAM: orion_v79_md.cu with -DREAL_PAIRS -DREAL_MESH -DREAL_TERMS -DREAL_UPDATE. SYSTEM_FOLDER has an md.tpr without coupling. Every run has to give the same .trr (x, v, f) and
.edr as the first one of its group; the path line has to say which way was taken. Environment: STEPS (40), FRAMES (20), PROCESSES (2), ONLY (names of runs, by commas), SCATTERS (3),
WAYS: switches for all runs, default GMX5X_PAIRS=all (no lists at all, fast on the CPU); GMX5X_CHARGES=all has the beads in bricks and the charges without lists; `none` leaves it to the
planner, which takes lists from 385 charges on. Groups: bonded terms ride in the update where they can, all apart, the planner's choice.
"""
import concurrent.futures as cf, os, pathlib, subprocess, sys

STEPS, FRAMES = int(os.environ.get("STEPS", 40)), os.environ.get("FRAMES", "20")
WAYS = dict(w.split("=", 1) for w in os.environ.get("WAYS", "GMX5X_PAIRS=all").split() if "=" in w)
APART, WAY = {"GMX5X_FIELD_JOINT": "0"}, ",with-terms"
GROUPS = {"ride": {"GMX5X_TERMS": "ride"}, "off": {"GMX5X_TERMS": "apart"}, "plan": {}}
RUNS = {}  # name: (group, environment, options)
for g, env in GROUPS.items():
    RUNS[g] = (g, env, ())
    RUNS[g + "_apart"] = (g, {**env, **APART}, ())
for n in range(1, int(os.environ.get("SCATTERS", 3)) + 1):
    RUNS[f"ride_random{n}"] = ("ride", {**GROUPS["ride"], "CUDA_ON_CPU_SCATTER": str(n)}, ())
RUNS["off_random1"] = ("off", {**GROUPS["off"], "CUDA_ON_CPU_SCATTER": "1"}, ())
RUNS["ride_single"] = ("ride", GROUPS["ride"], ("-nograph",))
# In tilted boxes a restart may round places at the edge of the box in another way than the run it comes from (memo of ORION, 2026-12-25 18:52), so restarts are a group of their own
RUNS["restart"] = ("restart", GROUPS["ride"], ("-restart", str(STEPS // 2 - 7)))
RUNS["restart_apart"] = ("restart", {**GROUPS["ride"], **APART}, ("-restart", str(STEPS // 2 - 7)))


def go(program, out, tpr, name):
    _, env, options = RUNS[name]
    for f in out.glob(name + ".*"):
        f.unlink()
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("GMX5X_", "CUDA_ON_CPU"))}
    e = {**clean, "OMP_NUM_THREADS": "1", "GMX5X_CONSTRAINT_PATCH": os.environ.get("GMX5X_CONSTRAINT_PATCH", "512"), **WAYS, **env}
    r = subprocess.run([str(program), "-s", str(tpr), "-deffnm", name, "-nsteps", str(STEPS), "-frames", FRAMES, *options], cwd=out, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    (out / f"{name}.txt").write_text(r.stdout)
    return r.returncode, r.stdout


def main():
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    only, bad, total = [n for n in os.environ.get("ONLY", "").split(",") if n], 0, 0
    for folder in sys.argv[3:]:
        folder = pathlib.Path(folder).resolve()
        out = root / folder.name
        out.mkdir(parents=True, exist_ok=True)
        names = [n for n in RUNS if not only or n in only or n == RUNS[n][0] and any(RUNS[m][0] == n for m in only)]
        with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
            result = dict(zip(names, pool.map(lambda n: go(program, out, folder / "md.tpr", n), names)))
        pulls = " pull=" in result[names[0]][1]
        for n in names:
            code, text = result[n]
            first = RUNS[n][0] if pulls or RUNS[n][0] == "restart" else RUNS[names[0]][0]  # the force of pulling is on no grid, so with it the last bits depend on whether terms ride
            joint = WAY in text
            files = ["trr", "edr"] if RUNS[n][0] == first else ["trr"]  # other blocks of the update: other last bits of the kinetic energy
            same = code == 0 and all((out / f"{first}.{e}").read_bytes() == (out / f"{n}.{e}").read_bytes() for e in files)
            expected = "GMX5X_FIELD_JOINT" not in RUNS[n][1] and "chargebricks=none" in text
            good = same and joint == expected
            bad, total = bad + (not good), total + 1
            why = f"exit code {code}: {text.strip().splitlines()[-1][:150] if text.strip() else ''}" if code else ("same bits" if same else "OTHER BITS") + f" as {first}" + ("" if joint == expected else ", the OTHER WAY was taken")
            print("ok  " if good else "FAIL", f"{folder.name:18s} {n:14s} {'charges with the terms' if joint else 'charges apart':22s} {why if n != first else 'first of its group'}", flush=True)
        for f in out.iterdir():
            if f.suffix in (".trr", ".edr", ".cpt") and not os.environ.get("KEEP"):
                f.unlink()
    print(f"{total - bad} of {total} ok")
    raise SystemExit(bad > 0)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main()
