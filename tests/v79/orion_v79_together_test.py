#!/usr/bin/env python3
"""All pair forces in one launch behind that of the terms, against the beads in front of them: orion_v79_together_test.py PROGRAM OUT FILE.tpr... (ORION)

PROGRAM: orion_v79_md.cu with -DREAL_PAIRS -DREAL_MESH -DREAL_TERMS -DREAL_UPDATE. Force sums don't depend on their order, so every run has to give the same .trr (x, v, f) and .edr as
the old way. The path line has to say `together` where the new way can be taken, and then the longest graph has to have fewer launches than the old one.
A direct Ewald sum in small pieces is another kernel with other last bits (orion_v79_pieces_test.py), so all runs here go without: GMX5X_WAVES_PIECES=0.
A file may bring switches along, NAME=VALUE+NAME=VALUE:FILE.tpr, for all runs of this box. Its name in the output then ends in the values.
Environment: STEPS (60), FRAMES (20), PROCESSES (2), ONLY (names of runs, by commas), OLD_ONLY (names of boxes, by commas, for which the new way is not possible),
EITHER=1 (it may take either way, only the bits count; for a look at many boxes), PLANTED=1 (a program with a mistake: every new run that takes the new way has to give other bits).
"""
import concurrent.futures as cf, os, pathlib, re, subprocess, sys

STEPS, FRAMES = int(os.environ.get("STEPS", 60)), os.environ.get("FRAMES", "20")
NEW = {"GMX5X_TOGETHER": "1"}
RUNS = {
    "old": ({"GMX5X_TOGETHER": "0"}, ()),
    "new": (NEW, ()),
    "random1": ({**NEW, "CUDA_ON_CPU_SCATTER": "1"}, ()),
    "random2": ({**NEW, "CUDA_ON_CPU_SCATTER": "2"}, ()),
    "single": (NEW, ("-nograph",)),
    "restart": (NEW, ("-restart", str(STEPS // 2 - 7))),
    "old_restart": ({"GMX5X_TOGETHER": "0"}, ("-restart", str(STEPS // 2 - 7))),
}


def go(program, out, tpr, extra, name):
    env, options = RUNS[name]
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("GMX5X_", "CUDA_ON_CPU"))}
    r = subprocess.run([str(program), "-s", str(tpr), "-deffnm", name, "-nsteps", str(STEPS), "-frames", FRAMES, *options], cwd=out, env={**clean, "OMP_NUM_THREADS": "1", "GMX5X_WAVES_PIECES": "0", **extra, **env},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    (out / f"{name}.txt").write_text(r.stdout)
    return r.returncode, r.stdout


def launches(text):
    found = re.search(r"(\d+) nodes in the longest graph", text)
    return int(found.group(1)) if found and int(found.group(1)) > 0 else None


def main():
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    only, never = ([n for n in os.environ.get(k, "").split(",") if n] for k in ("ONLY", "OLD_ONLY"))
    either, planted = os.environ.get("EITHER") == "1", os.environ.get("PLANTED") == "1"
    bad = total = 0
    for arg in sys.argv[3:]:
        way, _, file = arg.rpartition(":")
        extra, tpr = dict(w.split("=", 1) for w in way.split("+") if w), pathlib.Path(file).resolve()
        box = (tpr.parent.name if tpr.stem in ("eq", "md", "run", "prod") else tpr.stem) + "".join("_" + v for v in extra.values())
        out = root / box
        out.mkdir(parents=True, exist_ok=True)
        names = [n for n in RUNS if not only or n in only or n == "old" or (n == "old_restart" and "restart" in only)]
        with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
            result = dict(zip(names, pool.map(lambda n: go(program, out, tpr, extra, n), names)))
        first = launches(result["old"][1])
        for n in names:
            code, text = result[n]
            path = next((line for line in text.splitlines() if "GMX5X_PATH" in line), "")
            joint, wanted = ",together" in path, not n.startswith("old") and box not in never
            # A stop at a step without a new order of the beads may change the last bits (contract, section 9), in the old way as in the new one. So both are stopped at the same step
            against = "old_restart" if n == "restart" else n if n == "old_restart" else "old"
            same = code == 0 and all((out / f"{against}.{e}").read_bytes() == (out / f"{n}.{e}").read_bytes() for e in ("trr", "edr"))
            now = launches(text)
            fewer = not joint or n == "single" or now is None or first is None or now < first
            wanted = joint if either else wanted
            good = same and joint == wanted and fewer
            if planted and joint:
                good, why = code != 0 or not same, "the mistake was seen" if code or not same else "NOBODY SAW THE MISTAKE"
                bad, total = bad + (not good), total + 1
                print("ok  " if good else "FAIL", f"{box:24s} {n:12s} {why}", flush=True)
                continue
            bad, total = bad + (not good), total + 1
            why = f"exit code {code}: {text.strip().splitlines()[-1][:170] if text.strip() else ''}" if code else ("same bits" if same else "OTHER BITS") + f" as {against}"
            why += "" if joint == wanted else ", the OTHER WAY was taken" if joint else ", the common launch was NOT taken"
            why += "" if fewer else ", NOT FEWER launches"
            print("ok  " if good else "FAIL", f"{box:24s} {n:12s} {'together' if joint else 'apart':9s} {f'{now} launches' if now else '':14s} {why if not n.startswith('old') else 'the old way' if good else why}", flush=True)
        for f in out.iterdir():
            if f.suffix in (".trr", ".edr", ".cpt") and not os.environ.get("KEEP"):
                f.unlink()
    print(f"{total - bad} of {total} ok")
    raise SystemExit(bad > 0)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main()
