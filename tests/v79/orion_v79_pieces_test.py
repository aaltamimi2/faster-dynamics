#!/usr/bin/env python3
"""A direct Ewald sum in small pieces, against the kernels of V79.1 for the same plan: orion_v79_pieces_test.py PROGRAM OUT FILE.tpr... (ORION)

PROGRAM: orion_v79_md.cu with -DREAL_PAIRS -DREAL_MESH -DREAL_TERMS -DREAL_UPDATE. All runs with GMX5X_TOGETHER=0: a small box without terms may have all pair forces in one launch, and the waves
with them. For each box:
  forces   the forces of step 1, which has neither energies nor virial, with the pieces and without them (GMX5X_WAVES_PIECES=0), at the same positions. Beads that no charge acts on must have
           the same bits. At charges, and at the beads that a virtual site with a charge is built from, both ways round differently: LIMIT is the largest difference that is allowed, in
           kJ/mol/nm. The path line has to name the pieces, and only then
  pressure the same for the first step with the virial and without energies, against GMX5X_PIECES=plain, and its pressure, too: what the barostat of the box reads of it may differ by BAR. Up to there
           both runs have the same bits. Not for boxes without a barostat
  others   the pieces with blocks and threads in random order, as late as they may come, without graphs, with the charges kept in shared memory or not, and after a restart at a step with a new order
           of the beads: the same .trr and .edr, byte for byte
A file may bring switches along, NAME=VALUE+NAME=VALUE:FILE.tpr, for all runs of this box. Its name in the output then ends in the values.
Environment: STEPS (60), LIMIT (0.02), BAR (0.01), PERIOD (20, the step for the pressure is one of the first so many), PROCESSES (2), ONLY (names of runs, by commas), PLANTED=NAME (a program with mistakes, PLANT=NAME: the forces have to be wrong)
CARD=1: on a real card. There the bonded terms with and without small work beside them are two kernels, whose products and sums the compiler may fuse in different ways: beads without a charge may
differ by NEAR (0.01), too, and with the charges kept or turned again (keep0, keep1) other last bits are only a note. The orders of the emulator don't exist: "again" is the same run once more.
"""
import concurrent.futures as cf, os, pathlib, re, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orion_v79_stock_parity import read_trr

STEPS, LIMIT, BAR = int(os.environ.get("STEPS", 60)), float(os.environ.get("LIMIT", 0.02)), float(os.environ.get("BAR", 0.01))
PERIOD = int(os.environ.get("PERIOD", 20))
OTHERS = {"random1": {"CUDA_ON_CPU_SCATTER": "1"}, "random2": {"CUDA_ON_CPU_SCATTER": "2"}, "late": {"CUDA_ON_CPU_ORDER": "latest"}, "late_random": {"CUDA_ON_CPU_ORDER": "latest", "CUDA_ON_CPU_SCATTER": "3"},
          "single": {}, "keep0": {"GMX5X_WAVES_KEEP": "0"}, "keep1": {"GMX5X_WAVES_KEEP": "1"}, "restart": {}}
CARD, NEAR = bool(os.environ.get("CARD")), 0.0
if CARD:
    OTHERS, NEAR = {"again": {}, **{n: OTHERS[n] for n in ("single", "restart", "keep0", "keep1")}}, float(os.environ.get("NEAR", 0.01))


def go(program, out, tpr, name, env, *options):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("GMX5X_", "CUDA_ON_CPU"))}
    r = subprocess.run([str(program), "-s", str(tpr), "-deffnm", name, *options], cwd=out, env={**clean, "OMP_NUM_THREADS": "1", "GMX5X_TOGETHER": "0", **env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    (out / f"{name}.txt").write_text(r.stdout)
    return r.returncode, r.stdout


def last(text):
    return text.strip().splitlines()[-1][:170] if text.strip() else ""


def main():
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    only, planted = [n for n in os.environ.get("ONLY", "").split(",") if n], os.environ.get("PLANTED")
    bad = total = 0

    def say(good, box, what, more):
        nonlocal bad, total
        bad, total = bad + (not good), total + 1
        print("ok  " if good else "FAIL", f"{box:24s} {what:12s} {more}", flush=True)

    for arg in sys.argv[3:]:
        way, _, file = arg.rpartition(":")
        extra, tpr = dict(w.split("=", 1) for w in way.split("+") if w), pathlib.Path(file).resolve()
        box = (tpr.parent.name if tpr.stem in ("eq", "md", "run", "prod") else tpr.stem) + "".join("_" + v for v in extra.values())
        out = root / box
        out.mkdir(parents=True, exist_ok=True)
        first = {"first": {**extra, **({"PLANT": planted} if planted else {})}, "first_old": {**extra, "GMX5X_WAVES_PIECES": "0"}}
        with cf.ThreadPoolExecutor(int(os.environ.get("PROCESSES", 2))) as pool:
            jobs = {n: pool.submit(go, program, out, tpr, n, env, "-nsteps", "2", "-frames", "1") for n, env in first.items()}
            for n, env in {"press": first["first"], "press_old": {**extra, "GMX5X_PIECES": "plain"}}.items():
                jobs[n] = pool.submit(go, program, out, tpr, n, env, "-nsteps", str(PERIOD + 1), "-frames", "1", "-pressures")
            if not planted:
                jobs["new"] = pool.submit(go, program, out, tpr, "new", extra, "-nsteps", str(STEPS), "-frames", "20")
            result = {n: j.result() for n, j in jobs.items()}
            path = {n: next((line for line in r[1].splitlines() if "GMX5X_PATH" in line), "") for n, r in result.items()}
            named = [bool(re.search(r"ewald=direct\([^)]*pieces=\d+", path[n])) for n in ("first", "first_old")]
            if any(r[0] for r in result.values()) or named != [True, False]:
                say(False, box, "forces", f"exit {[r[0] for r in result.values()]}, pieces named {named}: {last(result['first'][1])}")
                continue
            a, b = ([f for f in read_trr(out / f"{n}.trr") if f["step"] == 1][0] for n in ("first", "first_old"))
            assert (a["x"] == b["x"]).all(), "the positions of step 1 have to be the same"
            off = np.abs(a["f"] - b["f"]).max(axis=1)
            charged, parents = charges(program, out, tpr, extra, len(off))
            free = ~(charged | parents)
            here, below, there = (float(off[which].max(initial=0.0)) for which in (charged, parents, free))
            good = max(here, below) <= LIMIT and there <= NEAR and len(off) > 0 and charged.any()
            split = re.search(r"chargebricks=\S+(?: split=\d+)?", path["first"])
            text = f"at charges at most {here:.1e} kJ/mol/nm, {f'at {parents.sum()} beads below charged sites {below:.1e}, ' if parents.any() else ''}at {free.sum()} others {there:.1e}; {charged.sum()} charges, "
            text += f"{split.group(0) if split else ''} {re.search(r'ewald=[^)]*[)]', path['first']).group(0)}"
            found = pressure(out, result, path, free)
            if planted:
                seen = not good or not found[0]
                say(seen, box, planted, ("the mistake was seen: " if seen else "NOBODY SAW THE MISTAKE: ") + text + "; " + found[1])
                continue
            say(good, box, "forces", text)
            if found[1]:
                say(found[0], box, "pressure", found[1])
            search = int(re.search(r"search=(\d+)", path["new"]).group(1))
            stop = (STEPS - 1) // search * search
            names = [n for n in OTHERS if (not only or n in only) and (n != "restart" or stop > 0)]
            options = {"single": ["-nograph"], "restart": ["-restart", str(stop)]}
            more = dict(zip(names, pool.map(lambda n: go(program, out, tpr, n, {**extra, **OTHERS[n]}, "-nsteps", str(STEPS), "-frames", "20", *options.get(n, [])), names)))
        for n in names:
            code, text = more[n]
            same = code == 0 and all((out / f"new.{e}").read_bytes() == (out / f"{n}.{e}").read_bytes() for e in ("trr", "edr"))
            if CARD and not same and code == 0 and n.startswith("keep"):
                print(f"note {box:24s} {n:12s} other last bits than usual", flush=True)
                continue
            say(same, box, n, ("same bits" + (f", stopped at step {stop}" if n == "restart" else "")) if same else f"exit code {code}, OTHER BITS: {last(text)}")
        for f in out.iterdir():
            if f.suffix in (".trr", ".edr", ".cpt") and not os.environ.get("KEEP"):
                f.unlink()
    print(f"{total - bad} of {total} ok")
    raise SystemExit(bad > 0)


def pressure(out, result, path, free):
    """The first step with the virial and without energies, with the pieces and without. Returns whether all is right, and a text; an empty one if the box has no barostat"""
    lines = [{int(m.group(1)): m for m in re.finditer(r"^pressure (\d+) (\w+) (.*) box (.*)$", result[n][1], re.M)} for n in ("press", "press_old")]
    assert lines[0] and lines[0].keys() == lines[1].keys(), "no lines with the pressure"
    steps = [k for k, m in lines[0].items() if m.group(2) in ("planar", "all")]
    if not steps:
        return True, ""
    step, kind = steps[0], lines[0][steps[0]].group(2)
    p, q  = (np.array(line[step].group(3).split(), float) for line in lines)
    named = ["virial=pieces" in path[n] for n in ("press", "press_old")]
    a, b  = ([f for f in read_trr(out / f"{n}.trr") if f["step"] == step][0] for n in ("press", "press_old"))
    assert (a["x"] == b["x"]).all(), "the positions of this step have to be the same"
    off = np.abs(a["f"] - b["f"]).max(axis=1)
    here, there, bar = float(off[~free].max(initial=0.0)), float(off[free].max(initial=0.0)), float(np.abs(p - q).max())
    good = named == [True, False] and bar <= BAR and here <= LIMIT and there <= NEAR
    return good, f"step {step} ({kind}): {p[::4].sum() / 3:.3f} bar, its nine parts other by at most {bar:.1e}; forces by {here:.1e}, away from charges by {there:.1e}" + ("" if named == [True, False] else f"; PIECES NAMED {named}")


def charges(program, out, tpr, extra, n):
    """Which beads have a charge, and which others is a virtual site with a charge built from? With -charges the program writes one line for each question"""
    code, text = go(program, out, tpr, "charges", extra, "-charges")
    masks = []
    for name in ("charges", "parents"):
        found = re.search(rf"^{name}:((?: \d+)*)$", text, re.M)
        assert code == 0 and found, last(text)
        masks.append(np.zeros(n, bool))
        masks[-1][[int(i) for i in found.group(1).split()]] = True
    return masks


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main()
