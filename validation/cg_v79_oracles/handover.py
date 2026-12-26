#!/usr/bin/env python3
"""Does V79 go on from a checkpoint of GROMACS, and GROMACS from one of V79?

    GMX=.../gmx python3 -B handover.py OUT KIT PROGRAM [NAME ...]      KIT: what suite.py prepare wrote. PROGRAM: a gmx with V79. GMX: a GROMACS for the CPU that reads the same run inputs

Whoever has equilibrated a system with GROMACS goes on with V79 and -cpi. What the thermostat, the barostat, the pulling and the sum of the conserved energy remember then stands in a file that GROMACS has written.
And what V79 writes into a checkpoint should be what GROMACS reads there: that is a look at the file by somebody else.
Four runs for each system, with every step and its energies in the files. In most inputs the couplings act every ten steps: then the thermostat needs the kinetic energy of the step before in step 11, Parrinello-Rahman
its stored pressure, and from step 12 on the velocity of the box:
  from 11, from 12   two steps by GROMACS that end there, the others by V79. Every check on the steps of V79
  to 11, to 12       from step 0 to there by V79, then two steps by GROMACS. With a mesh only the checks that don't ask for forces and energies: the mesh of GROMACS is coarser than the converged sum of this judge
GROMACS never does more than two steps here, and only for small systems."""
import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from against_stock import NOT_STOCK  # noqa: E402
from beadjudge import files, judge, tpr  # noqa: E402
import suite  # noqa: E402

MOST = 5000                                                        # beads
USUAL = ("plain", "chains", "groups", "sites_mesh", "nested", "frozen", "no_coupling", "held_com", "pr_iso", "pr_semi", "pr_aniso", "pr_always", "ber_semi", "ber_aniso", "tension_cr", "tension_ber", "tension_pr",
         "dodecahedron", "octahedron", "skew", "pull_all", "pull_relative", "pull_origin", "squeeze", "stretch", "every_bath", "every_step", "opt_periods_1_1", "opt_periods_3_7", "opt_eight_groups")
FORCES = ("net force", "forces in the file", "energies and pressure")
MEMORY = 1200000                                                   # KB of address space for V79, whose emulator may ask for more than the computer has


def mdrun(program, d, more, own):
    """Exit code and what it said. own: V79, in graphs as in production."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GMX5X")} | {"OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1", "GMX_DD_SINGLE_RANK": "0"}
    words = [str(program), "mdrun", "-ntmpi", "1", "-ntomp", "1", "-pin", "off", "-deffnm", "run", "-cpo", "run.cpt", "-bonded", "cpu", "-update", "cpu", "-pme", "cpu", *map(str, more)]
    if own:
        env |= {"CUDA_DISABLE_PTX_JIT": "1", "GMX5X_NATIVE": "graph", "GMX5X_FULL": "1", "GMX5X_OUTPUT_KEEPS_LISTS": "1", "GMX5X_LOOP": os.environ.get("LOOP", "auto")}
        words = ["bash", "-c", f'ulimit -v {MEMORY}; exec "$@"', "x", *words, "-notunepme"] if "EMULATOR" in os.environ else [*words, "-notunepme"]
    else:                                                          # the first two: see against_stock.stock
        env |= {"MALLOC_PERTURB_": "255", "GLIBC_TUNABLES": "glibc.malloc.tcache_count=0"}
        words += ["-nb", "cpu"]
    r = subprocess.run(words, cwd=d, env=env, capture_output=True, text=True)
    (d / "out.txt").write_text(r.stdout + r.stderr)
    return r.returncode


def one(name, c, d, program, way, at):
    """Runs both parts and judges the second one. Returns (verdict, text)."""
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    first = at - 2 if way == "from" else 0
    tpr.edit(c / "energies.tpr", d / "run.tpr", {"init-step": first, "nsteps": 24 - first})
    parts = [(os.environ["GMX"], ["-nsteps", 2], False), (program, [], True)] if way == "from" else [(program, ["-nsteps", at], True), (os.environ["GMX"], ["-nsteps", 2], False)]
    for k, (what, more, own) in enumerate(parts):
        code = mdrun(what, d, ["-s", "run.tpr", *more, *(["-cpi", "run.cpt", "-noappend"] if k else [])], own)
        if code:
            said = (suite.refusals_in(d) or [" ".join((d / "out.txt").read_text(errors="replace")[-600:].split())])[-1][:400]
            return own or None, f"{'V79' if own else 'GROMACS'} ends with exit code {code}: {said}"
    logs = [d / "run.log", d / "run.part0002.log"]
    ours = logs[way == "from"]
    s = suite.system(d, d / "run.tpr", next(iter(suite.lines_of(ours)), "") if way == "from" else "")
    if way == "to" and s.S["sites"].any and [k[0] for k in s.S["sites"].rounds].count("VSITEN") > 1:
        return None, "GROMACS itself loses forces of such sites on sites (STOCK_FACTS.md, 26)"
    try:
        lists = [suite.pair_lists(d, p) if p == ours else None for p in logs]
        ends = [next(e for e in files.read_edr(p.with_suffix(".edr")) if e["step"] == at) for p in logs]
        recs = []
        for r in judge.steps(s, [p.with_suffix(".trr") for p in logs], [p.with_suffix(".edr") for p in logs], lists=lists):
            if r["step"] >= at:
                recs.append(r)
            else:                                                  # the judge finds the split of the Ewald sum from the energies, and those of GROMACS have the error of its mesh: V79's split is found from V79's
                s.split = None
    except (judge.JudgeError, files.FileError) as err:
        return True, f"FAIL: {err}"
    end = suite.lines_of(ours, "GMX5X_PATH_END ")
    extra = [judge.length(s, recs, 24 - at if way == "from" else 2), judge.Check("V79 did its part", str(end[-1:]), judge.yes(end and "card_faults=0" in end[-1]))]
    if all("Conserved En." in e for e in ends):                    # without any coupling GROMACS doesn't write it
        booked, last = [float(e["Conserved En."]) - float(e["Total Energy"]) for e in ends], max(abs(float(e[k])) for e in ends for k in ("Conserved En.", "Total Energy"))
        extra.append(judge.Check("the sum of the conserved energy goes on", f"{booked[0]:.6f} and {booked[1]:.6f} kJ/mol more than the total energy at step {at}",
                                 {"kJ/mol": (booked[0] - booked[1], 1e-3 + 4 * float(judge.ulp(last)))}))
    r = judge.report(s, recs, f"{name} {way} {at}", extra=extra)
    if way == "to" and s.P["kind"] == "ewald":
        r.checks[:] = [k for k in r.checks if not k.name.startswith(FORCES)]
    return not r.ok, r.text


def main():
    if len(sys.argv) < 4 or "GMX" not in os.environ:
        raise SystemExit(__doc__)
    out, kit, program = (Path(k).resolve() for k in sys.argv[1:4])
    names = sys.argv[4:] or [n for n in USUAL if (kit / "cases" / n).is_dir()]
    good, bad, left = 0, 0, 0
    for name in names:
        c = kit / "cases" / name
        if not (c / "energies.tpr").exists():
            print(f"{name}: FAIL  not in this kit", flush=True)
            bad += 1
            continue
        t = tpr.read(c / "energies.tpr")
        if t.natoms > MOST or (c / "plumed.dat").exists():
            print(f"{name}: not here, {'it needs PLUMED' if (c / 'plumed.dat').exists() else f'{t.natoms} beads'}", flush=True)
            continue
        for way in ("from", "to"):
            if way == "to" and name in NOT_STOCK:                  # the judge would find what is wrong in GROMACS
                print(f"{name} to: not possible  {NOT_STOCK[name]}", flush=True)
                left += 2
                continue
            for at in (11, 12):
                files.room(c / "energies.tpr")
                d = out / name / f"{way}_{at}"
                try:
                    wrong, text = one(name, c, d, program, way, at)
                except Exception as err:                           # one case that this tool can't take doesn't keep it from the others
                    traceback.print_exc()
                    wrong, text = True, f"this tool itself stopped: {type(err).__name__}: {err}"
                word = "not possible" if wrong is None else "FAIL" if wrong else "PASS"
                good, bad, left = good + (wrong is False), bad + (wrong is True), left + (wrong is None)
                print(f"{name} {way} {at}: {word}" + ("" if wrong is False else "  " + re.sub(r"\n", "\n    ", text)), flush=True)
                if wrong is False:
                    shutil.rmtree(d)
    print(f"{good} of {good + bad} right" + (f", {left} that GROMACS itself can't do" if left else ""), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
