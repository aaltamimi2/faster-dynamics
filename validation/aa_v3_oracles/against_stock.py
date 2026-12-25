#!/usr/bin/env python3
"""The judge itself against GROMACS: energies and forces of whole systems, and whole steps with coupling.

    GMX_D=.../bin/gmx_d python3 -B against_stock.py WORK [NAME ...]     double precision (2021.7 is enough), CPU, runs with -nsteps 0 only
    AA3_PORIN: folder with the run inputs of the CHARMM-GUI membrane, made by gmx_d grompp; AA3_TILTED: that of make_tilted.py
    GMX=.../bin/gmx ...    adds AMBER19SB in OPC water, constraints on all bonds, position and torsion restraints: GROMACS 2025 or later, single precision

Part 1: every energy term within 2e-9 of the potential energy; virial and pressure tensor, with the virial of the constraints, within 1e-6 of what the kinetic
energy contributes; every force within 1e-6 of their rms. In single precision 1e-4 and 2e-4: there GROMACS itself is the coarser one.
Part 2: ORION's frames of GROMACS in double precision (reference/*/npt_*.f64, *_next.f64): one step at constant energy, two with V-rescale and C-rescale."""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aa3judge import files, forces as fo, judge, step, tpr  # noqa: E402

WORK3 = HERE.parents[1] / ".work/aa_v3"
DATA, MORE = Path(os.environ.get("AA3_DATA", WORK3 / "shared")), Path(os.environ.get("AA3_MORE", WORK3 / "opus/inputs"))
INPUTS = Path(os.environ.get("AA3_INPUTS", WORK3 / "lyra/inputs"))
TILTED = Path(os.environ.get("AA3_TILTED", INPUTS / "tilted"))
PORIN = Path(os.environ.get("AA3_PORIN", DATA / "charmm_gui/double"))
ONE = {"c27": DATA / "reference/c27/one.tpr", "a99": DATA / "reference/a99/one.tpr", "opl": DATA / "reference/opl/one.tpr", "c27k": DATA / "reference/c27k/one.tpr",
       "mix": DATA / "reference/mix/bench.tpr", "tip4p": DATA / "reference/a99/npt_semi.tpr", "dhfr": DATA / "reference/dhfr/bench.tpr",
       "crambin": DATA / "hecbiosim/crambin_20k.tpr", "water": MORE / "tip4pew/judge.tpr", "popc": MORE / "popc/judge.tpr", "gbp": DATA / "hecbiosim/gbp_70k.tpr",
       "egfr": DATA / "hecbiosim/egfr_membrane_465k.tpr", **{k: TILTED / f"{k}.tpr" for k in ("dodecahedron", "octahedron", "prism", "aquaporin")},
       "porin": PORIN / "step7_production.tpr", "porin-held": PORIN / "step6.3_equilibration.tpr", **{k: INPUTS / f"{k}.tpr" for k in ("opc", "bonds", "rest", "rest-all", "rest-com", "small")}}
SINGLE = ("opc", "bonds", "rest", "rest-all", "rest-com", "small")                           # made by GROMACS 2026, which the double precision version can't read
STEPS = [("c27", "npt_iso", 3), ("a99", "npt_semi", 3), ("opl", "npt_iso", 0), ("c27", "one", 2), ("a99", "one", 2), ("opl", "one", 2), ("c27k", "one", 2)]


def step0(name, work):
    """Stock's step 0 of an input: energies by name, forces, state."""
    single = name in SINGLE
    gmx = os.environ.get("GMX" if single else "GMX_D")
    if not gmx or not ONE[name].exists():
        return None
    work.mkdir(parents=True, exist_ok=True)
    one = {k: 1 for k in ("nstxout", "nstvout", "nstfout", "nstenergy", "nstcalcenergy", "nstlog", "continuation")}
    S, x = tpr.flatten(tpr.read(ONE[name])), None
    if "VSITE3" in S:                                                                       # -nsteps 0 takes the massless sites from the file as they are
        x = fo.place_sites(S, S["x"], S["box"])
    y = step.Stepper(S, fo.run_params(S["tpr"]))
    if len(y.w) and "SETTLE" not in S:
        # Water held by three constraints. GROMACS leaves it to LINCS, which at order 4 with one correction ends 1e-4 away from its shape; the judge solves it
        # exactly. The same task for both: positions on the constraints, and LINCS until nothing changes any more.
        x = y.prepare(S["x"].astype(float), S["v"].astype(float), S["box"].astype(float), converged=True)[0]
        one.update({"lincs-order": 8, "lincs-iter": 12})
    t = tpr.edit(ONE[name], work / "p0.tpr", {**one, "nsteps": 0}, x=x)
    top = Path(gmx).resolve().parents[1] / "share/gromacs"
    env = {**os.environ, "GMX_NBNXN_EWALD_ANALYTICAL": "1", "OMP_NUM_THREADS": "2", "GMX_MAXBACKUP": "-1", **({"GMXDATA": str(top), "GMXLIB": str(top / "top")} if top.exists() else {})}
    r = subprocess.run([gmx, "-quiet", "mdrun", "-s", "p0.tpr", "-deffnm", "p0", "-ntmpi", "1", "-ntomp", "2", "-nb", "cpu", "-pin", "off"], cwd=work, env=env,
                       capture_output=True, text=True, timeout=900)
    if r.returncode:
        raise SystemExit(f"{name}: {r.stderr[-900:]}")
    return t, single, files.read_edr(work / "p0.edr")[0], next(files.read_trr(work / "p0.trr"))


def compare(name, work):
    got = step0(name, work)
    if got is None:
        print(f"--   {name}: no GROMACS for it in GMX_D or GMX, or no input")
        return True
    t, single, e, f = got
    t0, y = time.time(), judge.System(work / "p0.tpr", 1, np.float32 if single else float, t.ir.lincs_order, t.ir.lincs_iter, idle=True)
    S, x, L = y.S, f["x"].astype(float), f["box"].astype(float)
    q = fo.evaluate(S, x, L, y.P)
    t0, o = time.time() - t0, y.step.advance(0, x, f["v"].astype(float), L, None, q)
    d = {k: v[0] for k, v in judge.judge_energies(y, o, q, e, L, 1.0, 1.0)["terms"].items()}
    scale = {"energies": abs(e["Potential"]), "virial": e["Kinetic En."], "pressure": 2 * fo.PRESFAC / fo.volume(L) * e["Kinetic En."]}
    worst = {}
    for k, v in d.items():
        kind = "virial" if k[:4] == "Vir-" else "pressure" if k[:4] == "Pres" else "energies" if k not in ("Temperature", "Volume") and k[:4] != "Box-" else None
        if kind:
            worst[kind] = max(worst.get(kind, (0.0, "")), (abs(v) / scale[kind], k))
    F, g = q["near"] + q["mesh"], fo.spread_sites(S, f["f"].copy())
    rms, off = np.sqrt((g ** 2).sum(1).mean()), np.linalg.norm(F - g, axis=1).max()
    limit = {"energies": 1e-4, "virial": 2e-4, "pressure": 2e-4} if single else {"energies": 2e-9, "virial": 1e-6, "pressure": 1e-6}
    ok = len(worst) == 3 and all(worst[k][0] <= limit[k] for k in limit) and off <= (2e-4 if single else 1e-6) * rms
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {S['n']} atoms, {len(d)} values{', single precision' if single else ''}; largest differences: "
          + ", ".join(f"{k} {v:.1e} ({n} {d[n]:+.2g})" for k, (v, n) in worst.items()) + f", one force {off / rms:.1e} of their rms; {t0:.1f} s", flush=True)
    return ok


def whole_steps(folder, name, frames):
    R = DATA / "reference" / folder
    names = [f"{name}_%s{k}" for k in range(frames)] if frames == 3 else ["%s", "%s_next"]
    if not frames or not (R / (names[1] % "x" + ".f64")).exists():
        return True
    T = tpr.read(R / f"{name}.tpr")
    S = fo.prepare(tpr.flatten(T))
    q, L, ek, big = step.Stepper(S, fo.run_params(T, float)), S["box"].copy(), None, [0.0, 0.0]
    x, v = (np.fromfile(R / (names[0] % k + ".f64")).reshape(-1, 3) for k in "xv")
    for s in range(len(names) - 1):
        o = q.advance(s, x, v, L, ek)
        xn, vn = (np.fromfile(R / (names[s + 1] % k + ".f64")).reshape(-1, 3) for k in "xv")
        big = [max(big[0], np.abs(fo.near(o["x"] - xn, o["L"]))[q.has].max()), max(big[1], np.abs(o["v"] - vn)[q.has].max())]
        x, v, L, ek = o["x"], o["v"], o["L"], o["ek"]
    ok = big[0] <= 1e-9 and big[1] <= 2e-7
    print(f"{'ok  ' if ok else 'FAIL'} {folder}/{name}: {len(names) - 1} step(s), thermostat {T.ir.etc}, barostat {T.ir.epc} type {T.ir.epct}: positions {big[0]:.1e} nm, velocities {big[1]:.1e} nm/ps")
    return ok


def main():
    if len(sys.argv) < 2 or [k for k in sys.argv[1:] if k.startswith("-")] or [k for k in sys.argv[2:] if k not in ONE and k != "steps"]:
        raise SystemExit(__doc__)
    work, names = Path(sys.argv[1]), sys.argv[2:]
    good = [compare(n, work / n) for n in ONE if not names or n in names]
    if not names or "steps" in names:
        good += [whole_steps(*s) for s in STEPS]
    print(f"{sum(good)} of {len(good)} agree")
    return 0 if all(good) else 1


if __name__ == "__main__":
    sys.exit(main())
