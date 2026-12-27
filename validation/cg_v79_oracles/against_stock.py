#!/usr/bin/env python3
"""The judge itself against GROMACS, on the CPU: energies, forces, virial and pressure of whole systems, and whole steps with coupling, constraints, frozen beads.

    GMX_D=.../gmx_d GMX=.../gmx python3 -B against_stock.py FOLDER [NAME ...] [step0|start10|every|plain] [double|single]       FOLDER as systems.py wrote it

  double   GMX_D, double precision, 2021.7: how exact the judge is. That version moves virtual sites along with the box instead of placing them again, and Parrinello-Rahman
           rests at the first step of a run; the judge does the same here.
  single   GMX, single precision, the version that the engine is built from: whether the judge follows its rules. The limits are those of single precision.
  step0    -nsteps 0
  start10  two steps from step 10 on, with the settings of the input: step 10 moves the box (Berendsen, C-rescale) and stores the pressure, step 11 couples the temperature
           and pushes the box (Parrinello-Rahman)
  every    two steps of a new run from step 0, coupling and removal of the centre of mass motion at each one: also what a new run does before its first step
  plain    two steps of a new run without energies, virial or coupling in step 1: GROMACS then calculates the bonded forces with other code, which treats dihedrals with an end on their axis in another way
  Every step starts from GROMACS' own frame. Systems of more than 5,000 beads: only step0, in double precision. See LIMITS."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from beadjudge import bonded, files, forces as fo, plumed as pl, pull, step, tpr  # noqa: E402
from beadjudge.bonded import near, rows, volume  # noqa: E402
from beadjudge.judge import MAY_LACK, energy_limit, energy_terms  # noqa: E402

KINDS = ("step0", "start10", "every", "plain", "begin")                      # begin: only what SHAKE makes of the start, with the shake-tol of the input
SUMS = ("Coulomb (SR)", "Coul. recip.", "Potential", "Total Energy")
OF_GROUPS = ("LJ-SR:", "Coul-SR:", "LJ-14:", "Coul-14:")                      # energygrps: parts of sums that are compared as a whole; the engine doesn't write them
# energies, conserved (its change from step to step): share of the potential energy; temperature: of 300 K; virial, pressure: share of the kinetic part; forces: share of their rms; noise: worst error of a force over what single precision explains; nm, nm/ps
LIMITS = {"double": {"energies": 2e-9, "conserved": 4e-9, "temperature": 1e-9, "virial": 1e-6, "pressure": 1e-6, "forces": 1e-6, "noise": 0.01, "x": 1e-9, "v": 1e-7, "box": 2e-9},
          "single": {"energies": 3e-6, "conserved": 6e-6, "temperature": 3e-6, "virial": 3e-5, "pressure": 3e-5, "forces": 1e-3, "noise": 15.0, "x": 5e-6, "v": 5e-4, "box": 5e-6}}
ALL = {k: 1 for k in ("nstxout", "nstvout", "nstfout", "nstenergy", "nstcalcenergy", "nstlog")}
CHANGES = {"step0": {"nsteps": 0, "continuation": 1}, "start10": {"nsteps": 2, "init-step": 10, "continuation": 1},
           "every": {"nsteps": 2, "nsttcouple": 1, "nstpcouple": 1, "nstcomm": 1, "continuation": 0},
           "begin": {"nsteps": 0, "continuation": 0},
           "plain": {"nsteps": 2, "nsttcouple": 10, "nstpcouple": 10, "nstcomm": 10, "continuation": 0, "nstenergy": 100, "nstcalcenergy": 100, "nstlog": 100}}
NOT_STOCK = {"pull_relative": "GROMACS adds a force to the reference groups that was never set (pull.cpp, calculateVectorForces: force23)",
             "pull_origin": "a fixed point is taken for the start of the second and third distance, too (pull.cpp, low_get_pull_coord_dr); a cylinder along -z (pullutil.cpp, cyl_dev)",
             "pull_turns": "a dihedral's reference is taken back by one turn only (pull.cpp, make_periodic_2pi)",
             "bias_energy": "GROMACS never tells PLUMED the energy",
             "switch_lump": "the switched part of the force acts on excluded pairs, but only where a cluster has a charge (STOCK_FACTS.md, 24)"}
# share of the energies that GROMACS itself loses in single precision, because it adds them up one by one: 0.6 kJ/mol for 3,200 ions, 0.02 kJ/mol of the kinetic energy of 4,096 beads (added up one by one in
# single precision here: 0.01). In double precision it agrees with the judge to 4e-12 in both systems; gather_bias is gather_waves with a bias
ROUGH = {"gather_waves": 2e-5, "gather_bias": 2e-5, "gather_tug": 5e-6}
ONLY_DOUBLE = {"melt_2": "GROMACS adds up the Coulomb energy of its thousands of charges in single precision, which leaves it off by 0.75 kJ/mol, 5e-6 of all energies"}


def stock(gmx, d, name, threads=1, plumed=None):
    """Runs mdrun on the CPU in d. Returns energies and frames. plumed: folder in which PLUMED runs with the script d/plumed.dat."""
    top = Path(gmx).resolve().parents[1] / "share/gromacs"
    # the first two: new memory holds zeros. 2021.7 moves beads outside of all COM groups by a velocity that it never sets (STOCK_FACTS.md, 6)
    env = {**os.environ, "MALLOC_PERTURB_": "255", "GLIBC_TUNABLES": "glibc.malloc.tcache_count=0", "GMX_NBNXN_EWALD_ANALYTICAL": "1", "GMX_DD_SINGLE_RANK": "0", "OMP_NUM_THREADS": str(threads), "GMX_MAXBACKUP": "-1", **({"GMXDATA": str(top), "GMXLIB": str(top / "top")} if top.exists() else {})}
    more = []
    if plumed:
        env["PLUMED_KERNEL"], more = str(Path(pl.library()).parent / "libplumedKernel.so"), ["-plumed", str(d / "plumed.dat")]
    r = subprocess.run(["nice", "-n", "10", gmx, "-quiet", "mdrun", "-s", str(d / f"{name}.tpr"), "-deffnm", str(d / name), "-ntmpi", "1", "-ntomp", str(threads), "-nb", "cpu", "-pin", "off", "-cpt", "-1",
                        *more], cwd=plumed or d, env=env, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit(f"{d} {name}: {r.stderr[-1500:]}")
    return files.read_edr(d / f"{name}.edr"), list(files.read_trr(d / f"{name}.trr"))


def worse(a, b):
    """The larger one of two (value, ...); one that isn't a number beats everything."""
    return b if not b[0] <= a[0] else a


def energies(q, o, r, e, L):
    """Largest differences of energies, virial and pressure, each against its natural size: kind -> (share, name, difference)."""
    mine = {k: v for k, v in energy_terms(q, o, r, L).items() if not k.startswith(("Box-", "Volume", "Density"))}
    V = volume(L)
    size = {"temperature": 300.0, "energies": sum(abs(v) for k, v in fo.gromacs_terms(r["E"]).items() if k != "Potential"), "virial": e["Kinetic En."], "pressure": 2 * fo.PRESFAC / V * e["Kinetic En."]}
    worst, missing, chains = {}, [], 0.01 / size["virial"] * len(q.S.get("CONSTR", ())) if q.real is np.float32 else 0.0      # rounding of each constraint, all in one row at worst
    sums = energy_limit(q.r) / size["energies"] if q.real is np.float32 else 0.0         # GROMACS adds up the energies of charges in single precision
    for k, y in mine.items():
        kind = "virial" if k[:4] == "Vir-" else "pressure" if k[:4] == "Pres" else "temperature" if k[:2] in ("T-", "Te") else "energies"
        if k not in e:
            if not k.startswith(MAY_LACK):
                missing.append(k)
            continue
        worst[kind] = worse(worst.get(kind, (0.0, "", 0.0)), (max(abs(e[k] - y) / size[kind] - (chains if kind in ("virial", "pressure") else sums if k in SUMS else 0.0), 0.0), k, e[k] - y))
    known = set(mine) | {"Conserved En.", "Temperature", "Constr. rmsd", "Box-X", "Box-Y", "Box-Z", "Volume", "Density", "pV", "Enthalpy", "#Surf*SurfTen", "Position Rest.", "step", "t"}
    known |= {k for k in e if k.startswith(OF_GROUPS) or k[:2] in ("T-", "La", "Bo", "Mu", "Co", "Pc") and k not in ("Coulomb (SR)", "Coul. recip.", "Coulomb-14", "COM Pull En.")}
    return worst, missing, [k for k in e if k not in known and e[k] != 0]


def by_mistake(S, P, r, L, left):
    """Puts into r the force that GROMACS leaves on excluded pairs by mistake (STOCK_FACTS.md, 24). It does so only in clusters with a charge, and the clusters aren't known here. But for each pair the force is there or
    it isn't: so take the pairs that explain what is left between GROMACS' forces and the judge's. If that isn't the reason, it stays, and the comparison fails."""
    pairs = fo.switched_pairs(S, P, r["x"], L)
    if not len(pairs):
        return
    push = [fo.without(S, {**r, "E": dict(r["E"]), "vir": dict(r["vir"])}, L, w[None]) for w in pairs]
    group = np.arange(S["n"])                                      # pairs that push the same beads belong together
    for f in push:
        k = np.flatnonzero(f.any(1))
        for g in group[k]:
            group[group == g] = group[k[0]] if len(k) else g
    take = np.zeros(len(pairs), bool)
    of = np.array([group[np.flatnonzero(f.any(1))[0]] if f.any() else -1 for f in push])
    for g in set(of) - {-1}:
        k, b = np.flatnonzero(of == g), np.flatnonzero(group == g)
        A, d = np.array([push[m][b].ravel() for m in k]).T, left[b].ravel()
        u, s, v = np.linalg.svd(A, full_matrices=True)
        rank = int((s > 1e-7 * s[0]).sum())
        w, free = (v[:rank].T / s[:rank]) @ (u[:, :rank].T @ d), np.flatnonzero((np.abs(v[rank:]) > 1e-6).any(0))     # free: pairs whose forces add up to others'; for them try everything
        w = np.where(w > 0.5, 1.0, 0.0)
        if 0 < len(free) <= 20:
            w[free] = 0.0
            B, e = A[:, free], d - A @ w
            G, h = B.T @ B, B.T @ e
            z = ((np.arange(2 ** len(free))[:, None] >> np.arange(len(free))) & 1).astype(np.float32)
            w[free] = z[np.argmin(((z @ G) * z).sum(1) - 2 * z @ h)]
        take[k] = w > 0.5
    if take.any():
        fo.without(S, r, L, pairs[take])


def compare(d, kind, gmx, precision="double"):
    name, lim, single = {"step0": "p0", "start10": "p10", "every": "p1", "plain": "p2", "begin": "p3"}[kind], LIMITS[precision], precision == "single"
    d = d.resolve()
    lim = {**lim, "energies": ROUGH[d.name]} if single and d.name in ROUGH else lim
    source, biased = d / ("run.tpr" if single else "double.tpr"), (d / "plumed.dat").exists()
    if biased and not single:                                      # 2021.7 has no interface to PLUMED
        return None
    S = fo.prepare(tpr.flatten(tpr.read(source)))
    if S["n"] > 5000 and (kind != "step0" or single):              # GROMACS adds up energies in single precision: the sums of large systems are off
        return None
    x = S["sites"].place(S["x"].astype(float), S["box"])
    if kind == "begin" and (S["tpr"].ir.constr_alg != step.SHAKE or "CONSTR" not in S):
        return None
    r = S["tpr"].ir                                                # a list with a fixed, wide buffer: with a tolerance GROMACS prunes it to 0.001 nm beyond the cutoff and loses pairs
    change = {**ALL, **CHANGES[kind], "verlet-buffer-tolerance": -1, "rlist": max(r.rvdw, r.rcoulomb) + 0.25}
    if kind == "every" and r.epc == 2 and single:                  # a push at the very first step that single precision can show
        change["tau-p"] = r.tau_p / 20
    if r.constr_alg == step.SHAKE and not single and kind != "begin":     # then it solves the constraints exactly, and LINCS with many iterations does, too
        change["shake-tol"] = 1e-12
    t = tpr.edit(source, d / f"{name}.tpr", change, x=x)
    here = [d / f"{name}_plumed_{k}" for k in ("stock", "judge")] if biased else [None, None]
    for k in here:
        if k:
            shutil.rmtree(k, ignore_errors=True)
            shutil.copytree(d / "plumed_start", k)
    en, fr = stock(gmx, d, name, plumed=here[0])
    book = {int(e["step"]): e for e in en}
    files.FIRST = t.ir.init_step                                    # .trr files hold 32 bits of a step
    fr = [dict(f, step=files.whole(f["step"])) for f in fr]
    S = fo.prepare(tpr.flatten(t))
    S["sites"].forward = True                                      # GROMACS' order when it hands on the forces of sites (STOCK_FACTS.md, 26): matters only for type N built from type N
    if not single and len(S.get("PIDIHS", ())) and not len(S.get("IDIHS", ())):                      # 2021.7 has one name for both kinds of impropers
        for w in en:
            w["Per. Imp. Dih."] = w.pop("Improper Dih.")
    q = step.Stepper(S, fo.run_params(t, np.float32 if single else float, "input"), extras=pull.attach(S), real=np.float32 if single else np.float64, old=not single,
                     plumed=pl.Plumed(S, d / "plumed.dat", here[1]) if biased else None)
    if r.constr_alg == step.SHAKE and q.lincs is not None:
        q.lincs.order, q.lincs.iter = 8, 12
    bonded.SOFT, bonded.HARD = (2.0 ** -22, 2.0 ** -23) if single else (2.0 ** -51, 2.0 ** -52)                        # the limits near the axis of a dihedral are roundings of the precision
    q.soft = lambda s: bonded.SIMD if q.plain(s) else ()
    t0, bad, text = time.time(), [], []
    worst, ek, before = {}, None, 0.0
    if kind in ("every", "plain", "begin"):                                   # what a new run does before its first step
        px, pv = q.prepare(S["x"].astype(float), S["v"].astype(float), S["box"])
        worst["start x"] = (np.abs(near(px - fr[0]["x"], S["box"]))[q.has].max(), lim["x"])
        worst["start v"] = (np.abs(pv - fr[0]["v"])[q.has].max(), lim["v"])
    if kind == "begin":
        text.append(f"moved by up to {np.abs(near(fr[0]['x'] - S['x'], S['box'])).max():.1e} nm, the last bead {q.shake.moved.max()} times")
    for k, a in enumerate(fr if kind != "begin" else ()):
        s, x, v, L = a["step"], a["x"], a["v"], a["box"]
        e = book.get(s)                                            # None: a step without energies
        r = q.forces(s, x, L, edge=3e-6 if single else 0.0, noise=True)     # edge: a pair that close to the cutoff may fall on either side
        by_mistake(S, q.P, r, L, np.where(q.has[:, None], a["f"], 0.0) - r["near"] - r["mesh"])
        q.heard = np.array([[e[f"Pres-{a}{b}"] for b in "XYZ"] for a in "XYZ"]) if single and e and "Pres-XX" in e else None     # as in the judge: the box follows GROMACS' own pressure
        o = q.advance(s, x, v, L, ek, r)
        ek = o["ek"]
        w, missing, more = energies(q, o, r, e, L) if e else ({}, [], [])
        now = fo.gromacs_terms(r["E"])["Potential"] + o["ekin"] + o["box_energy"]
        if e and s - 1 in book and "Conserved En." in e:           # its change: the sum of heat and work begins somewhere
            miss = e["Conserved En."] - book[s - 1]["Conserved En."] - (now - before - o["heat"] + o["work"])
            w["conserved"] = (abs(miss) / max(abs(e["Potential"]), abs(r["E"].get("self", 0.0)) if single else 0.0), "Conserved En.", miss)      # a few charges alone: their sum over the mesh is as large as their self-energy
        before = now
        for key, (share, term, diff) in w.items():
            worst[key] = worse(worst.get(key, (0.0, lim[key], "")), (share, lim[key], f"{term} {diff:+.1e}"))
        if missing or more:
            bad.append(f"step {s}: GROMACS lacks {missing}, the judge lacks {more}")
        F = r["near"] + r["mesh"]
        f = np.where(q.has[:, None], a["f"], 0.0)
        off = np.maximum(np.linalg.norm(F - f, axis=1) - r["edge"], 0.0)
        if off[~q.has].any():
            bad.append(f"step {s}: force left on a site")
        size = np.sqrt((F ** 2).sum(1).mean())
        fine = np.where(r["noise"] < 0.1 * lim["forces"] * size, off, 0.0) if single else off          # a bead next to the axis of a dihedral has a force with large rounding: that one only against what it has to be
        worst["forces"] = worse(worst.get("forces", (0.0, lim["forces"], "")), (fine.max() / size, lim["forces"], f"bead {fine.argmax()}"))
        z = np.where(q.has, off, 0.0) / np.where(r["noise"] > 0, r["noise"], 1.0)
        worst["noise"] = worse(worst.get("noise", (0.0, lim["noise"], "")), (z.max(), lim["noise"], f"bead {z.argmax()}"))
        if k + 1 < len(fr):
            b = fr[k + 1]
            for key, val in (("x", np.abs(near(o["x"] - b["x"], b["box"])).max()), ("v", np.abs(o["v"] - b["v"])[q.has].max()), ("box", np.abs(np.asarray(o["L"]) - b["box"]).max())):
                worst[key] = worse(worst.get(key, (0.0, lim[key])), (val, lim[key]))
            moved = np.abs(np.array(rows(b["box"])) - rows(L)).max()
            text.append(f"{s}->{s + 1}: lam {np.ptp(o['lam']) + abs(o['lam'][0] - 1):.1e} box {moved:.1e}")
    if biased:                                                     # what PLUMED wrote: number by number
        q.plumed.close()
        text.append(f"bias {q.plumed.bias:.1f}")
        for a in sorted(here[0].iterdir()):
            if a.name in ("PLUMED.OUT", "judge_plumed.err") or a.name.startswith("bck."):
                continue
            if not (here[1] / a.name).exists():
                bad.append(f"the judge's PLUMED wrote no {a.name}")
                continue
            lines, wrong = pl.compare_files(here[1] / a.name, a)
            text.append(f"{a.name} {lines} lines")
            bad += [f"{a.name}: {w}" for w in wrong[:3]]
        for k in here:
            shutil.rmtree(k)
    bad += [f"{k} {v[0]:.1e} > {v[1]:.0e}" for k, v in worst.items() if not v[0] <= v[1]]
    print(f"{'FAIL' if bad else 'ok  '} {d.name:13s} {precision} {kind:7s} " + ", ".join(f"{k} {v[0]:.0e}" + (f" ({v[2]})" if len(v) > 2 and v[0] > 0.1 * v[1] else "") for k, v in worst.items())
          + (" | " + "; ".join(text) if text else "") + f" | {time.time() - t0:.1f} s" + ("\n     " + "; ".join(bad) if bad else ""), flush=True)
    for e in ("edr", "log", "gro", "cpt", "tpr", "trr", "xvg"):
        (d / f"{name}.{e}").unlink(missing_ok=True)
    for e in ("pullx", "pullf"):
        (d / f"{name}_{e}.xvg").unlink(missing_ok=True)
    return not bad


def main():
    a = sys.argv[1:]
    have = {"double": os.environ.get("GMX_D"), "single": os.environ.get("GMX")}
    if not a or a[0].startswith("-") or not any(have.values()):
        raise SystemExit(__doc__)
    kinds, precisions = [k for k in a[1:] if k in KINDS] or KINDS, [k for k in a[1:] if k in LIMITS] or [k for k in LIMITS if have[k]]
    names = [k for k in a[1:] if k not in KINDS and k not in LIMITS] or sorted(p.parent.name for p in Path(a[0]).glob("*/double.tpr"))
    for n in names:
        if n in NOT_STOCK:
            print(f"--   {n:13s} left out: {NOT_STOCK[n]}")
        elif n in ONLY_DOUBLE and "single" in precisions:
            print(f"--   {n:13s} left out in single precision: {ONLY_DOUBLE[n]}")
    good = [compare(Path(a[0]) / n, k, have[p], p) for n in names if n not in NOT_STOCK for p in precisions if p == "double" or n not in ONLY_DOUBLE for k in kinds]
    good = [g for g in good if g is not None]
    print(f"{sum(good)} of {len(good)} agree")
    return 0 if all(good) else 1


if __name__ == "__main__":
    sys.exit(main())
