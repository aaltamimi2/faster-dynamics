#!/usr/bin/env python3
"""Small systems in boxes that aren't rectangular: a peptide in a rhombic dodecahedron, a truncated octahedron and a hexagonal prism, with at least 0.6 nm more than two cutoffs along each edge.
The octahedron has 1.0 nm more: 3.9 nm wide it was 3.18 nm high and shrank by 1.9 %, but the program needs 3.25 nm for lists that last ten steps of 4 fs.

    GMX_D=.../bin/gmx_d python3 -B make_tilted.py OUT        writes OUT/{dodecahedron,octahedron,prism}.tpr, double precision, readable by every newer GROMACS

With AA3_AQUAPORIN, the folder aqp_ensemble of Zenodo 3893789 (CC BY 4.0), also aquaporin.tpr: four channels in POPC, 109,992 atoms, hexagonal as published, but without
pulling and AWH. GROMACS only builds (editconf, solvate, grompp). The overlaps that solvate leaves are taken away by steps downhill in the judge's own forces, no mdrun."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aa3judge import files, forces as fo, step, tpr  # noqa: E402

DATA = Path(os.environ.get("AA3_DATA", HERE.parents[1] / ".work/aa_v3/shared")) / "reference"
MDP = {"integrator": "md", "dt": 0.002, "nsteps": 5000, "nstlist": 20, "cutoff-scheme": "Verlet", "coulombtype": "PME", "rcoulomb": 1.0, "rvdw": 1.0, "vdw-modifier": "Potential-shift",
       "DispCorr": "EnerPres", "fourierspacing": 0.12, "constraints": "h-bonds", "lincs-order": 6, "lincs-iter": 2, "tcoupl": "V-rescale", "tc-grps": "System", "tau-t": 0.5, "ref-t": 300,
       "nsttcouple": 10, "nstcalcenergy": 10, "nstenergy": 100, "pcoupl": "C-rescale", "pcoupltype": "isotropic", "nstpcouple": 10, "tau-p": 2.0, "ref-p": 1.0, "compressibility": 4.5e-5,
       "comm-mode": "linear", "nstcomm": 100, "continuation": "yes", "ld-seed": 5317}
CHARMM = {"rcoulomb": 1.2, "rvdw": 1.2, "vdw-modifier": "Force-switch", "rvdw-switch": 1.0, "DispCorr": "no"}
SEMI = {"pcoupltype": "semiisotropic", "ref-p": "1.0 1.0", "compressibility": "4.5e-5 3e-5", "tau-p": 3.0}
HELD = {"define": "-DPOSRES", "refcoord-scaling": "com"}
SYSTEMS = {"dodecahedron": ("a99", ["-bt", "dodecahedron", "-box", "3.9"], "tip4p.gro", MDP), "octahedron": ("c27", ["-bt", "octahedron", "-box", "4.2"], "spc216.gro", {**MDP, **CHARMM}),
           "prism": ("a99", ["-bt", "triclinic", "-box", "3.4", "3.4", "3.5", "-angles", "90", "90", "60"], "tip4p.gro", {**MDP, **SEMI, **HELD})}

MEMBRANE = {**MDP, **CHARMM, "dt": 0.0025, "fourierspacing": 0.14, "ewald-rtol": 1e-6, "ref-t": 310, "pcoupltype": "semiisotropic", "ref-p": "1.0 1.0",
            "compressibility": "4.5e-5 4.5e-5", "tau-p": 5.0, "refcoord-scaling": "com", "lincs-order": 4, "lincs-iter": 1}


def gmx(d, *a, text=None):
    top = Path(os.environ["GMX_D"]).resolve().parents[1] / "share/gromacs"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1", "GMXDATA": str(top), "GMXLIB": str(top / "top")}
    r = subprocess.run([os.environ["GMX_D"], "-quiet", *a], cwd=d, env=env, input=text, capture_output=True, text=True, timeout=300)
    if r.returncode:
        raise SystemExit(f"{' '.join(a)}\n{(r.stdout + r.stderr)[-1500:]}")


def relax(src, dst, steps=150, seed=7):
    """Downhill along the forces, at most 0.01 nm per step, constraints kept; then velocities for 300 K, the centre of mass at rest."""
    t = tpr.read(src)
    S = fo.prepare(tpr.flatten(t))
    P = fo.run_params(t, float)
    q, x, L, most = step.Stepper(S, P), S["x"].astype(float), np.asarray(S["box"], float), 0.01
    x, r = fo.place_sites(S, q.constrain(x, x.copy(), L)[0], L), None
    for k in range(steps):
        r = fo.evaluate(S, x, L, P) if r is None else r
        F = r["near"] + r["mesh"]
        y = x + F / np.linalg.norm(F, axis=1).max() * most * q.has[:, None]
        y = fo.place_sites(S, q.constrain(x, y, L)[0], L)
        new = fo.evaluate(S, y, L, P)
        if sum(new["E"].values()) < sum(r["E"].values()):
            x, r, most = y, new, most * 1.2
        else:
            most *= 0.4
        if most < 1e-6:
            break
    v = np.random.default_rng(seed).normal(size=x.shape) * np.sqrt(fo.BOLTZ * 300.0 * q.im)[:, None]
    x, v = q.prepare(x, v, L, converged=True)
    x = fo.place_sites(S, x, L)
    tpr.edit(src, dst, {}, x=x, v=v)
    r = fo.evaluate(S, x, L, P)
    print(f"{dst.name}: {S['n']} atoms, box {np.array2string(L.ravel(), precision=4)}, mesh {P['K']}, potential energy {sum(r['E'].values()):.0f} kJ/mol, largest force "
          f"{np.linalg.norm(r['near'] + r['mesh'], axis=1).max():.0f}, {k + 1} steps", flush=True)


def main(out):
    out = Path(out).resolve()
    for name, (base, box, water, mdp) in SYSTEMS.items():
        d = out / f"build_{name}"
        d.mkdir(parents=True, exist_ok=True)
        top = (DATA / base / "topol.top").read_text()
        head = top[:top.index("[ molecules ]")]
        atoms = int((tpr.flatten(tpr.read(DATA / base / "one.tpr"))["molid"] == 0).sum())
        (d / "topol.top").write_text(head + "[ molecules ]\nProtein_chain_A 1\n")
        (d / "posre.itp").write_text("[ position_restraints ]\n" + "".join(f"{i + 1} 1 1000 1000 1000\n" for i in range(0, atoms, 5)))
        gmx(d, "trjconv", "-s", str(DATA / base / "one.tpr"), "-f", str(DATA / base / "conf.gro"), "-pbc", "whole", "-o", "pep.gro", text="Protein\n")
        gmx(d, "editconf", "-f", "pep.gro", *box, "-c", "-o", "box.gro")
        gmx(d, "solvate", "-cp", "box.gro", "-cs", water, "-p", "topol.top", "-o", "solv.gro")
        (d / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in mdp.items()))
        gmx(d, "grompp", "-f", "md.mdp", "-c", "solv.gro", "-r", "solv.gro", "-p", "topol.top", "-o", "raw.tpr", "-maxwarn", "5")
        relax(d / "raw.tpr", out / f"{name}.tpr")
    if os.environ.get("AA3_AQUAPORIN"):
        d, src = out / "build_aquaporin", Path(os.environ["AA3_AQUAPORIN"]).resolve()
        d.mkdir(exist_ok=True)
        (d / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in MEMBRANE.items()))
        gmx(d, "grompp", "-f", str(d / "md.mdp"), "-c", str(src / "conf.gro"), "-p", str(src / "topol.top"), "-o", str(out / "aquaporin.tpr"), "-maxwarn", "5")
        print("aquaporin.tpr", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.environ.get("GMX_D"):
        raise SystemExit(__doc__)
    main(sys.argv[1])
