#!/usr/bin/env python3
"""AA-v3 program against stock GROMACS in double precision (ORION): the same .tpr in both, two steps, everything that ends up in the files.

  aa_v3_stock_parity.py PROGRAM SYSTEMS OUT [CASE ...]

PROGRAM   src/aa_v3_md_cli.cu, built for the CPU (tests/cuda_on_cpu/build.sh) or with nvcc. Or a folder with files CASE.trr, .edr, .gro and .out that the
          program has written elsewhere from the CASE.tpr of .work/aa_v3/shared/reference/cases, on a card for example (20_orion.sh does it): then these are compared
SYSTEMS   folder with prepared systems, each with em.gro and topol.top (+ posre.itp, ref.gro, index.ndx); GMX_D: the gmx_d to use, 2021.7
          GMX_NEW: a gmx of 2025 or later in mixed precision. Only with it the cases with several centres of the references are run and com is tested from text files
OUT       work folder, used again by the next run
CASE      a name of the table below (all of them if none is given), or a ready FILE.tpr, of which both programs run two steps
Every case of the table is a small change of the run settings. Compared: positions, velocities and forces of steps 0, 1 and 2, all energies, the pressure tensor, the box.
Then the program runs once from a .tpr and once from the files behind it (-f -c -p -r), which has to give the same trajectory.
Two cases at a time.
"""
import concurrent.futures as cf, os, pathlib, shutil, subprocess, sys, time
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import aa_v3_fp64_oracle as oracle

GMX = pathlib.Path(os.environ.get("GMX_D", "/home/aaltamimi2/gromacs-2021.7-double-local/bin/gmx_d"))
SHARE = GMX.parent.parent / "share/gromacs"
NEW = pathlib.Path(os.environ.get("GMX_NEW", "/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build/bin/gmx"))
ENV = {**os.environ, "GMXDATA": str(SHARE), "GMXLIB": str(SHARE / "top"), "GMX_MAXBACKUP": "-1", "OMP_NUM_THREADS": "1", "GMX_NBNXN_EWALD_ANALYTICAL": "1"}

BASE = {"integrator": "md", "dt": "0.002", "nsteps": "2", "cutoff-scheme": "Verlet", "verlet-buffer-tolerance": "-1", "rlist": "1.35", "nstlist": "10", "coulombtype": "PME",
        "rcoulomb": "1.2", "rvdw": "1.2", "vdw-modifier": "Force-switch", "rvdw-switch": "1.0", "DispCorr": "no", "fourier-nx": "32", "fourier-ny": "36", "fourier-nz": "40",
        "pme-order": "4", "ewald-rtol": "1e-5", "constraints": "h-bonds", "lincs-order": "8", "lincs-iter": "4", "continuation": "no", "gen-vel": "yes", "gen-temp": "300",
        "gen-seed": "4711", "ld-seed": "2026", "comm-mode": "linear", "nstcomm": "1", "nstxout": "1", "nstvout": "1", "nstfout": "1", "nstenergy": "1", "nstcalcenergy": "1",
        "nstlog": "1", "tcoupl": "V-rescale", "nsttcouple": "1", "tc-grps": "System", "tau-t": "0.5", "ref-t": "300", "pcoupl": "C-rescale", "nstpcouple": "1", "tau-p": "2",
        "pcoupltype": "isotropic", "compressibility": "4.5e-5", "ref-p": "1", "refcoord-scaling": "no"}
SHIFT = {"rcoulomb": "1.0", "rvdw": "1.0", "vdw-modifier": "Potential-shift", "rvdw-switch": "0"}
NVE = {"tcoupl": "no", "pcoupl": "no", "comm-mode": "none"}
PRESS = {"ref-p": "10000", "tau-p": "0.2"}
HEAVY = {"dt": "0.004", "lincs-order": "6", "lincs-iter": "2"}
CUBE = {"fourier-nx": "40", "fourier-ny": "40", "fourier-nz": "40"}
CASES = {  # name: (system, changes)
    "charmm": ("c27", {}),
    "amber-tip4p-tail": ("a99", {**SHIFT, "DispCorr": "EnerPres"}),
    "opls-tip4p": ("opl", SHIFT),
    # fourier.py makes these two: the dihedrals of OPLS as type 5, all of them or every second one
    "fourier": ("oplf", SHIFT),
    "fourier-ryckaert": ("oplm", SHIFT),
    "charged": ("c27k", {}),
    "nve": ("c27", NVE),
    "groups": ("c27", {"tc-grps": "Protein Water_and_ions", "tau-t": "0.5 0.2", "ref-t": "300 300", "comm-grps": "Protein Water_and_ions"}),
    "semi": ("a99", {**SHIFT, "DispCorr": "EnerPres", "pcoupltype": "semiisotropic", "compressibility": "4.5e-5 3e-5", "ref-p": "1 2"}),
    "fixed-z": ("c27", {"pcoupltype": "semiisotropic", "compressibility": "4.5e-5 0", "ref-p": "1 1"}),
    "lincs-4-1": ("c27", {"lincs-order": "4", "lincs-iter": "1"}),
    "all-bonds": ("c27", {"constraints": "all-bonds"}),
    "all-bonds-4-1": ("a99", {**SHIFT, "constraints": "all-bonds", "lincs-order": "4", "lincs-iter": "1", "continuation": "yes"}),
    "no-constraints": ("a99", {**SHIFT, "constraints": "none", "dt": "0.0005"}),
    "split-pme": ("c27", {"mts": "yes", "mts-levels": "2", "mts-level2-forces": "longrange-nonbonded", "mts-level2-factor": "2", "nstcalcenergy": "2", "nstenergy": "2", "nstlog": "2",
                          "nstfout": "2", "nsttcouple": "2", "nstpcouple": "2", "nstcomm": "2"}),
    "restraints": ("c27", {"define": "-DPOSRES"}),
    # restrain.py in .work/aa_v3/orion/ref makes c27r, a99r and mixr: dihedral restraints, and references moved by up to 0.05 nm in a box 2 % larger. At
    # 10,000 bar the box shrinks by 0.15 % per step, so references that follow it wrongly are found within two steps.
    "restraints-all": ("c27r", {"define": "-DPOSRES", "refcoord-scaling": "all", **PRESS}),
    "restraints-com": ("c27r", {"define": "-DPOSRES", "refcoord-scaling": "com", **PRESS}),
    "restraints-semi": ("a99r", {**SHIFT, "define": "-DPOSRES", "refcoord-scaling": "com", **PRESS, "pcoupltype": "semiisotropic", "compressibility": "4.5e-5 3e-5", "ref-p": "10000 5000"}),
    "restraints-nvt": ("a99r", {**SHIFT, "define": "-DPOSRES", "refcoord-scaling": "com", "pcoupl": "no"}),
    "dihedral-restraints": ("c27r", {"define": "-DDIHRES"}),
    "equilibration": ("a99r", {**SHIFT, "define": "-DPOSRES -DDIHRES", "refcoord-scaling": "com", "pcoupltype": "semiisotropic", "compressibility": "4.5e-5 4.5e-5", "ref-p": "1 1",
                               "tc-grps": "Protein Water_and_ions", "tau-t": "1 1", "ref-t": "300 300", "comm-grps": "Protein Water_and_ions"}),
    "several-centres": ("mixr", {**SHIFT, "define": "-DPOSRES -DDIHRES", "refcoord-scaling": "com", **PRESS, "comm-grps": "First Second"}),
    "switch-tail": ("c27", {"DispCorr": "EnerPres"}),
    "tail-energy": ("a99", {**SHIFT, "DispCorr": "Ener"}),
    "water-3": ("wat3", SHIFT),
    "water-4": ("wat4", {**SHIFT, "DispCorr": "EnerPres"}),
    "water-opc": ("opc", {**SHIFT, "DispCorr": "EnerPres"}),
    "water-tip4p-2005": ("tip4p2005", {**SHIFT, "DispCorr": "EnerPres"}),
    "no-water": ("dry", SHIFT),
    # boxes that lean over; prep_tilted.sh in .work/aa_v3/orion/ref makes the systems
    "dodecahedron": ("dode", CUBE),
    "dodecahedron-all": ("dode", {**CUBE, "define": "-DPOSRES", "refcoord-scaling": "all", **PRESS}),
    "octahedron": ("octa", {**CUBE, **SHIFT, "DispCorr": "EnerPres"}),
    "octahedron-nve": ("octa", {**CUBE, **SHIFT, **NVE}),
    "prism-semi": ("hexa", {**CUBE, **SHIFT, "DispCorr": "EnerPres", "define": "-DPOSRES", "refcoord-scaling": "com", **PRESS, "pcoupltype": "semiisotropic", "compressibility": "4.5e-5 3e-5",
                            "ref-p": "10000 5000"}),
    # hydrogens with three times their mass, water too (.work/aa_v3/orion/ref/heavy_h.py makes these systems)
    "4-fs-amber": ("a99h", {**SHIFT, "DispCorr": "EnerPres", **HEAVY}),
    "4-fs-charmm": ("c27h", HEAVY),
}
# For 2 fs. Positions in single precision are good to about 1e-7 nm. A constraint turns that into a velocity (divided by dt) and a virial (divided by dt^2),
# so the limits of v and p grow for shorter steps. The rounding of a position grows with the box: 2.4e-7 nm per unit in the last place up to 4 nm, 9.5e-7 nm
# from 8 nm on. So the limits of x and v grow with the longest edge above 4 nm.
LIMIT = {"x": 2e-6, "v": 1e-3, "f": 1e-3, "E": 2e-6, "p": 0.5, "box": 1e-6}
# 2021.7 has one centre for all references with refcoord-scaling = com. Since 2025 every group of comm-grps has its own, over all atoms of the molecule blocks with
# restraints, and the box of -c counts, not that of -r. The program follows 2026, so these text files are compared with a .tpr of NEW, and the last case with its mdrun.
RECENT = {"several-centres"}


def run(out, name, *cmd, **kw):
    r = subprocess.run([str(c) for c in cmd], cwd=out, env={**ENV, "GMXDATA": str(NEW.parents[2] / "stock/share")} if cmd[0] == NEW else ENV, stdout=open(out / f"{name}.txt", "w"), stderr=subprocess.STDOUT, timeout=900, **kw)
    if r.returncode:
        raise RuntimeError(f"{name} failed: " + " | ".join((out / f"{name}.txt").read_text().strip().splitlines()[-6:])[:600])


def nearest(d, box):
    """d without whole box vectors (the rows of box, as GROMACS writes them): along z, then y, then x"""
    for k in (2, 1, 0):
        d = d - np.outer(np.rint(d[:, k] / box[k, k]), box[k])
    return d


def differences(a, b, x, v, f):
    """Largest differences of two .trr of the same steps (nm, nm/ps, of the rms force) that are above the given limits"""
    a, b, out = oracle.read_trr(a), oracle.read_trr(b), []
    if [p["step"] for p in a] != [q["step"] for q in b]:
        return ["other frames"]
    for p, q in zip(a, b):
        box = np.asarray(q["box"], float).reshape(3, 3)
        for c, limit in (("x", x), ("v", v), ("f", f)):
            if (p.get(c) is None) != (q.get(c) is None):
                out.append(f"{c} of step {p['step']} is only in one file")
            elif q.get(c) is not None:
                d = np.asarray(p[c], float) - np.asarray(q[c], float)
                d = nearest(d, box) if c == "x" else d
                scale = np.sqrt((np.asarray(q[c], float) ** 2).sum(1).mean()) if c == "f" else 1.0
                worst = np.linalg.norm(d, axis=1).max() / scale
                if not worst <= limit:
                    out.append(f"{c}, step {p['step']}: {worst:.1e}")
    return out


def case(program, systems, root, name):
    ready = name.endswith(".tpr")
    system, change = ("", {}) if ready else CASES[name]
    src, out, tpr = systems / system, root / pathlib.Path(name).stem, pathlib.Path(name).resolve() if ready else "md.tpr"
    out.mkdir(parents=True, exist_ok=True)
    stock, recent = NEW if name in RECENT else GMX, change.get("refcoord-scaling") == "com" and "POSRES" in change.get("define", "")
    t = time.time()
    if not ready:
        (out / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**BASE, **change}.items()))
    files = ["-p", src / "topol.top", "-r", src / ("ref.gro" if (src / "ref.gro").exists() else "em.gro")] + (["-n", src / "index.ndx"] if (src / "index.ndx").exists() else [])
    grompp = [stock, "-quiet", "-nobackup", "grompp", *files, "-maxwarn", "5"]
    if change.get("continuation") == "yes":
        # mdrun constrains the start of a new run with the LINCS of the run, the program does it exactly. With few LINCS iterations the two differ. So this
        # case starts from a state that has been constrained with many of them.
        first = {**BASE, **change, "continuation": "no", "nsteps": "0", "lincs-order": "8", "lincs-iter": "8"}
        (out / "start.mdp").write_text("".join(f"{k} = {v}\n" for k, v in first.items()))
        run(out, "grompp0", *grompp, "-f", "start.mdp", "-c", src / "em.gro", "-o", "start.tpr", "-po", "out0.mdp")
        run(out, "stock0", GMX, "-quiet", "-nobackup", "mdrun", "-s", "start.tpr", "-deffnm", "start", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu")
        (out / "md.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**BASE, **change, "gen-vel": "no"}.items()))
        run(out, "grompp", *grompp, "-f", "md.mdp", "-c", "start.gro", "-t", "start.trr", "-o", "md.tpr", "-po", "out.mdp")
    elif not ready:
        run(out, "grompp", *grompp, "-f", "md.mdp", "-c", src / "em.gro", "-o", "md.tpr", "-po", "out.mdp")
    steps = ("-nsteps", "2") if ready else ()
    run(out, "stock", stock, "-quiet", "-nobackup", "mdrun", "-s", tpr, "-deffnm", "st", *(() if name in RECENT else ("-ntmpi", "1")), "-ntomp", "1", "-nb", "cpu", *steps)
    elsewhere = program.is_dir()
    if elsewhere:
        for source, target in (("trr", "us.trr"), ("edr", "us.edr"), ("gro", "us.gro"), ("out", "ours.txt")):
            shutil.copyfile(program / f"{name}.{source}", out / target)
    else:
        run(out, "ours", program, "-s", tpr, "-deffnm", "us", *steps)
    for f in ("st", "us"):
        run(out, f"energy_{f}", GMX, "-quiet", "-nobackup", "energy", "-f", f"{f}.edr", "-o", f"{f}.xvg", "-dp", input=b" ".join(b"%d" % n for n in range(1, 80)))
    worst, bad = dict.fromkeys(LIMIT, 0.0), []

    def take(kind, value, what):
        worst[kind] = max(worst[kind], float(value))
        if not value <= limit[kind]:
            bad.append(f"{what}: {value:.2e}")

    a = oracle.read_trr(out / "us.trr")
    if ready:  # stock keeps its last state in the checkpoint only, the program always writes it to the .trr
        run(out, "last", GMX, "-quiet", "-nobackup", "trjconv", "-f", "st.cpt", "-s", tpr, "-o", "last.trr", input=b"0\n")
        a, b = a[-1:], oracle.read_trr(out / "last.trr")
        b[0]["step"] = a[0]["step"]
    else:
        b = oracle.read_trr(out / "st.trr")
    if [f["step"] for f in a] != [f["step"] for f in b] or len(b) < (1 if ready else 2):
        raise RuntimeError(f"frames {[f['step'] for f in a]}, stock has {[f['step'] for f in b]}")
    shorter = max(1.0, 0.002 / float((out / "ours.txt").read_text().split("time step ")[1].split()[0]))
    larger = max(1.0, np.asarray(b[0]["box"], float).max() / 4.0)
    limit = {**LIMIT, "x": LIMIT["x"] * larger, "v": LIMIT["v"] * shorter * larger, "p": LIMIT["p"] * shorter ** 2, "box": LIMIT["box"] * larger}
    sites = a[0]["x"].shape[0]
    # M sites of water: no velocity and no own force; stock writes their position before the last constraint
    virtual = np.array([l[10:15].strip() in ("MW", "EPW", "OM") for l in (out / "us.gro").read_text().splitlines()[2:2 + sites]])
    for f, g in zip(a, b):
        box = np.asarray(g["box"], float).reshape(3, 3)
        take("box", abs(np.asarray(f["box"], float).reshape(3, 3) - box).max(), f"box, step {g['step']}")
        for c in "xvf":
            if (f.get(c) is None) != (g.get(c) is None):
                bad.append(f"{c} of step {g['step']} is only in one file")
            elif g.get(c) is not None:
                p, q = np.asarray(f[c], float)[~virtual], np.asarray(g[c], float)[~virtual]
                d = p - q
                if c == "x":
                    d = nearest(d, box)
                rms = np.sqrt((q ** 2).sum(1).mean()) if c == "f" else 1.0
                take(c, np.linalg.norm(d, axis=1).max() / rms, f"{c}, step {g['step']}")
    e, s = oracle.read_xvg(out / "us.xvg"), oracle.read_xvg(out / "st.xvg")
    if len(e) != len(s):
        bad.append(f"{len(e)} energy frames, stock has {len(s)}")
    for q in s:  # with both types of dihedrals the program writes one sum
        if "Fourier Dih." in q and "Ryckaert-Bell." in q:
            q["Ryckaert-Bell."] += q.pop("Fourier Dih.")
    volume = float(np.prod(np.diag(np.asarray(b[0]["box"], float).reshape(3, 3))))  # an .edr at constant volume doesn't have it
    skip = [k for k in s[0] if k.startswith("Lamb-") or k == "Constr. rmsd"]
    for n, (p, q) in enumerate(zip(e, s)):
        scale = abs(q["Potential"]) if name not in RECENT else max(abs(v) for k, v in q.items() if k in ("Coulomb (SR)", "LJ (SR)"))  # sums of FP32 numbers there
        for k, want in q.items():
            if k in skip:
                continue
            mine = p.get(k, p.get("Per. Imp. Dih.") if k == "Improper Dih." else None)
            if mine is None:
                bad.append(f"{k} is missing")
            elif k.startswith("Vir-"):  # the same limit as for the pressure
                take("p", abs(mine - want) * 2 * 16.6054 / volume, f"{k}, frame {n}: {mine:.4f} instead of {want:.4f}")
            elif k.startswith(("Pres", "#Surf")) or k == "Pressure":
                take("p", abs(mine - want) / (100.0 if k.startswith("#Surf") else 1.0), f"{k}, frame {n}: {mine:.4f} instead of {want:.4f}")
            elif k.startswith("Box"):
                take("box", abs(mine - want), f"{k}, frame {n}")
            else:
                take("E", abs(mine - want) / scale, f"{k}, frame {n}: {mine:.6f} instead of {want:.6f}")
    if not ready and not elsewhere and change.get("continuation") != "yes":
        # From .mdp, .gro and .top instead of the .tpr. Both have their parameters in double precision, so only the last bit of some forces may differ. NEW is in
        # mixed precision: C6 and C12 in its .tpr are good to 4e-7. That changes the last bit of forces, then of positions (2e-7 nm: 1e-4 nm/ps, and up to
        # 1e-4 of the rms force from stiff bonds one step later). A centre that is wrong by 2e-4 nm is still found.
        # Tilted boxes get the same limits: the program reads the box of a .gro in FP32, as NEW does it, GMX in double precision. So a ratio of the tilt can differ by
        # one unit in the last place, and an atom that is put across a face lands one unit of its coordinate (4.8e-7 nm between 4 and 8 nm) away.
        tilted = np.count_nonzero(np.asarray(b[0]["box"], float)) > 3
        (out / "text.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**BASE, **change, "gen-vel": "no"}.items()))
        if recent and not NEW.exists():
            return worst, bad, time.time() - t
        run(out, "grompp2", NEW if recent else GMX, *grompp[1:], "-f", "text.mdp", "-c", "st.gro", "-o", "text.tpr", "-po", "out2.mdp")
        run(out, "ours_tpr", program, "-s", "text.tpr", "-deffnm", "a")
        run(out, "ours_text", program, "-f", "text.mdp", "-c", "st.gro", *files, "-deffnm", "b")
        bad += [f"started from text files: {line}" for line in differences(out / "a.trr", out / "b.trr", *((1e-6, 5e-4, 1e-4) if recent or tilted else (5e-7, 1e-5, 1e-6)))]
    return worst, bad, time.time() - t


def main():
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    program, systems, root = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
    names, failed = sys.argv[4:] or [n for n in CASES if n not in RECENT or NEW.exists()], 0
    print(f"{'case':18s} {'x (nm)':>9s} {'v (nm/ps)':>9s} {'f / rms':>9s} {'E / Epot':>9s} {'p (bar)':>9s} {'box (nm)':>9s}")
    print(f"{'limit (2 fs, 4 nm)':18s} " + " ".join(f"{LIMIT[k]:9.0e}" for k in ("x", "v", "f", "E", "p", "box")))
    with cf.ThreadPoolExecutor(2) as pool:
        for name, job in [(n, pool.submit(case, program, systems, root, n)) for n in names]:
            try:
                worst, bad, seconds = job.result()
                print(f"{pathlib.Path(name).stem:18s} " + " ".join(f"{worst[k]:9.1e}" for k in ("x", "v", "f", "E", "p", "box")) + f"  {'FAIL' if bad else 'PASS'}")
            except Exception as e:  # noqa: BLE001: a case that can't run is a failed case
                bad = [str(e)]
                print(f"{pathlib.Path(name).stem:18s} FAIL")
            failed += bool(bad)
            for line in bad[:6]:
                print("     ", line)
    print(f"{'FAIL' if failed else 'PASS'}: {len(names) - failed} of {len(names)} cases")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
