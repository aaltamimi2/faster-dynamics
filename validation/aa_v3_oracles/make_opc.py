#!/usr/bin/env python3
"""DHFR with AMBER19SB (torsion maps for every residue) in OPC water (four sites), from a frame of the usual DHFR box with TIP3P water.

    GMX=.../bin/gmx GMX_TOP=.../share/top python3 -B make_opc.py START.tpr FOLDER [SMALL]

START.tpr: 23,716 atoms, AMBER99SB-ILDN, TIP3P. GMX: GROMACS 2025 or later, only pdb2gmx and grompp run. The hydrogens have other names in AMBER19SB, so
pdb2gmx makes them anew, and each gets the position of the hydrogen that it replaces.
Every water keeps its oxygen, its plane and its bisector and gets the lengths of OPC. Writes FOLDER/opc.tpr (2 fs), opc4.tpr (4 fs, heavy hydrogens by
grompp), bonds.tpr (constraints on all bonds), and with restraints on protein and ions: rest.tpr (constant volume), rest-all.tpr and rest-com.tpr (references that
follow the box, isotropic and semi-isotropic pressure, one and two centres). SMALL: folder with topol.top and conf.gro of a peptide in water (AMBER99SB-ILDN,
TIP4P-Ew), from which small.tpr is made, with the same restraints as rest-com.tpr."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scipy.optimize import linear_sum_assignment  # noqa: E402
from aa3judge import tpr  # noqa: E402
from aa3judge.forces import near  # noqa: E402

MDP = """integrator = md
nsteps = 5000
cutoff-scheme = Verlet
nstlist = 20
verlet-buffer-tolerance = 0.005
coulombtype = PME
rcoulomb = 1.0
rvdw = 1.0
vdw-modifier = Potential-shift
DispCorr = EnerPres
fourierspacing = 0.105
pme-order = 4
ewald-rtol = 1e-5
constraints = h-bonds
continuation = no
tcoupl = V-rescale
tc-grps = Protein Water_and_ions
tau-t = 0.5 0.5
ref-t = 300 300
nsttcouple = 10
pcoupl = C-rescale
nstpcouple = 10
tau-p = 2.0
compressibility = 4.5e-5
ref-p = 1.0
nstcomm = 100
nstcalcenergy = 100
nstenergy = 1000
nstlog = 0
gen-vel = no
"""


def gmx(work, *args, **kw):
    env = {**os.environ, "OMP_NUM_THREADS": "2", "GMX_MAXBACKUP": "-1"}
    r = subprocess.run([os.environ["GMX"], "-quiet", *args], cwd=work, env=env, capture_output=True, text=True, timeout=300, **kw)
    if r.returncode:
        raise SystemExit(f"gmx {args[0]} failed:\n{r.stderr[-1500:]}")
    return r.stderr


def gro_line(res, name, atom, k, x, v):
    return f"{res % 100000:5d}{name:<5s}{atom:>5s}{k % 100000:5d}" + "".join(f"{c:12.7f}" for c in x) + "".join(f"{c:12.8f}" for c in v)


def hold(top, atoms, x, ion_type):
    """The topology with restraints: heavy atoms of the protein, sodium ions (as molecule NAR, one force constant differs), and torsions of the backbone: phi
    pulled away, psi inside of a flat part, omega around 180 degrees. atoms: lines of a .gro file, x: positions of the whole protein."""
    names, rn = [q[10:15].strip() for q in atoms], np.array([int(q[:5]) for q in atoms])
    heavy = [f"{k + 1} 1 1000 1000 1000" for k, a in enumerate(names) if a.strip("0123456789")[0] != "H"]
    pull = []
    for r in np.unique(rn):
        at, nx = ({names[k]: k for k in np.flatnonzero(rn == c)} for c in (r, r + 1))
        if nx:
            for q, add, flat, force in (((at["C"], nx["N"], nx["CA"], nx["C"]), 25.0, 0.0, 200.0), ((at["N"], at["CA"], at["C"], nx["N"]), 10.0, 20.0, 400.0),
                                        ((at["CA"], at["C"], nx["N"], nx["CA"]), None, 4.0, 300.0)):
                b1, b2, b3 = (x[q[k + 1]] - x[q[k]] for k in range(3))
                n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
                phi = np.degrees(np.arctan2(np.linalg.norm(b2) * b1 @ n2, n1 @ n2))
                ref = 178.0 if add is None else (phi + add + 180.0) % 360.0 - 180.0
                pull.append(" ".join(str(k + 1) for k in q) + f" 1 {ref:.2f} {flat} {force}")
    more = {"; Include water topology": "\n".join(["[ position_restraints ]", *heavy, "", "[ dihedral_restraints ]", *pull, ""]),
            "[ system ]": f"[ moleculetype ]\nNAR 1\n[ atoms ]\n1 {ion_type} 1 NA NA 1 1.0\n[ position_restraints ]\n1 1 500 500 900\n"}
    for mark, text in more.items():
        if top.count(mark) != 1:
            raise SystemExit(f"the topology has no line {mark}")
        top = top.replace(mark, f"{text}\n{mark}")
    return top


def shake(atoms, width=12):
    """Lines of a .gro file, every coordinate 0.017 nm away."""
    rng = np.random.default_rng(1)
    return [q[:20] + "".join(f"{float(q[20 + width * d:20 + width * (d + 1)]) + 0.017 * rng.normal():12.7f}" for d in range(3)) for q in atoms]


def small(folder, work, seed):
    """A peptide in 850 waters, all restraints, semi-isotropic pressure, references with two centres."""
    folder = folder.resolve()
    gro, top = (folder / "conf.gro").read_text().split("\n"), (folder / "topol.top").read_text()
    n, np_ = int(gro[1]), next(k for k, q in enumerate(gro[2:]) if q[5:10].strip() == "SOL")
    x = np.array([[float(q[20 + 8 * d:28 + 8 * d]) for d in range(3)] for q in gro[2:2 + np_]])
    head, mols = hold(top, gro[2:2 + np_], x, "Na").split("[ molecules ]")
    (work / "small.top").write_text(head + "[ molecules ]" + "\n".join("NAR" + q[2:] if q.split()[:1] == ["NA"] else q for q in mols.split("\n")))
    (work / "small.gro").write_text("\n".join(gro))
    (work / "smallrefs.gro").write_text("\n".join(["references", str(n), *shake(gro[2:2 + n], 8), gro[2 + n]]) + "\n")
    make(work, "small", HELD + SEMI, SEMI_NOT, "small.gro", "smallrefs.gro", "small.top", seed)


def make(work, name, more, less, conf, refs, top, seed):
    mdp = MDP
    for q in less:
        if q + "\n" not in mdp:
            raise SystemExit(f"{q} is not in the .mdp file")
        mdp = mdp.replace(q + "\n", {"constraints = h-bonds": "constraints = all-bonds\n", "pcoupl = C-rescale": "pcoupl = no\n"}.get(q, ""))
    (work / f"{name}.mdp").write_text(mdp + more + f"ld-seed = {seed}\n")
    msg = gmx(work, "grompp", "-f", f"{name}.mdp", "-c", conf, "-r", refs, "-p", top, "-o", f"{name}.tpr", "-po", f"{name}.out.mdp", "-maxwarn", "0")
    for s in msg.split("\n"):
        if s.startswith(("NOTE", "WARNING")):
            print(s)
    print(tpr.summary(tpr.read(work / f"{name}.tpr")))


USUAL = "dt = 0.002\nlincs-order = 4\nlincs-iter = 1\n"
HELD = USUAL.replace("0.002", "0.001")
SEMI = "pcoupltype = semiisotropic\ncompressibility = 4.5e-5 4.5e-5\nref-p = 1.0 1.0\nrefcoord-scaling = com\ncomm-grps = Protein Water_and_ions\n"
SEMI_NOT = ("compressibility = 4.5e-5", "ref-p = 1.0")


def main():
    start, work = sys.argv[1], Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    t = tpr.read(start)
    S = tpr.flatten(t)
    L, x, v = S["box"], S["x"], S["v"]
    w = S["SETTLE"]
    names, res = np.char.strip(np.array(S["atomname"], str)), np.char.strip(np.array(S["resname"], str))
    prot = np.ones(S["n"], bool)
    prot[w.ravel()] = False
    ion = prot & (np.bincount(S["molid"])[S["molid"]] == 1)
    prot &= ~ion
    # ---- the protein as one whole molecule
    p = np.flatnonzero(prot)
    y = x[p].copy()
    for k in range(1, len(p)):                                                          # neighbours in the file are never far apart
        y[k] = y[k - 1] + near(y[k] - y[k - 1], L)
    ri = S["resid"][p] - S["resid"][p[0]] + 1
    heavy = S["mass"][p] > 3.5
    with open(work / "protein.pdb", "w") as f:
        for k, i in enumerate(p):
            if not heavy[k]:
                continue
            have = set(names[p[ri == ri[k]]])
            r = res[i] if res[i][:2] != "HI" else "HIP" if {"HD1", "HE2"} <= have else "HID" if "HD1" in have else "HIE"
            a = {"OC1": "O", "OC2": "OXT"}.get(names[i], "CD1" if (r, names[i]) == ("ILE", "CD") else names[i])
            f.write(f"ATOM  {k + 1:5d}  {a:<3s} {r:>3s} A{ri[k]:4d}    " + "".join(f"{10 * c:8.3f}" for c in y[k]) + "  1.00  0.00\n")
        f.write("TER\nEND\n")
    gmx(work, "pdb2gmx", "-f", "protein.pdb", "-o", "protein.gro", "-p", "protein.top", "-i", "posre.itp", "-ff", "amber19sb", "-water", "opc")
    lines = (work / "protein.gro").read_text().split("\n")
    n = int(lines[1])
    if n != len(p):
        raise SystemExit(f"pdb2gmx made {n} of {len(p)} atoms")
    rn = np.array([int(q[:5]) for q in lines[2:2 + n]])
    new = np.array([[float(q[20 + 8 * d:28 + 8 * d]) for d in range(3)] for q in lines[2:2 + n]])
    order = np.full(n, -1)                                                              # atom of the old protein for each new one
    for r in np.unique(rn):
        a, b = np.flatnonzero(rn == r), np.flatnonzero(ri == r)
        d = np.linalg.norm(new[a][:, None] - y[b][None], axis=2)
        isH = np.array([lines[2 + k][10:15].strip()[0] == "H" for k in a])
        d = np.where(isH[:, None] == heavy[b][None, :], 100.0, d)                       # a hydrogen for a hydrogen
        g, h = linear_sum_assignment(d ** 2)
        if len(a) != len(b) or d[g, h].max() > 0.13 or d[g, h][~isH[g]].max() > 2e-3:
            raise SystemExit(f"residue {r}: atoms don't match, farthest {d[g, h].max():.3f} nm")
        order[a[g]] = b[h]
    # ---- the waters
    itp = (Path(os.environ["GMX_TOP"]) / "amber19sb.ff/opc.itp").read_text()
    d, h = (float(c) for c in next(s for s in itp.split("[ settles ]")[1].split("\n") if s.split() and s.split()[0] == "1").split()[2:4])
    share = float(next(s for s in itp.split("[ virtual_sites3 ]")[1].split("\n") if s.split() and s.split()[0] == "4").split()[5])
    o, a, b = x[w[:, 0]], near(x[w[:, 1]] - x[w[:, 0]], L), near(x[w[:, 2]] - x[w[:, 0]], L)
    mid, side = a + b, b - a
    mid /= np.linalg.norm(mid, axis=1)[:, None]
    side -= np.einsum("ij,ij->i", side, mid)[:, None] * mid                             # the frame has three digits only
    side /= np.linalg.norm(side, axis=1)[:, None]
    up = np.sqrt(d * d - h * h / 4)
    h1, h2 = o + up * mid - h / 2 * side, o + up * mid + h / 2 * side
    top = (work / "protein.top").read_text().split("[ molecules ]")[0]
    nw, ni = len(w), int(ion.sum())
    (work / "topol.top").write_text(top + f"[ molecules ]\nProtein_chain_A 1\nNA {ni}\nSOL {nw}\n")
    out, k = [], 0
    for r, s in zip(order, lines[2:2 + n]):
        k += 1
        out.append(gro_line(int(s[:5]), s[5:10].strip(), s[10:15].strip(), k, y[r], v[p[r]]))
    top_res = int(lines[1 + n][:5])
    for c, i in enumerate(np.flatnonzero(ion)):
        k += 1
        out.append(gro_line(top_res + c + 1, "NA", "NA", k, x[i], v[i]))
    for c in range(nw):
        r = top_res + ni + c + 1
        for q, (nm, pos, vel) in enumerate((("OW", o[c], v[w[c, 0]]), ("HW1", h1[c], v[w[c, 1]]), ("HW2", h2[c], v[w[c, 2]]), ("MW", o[c] + 2 * share * up * mid[c], v[w[c, 0]] * 0))):
            k += 1
            out.append(gro_line(r, "SOL", nm, k, pos, vel))
    (work / "conf.gro").write_text(f"DHFR, AMBER19SB, OPC\n{k}\n" + "\n".join(out) + "\n" + " ".join(f"{c:.8f}" for c in L) + "\n")
    ion_type = next(q.split()[1] for q in (Path(os.environ["GMX_TOP"]) / "amber19sb.ff/ions_opc.itp").read_text().split("\n") if q.split()[3:4] == ["NA"])
    (work / "held.top").write_text(hold(top, lines[2:2 + n], y[order], ion_type) + f"[ molecules ]\nProtein_chain_A 1\nNAR {ni}\nSOL {nw}\n")
    (work / "refs.gro").write_text("\n".join(["references", str(k), *shake(out), " ".join(f"{c:.8f}" for c in L)]) + "\n")
    seed = t.ir.ld_seed                                                                 # the one of the frame: the same files every time
    for name, more, less in (("opc", USUAL, ()), ("opc4", "dt = 0.004\nlincs-order = 6\nlincs-iter = 2\nmass-repartition-factor = 3\n", ()), ("bonds", USUAL, ("constraints = h-bonds",)),
                             ("rest", USUAL, ("pcoupl = C-rescale",)), ("rest-all", USUAL + "refcoord-scaling = all\n", ()), ("rest-com", HELD + SEMI, SEMI_NOT)):
        held = name[:4] == "rest"
        make(work, name, more, less, "conf.gro", "refs.gro" if held else "conf.gro", "held.top" if held else "topol.top", seed)
    if len(sys.argv) > 3:
        small(Path(sys.argv[3]), work, seed)


if __name__ == "__main__":
    main()
