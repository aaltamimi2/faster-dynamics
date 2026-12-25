"""Inputs that CG-V79 has to refuse, with the reason and before it writes anything (contract, section 11). Each one is the system chains or dodecahedron with one change."""
import re
import shutil
from pathlib import Path

from catalog import ANISO, SHEAR, TENSION
from systems import grompp


def line(section, *fields, molecule="CHAIN_A"):
    """One more line in a section of a molecule."""
    def edit(top):
        head, tail = top.split(f"[ moleculetype ]\n{molecule} ", 1)
        body, *others = re.split(r"(?=\[ moleculetype \]|\[ system \])", tail, maxsplit=1)
        return head + f"[ moleculetype ]\n{molecule} " + body.rstrip("\n") + f"\n[ {section} ]\n" + " ".join(map(str, fields)) + "\n" + "".join(others)
    return edit


def tail(text):
    return lambda top: top.rstrip("\n") + "\n" + text + "\n"


PR = {"pcoupl": "Parrinello-Rahman"}
# name -> (system, changes of the .mdp file, change of the topology)
REFUSED = {
    "vdw-switch": ("chains", {"vdw-modifier": "Potential-switch", "rvdw-switch": 0.9}, None),
    "lj-pme": ("chains", {"coulombtype": "PME", "fourierspacing": 0.2, "vdwtype": "PME"}, None),
    "disp-all": ("chains", {"DispCorr": "AllEnerPres"}, None),
    "nose-hoover": ("chains", {"tcoupl": "nose-hoover"}, None),
    "berendsen-thermostat": ("chains", {"tcoupl": "berendsen"}, None),
    "sd": ("chains", {"integrator": "sd"}, None),
    "bd": ("chains", {"integrator": "bd", "tcoupl": "no", "bd-fric": 2000}, None),
    "md-vv": ("chains", {"integrator": "md-vv"}, None),
    "steep": ("chains", {"integrator": "steep", "nsteps": 5}, None),
    "energy-groups": ("chains", {"energygrps": "CHAIN_A Rest"}, None),
    "shake": ("rods", {"constraint-algorithm": "shake"}, None),
    "pr-shear": ("chains", {**PR, **SHEAR}, None),
    "pr-aniso-tilted": ("dodecahedron", {**PR, **ANISO}, None),
    "pr-tension-tilted": ("dodecahedron", {**PR, **TENSION}, None),
    "annealing": ("chains", {"annealing": "single no", "annealing-npoints": "2 0", "annealing-time": "0 10", "annealing-temp": "300 310"}, None),
    "field": ("chains", {"electric-field-z": "0.05 0 0 0"}, None),
    "cos-acceleration": ("chains", {"cos-acceleration": 0.02}, None),
    "acceleration": ("chains", {"acc-grps": "CHAIN_A", "accelerate": "0.05 0 0"}, None),
    "deform": ("chains", {"tc-grps": "System", "tau-t": 1, "ref-t": 300, "deform": "0.001 0 0 0 0 0"}, None),
    "free-energy": ("chains", {"free-energy": "yes", "couple-moltype": "ION_1", "couple-lambda1": "none", "init-lambda": 0.3, "sc-alpha": 0.5}, None),
    "walls": ("chains", {"pbc": "xy", "nwall": 2, "wall-type": "12-6", "wall-atomtype": "T1 T2", "wall-density": "5 5", "wall-r-linpot": 1.0, "verlet-buffer-tolerance": 0.005, "ewald-geometry": "3dc"}, None),
    "restricted-torsion": ("chains", {}, line("dihedrals", 1, 2, 3, 4, 10, 100.0, 40.0)),
    "morse": ("chains", {}, line("bonds", 1, 2, 3, 0.45, 60.0, 4.0)),
    "cubic": ("chains", {}, line("bonds", 1, 2, 4, 0.45, 600.0, 2.0)),
    "cross-bond": ("chains", {}, line("angles", 1, 2, 3, 3, 0.42, 0.43, 80.0)),
    "cross-angle": ("chains", {}, line("angles", 1, 2, 3, 4, 0.42, 0.43, 0.7, 80.0)),
    "quartic-angle": ("chains", {}, line("angles", 1, 2, 3, 6, 118.0, 1.0, 1.0, 1.0, 1.0, 1.0)),
    "distance-restraint": ("chains", {"disre": "simple", "disre-fc": 500}, line("distance_restraints", 1, 5, 1, 0, 1, 0.5, 0.8, 1.2, 1.0)),
    "angle-restraint": ("chains", {}, line("angle_restraints", 1, 2, 3, 4, 1, 60.0, 50.0, 1)),
    "pull-start": ("pull_origin", {"pull-coord3-start": "yes"}, None),                       # grompp writes a wrong reference (STOCK_FACTS.md, 20)
    "between-molecules": ("chains", {}, tail("[ intermolecular_interactions ]\n[ bonds ]\n3 19 6 1.2 50.0")),
}


def write(source, out, scratch):
    """Run inputs OUT/NAME.tpr; returns what grompp itself didn't take."""
    lost = []
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, (system, mdp, edit) in REFUSED.items():
        d, s = Path(scratch) / name, Path(source) / system
        d.mkdir(parents=True)
        for k in ("conf.gro", "ref.gro", "index.ndx"):
            shutil.copyfile(s / k, d / k)
        top = (s / "topol.top").read_text()
        (d / "topol.top").write_text(edit(top) if edit else top)
        have = dict(w.split(" = ", 1) for w in (s / "grompp.mdp").read_text().strip().split("\n"))
        (d / "grompp.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**have, **{k: str(v) for k, v in mdp.items()}}.items()))
        try:
            grompp(d, Path(out) / f"{name}.tpr", False, 20)
        except SystemExit as err:
            lost.append(f"{name}: {str(err).strip()[-400:]}")
        shutil.rmtree(d)
    return lost
