#!/usr/bin/env python3
"""Nothing may be dropped silently: every option the program can't do has to be refused with the reason, all others have to give the physics of GROMACS.

    GMX=.../bin/gmx GMX_TOP=.../share/top python3 -B options.py WORK PROGRAM [NAME ...] [--text] [--part K/N] [--random FIRST-LAST]

One small system (AA3_DATA/reference/a99: a peptide in 850 waters with four sites, 10 ions), changed in one point at a time. grompp makes the run input; with
--text the program reads the .mdp, .gro and .top files itself instead. What it accepts is compared with GROMACS at step 0 (single precision, mdrun -nsteps 0:
every energy term, pressure tensor, forces) and with the judge over two steps.

--random 1-200: instead of the list, 200 random mixtures of settings and interactions that the program supports, six steps each, with AMBER99SB-ILDN and TIP4P-Ew,
CHARMM27 with either of its waters, or OPLS-AA and TIP4P. All of them have to run and be right. --random 1001-1200: in boxes that aren't rectangular."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from aa3judge import files, forces as fo, judge, step, tpr  # noqa: E402

DATA = Path(os.environ.get("AA3_DATA", HERE.parents[1] / ".work/aa_v3/shared")) / "reference/a99"
MDP = {"integrator": "md", "nsteps": 2, "dt": 0.002, "continuation": "yes", "nstlist": 10, "coulombtype": "PME", "rcoulomb": 1.0, "rvdw": 1.0, "vdw-modifier": "Potential-shift",
       "DispCorr": "EnerPres", "fourierspacing": 0.1, "pme-order": 4, "constraints": "h-bonds", "tcoupl": "V-rescale", "tc-grps": "Protein Water_and_ions", "tau-t": "0.5 0.5",
       "ref-t": "300 300", "nsttcouple": 1, "pcoupl": "C-rescale", "nstpcouple": 1, "tau-p": 1.0, "compressibility": 4.5e-5, "ref-p": 1.0, "nstcomm": 1, "nstxout": 1, "nstvout": 1,
       "nstfout": 1, "nstenergy": 1, "nstcalcenergy": 1, "nstlog": 0, "ld-seed": 7}
END, BONDS, ANGLES, DIH = "; Include water topology", "[ bonds ]", "[ angles ]", "[ dihedrals ]"      # places in the topology: end of the protein, its lists
NVT, NVE = {"pcoupl": "no"}, {"pcoupl": "no", "tcoupl": "no"}
PULL = {"pull": "yes", "pull-ngroups": 2, "pull-ncoords": 1, "pull-group1-name": "one", "pull-group2-name": "two", "index": "[ one ]\n70 71\n[ two ]\n3535\n",
        "pull-coord1-type": "umbrella", "pull-coord1-geometry": "distance", "pull-coord1-groups": "1 2", "pull-coord1-k": 1000, "pull-coord1-start": "yes"}


def add(place, *lines):
    return lambda top: top.replace(place, "\n".join(lines) + "\n" + place, 1) if place == END else re.sub(re.escape(place) + r"[^\n]*\n(;[^\n]*\n)*", lambda m: m.group(0) + "\n".join(lines) + "\n",
                                                                                                          top, count=1)


def groups(option, n):
    """The system in n parts for an option that takes groups, with their index file."""
    at = np.array_split(np.arange(1, 3543), n)
    if option == "tc-grps":                                                             # no molecule of water in two groups
        at = np.split(np.arange(1, 3543), 142 - 10 + 4 * np.linspace(0, 850, n).astype(int)[:-1])
    return {option: " ".join(f"part{k}" for k in range(n)), "index": "".join(f"[ part{k} ]\n" + "\n".join(map(str, a)) + "\n" for k, a in enumerate(at))}


def second_water(change):
    """The last molecule of water gets a name of its own, and other charges if wanted."""
    def edit(top):
        s = (Path(os.environ["GMX_TOP"]) / "amber99sb-ildn.ff/tip4pew.itp").read_text().replace("SOL ", "WAT ").replace("SOL\t", "WAT\t")
        if change:
            s = s.replace("0.52422", "0.5").replace("-1.04844", "-1.0")
        return top.replace("[ system ]", s + "\n[ system ]").replace("SOL         850", "SOL 849\nWAT 1")
    return edit


def no_settle(top):
    """The same water with three ordinary constraints, as some programs write it. GROMACS then uses LINCS, which needs more terms to be exact."""
    s = (Path(os.environ["GMX_TOP"]) / "amber99sb-ildn.ff/tip4pew.itp").read_text()
    s = re.sub(r"\[ settles \][^#]*", "[ constraints ]\n1 2 1 0.09572\n1 3 1 0.09572\n2 3 1 0.15139\n\n", s)
    return top.replace('#include "amber99sb-ildn.ff/tip4pew.itp"', s)


# name: (changes of the .mdp file, change of the topology, what has to happen). A text: refused, and the message has to match it. None: may be refused, but if it
# runs, it has to be right. True: has to run and to be right.
V = {
    "as it is": ({}, None, True),
    # ---- integrators, coupling
    "leap-frog with friction (sd)": ({**NVE, "integrator": "sd"}, None, "integrator|sd"),
    "bd": ({**NVE, "integrator": "bd"}, None, "integrator|bd"),
    "md-vv": ({**NVE, "integrator": "md-vv"}, None, "integrator|vv"),
    "steep": ({**NVE, "integrator": "steep"}, None, "integrator|steep|minimi"),
    "berendsen thermostat": ({**NVT, "tcoupl": "berendsen"}, None, "tcoupl|thermostat|erendsen"),
    "nose-hoover": ({**NVT, "tcoupl": "nose-hoover", "nsttcouple": 10}, None, "tcoupl|thermostat|ose"),
    "berendsen barostat": ({"pcoupl": "berendsen"}, None, "pcoupl|barostat|erendsen"),
    "parrinello-rahman": ({"pcoupl": "Parrinello-Rahman", "nstpcouple": 10, "tau-p": 5}, None, "pcoupl|barostat|arrinello"),
    "anisotropic pressure": ({"pcoupltype": "anisotropic", "compressibility": "4.5e-5 4.5e-5 4.5e-5 0 0 0", "ref-p": "1 1 1 0 0 0"}, None, "aniso|pcoupltype|isotropic"),
    "surface tension": ({"pcoupltype": "surface-tension", "compressibility": "4.5e-5 4.5e-5", "ref-p": "100 1"}, None, "surface|pcoupltype"),
    "semi-isotropic, z fixed": ({"pcoupltype": "semiisotropic", "compressibility": "4.5e-5 0", "ref-p": "1 1"}, None, True),
    "annealing": ({**NVT, "annealing": "single no", "annealing-npoints": "2 0", "annealing-time": "0 0.002", "annealing-temp": "300 600"}, None, "anneal"),
    "one group without thermostat (tau -1)": ({**NVT, "tau-t": "-1 0.5"}, None, None),
    "one group without thermostat (tau 0)": ({**NVT, "tau-t": "0 0.5"}, None, None),
    "two temperatures": ({**NVT, "ref-t": "300 400"}, None, True),
    "one group at 0 K": ({**NVT, "ref-t": "0 300"}, None, None),
    "nothing coupled": (NVE, None, True),
    "coupling every 7 and 3 steps": ({"nsttcouple": 7, "nstpcouple": 3}, None, None),
    "automatic coupling periods": ({"nsttcouple": -1, "nstpcouple": -1, "nstcalcenergy": 100, "nstcomm": 100}, None, True),
    "semi-isotropic, two pressures": ({"pcoupltype": "semiisotropic", "compressibility": "4.5e-5 3e-5", "ref-p": "1 300"}, None, True),
    "nine temperature groups": ({**groups("tc-grps", 9), "tau-t": "0.5 " * 9, "ref-t": "300 " * 9}, None, None),
    "five groups for the centre of mass": (groups("comm-grps", 5), None, None),
    "nstcomm 0": ({"nstcomm": 0}, None, None),
    "comm-mode none": ({"comm-mode": "none"}, None, True),
    "comm-mode angular": ({**NVE, "comm-mode": "angular"}, None, "comm|angular"),
    "comm-mode linear-acceleration-correction": ({"comm-mode": "linear-acceleration-correction"}, None, "comm"),
    "three groups for the centre of mass": ({"comm-grps": "Protein SOL Ion"}, None, True),
    "centre of mass of the protein only": ({"comm-grps": "Protein"}, None, None),
    # ---- external forces, other motion
    "electric field": ({"electric-field-x": "1.0 0 0 0"}, None, "electric"),
    "electric field, oscillating": ({"electric-field-z": "1.0 100 0 0"}, None, "electric"),
    "frozen protein": ({**NVT, "freezegrps": "Protein", "freezedim": "Y Y Y"}, None, "freez|frozen"),
    "acceleration": ({**NVT, "acc-grps": "Protein SOL", "accelerate": "1 0 0 -0.1 0 0"}, None, "accel|acc-grps"),
    "cosine acceleration": ({**NVT, "cos-acceleration": 0.05}, None, "accel|cos"),
    "deform": ({**NVT, "tc-grps": "System", "tau-t": 0.5, "ref-t": 300, "deform": "0.001 0 0 0 0 0"}, None, "deform"),
    "pull": (PULL, None, "pull"),
    "awh": ({**PULL, "pull-coord1-type": "external-potential", "pull-coord1-potential-provider": "awh", "awh": "yes", "awh-potential": "convolved", "awh-nbias": 1, "awh1-ndim": 1,
             "awh1-dim1-coord-index": 1, "awh1-dim1-force-constant": 1000, "awh1-dim1-start": 0.5, "awh1-dim1-end": 1.2, "awh1-dim1-diffusion": 1e-5, "awh1-error-init": 5}, None, "pull|awh"),
    "enforced rotation": ({**NVT, "rotation": "yes", "rot-ngroups": 1, "rot-group0": "Protein", "rot-type0": "iso", "rot-vec0": "0 0 1", "rot-pivot0": "1.5 1.5 1.5", "rot-rate0": 1,
                           "rot-k0": 100}, None, "rotat"),
    "free energy": ({"free-energy": "yes", "init-lambda": 0.5, "couple-moltype": "Protein_chain_A", "couple-lambda0": "vdw-q", "couple-lambda1": "vdw", "couple-intramol": "yes"}, None,
                    "free energy|free-energy|perturb"),
    "free energy, nothing perturbed": ({"free-energy": "yes", "init-lambda": 0.5}, None, None),
    "walls": ({**NVT, "pbc": "xy", "nwall": 2, "wall-atomtype": "CT CT", "wall-type": "9-3", "wall-density": "50 50", "ewald-geometry": "3dc", "wall-ewald-zfac": 3}, None, "wall|pbc|3dc"),
    "pbc xy": ({**NVT, "pbc": "xy", "nwall": 1, "wall-atomtype": "CT", "wall-density": "50", "ewald-geometry": "3dc"}, None, "wall|pbc|3dc"),
    "periodic molecules": ({"periodic-molecules": "yes"}, None, None),
    "density guided": ({"density-guided-simulation-active": "yes", "density-guided-simulation-group": "Protein", "density-guided-simulation-reference-density-filename": "map.mrc"}, None, "density"),
    "interactive (IMD)": ({"IMD-group": "Protein"}, None, None),
    # ---- electrostatics
    "reaction field": ({"coulombtype": "Reaction-field", "epsilon-rf": 78}, None, "coulombtype|eaction|PME"),
    "plain cutoff": ({"coulombtype": "Cut-off"}, None, "coulombtype|ut-off|PME"),
    "P3M-AD": ({"coulombtype": "P3M-AD"}, None, "coulombtype|P3M|PME"),
    "PME order 6": ({"pme-order": 6, "fourierspacing": 0.12}, None, None),
    "PME order 5": ({"pme-order": 5}, None, None),
    "epsilon-r 2": ({"epsilon-r": 2}, None, None),
    "epsilon-surface 80": ({"epsilon-surface": 80}, None, "surface|epsilon"),
    "3DC": ({"ewald-geometry": "3dc"}, None, None),
    "ewald-rtol 1e-3": ({"ewald-rtol": 1e-3}, None, None),
    "ewald-rtol 1e-4": ({"ewald-rtol": 1e-4}, None, None),
    "ewald-rtol 1e-6": ({"ewald-rtol": 1e-6, "fourierspacing": 0.08}, None, None),
    "ewald-rtol 1e-7": ({"ewald-rtol": 1e-7, "fourierspacing": 0.07}, None, None),
    "ewald-rtol 1e-8": ({"ewald-rtol": 1e-8, "fourierspacing": 0.07}, None, None),
    "cutoffs 0.8": ({"rcoulomb": 0.8, "rvdw": 0.8, "fourierspacing": 0.08}, None, None),
    "cutoffs too long for the box": ({"rcoulomb": 1.35, "rvdw": 1.35}, None, "box|small|cutoff"),
    "net charge": ({}, lambda t: t.replace("0.1414 ", "0.6414 ", 1), True),
    "cutoffs 1.15": ({"rcoulomb": 1.15, "rvdw": 1.15}, None, None),
    "coulomb-modifier none": ({"coulomb-modifier": "None"}, None, None),
    "rvdw below rcoulomb": ({"rvdw": 0.9}, None, None),
    "rcoulomb below rvdw": ({"rcoulomb": 0.9}, None, None),
    "coarse mesh": ({"fourierspacing": 0.3}, None, None),
    "mesh 35 x 27 x 45": ({"fourier-nx": 35, "fourier-ny": 27, "fourier-nz": 45}, None, None),
    # ---- Lennard-Jones
    "LJ-PME": ({"vdwtype": "PME", "DispCorr": "no"}, None, "vdwtype|LJ-PME|PME"),
    "potential switch": ({"vdw-modifier": "Potential-switch", "rvdw-switch": 0.8, "DispCorr": "no"}, None, "switch"),
    "force switch": ({"vdw-modifier": "Force-switch", "rvdw-switch": 0.8, "DispCorr": "no"}, None, True),
    "force switch with tail": ({"vdw-modifier": "Force-switch", "rvdw-switch": 0.8}, None, True),
    "vdwtype Shift": ({"vdwtype": "Shift", "rvdw-switch": 0.8, "DispCorr": "no"}, None, None),
    "vdwtype Switch": ({"vdwtype": "Switch", "rvdw-switch": 0.8, "DispCorr": "no"}, None, None),
    "vdw-modifier none": ({"vdw-modifier": "None"}, None, None),
    "DispCorr no": ({"DispCorr": "no"}, None, True),
    "DispCorr Ener": ({"DispCorr": "Ener"}, None, True),
    "DispCorr AllEner": ({"DispCorr": "AllEner"}, None, None),
    "DispCorr AllEnerPres": ({"DispCorr": "AllEnerPres"}, None, None),
    "energy groups": ({"energygrps": "Protein SOL"}, None, None),
    "excluded energy groups": ({"energygrps": "Protein SOL", "energygrp-excl": "Protein SOL"}, None, "energygrp|exclu"),
    "compressed positions of the protein only": ({"nstxout-compressed": 1, "compressed-x-grps": "Protein"}, None, None),
    "unknown option": ({"nonsense-option": 5}, None, None),
    "names with capitals and underscores": ({"CAPITALS": ""}, None, True),
    # ---- constraints, time
    "constraints none": ({"constraints": "none", "dt": 0.0005}, None, True),
    "constraints all-bonds": ({"constraints": "all-bonds"}, None, True),
    "constraints h-angles": ({"constraints": "h-angles", "continuation": "no"}, None, "not finite|stopped|constraint"),      # GROMACS blows up, too
    "shake": ({**NVT, "constraint-algorithm": "shake"}, None, None),
    "lincs order 8, 4 corrections": ({"lincs-order": 8, "lincs-iter": 4}, None, None),
    "lincs order 2": ({"lincs-order": 2}, None, None),
    "morse": ({"morse": "yes", "constraints": "none", "dt": 0.0005}, None, None),
    "flexible water": ({"define": "-DFLEXIBLE", "constraints": "none", "dt": 0.0005}, None, None),
    "water held by three constraints": ({"lincs-order": 12, "lincs-iter": 8}, no_settle, None),
    "restrained water": ({"define": "-DPOSRES_WATER", "refcoord-scaling": "com"}, None, None),
    "init-step 1000, tinit 5": ({"init-step": 1000, "tinit": 5}, None, True),
    "heavy hydrogens, 4 fs": ({"mass-repartition-factor": 3, "dt": 0.004}, None, True),
    "mts 2": ({"mts": "yes", "mts-level2-factor": 2, "nstcalcenergy": 2, "nstenergy": 2, "nsttcouple": 2, "nstpcouple": 2, "nstfout": 2}, None, True),
    "mts 4": ({"mts": "yes", "mts-level2-factor": 4, "nstcalcenergy": 4, "nstenergy": 4, "nsttcouple": 4, "nstpcouple": 4, "nstfout": 4}, None, None),
    "mts with pairs and torsions": ({"mts": "yes", "mts-level2-factor": 2, "mts-level2-forces": "longrange-nonbonded pair dihedral", "nstcalcenergy": 2, "nstenergy": 2, "nsttcouple": 2,
                                     "nstpcouple": 2, "nstfout": 2}, None, None),
    "velocities from grompp": ({"gen-vel": "yes", "gen-temp": 280, "gen-seed": 5, "continuation": "no"}, None, None),
    "a new start": ({"continuation": "no"}, None, True),
    # ---- topology: molecules
    "water listed twice": ({}, lambda t: t.replace("SOL         850", "SOL 400\nSOL 450"), True),
    "a molecule with no copies": ({}, lambda t: t + "K 0\n", True),
    "the same water under two names": ({}, second_water(False), None),
    "two water models": ({}, second_water(True), "water"),
    # ---- one more interaction in the protein
    "bond type 2 (G96)": ({}, add(BONDS, "38 47 2 0.4 1000"), None),
    "bond type 3 (Morse)": ({}, add(BONDS, "38 47 3 0.4 100 10"), None),
    "bond type 4 (cubic)": ({}, add(BONDS, "38 47 4 0.4 1000 10"), None),
    "bond type 5 (no force)": ({}, add(BONDS, "38 47 5"), None),
    "bond type 6 (no exclusions)": ({}, add(BONDS, "38 47 6 0.4 5000"), None),
    "bond type 10 (restraint)": ({}, add(BONDS, "38 47 10 0.1 0.2 0.3 1000"), None),
    "angle type 2 (G96)": ({}, add(ANGLES, "38 47 74 2 100 100"), None),
    "angle type 3 (cross)": ({}, add(ANGLES, "38 47 74 3 0.3 0.3 100"), None),
    "angle type 5 (Urey-Bradley)": ({}, add(ANGLES, "38 47 74 5 100 100 0.5 1000"), True),
    "angle type 6 (quartic)": ({}, add(ANGLES, "38 47 74 6 100 10 10 10 10 10"), None),
    "angle type 10 (restricted)": ({}, add(ANGLES, "38 47 74 10 100 100"), None),
    "dihedral type 2": ({}, add(DIH, "38 47 74 89 2 100 100"), True),
    "dihedral type 3": ({}, add(DIH, "38 47 74 89 3 1 2 3 4 5 6"), True),
    "dihedral type 5 (Fourier)": ({}, add(DIH, "38 47 74 89 5 1 2 3 4"), None),
    "dihedral type 9, negative": ({}, add(DIH, "38 47 74 89 9 30 -20 3"), True),
    "dihedral type 10 (restricted)": ({}, add(DIH, "38 47 74 89 10 100 10"), None),
    "dihedral type 11 (combined)": ({}, add(DIH, "38 47 74 89 11 1 2 3 4 5 6"), None),
    "pair type 2": ({}, add("[ pairs ]", "38 47 2 0.5 0.3 -0.3 0.3 0.5"), None),
    "pair without exclusion (pairs_nb)": ({}, add(END, "[ pairs_nb ]", "38 47 1 0.3 -0.3 0.3 0.5"), None),
    "pair type 1 for atoms without exclusion": ({}, add("[ pairs ]", "38 47 1 0.3 0.5"), None),
    "more exclusions": ({}, add(END, "[ exclusions ]", "38 47 74 89", "47 89"), None),
    "a constraint, type 1": ({}, add(END, "[ constraints ]", "38 47 1 0.468"), None),
    "a constraint, type 2": ({}, add(END, "[ constraints ]", "38 47 2 0.468"), None),
    "flat-bottomed position restraint": ({"refcoord-scaling": "com"}, add(END, "[ position_restraints ]", "38 2 1 0.01 1000"), "flat|osition"),
    "position restraint": ({"refcoord-scaling": "com"}, add(END, "[ position_restraints ]", "5 1 1000 0 500"), True),
    "position restraint, refcoord-scaling no": ({}, add(END, "[ position_restraints ]", "5 1 1000 0 500"), True),
    "torsion restraint": ({}, add(END, "[ dihedral_restraints ]", "38 47 74 89 1 100 10 100"), True),
    "angle restraint": ({}, add(END, "[ angle_restraints ]", "38 47 74 89 1 100 100 1"), "ngle"),
    "angle restraint with z": ({}, add(END, "[ angle_restraints_z ]", "38 47 1 100 100 1"), "ngle"),
    "distance restraint": ({"disre": "simple", "disre-fc": 1000}, add(END, "[ distance_restraints ]", "38 47 1 0 1 0.1 0.2 0.3 1.0"), "istance|disre"),
    "disre without restraints": ({"disre": "simple"}, None, None),
    "orientation restraint": ({"orire": "yes", "orire-fc": 1, "orire-fitgrp": "Protein"}, add(END, "[ orientation_restraints ]", "38 47 1 1 1 3 6.083 -6.7 1.0"), "rient|orire"),
    "B state of a bond, no free energy": ({}, add(BONDS, "38 47 1 0.4 1000 0.5 2000"), None),
    "bond between molecules": ({}, lambda t: t + "\n[ intermolecular_interactions ]\n[ bonds ]\n38 200 6 0.8 5000\n", "ntermolecular"),
    "own C6 and C12 for a pair of types": ({}, lambda t: t.replace("[ moleculetype ]", "[ nonbond_params ]\nCT OW_tip4pew 1 0.33 0.9\n\n[ moleculetype ]", 1), None),
}
BOX = {  # last line of the .gro file: ax by cz ay az bx bz cx cy. 0.4 nm of free space between layers that a tilt shifts against each other
    "edges of 3.0, 3.2 and 3.4 nm": ("3.0 3.2 3.4", True),
    "slightly skewed box": ("3.0 3.0 3.0 0 0 0.01 0 0 0", True),
    "b tilted by half an edge": ("3.0 3.4 3.0 0 0 1.5 0 0 0", True),
    "c tilted along x and y": ("3.0 3.4 3.4 0 0 0 0 0.6 -1.1", True),
    "b and c tilted": ("3.0 3.4 3.4 0 0 -0.7 0 1.2 1.6", True),
    "tilted by more than half an edge": ("3.0 3.4 3.4 0 0 1.7 0 0 0", True),               # grompp makes an equal box of it, which leans over less
    "first box vector not along x": ("3.0 3.4 3.4 0.3 0 0 0 0 0", "vector"),
    "long edges, but low": ("5.0 2.1 5.0 0 0 2.4 0 0 0", "box|nm|cut"),                    # b is 3.2 nm long, its layers are 2.1 nm apart
}
for _name, (_line, _want) in BOX.items():
    V[_name] = ({}, None, _want, _line)
TEXT = {"tilted by more than half an edge": "tilt|half"}                                    # what a program that reads the .gro file itself has to do instead


BASES = {"a99": "CT OW_tip4pew", "c27": "CT1 OT", "c27k": "CT1 OT", "opl": "opls_224B opls_113"}    # the same peptide in other force fields: types of a carbon and of the water


def mixture(number):
    """Settings drawn at random from what the program promises, the same ones for the same number. Numbers above 1000 have boxes that aren't rectangular."""
    rng = np.random.default_rng(number)
    base = list(BASES)[rng.integers(len(BASES))]
    any_of = lambda *a: a[rng.integers(len(a))]
    some = lambda a, b, digits=3: round(float(rng.uniform(a, b)), digits)
    rc, constraints = any_of(0.8, 0.9, 1.0, 1.0, 1.1, 1.15), any_of("none", "h-bonds", "h-bonds", "all-bonds")
    heavy = constraints != "none" and rng.random() < 0.3
    ch = {"nsteps": 6, "dt": 0.0005 if constraints == "none" else any_of(0.003, 0.004) if heavy else any_of(0.001, 0.002), "constraints": constraints, "continuation": any_of("yes", "no"),
          "init-step": any_of(0, 0, 6, 7, 1002), "rcoulomb": rc, "rvdw": rc, "vdw-modifier": any_of("Potential-shift", "Force-switch", "None"), "DispCorr": any_of("no", "Ener", "EnerPres"),
          "coulomb-modifier": any_of("Potential-shift", "Potential-shift", "None"), "ewald-rtol": any_of(1e-4, 1e-5, 1e-5, 3e-6), "fourierspacing": any_of(0.08, 0.1, 0.12, 0.14),
          "epsilon-r": any_of(1, 1, 1, 2), "lincs-order": any_of(2, 3, 4, 4, 6, 8), "lincs-iter": any_of(1, 1, 2, 3), "nstcomm": any_of(1, 2, 3, 5, 100), "comm-mode": any_of("linear", "linear", "none"),
          "comm-grps": any_of("System", "Protein SOL Ion", "Protein Water_and_ions"), "nstenergy": any_of(1, 2, 3)}
    ch["nstcalcenergy"] = ch["nstenergy"]
    if heavy:
        ch["mass-repartition-factor"] = 3
    if ch["vdw-modifier"] == "Force-switch":
        ch["rvdw-switch"] = round(rc - some(0.05, 0.4), 2)
    n, split = any_of((1, "System"), (2, "Protein Water_and_ions"), (3, "Protein SOL Ion"))
    T = [some(280, 330, 1) for _ in range(n)]
    ch |= {"tcoupl": "no"} if rng.random() < 0.2 else {"nsttcouple": any_of(1, 2, 3, 5, 7), "tc-grps": split, "tau-t": " ".join(str(some(0.1, 2)) for _ in range(n))}
    kind = any_of("no", "isotropic", "semiisotropic", "semiisotropic")
    if kind == "no" or ch.get("tcoupl") == "no":
        ch["pcoupl"] = "no"
    else:                                                                               # C-rescale needs one temperature for all, and something to compress
        T = T[:1] * n
        ch |= {"pcoupltype": kind, "nstpcouple": any_of(1, 2, 3, 5, 7), "tau-p": some(0.5, 5),
               "compressibility": any_of("4.5e-5", "3e-5") if kind == "isotropic" else any_of("4.5e-5 4.5e-5", "3e-5 4.5e-5", "0 4.5e-5", "4.5e-5 0"),
               "ref-p": " ".join(str(some(-500, 1500, 0)) for _ in range(1 if kind == "isotropic" else 2))}
    if "tc-grps" in ch:
        ch["ref-t"] = " ".join(map(str, T))
    if rng.random() < 0.2:                                                              # GROMACS wants everything else on even steps then
        ch |= {"mts": "yes", "mts-level2-factor": 2, "nstfout": 2, **{k: 2 * int(ch[k]) for k in ("nstenergy", "nstcalcenergy", "nsttcouple", "nstpcouple") if k in ch}}
        ch |= {k: 2 for k in ("nsttcouple", "nstpcouple") if k not in ch} | {"init-step": ch["init-step"] + ch["init-step"] % 2}
    t = tpr.read(DATA.parent / base / "one.tpr")
    apart = float(np.linalg.norm(fo.near(t.x[37].astype(float) - t.x[46], np.diag(t.box))))
    parts = [add(BONDS, "38 47 1 0.4 1000"), add(BONDS, "38 74 5"), add(ANGLES, "38 47 74 5 100 100 0.5 1000"), add(DIH, "38 47 74 89 2 100 100"), add(DIH, "38 47 74 89 3 1 2 3 4 5 6"),
             add(DIH, "38 47 74 89 9 30 -20 3"), add("[ pairs ]", "38 47 2 0.5 0.3 -0.3 0.3 0.5"), add("[ pairs ]", "38 74 1 0.3 0.5"), add(END, "[ exclusions ]", "38 47 74 89", "47 89"),
             add(END, "[ constraints ]", f"38 47 2 {apart:.4f}"), add(END, "[ dihedral_restraints ]", "38 47 74 89 1 100 10 100", "5 17 38 47 1 -60 0 300"),
             add(END, "[ position_restraints ]", "5 1 1000 0 500", "38 1 200 300 400"),
             lambda t: re.sub(r"(\n +1 +\S+ +\d+ +ALA +N +1 +)(\S+)", lambda m: f"{m.group(1)}{float(m.group(2)) + 0.5:.4f}", t, count=1),
             lambda t: re.sub(r"\nSOL +(\d+)", lambda m: f"\nSOL 400\nSOL {int(m.group(1)) - 400}", t),
             lambda t: t.replace("[ moleculetype ]", f"[ nonbond_params ]\n{BASES[base]} 1 0.33 0.9\n\n[ moleculetype ]", 1)]
    if constraints in ("none", "all-bonds"):                                            # nothing held at 0.5 fs; not a bond and a constraint of other lengths
        del parts[9 if constraints == "none" else 0]
    ch["refcoord-scaling"] = any_of("no", "com", "all")
    chosen = [p for p in parts if rng.random() < 0.2]

    def change(top):
        for p in chosen:
            top = p(top)
        return top
    ch["base"], L = base, 3.2 if base == "c27k" else 3.0
    if number > 1000:                                                                   # any tilt that GROMACS takes, for each of the three with its sign; the layers have 0.4 nm of free space or more
        ratio = lambda: any_of(0.0, 0.5, -0.5, 1 / 3, some(-0.5, 0.5), some(-0.5, 0.5), some(-0.05, 0.05, 4))
        a, b, c, xy, xz, yz = L, L + some(0.4, 0.9), L + some(0.4, 1.4), ratio(), ratio(), ratio()
        if not (xy or xz or yz):
            xy = 0.25
        return ch, change if chosen else None, True, f"{a:.5f} {b:.5f} {c:.5f} 0 0 {xy * a:.5f} 0 {xz * a:.5f} {yz * b:.5f}"
    return (ch, change if chosen else None, True, *any_of((), (), (f"{L} {L + 0.2:.1f} {L + 0.4:.1f}",), (f"{L + 0.1:.1f} {L + 0.1:.1f} {L + 1.6:.1f}",)))


def shell(args, cwd, env=None, limit=300):
    r = subprocess.run([str(a) for a in args], cwd=cwd, env={**os.environ, "OMP_NUM_THREADS": "1", "GMX_MAXBACKUP": "-1", **(env or {})}, capture_output=True, text=True, timeout=limit)
    return r.returncode, r.stdout + r.stderr


def last_words(text):
    lines = [s.strip() for s in text.split("\n") if s.strip() and not s.startswith(("---", "For more", "website"))]
    return lines[-1][:230] if lines else ""


def against_stock(d, S):
    """Step 0 of the program (md.edr, md.trr) and of GROMACS (st.edr, st.trr). Returns a list of what doesn't agree."""
    bad, a, b = [], files.read_edr(d / "md.edr")[0], files.read_edr(d / "st.edr")[0]
    fa, fb = next(files.read_trr(d / "md.trr")), next(files.read_trr(d / "st.trr"))
    kin, V = b["Kinetic En."], fo.volume(fb["box"])
    for k in sorted(set(a) | set(b)) if a["step"] == b["step"] else []:                     # a run may begin between two steps with energies
        if k in ("step", "t", "Constr. rmsd", "pV", "Enthalpy", "Density", "Volume", "#Surf*SurfTen", "Pres. DC", "dVremain/dl") or k[:4] == "Box-" or ":" in k or k[:2] in ("T-", "La") or "Conserved" in k:
            continue
        if k not in a or k not in b:
            if abs(a.get(k, b.get(k))) > 1e-6:
                bad.append(f"{k} only in the file of {'the program' if k in a else 'GROMACS'} ({a.get(k, b.get(k)):.4g})")
            continue
        lim = 5e-4 * kin if k[:4] == "Vir-" else 5e-4 * kin * 2 * fo.PRESFAC / V if k[:4] == "Pres" else 0.1 if k == "Temperature" else 1.5e-4 * abs(b["Potential"]) if k in ("Potential", "Total Energy",
              "Coulomb (SR)") else 2e-5 * abs(b[k]) + 0.05
        if not abs(a[k] - b[k]) <= lim:
            bad.append(f"{k} {a[k]:.6g}, GROMACS {b[k]:.6g}")
    if S is not None and fa["step"] == fb["step"] and fa["f"] is not None:
        ga, gb = (fo.spread_sites(S, f["f"].astype(float)) for f in (fa, fb))
        off = np.linalg.norm(ga - gb, axis=1)
        rms = np.sqrt((gb ** 2).sum(1).mean())
        if not off.max() <= 1e-3 * rms:
            bad.append(f"force on atom {off.argmax() + 1} off by {off.max():.3g} (rms of all forces {rms:.3g})")
    return bad


def tears(y, steps):
    """Largest relative error of a constraint within these steps in double precision: settings can be too coarse for a system. One more step than asked for:
    the energies of the last one need its update, too."""
    q, S, worst = y.step, y.S, 0.0
    x, v, L, ek = S["x"].astype(float), S["v"].astype(float), S["box"].astype(float), None
    if not q.r.continuation:
        x, v = q.prepare(x, v, L, converged=True)
    for s in range(q.r.init_step, q.r.init_step + steps + 1):
        with np.errstate(all="ignore"):
            o = q.advance(s, x, v, L, ek, fo.evaluate(S, x, L, y.P, with_mesh=q.mesh_step(s)), energies=False)
        x, v, L, ek = fo.place_sites(S, o["x"], o["L"]), o["v"], o["L"], o["ek"]
        worst = max(worst, float(np.abs(np.linalg.norm(fo.near(x[q.lincs.i] - x[q.lincs.j], L), axis=1) / q.lincs.d - 1).max()))
        if not worst < 0.1:
            break
    return worst


def start(work, base):
    """conf.gro with ten digits, bonds of their right length and massless sites in their place."""
    S = tpr.flatten(tpr.read(DATA.parent / base / "one.tpr"))
    y = step.Stepper(S, fo.run_params(S["tpr"]))
    x, v = y.prepare(S["x"].astype(float), S["v"].astype(float), S["box"].astype(float), converged=True)
    first = np.concatenate([[0], np.flatnonzero(np.diff(S["molid"])) + 1])[S["molid"]]
    y = fo.near(x - x[first], S["box"])
    for i, j in S["BONDS"].tolist() + S["CONSTR"].tolist():                                 # whole molecules, so that the box can have any shape
        y[j] = y[i] + fo.near(x[j] - x[i], S["box"])
    x = fo.place_sites(S, np.mod(x[first], S["box"]) + y, S["box"].astype(float))
    gro = (DATA.parent / base / "conf.gro").read_text().rstrip().split("\n")
    out = [q[:20] + "".join(f"{c:14.9f}" for c in a) + "".join(f"{c:14.10f}" for c in b) for q, a, b in zip(gro[2:-1], x, v)]
    (work / f"start_{base}.gro").write_text("\n".join(gro[:2] + out + gro[-1:]) + "\n")


def one(name, work, program, text, **more):
    ch, change, want, *box = V[name] if name in V else mixture(int(name.split()[1]))
    want = TEXT.get(name, want) if text else want
    ch = {**ch, **more}
    d = work / re.sub(r"[^a-zA-Z0-9]+", "_", name)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    index, base = ch.pop("index", None), ch.pop("base", "a99")
    if not (work / f"start_{base}.gro").exists():
        start(work, base)
    lines = "".join(f"{k} = {v}\n" for k, v in {**MDP, **ch}.items() if k != "CAPITALS")
    (d / "md.mdp").write_text("; a comment\n" + re.sub(r"(?m)^[^=]*", lambda m: m.group().upper().replace("-", "_"), lines).replace("\n", "   ; another\n") if "CAPITALS" in ch else lines)
    if index:
        protein, rest = "\n".join(map(str, range(1, 133))), "\n".join(map(str, range(133, 3543)))
        (d / "index.ndx").write_text(f"[ Protein ]\n{protein}\n[ Water_and_ions ]\n{rest}\n{index}")
    top, gro = (DATA.parent / base / "topol.top").read_text(), (work / f"start_{base}.gro").read_text().rstrip().split("\n")
    (d / "topol.top").write_text(change(top) if change else top)
    if change and change(top) == top:
        raise SystemExit(f"{name}: the topology didn't change")
    (d / "conf.gro").write_text("\n".join(gro[:-1] + [box[0] if box else gro[-1]]) + "\n")
    inputs = ["-f", "md.mdp", "-c", "conf.gro", "-r", "conf.gro", "-p", "topol.top"] + (["-n", "index.ndx"] if index else [])
    code, out = shell([os.environ["GMX"], "-quiet", "grompp", *inputs, "-o", "md.tpr", "-maxwarn", "9"], d)
    made = code == 0
    if not made:
        why = " ".join(s.strip() for s in out[out.find("ERROR" if "ERROR" in out else "rror"):].split("\n")[:4])[:160]
    if text:
        args, env = inputs, {"GMXLIB": os.environ["GMX_TOP"]}
    elif made:
        args, env = ["-s", "md.tpr"], {}
    else:
        return None, f"not tested, grompp refuses it: {why}"
    code, out = shell([program, *args, "-deffnm", "md"], d, env)
    if code:
        said = last_words(out)
        if want is True and made and "constraint is more than 1 % off" in said:
            worst = tears(judge.System(d / "md.tpr", 2 if ch.get("mts") else 1), ch["nsteps"])
            return not worst < 0.01, f"stops, a constraint is more than 1 % off; in double precision up to {100 * worst:.2g} %"
        if name not in V and "even number of points along z" in said and not more:       # GROMACS likes 25; the documented cure
            return one(name, work, program, text, **{"fourier-nz": 28})
        if want is True and made:
            return False, f"REFUSED, but it should run: {said}"
        if isinstance(want, str) and not re.search(want, said):
            return False, f"refused for another reason? {said}"
        return code == 1, f"refused{'' if code == 1 else f' WITH EXIT CODE {code}'}: {said}" + ("" if made else "   (grompp refuses it, too)")
    if not made:
        return False, f"RUNS, but grompp refuses it: {why}"
    st = "md.tpr"
    if name not in V:                                                                    # GROMACS gets the start and the LINCS settings of the program, which are
        fr, st = next(files.read_trr(d / "md.trr")), "st.tpr"                             # better than those of the file; the judge checks both
        tight = {"lincs-order": max(ch["lincs-order"], 6), "lincs-iter": max(ch["lincs-iter"], 2)} if ch["dt"] > 0.003001 else {}
        tpr.edit(d / "md.tpr", d / st, {"continuation": 1, **tight}, x=fr["x"], v=fr["v"])
    code, out = shell([os.environ["GMX"], "-quiet", "mdrun", "-s", st, "-deffnm", "st", "-nsteps", "0", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu", "-pin", "off"], d)
    bad = [] if code == 0 else [f"GROMACS stops: {last_words(out)}"]
    try:
        y = judge.System(d / "md.tpr", 2 if ch.get("mts") else 1)
    except (tpr.TprError, fo.PhysicsError) as e:
        y, why = None, str(e)
    if text and ch.get("gen-vel"):                                                        # the program draws its own velocities: right if the temperature is
        T, ndf = files.read_edr(d / "md.edr")[0]["Temperature"], y.ndf if y else 1
        if not abs(T / ch["gen-temp"] - 1) <= 4 * (2 / ndf) ** 0.5:
            bad.append(f"new velocities have {T:.1f} K, wanted {ch['gen-temp']} K")
    elif code == 0:
        bad += against_stock(d, y.S if y else tpr.flatten(tpr.read(DATA.parent / base / "one.tpr")))
    if y is None:
        bad.append(f"the judge can't judge it: {why}")
    else:
        ok, words = judge.report(y, list(judge.steps(y, d / "md.trr", d / "md.edr")), name)
        bad += [s.strip() for s in words.split("\n") if s.strip().startswith("FAIL")][:3] if not ok else []
    if "compressed-x-grps" in ch:
        n = int.from_bytes((d / "md.xtc").read_bytes()[4:8], "big") if (d / "md.xtc").exists() else 0
        if n != 132:
            bad.append(f"the .xtc file has {n} atoms, the protein 132")
    if isinstance(want, str):
        bad.insert(0, "RUNS, but it should be refused")
    return not bad, "runs and agrees" if not bad else "; ".join(bad)[:700]


def main():
    a = sys.argv[1:]
    part, text = (0, 1), "--text" in a
    a = [s for s in a if s != "--text"]
    if "--part" in a:
        k = a.index("--part")
        i, n = a[k + 1].split("/")
        part = int(i) - 1, int(n)
        del a[k:k + 2]
    mixed = []
    if "--random" in a:
        k = a.index("--random")
        i, n = a[k + 1].split("-")
        mixed = [f"mixture {j}" for j in range(int(i), int(n) + 1)]
        del a[k:k + 2]
    if len(a) < 2 or [s for s in a if s.startswith("-")] or [s for s in a[2:] if s not in V and not re.fullmatch(r"mixture \d+", s)] or not os.environ.get("GMX") or text and not os.environ.get("GMX_TOP"):
        raise SystemExit(__doc__ + "\n\nNames: " + "; ".join(V))
    work, program = Path(a[0]).resolve(), Path(a[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    count = {True: 0, False: 0, None: 0}
    for name in (mixed or a[2:] or list(V))[part[0]::part[1]]:
        ok, words = one(name, work, program, text)
        count[ok] += 1
        print(f"{ {True: 'ok  ', False: 'FAIL', None: '--  '}[ok]} {name}: {words}", flush=True)
        if ok is False and name not in V:
            print("     " + ", ".join(f"{k} {v}" for k, v in mixture(int(name.split()[1]))[0].items()))
        if ok is not False:
            shutil.rmtree(work / re.sub(r"[^a-zA-Z0-9]+", "_", name))
    print(f"{count[True]} right, {count[False]} wrong, {count[None]} not tested")
    return 1 if count[False] else 0


if __name__ == "__main__":
    sys.exit(main())
