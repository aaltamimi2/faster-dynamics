#!/usr/bin/env python3
"""What a GROMACS run input really contains, and whether the engine should take it.

    census.py FILE.tpr [FILE.tpr ...] [--json]     features, sizes and the expected decision (support.json)
    census.py plumed.dat [--json]                  actions of a PLUMED script

Reads `gmx dump` up to the coordinates, so a file with a million beads takes seconds. Nothing is taken from file names.
A setting that this program doesn't know and that isn't at its default is reported as unknown, and unknown means refuse.
Environment: GMX = the gmx program that reads the file (any build that knows its format).
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

# Interaction types as `gmx dump` names them -> feature. Types that are missing here come out as "term:NAME".
TERMS = {
    "BONDS": "bond_harmonic", "HARMONIC": "bond_harmonic_nb", "G96BONDS": "bond_g96", "MORSE": "bond_morse", "CUBICBONDS": "bond_cubic",
    "CONNBONDS": "bond_connection", "FENEBONDS": "bond_fene", "TABBONDS": "bond_table", "TABBONDSNC": "bond_table", "RESTRAINTPOT": "bond_restraint",
    "ANGLES": "angle_harmonic", "G96ANGLES": "angle_cosine", "RESTRANGLES": "angle_restricted", "LINEAR_ANGLES": "angle_linear",
    "CROSS_BOND_BOND": "angle_cross", "CROSS_BOND_ANGLE": "angle_cross", "UREY_BRADLEY": "angle_urey_bradley", "QANGLES": "angle_quartic", "TABANGLES": "angle_table",
    "PDIHS": "dih_proper", "RBDIHS": "dih_rb", "RESTRDIHS": "dih_restricted", "CBTDIHS": "dih_cbt", "FOURDIHS": "dih_fourier",
    "IDIHS": "dih_improper", "PIDIHS": "dih_improper_periodic", "TABDIHS": "dih_table", "CMAP": "dih_cmap",
    "LJ14": "pairs_lj14", "LJC14_Q": "pairs_ljc14", "LJC_NB": "pairs_ljc_nb",
    "CONSTR": "constraints", "CONSTRNC": "constraints_nc", "SETTLE": "settle",
    "VSITE1": "vsite1", "VSITE2": "vsite2", "VSITE2FD": "vsite2fd", "VSITE3": "vsite3", "VSITE3FD": "vsite3fd", "VSITE3FAD": "vsite3fad",
    "VSITE3OUT": "vsite3out", "VSITE4FD": "vsite4fd", "VSITE4FDN": "vsite4fdn", "VSITEN": "vsiten",
    "POSRES": "posres", "FBPOSRES": "fbposres", "DISRES": "disres", "ORIRES": "orires", "ANGRES": "angres", "ANGRESZ": "angresz", "DIHRES": "dihres",
    "POLARIZATION": "polarization", "WATERPOL": "polarization", "THOLE": "polarization", "ANHARM_POL": "polarization",
}
TIES = {"BONDS", "G96BONDS", "MORSE", "CUBICBONDS", "CONNBONDS", "HARMONIC", "FENEBONDS", "TABBONDS", "CONSTR", "CONSTRNC"}  # what holds two beads together
DIHEDRALS = {"dih_proper", "dih_rb", "dih_restricted", "dih_cbt", "dih_fourier", "dih_improper", "dih_improper_periodic", "dih_table"}
# Settings that never change what an engine has to compute: output, bookkeeping, and those that the code below turns into features.
QUIET = set("""tinit dt nsteps init-step simulation-part bd-fric ld-seed emtol emstep niter fcstep nstcgsteep nbfgscorr rtpi nstxout nstvout nstfout nstlog nstcalcenergy nstenergy
 nstxout-compressed compressed-x-precision nstcomm nstlist verlet-buffer-tolerance verlet-buffer-pressure-tolerance rlist rcoulomb-switch table-extension fourierspacing fourier-nx fourier-ny
 fourier-nz ewald-rtol-lj lj-pme-comb-rule ensemble-temperature-setting ensemble-temperature nsttcouple nh-chain-length print-nose-hoover-chain-variables nstpcouple tau-p continuation
 shake-tol Shake-SOR lincs-warnangle wall-type wall-r-linpot wall-density[0] wall-density[1] wall-atomtype[0] wall-atomtype[1] wall-ewald-zfac disre disre-weighting disre-mixed dr-fc dr-tau nstdisreout
 orire-fc orire-tau nstorireout ngQM ewald-rtol epsilon-r rcoulomb rvdw rvdw-switch epsilon-rf output-control mts-levels""".split())
DEFAULT = {"mts": "false", "mass-repartition-factor": "1", "pbc": "xyz", "periodic-molecules": "false", "ewald-geometry": "3d", "epsilon-surface": "0", "QMMM": "false", "awh": "false",
           "rotation": "false", "interactiveMD": "false", "free-energy": "no", "cos-acceleration": "0", "simulated-tempering": "false", "swapcoords": "no",
           "cutoff-scheme": "Verlet", "constraint-algorithm": "Lincs", "nwall": "0", "pull": "false", "implicit-solvent": "false"}


NAMED = {"free-energy": "free_energy", "cos-acceleration": "cos_acceleration", "mts": "mts", "periodic-molecules": "periodic_molecules", "awh": "awh", "rotation": "rotation", "swapcoords": "swap", "simulated-tempering": "tempering",
         "QMMM": "qmmm", "ewald-geometry": "ewald_geometry", "epsilon-surface": "epsilon_surface", "interactiveMD": "imd"}


def gmx():
    return os.environ.get("GMX", "gmx")


def dump(path):
    """Lines of `gmx dump` up to the coordinates."""
    p = subprocess.Popen([gmx(), "-quiet", "dump", "-s", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    done = False
    for line in p.stdout:
        if re.match(r"x \(\d+x3\):", line):
            done = True
            break
        yield line.rstrip("\n")
    p.stdout.close()
    if done:
        p.terminate()
    err = p.stderr.read()
    p.wait()
    if not done:
        raise RuntimeError(f"{path}: gmx dump ended before the coordinates: {err.strip()[-300:]}")


def vector(text):
    return [float(v) for v in re.findall(r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|nan|inf)", text.split("={", 1)[1])]


class Census:
    def __init__(self, path):
        self.ir, self.matrix = {}, collections.defaultdict(dict)       # run parameters by their full name; 3x3 tables
        self.opts, self.groups, self.blocks, self.types = {}, {}, [], {}
        self.pull, self.pull_groups, self.pull_centres, self.in_pull = [], [], [], False      # one dict per pull coordinate; beads and reference bead of each pull group
        self.nan = self.state_b = False                    # state_b: the topology has a second state that differs from the first
        self.between = collections.Counter()               # terms of [ intermolecular_interactions ]
        self.com_none, com = 0, False                      # beads outside of all comm-grps; whether the file has a group number for every bead
        self.bead = None                                   # whose list of exclusions is being read
        kind, where, mol = None, [], None
        for line in dump(path):
            text = line.strip()
            if line and not line.startswith((" ", "annealing", "grid[", "}")):       # a new part of the dump; annealing and the tables of CMAP stand in the first column in the middle of one
                kind = text.split(" ")[0].split("[")[0].rstrip(":")
                where = []
                if kind == "grp":
                    m = re.match(r"grp\[(.{12})\] nr=\s*(\d+), name=\[(.*)\]", text)
                    if m:
                        self.groups[m.group(1).strip()] = m.group(3).split()
                continue
            if kind in ("inputrec", "qm-opts"):
                self.setting(line, text, where)
            elif kind == "grpopts":
                key, _, value = text.partition(":")
                self.opts[key.split("[")[0].strip()] = value.split()
            elif kind == "grp" and text.startswith("allocated"):       # columns: T-Coupling, Energy Mon., Acceleration, Freeze, User1, User2, VCM, ...
                com = int(text.split()[7]) > 0
            elif kind == "grp" and com and text.startswith("groupnr["):
                self.com_none += int(text.split("=")[1].split()[6]) >= len(self.groups["VCM"])
            elif kind == "box" and "={" in text:
                self.matrix["box"][int(re.search(r"\[\s*(\d+)\]", text).group(1))] = vector(text)
            elif kind in ("topology", "cmap"):
                mol = self.topology(line, text, mol)

    def setting(self, line, text, where):
        depth = len(line) - len(line.lstrip())
        while where and where[-1][0] >= depth:
            where.pop()
        m = re.match(r"([\w-]+)\[\s*(\d+)\]=\{", text)
        if m:
            self.matrix[m.group(1)][int(m.group(2))] = vector(text)
            return
        key, eq, value = text.partition("=")
        key, value = key.strip(), value.strip()
        if not eq:
            where.append((depth, key.rstrip(":").strip()))
            m = re.match(r"atom \((\d+)\)|(atom): not", text)
            if m and self.in_pull:
                self.pull_groups.append(int(m.group(1) or 0))
                return
            if re.match(r"pull-coord \d+", where[-1][1]):
                self.pull.append({})
            self.in_pull = where[-1][1].startswith("pull-") or (self.in_pull and bool(re.match(r"(dim|origin|vec) |weight", where[-1][1])))      # its settings stand at the same depth as this line
            return
        if self.in_pull and not key.startswith(("pull-", "awh")):
            if key == "pbcatom":
                self.pull_centres.append(int(value))
            elif self.pull:
                self.pull[-1][key] = value
            return
        self.in_pull = False
        name = ".".join([w[1] for w in where] + [key])
        self.ir[name] = value

    def topology(self, line, text, mol):
        m = re.match(r'moltype\s+= (\d+) "(.*)"', text)
        if m:
            self.blocks.append([int(m.group(1)), 0])
        elif text.startswith("#molecules"):
            self.blocks[-1][1] = int(text.split("=")[1])
        elif text.startswith("atnr="):
            self.atnr = int(text[5:])
        elif text.startswith("functype["):
            self.nan |= bool(re.search(r"=\s*[-+]?(nan|inf)", text))
            self.states(text, "=POSRES," in text)          # reference positions of a pressure coupling aren't a second state
        elif text.startswith(("rbcA[", "rbcB[")):          # Ryckaert-Bellemans: each state has its own line
            self.states(text)
        elif text.startswith("bIntermolecularInteractions"):
            self.intermolecular = text.endswith("true")
        elif mol is None and (m := re.match(r"\d+ type=\d+ \((\w+)\)", text)):     # between that line and the first molecule
            self.between[m.group(1)] += 1
        elif re.match(r"moltype \(\d+\):", text):
            mol = self.types[int(text[9:-2])] = {"beads": 0, "q": 0.0, "charged": 0, "qmax": 0.0, "massless": 0, "terms": collections.Counter(), "used": set(), "sites": set(), "parents": set(), "early": set(),
                                                "excluded": 0, "held": collections.Counter(), "built": collections.Counter(), "tied": [], "other": 0,
                                                "charges": [], "apart": [], "links": []}
        elif mol is not None:
            if text.startswith("atom[") and "ptype=" in text:
                q, m0 = float(re.search(r" q=\s*([-+\d.eE]+)", text).group(1)), float(re.search(r" m=\s*([-+\d.eE]+)", text).group(1))
                b = {k: re.search(rf"[ {{]{k}=\s*([-+\d.eE]+)", text) for k in ("type", "typeB", "m", "mB", "q", "qB")}
                self.state_b |= any(b[k + "B"] and b[k + "B"].group(1) != b[k].group(1) for k in ("type", "m", "q"))
                mol["beads"] += 1
                mol["q"] += q
                mol["charged"] += q != 0
                mol["charges"].append(q != 0)
                mol["qmax"] = max(mol["qmax"], abs(q))
                mol["massless"] += m0 == 0
                mol["other"] += not re.search(r"ptype=\s*(Atom|VSite)", text)
                mol["used"].add(int(re.search(r"\{type=\s*(\d+)", text).group(1)))
            elif text.startswith("excls[") or (self.bead is not None and re.fullmatch(r"[\d, ]+\}?", text)):     # a long list goes on in the next lines
                if text.startswith("excls["):
                    self.bead, number, text = re.match(r"excls\[(\d+)\]\[num=(\d+)\]=\{(.*)", text).groups()
                    self.bead, mol["excluded"] = int(self.bead), max(mol["excluded"], int(number) - 1)      # the bead itself is in its list
                if mol["charges"][self.bead]:
                    mol["apart"] += [(self.bead, j) for j in map(int, re.findall(r"\d+", text)) if j > self.bead and mol["charges"][j]]
                if "}" in text:
                    self.bead = None
            else:
                m = re.match(r"\d+ type=\d+ \((\w+)\)([ \d]*)", text)
                if m:
                    mol["terms"][m.group(1)] += 1
                    if m.group(1) in ("CONSTR", "CONSTRNC"):
                        mol["held"].update(m.group(2).split())
                        mol["tied"].append(m.group(2).split())
                    if m.group(1) == "VSITEN":
                        mol["built"][m.group(2).split()[0]] += 1
                    if m.group(1) in TIES:
                        mol["links"].append(tuple(map(int, m.group(2).split())))
                    if m.group(1).startswith("VSITE"):
                        atoms = m.group(2).split()
                        mol["links"] += [(int(atoms[0]), int(a)) for a in atoms[1:]]
                        mol["early"] |= set(atoms[1:]) - mol["sites"]              # the dump lists the sites in the order in which stock builds them
                        mol["sites"].add(atoms[0])
                        mol["parents"].update(atoms[1:])
        return mol

    def states(self, text, restraint=False):
        """Compares the two states of an interaction: xiA= 0.0, cxA= 80.0, xiB= 0.0, cxB= 80.0, or rbcA[0]=... in one line and rbcB[0]=... in the next."""
        a, b = ({k + n: v for k, s, n, v in re.findall(r"(\w*?)([AB])(\[\d+\])?=\s*([^\s,]+)", text) if s == state} for state in "AB")
        if text.startswith("rbcA["):
            self.first = a
            return
        self.state_b |= not restraint and any(v != b[k] for k, v in (self.first if text.startswith("rbcB[") else a).items() if k in b)

    @staticmethod
    def shared_side(pairs):
        """Whether a constraint is a side of two triangles of constraints: LINCS, which V79.2 takes for SHAKE, doesn't converge there."""
        near = collections.defaultdict(set)
        for a, b in pairs:
            near[a].add(b)
            near[b].add(a)
        return any(len(near[a] & near[b]) > 1 for a, b in pairs)

    @staticmethod
    def coupled(pairs):
        """Most constraints that hang together through shared beads."""
        root = {}

        def top(a):
            while root.setdefault(a, a) != a:
                a = root[a]
            return a
        for a, b in pairs:
            root[top(a)] = top(b)
        return max(collections.Counter(top(a) for a, _ in pairs).values(), default=0)

    @staticmethod
    def loose(mol):
        """Whether two excluded charges are more than three bonds, constraints or site constructions apart, so that they can drift out of the cutoff."""
        near = collections.defaultdict(set)
        for a, b in mol["links"]:
            near[a].add(b)
            near[b].add(a)
        close = {}
        for i, j in mol["apart"]:
            if i not in close:
                close[i] = {i}
                for _ in range(3):
                    close[i] |= {b for a in close[i] for b in near[a]}
            if j not in close[i]:
                return True
        return False

    def summary(self):
        n = collections.Counter()
        for t, count in self.blocks:
            n[t] += count
        total = lambda key: sum(self.types[t][key] * c for t, c in n.items())
        terms = collections.Counter()
        for t, c in n.items():
            for k, v in self.types[t]["terms"].items():
                terms[k] += v * c
        box = [self.matrix["box"][i] for i in range(3)]
        ir = self.ir
        big = max(n, key=lambda t: (sum(self.types[t]["terms"].values()), self.types[t]["beads"]))
        return {
            "beads": total("beads"), "lj_types": self.atnr, "lj_types_used": len(set().union(*(self.types[t]["used"] for t in n))), "charged": total("charged"), "net_charge": round(total("q"), 4),
            "largest_charge": max(self.types[t]["qmax"] for t in n), "massless": total("massless"), "molecules": sum(n.values()), "kinds": len(n),
            "largest_molecule": {"beads": max(self.types[t]["beads"] for t in n), "terms": sum(self.types[big]["terms"].values())},
            "coupled_constraints": max(self.coupled(self.types[t]["tied"]) for t in n),
            "charged_constraints": sum(len({tuple(sorted(map(int, q[:2]))) for q in self.types[t]["tied"]} & set(self.types[t]["apart"])) * c for t, c in n.items()),      # between two excluded charges
            "terms": dict(sorted(terms.items())), "between": dict(sorted(self.between.items())), "box": box, "dt": float(ir["dt"]), "integrator": ir["integrator"],
            "rvdw": float(ir["rvdw"]), "rcoulomb": float(ir["rcoulomb"]), "epsilon_r": float(ir["epsilon-r"]), "epsilon_rf": float(ir["epsilon-rf"]),
            "grid": [int(ir[f"fourier-n{d}"]) for d in "xyz"], "lincs": [int(ir["lincs-order"]), int(ir["lincs-iter"]), float(ir["lincs-warnangle"])],
            "t_groups": len(self.opts["ref-t"]), "com_groups": len(self.groups.get("VCM", [])), "features": sorted(self.features(n, terms, box)),
        }

    def features(self, n, terms, box):
        """Names of everything that an engine has to support for this file."""
        ir, f = self.ir, set()
        g = lambda key: ir.get(key, "")
        # pair forces
        kinds = len(set().union(*(self.types[t]["used"] for t in n)))
        f.add("types_32" if kinds <= 32 else "types_64" if kinds <= 64 else "types_256" if kinds <= 256 else "types_512" if kinds <= 512 else "types_2048" if kinds <= 2048 else "types_over_2048")
        f.add({"Potential-shift": "lj_shift", "Force-switch": "lj_force_switch", "None": "lj_plain", "Potential-switch": "lj_potential_switch"}.get(g("vdw-modifier"), f"unknown:vdw-modifier={g('vdw-modifier')}"))
        if g("vdw-type") != "Cut-off":
            f.add(f"vdwtype_{g('vdw-type').lower()}")
        if abs(float(g("rvdw")) - 1.1) > 1e-6 or abs(float(g("rcoulomb")) - 1.1) > 1e-6:
            f.add("cutoff_other" if 0.8 <= float(g("rvdw")) <= 1.6 else "cutoff_out_of_range")
        if g("rvdw") != g("rcoulomb"):
            f.add("cutoffs_differ")
        if min(float(g("verlet-buffer-tolerance") or 1), float(g("verlet-buffer-pressure-tolerance") or 1)) <= 0:
            f.add("buffer_by_hand")
        if g("DispCorr") != "No":
            f.add(f"dispcorr_{g('DispCorr').lower()}")
        # charges
        q = sum(self.types[t]["charged"] * c for t, c in n.items())
        net = sum(self.types[t]["q"] * c for t, c in n.items())
        if q:
            f.add({"Reaction-Field": "rf", "PME": "pme", "P3M-AD": "coulomb_p3m", "Cut-off": "coulomb_cutoff"}.get(g("coulombtype"), f"coulomb_{g('coulombtype').lower()}"))
            if g("coulombtype") == "Reaction-Field" and float(g("epsilon-rf")) not in (0.0, float("inf")):
                f.add("rf_finite_epsilon")
            if g("coulomb-modifier") != "Potential-shift":
                f.add(f"coulomb_modifier_{g('coulomb-modifier').lower()}")
            if float(g("epsilon-r")) != 15:
                f.add("epsilon_r_other")
            if g("coulombtype") in ("PME", "P3M-AD") and g("pme-order") != "4":
                f.add("pme_order_other")
            if q > 16384:
                f.add("charges_over_16384")
            if abs(net) > 1e-3:
                f.add("net_charge")
            if max(self.types[t]["qmax"] for t in n) > 4:
                f.add("charge_over_4e")
            if g("coulombtype") in ("PME", "P3M-AD", "Ewald") and any(self.loose(self.types[t]) for t in n):
                f.add("excluded_charges_loose")
        else:
            f.add("no_charges")
        # box and size
        tilt = any(abs(box[i][j]) > 0 for i in range(3) for j in range(3) if i != j)
        f.add("box_tilted" if tilt else "box_rectangular")
        beads = sum(self.types[t]["beads"] * c for t, c in n.items())
        if beads > 131072:
            f.add("beads_over_131072")
        if beads >= 1000000:
            f.add("beads_1M" if beads <= 2 ** 21 else "beads_over_2M")
        if any(self.types[t]["other"] for t in n):
            f.add("shells")
        # sizes that an engine stores in fixed arrays
        most = lambda key: max(max(self.types[t][key].values(), default=0) for t in n)
        for name, value, limit in (("site_parents", most("built"), 64), ("bead_constraints", most("held"), 12), ("bead_exclusions", max(self.types[t]["excluded"] for t in n), 1023), ("pull_groups", len(self.pull_groups) - 1, 64), ("pull_coords", len(self.pull), 32)):
            if value > limit:
                f.add(f"{name}_over_{limit}")
        # interactions
        used = {TERMS.get(k, f"term:{k}") for k in (*terms, *self.between)}
        f |= used
        if any(self.types[t]["sites"] & self.types[t]["parents"] for t in n):
            f.add("vsite_nested")
        if any(self.types[t]["sites"] & self.types[t]["early"] for t in n):
            f.add("vsite_nested_backwards")
        if self.nan:
            f.add("parameter_not_finite")
        if len(used & DIHEDRALS) >= 3:
            f.add("dih_three_kinds")
        if self.intermolecular:
            f.add("intermolecular_interactions")
            if {"POSRES", "FBPOSRES", "SETTLE", "CONSTR", "CONSTRNC"} & set(self.between):
                f.add("intermolecular_no_potential")
        if any(self.types[t]["beads"] > 128 or sum(self.types[t]["terms"].values()) > 512 for t in n):
            f.add("large_molecule")
        if used & {"constraints", "constraints_nc"} and [int(g("lincs-order")), int(g("lincs-iter"))] != [8, 2]:
            order, iterations = int(g("lincs-order")), int(g("lincs-iter"))
            f.add("lincs_other" if 4 <= order <= 12 and iterations <= 4 else "lincs_unusual" if order <= 12 and iterations <= 8 else "lincs_out_of_range")
        if "posres" in used or "fbposres" in used:
            f.add(f"refcoord_{g('refcoord-scaling').lower()}")
        # motion
        if g("integrator") != "md":
            f.add(f"integrator_{g('integrator')}")
        t = g("tcoupl")
        f.add("t_none" if t in ("No", "no") else f"t_{t.lower()}")
        ngtc = len(self.opts["ref-t"])
        if ngtc > 3:
            f.add("t_groups_4_to_8" if ngtc <= 8 else "t_groups_over_8")
        if t not in ("No", "no") and any(float(a) < 0 for a in self.opts.get("tau-t", [])):
            f.add("t_group_uncoupled")
        if t not in ("No", "no") and any(float(a) >= 0 and float(n) < 3 and abs(float(n) - round(float(n))) > 1e-4 for a, n in zip(self.opts.get("tau-t", []), self.opts.get("nrdf", []))):
            f.add("t_group_few_dof")                       # below 3, V-rescale adds up single random numbers, and there are only whole numbers of them. Stock's mdrun stops, too
        if any(a not in ("No", "no") for a in self.opts.get("annealing", [])):
            f.add("annealing")
        p = g("pcoupl")
        f.add("p_none" if p in ("No", "no") else f"p_{p.lower()}_{g('pcoupltype').lower()}")
        mode = g("comm-mode")
        com = len(self.groups.get("VCM", []))
        f.add(f"com_{mode.lower()}")
        if mode == "Linear" and com > 1:
            f.add("com_groups_2_to_4" if com <= 4 else "com_groups_over_4")
        if mode != "None" and self.com_none:
            f.add("com_partial")
        if "Y" in self.opts.get("nfreeze", []):
            f.add("freeze")
        if any(float(a) for a in self.opts.get("acc", [])):
            f.add("acceleration")
        if any(v for key in ("ref-p", "compressibility") for i, row in self.matrix.get(key, {}).items() for j, v in enumerate(row) if i != j):
            f.add("pressure_off_diagonal")
        if any(v != "0" for v in self.opts.get("energygrp-flags", [])):
            f.add("energygrp_excl")
        if any(v for row in self.matrix.get("deform", {}).values() for v in row):
            f.add("deform")
        if int(g("nwall") or 0):
            f.add("walls")
        if len(self.groups.get("Energy Mon.", [])) > 1 and not int(g("nwall") or 0) and "energygrp_excl" not in f:   # walls bring their own
            f.add("energy_groups_over_1")
        if g("pbc") != "xyz" and not int(g("nwall") or 0):                            # walls always come with pbc = xy
            f.add(f"pbc_{g('pbc')}")
        if any(0 < int(g(k)) < int(g("nsteps")) for k in ("nstxout", "nstvout", "nstfout")):        # frames between start and end
            f.add("output_trr")
        for c in self.pull:
            if not (g("awh") == "true" and c.get("type") == "external-potential"):    # AWH brings its own coordinates
                f.add(f"pull_{c.get('type', 'unknown')}".lower())
            f.add(f"pull_{c.get('geometry', 'unknown')}".lower())
            if float(c.get("rate", 0)):
                f.add("pull_moving")
            if "0" in (c.get("group[0]"), c.get("group[1]")):
                f.add("pull_absolute_reference")
            if c.get("group[0]") == "0" and c.get("start") == "true" and c.get("geometry") in ("angle", "dihedral"):      # grompp measures the start value wrongly there
                f.add("pull_start_absolute_angle")
        if len(self.pull) > 1:
            f.add("pull_coords_over_1")
        if any(beads > 1 and centre < 0 for beads, centre in list(zip(self.pull_groups, self.pull_centres))[1:]):
            f.add("pull_cosine")
        if 1 in self.pull_groups:
            f.add("pull_group_of_one_bead")
        if self.pull and "true" in (g("pull-xout-average"), g("pull-fout-average"), g("pull-print-COM"), g("pull-print-ref-value"), g("pull-print-components")):
            f.add("pull_output_extra")
        if self.pull and g("pull-pbc-ref-prev-step-com") != "true":
            f.add("pull_reference_bead")
        if g("free-energy") != "no":
            f.add("free_energy")
        elif self.state_b:
            f.add("state_b_unused")
        if g("constraint-algorithm") == "Shake" and used & {"constraints", "constraints_nc"}:
            f.add("shake")
            if any(self.shared_side(self.types[t]["tied"]) for t in n):
                f.add("shake_shared_side")
        # everything else has to be at its default
        for key, value in ir.items():
            leaf = key.split(".")[-1]
            if ("free_energy" in f and re.search(r"lambda|^sc-|dhdl|dh-hist", key)) or re.match(r"mts-level|awh\d*-|rot-|IMD-", key) or \
                    ("swap" in f and re.match(r"swap-|massw_split|coupl-steps|cyl[01]-|bulk-offset|threshold|.*-in-[AB]$", key)):      # its own settings come with it
                continue
            if "." in key:
                if leaf == "active" and value == "true":
                    f.add("module_" + key.split(".")[-2])
                elif leaf == "E0" and float(value):
                    f.add("electric_field")
                elif key.endswith("fmm.backend") and value != "inactive":
                    f.add(f"unknown:{key}={value}")
            elif key in DEFAULT:
                if value != DEFAULT[key] and key not in ("nwall", "pbc", "pull") and (key, value) != ("constraint-algorithm", "Shake"):
                    f.add(NAMED.get(key, f"unknown:{key}={value}"))
            elif key not in QUIET and not re.match(r"user(int|real)\d$|(coulomb|vdw)-?|pme-order$|DispCorr|integrator|tcoupl|pcoupl|comm-mode|refcoord-scaling|lincs-(order|iter)|pull-", key):
                f.add(f"unknown:{key}={value}")
        return f


def census(path):
    return {"sha256": hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest(), **Census(path).summary()}


def decide(c, table):
    """Expected decision for a census: ("accept", []) or ("refuse", reasons). `table` = one engine of support.json."""
    ok, why = set(table["accept"]), []
    for f in c["features"]:
        if f not in ok:
            why.append(f)
    for name, limit in table["limits"].items():
        value = c["largest_molecule"][name.split(".")[1]] if "." in name else c[name]
        if value > limit:
            why.append(f"{name}={value} over {limit}")
    for group in table.get("not_together", []):
        both = [f for f in group if f in c["features"]]
        if len(both) > 1:
            why.append("not together: " + ", ".join(both))
    return ("refuse", why) if why else ("accept", [])


def plumed(path):
    """What a PLUMED script contains: its actions, and the options of a bias that ask something else of the engine."""
    raw = pathlib.Path(path).read_bytes()
    statements, block = [], None
    for line in raw.decode(errors="replace").splitlines():
        words = line.split("#")[0].split()
        if not words:
            continue
        if block is not None:
            if words[0] == "...":                          # end of a statement over several lines
                statements.append(block)
                block = None
            else:
                block += words
        elif words[-1] == "...":
            block = words[:-1]
        else:
            statements.append(words)
    f, label = set(), 0
    for words in statements:
        label = 1 if words[0].endswith(":") else 0
        action, options = words[label], {w.split("=")[0] for w in words[label + 1:]}
        f.add(f"plumed_{action}")
        for option, name in (("BIASFACTOR", "WELLTEMPERED"), ("WALKERS_DIR", "WALKERS"), ("GRID_MIN", "GRID"), ("NLIST", "NLIST")):
            if option in options:
                f.add(f"plumed_{action}_{name}")
        if action == "ENDPLUMED":
            break
    return {"sha256": hashlib.sha256(raw).hexdigest(), "statements": len(statements), "features": sorted(f), "decision": "accept", "reasons": []}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--engine", default="v79")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    table = json.loads((HERE / "support.json").read_text())["engines"][a.engine]
    out = {}
    for f in a.files:
        name = "/".join(pathlib.Path(f).parts[-3:])                                                     # many files are called run.tpr or plumed.dat
        if not f.endswith(".tpr"):
            out[name] = c = plumed(f)
            if not a.json:
                print(f"{f}: PLUMED script, {c['statements']} statements\n   " + ", ".join(c["features"]))
            continue
        c = census(f)
        c["decision"], c["reasons"] = decide(c, table)
        if a.json:
            out[name] = c
            continue
        print(f"{f}: {c['beads']} beads, {c['lj_types']} bead types, {c['charged']} charges (net {c['net_charge']:+g}), {c['kinds']} kinds of molecules, largest {c['largest_molecule']['beads']} beads and {c['largest_molecule']['terms']} terms")
        print("   " + ", ".join(c["features"]))
        print(f"   {a.engine}: {c['decision']}" + (": " + "; ".join(c["reasons"]) if c["reasons"] else ""))
    if a.json:
        print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
