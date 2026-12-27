#!/usr/bin/env python3
"""Run inputs that the engine has to refuse, one for every feature on the refusal list of support.json and one for every pair that it doesn't take together. And those that it takes only since V79.2.

    refusals.py make STATES OUT [NAME ...]      NAME.tpr: the box TERM_1 with exactly one thing that the engine doesn't support
    refusals.py run OUT RECEIPT.json            starts the engine on each of them (GMX, ENGINE as in plumed_kit.py)
    refusals.py make-taken STATES OUT           the inputs that V79.1 still refused and V79.2 takes: again TERM_1 with exactly one thing more
    refusals.py take OUT RECEIPT.json           starts the LAUNCHER of the release on each of them, for 1,000 steps (environment as for qualify.py)
    refusals.py importer PROGRAM OUT [TPR|FOLDER ...]   only the importer, on the CPU: these have to be refused, the others taken. PROGRAM: import_check.cu

The engine has to stop before its first step with a reason and an exit code other than 0, and no trajectory, energy or checkpoint file may exist afterwards.
An input that runs all the same would be computed wrongly without anybody noticing, so this list is as important as the one of the supported features.
The launcher gives mdrun more than the input, such as -nb gpu, with which GROMACS itself stops some inputs before the engine sees them. So `take` goes through it: exit code 0, all steps, readable files, and
the line in the log that tells the user what this run does in another way. Whether the forces are right is the matter of LYRA's judge."""
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census  # noqa: E402
from archetypes import settings  # noqa: E402
from boxes import Kind, grompp, groups, index, retype, tile, write  # noqa: E402
from qualify import energies, start, step_of  # noqa: E402
from plumed_kit import repeats  # noqa: E402
from suite import alone, load, pull, starts  # noqa: E402


def mdp(**changes):
    return lambda b: (b, {k.replace("_", "-"): v for k, v in changes.items()}, {}, "")


def term(section, beads, text, **changes):
    """One more interaction in the molecule G96_A."""
    def f(b):
        next(k for k in b.kinds if k.name == "G96_A").terms.append((section, beads, text))
        return b, {k.replace("_", "-"): v for k, v in changes.items()}, {}, ""
    return f


def once(section, terms, **changes):
    """Interactions in a molecule that occurs only once: with more copies stock's mdrun stops before the engine gets to see the input."""
    def f(b):
        alone(b, "G96_A").terms += [(section, beads, text) for beads, text in terms]
        return b, {k.replace("_", "-"): v for k, v in changes.items()}, {}, ""
    return f


def with_groups(n_t, n_com):
    def f(b):
        text, change = groups(b, n_t, n_com)
        return b, change, text, ""
    return f


def one_bead(b):
    """A temperature group of a single bead. It has a little less than 3 degrees of freedom, because each bead gives its share to the removal of the centre-of-mass motion."""
    at = starts(b, "SOLV")[0].start
    return b, {"tc-grps": "ONE REST", "tau-t": "1 1", "ref-t": "300 300"}, index({"ONE": [at], "REST": np.delete(np.arange(b.n), at)}), ""


def pulling(*coordinates, beads=3, n=2, **more):
    """`n` groups of neighbouring beads and these pull coordinates."""
    def f(b):
        parts = {f"G{i + 1}": np.arange(i * beads, (i + 1) * beads) for i in range(n)}
        return b, {**pull([{"type": "umbrella", "geometry": "distance", "groups": ("G1", "G2"), **c} for c in coordinates], list(parts)), **{k.replace("_", "-"): v for k, v in more.items()}}, index(parts), ""
    return f


def large(n, terms, site=False, **changes):
    """The last n beads of the solvent become one molecule with these interactions, all close together."""
    def f(b):
        s = b.solvent()
        kind = Kind("LARGE")
        kind.beads = [list(b.kinds[s].beads[0]) for _ in range(n)]
        if site:
            kind.beads[-1][1] = 0.0
        if terms == "exclusions":
            kind.excluded = {(0, i) for i in range(1, n)}
        else:
            kind.terms = terms
        last = np.array([at for k, at in b.starts() if k == s][-n:])
        order = np.concatenate([np.setdiff1d(np.arange(b.n), last), last])
        b.x, b.v, b.map = b.x[order], b.v[order], b.map[order]
        b.x[-n:] = b.x[-n] + np.random.default_rng(1).uniform(-0.2, 0.2, (n, 3))
        b.kinds.append(kind)
        b.run = [[k, c - n if k == s else c] for k, c in b.run] + [[len(b.kinds) - 1, 1]]
        return b, {k.replace("_", "-"): v for k, v in changes.items()}, "", ""
    return f


def cmap(b):
    k = next(k for k in b.kinds if k.name == "G96_A")
    k.terms.append(("cmap", (0, 1, 2, 3, 4), "1"))
    kinds = " ".join(f"T{b_[0]:03d}" for b_ in k.beads[:5])
    values = "\\\n".join(" ".join(f"{0.1 * ((i * j) % 5):.1f}" for j in range(24)) for i in range(24))
    return b, {}, "", f"[ cmaptypes ]\n{kinds} 1 24 24\\\n{values}\n"


def shells(b):
    """The first bead type becomes a type of shell particles."""
    return b, {}, "", lambda text: text.replace(" A ", " S ", 1)


def colvars(b):
    pathlib.Path("colvars.dat").write_text("colvar {\n name d\n distance {\n group1 { atomNumbers 1 2 }\n group2 { atomNumbers 5 6 }\n }\n}\nharmonic {\n colvars d\n centers 0.5\n forceConstant 100\n}\n")
    return b, {"colvars-active": "yes", "colvars-configfile": "colvars.dat"}, "", ""


def tilted(**changes):
    """Couplings that would change the angles of a tilted box. Beads overlap at the new border, but the engine has to stop before it computes anything."""
    def f(b):
        b.h = b.h.copy()
        b.h[1, 0] = 0.3 * b.h[0, 0]
        return b, {"pcoupl": "Parrinello-Rahman", "tau-p": 12, **{k.replace("_", "-"): v for k, v in changes.items()}}, {}, ""
    return f


def swap(b):
    kind = lambda name: np.concatenate([np.arange(q.start, q.stop) for q in starts(b, name)])
    parts = {"SPLIT_A": kind("G96_A")[:6], "SPLIT_B": kind("G96_A")[-6:], "SOLV": kind("SOLV"), "IONS": kind("ION_P")}
    return b, {"swapcoords": "Z", "swap-frequency": 100, "split-group0": "SPLIT_A", "split-group1": "SPLIT_B", "solvent-group": "SOLV", "iontypes": 1, "iontype0-name": "IONS"}, index(parts), ""


NO_P = {"pcoupl": "no"}
BETWEEN = "END[ intermolecular_interactions ]\n[ bonds ]\n1 7 6 1.0 10\n"
ROWS = {
    "acceleration": mdp(acc_grps="SOLV", accelerate="0.01 0 0"),
    "angle_cross": term("angles", (0, 1, 2), "3 0.42 0.42 100"),
    "angle_linear": term("angles", (0, 1, 2), "9 0.5 100"),
    "angle_quartic": term("angles", (0, 1, 2), "6 110 1 1 1 1 1"),
    "angle_table": term("angles", (0, 1, 2), "8 0 10"),
    "angres": term("angle_restraints", (0, 1, 2, 3), "1 60 10 1"),
    "angresz": term("angle_restraints_z", (0, 1), "1 60 10 1"),
    "annealing": mdp(annealing="single", annealing_npoints=2, annealing_time="0 100", annealing_temp="300 310"),
    "awh": pulling({"type": "external-potential", "potential-provider": "awh"}, awh="yes", awh_nstout=50000, awh_nbias=1, awh1_ndim=1, awh1_dim1_coord_index=1, awh1_dim1_start=0.3, awh1_dim1_end=2.0, awh1_dim1_force_constant=1000, awh1_dim1_diffusion=1e-3, awh1_error_init=5),
    "bead_constraints_over_12": large(14, [("constraints", (0, i), "1 0.47") for i in range(1, 14)]),
    "bead_exclusions_over_1023": large(1030, "exclusions"),
    "beads_over_2M": lambda b: (tile(b, 6, 6, 6), {}, "", ""),
    "bond_cubic": term("bonds", (0, 2), "4 0.7 100 10"),
    "bond_morse": term("bonds", (0, 2), "3 0.7 50 2"),
    "bond_table": term("bonds", (0, 2), "8 0 100"),
    "com_angular": mdp(comm_mode="Angular"),
    "com_groups_over_4": with_groups(1, 5),
    "com_linear-acceleration-correction": mdp(comm_mode="Linear-acceleration-correction"),
    "cos_acceleration": mdp(cos_acceleration=0.01),
    "cutoff_out_of_range": mdp(rvdw=0.7, rcoulomb=0.7),
    "deform": mdp(deform="0 0 0 0 0.0001 0", deform_init_flow="no", **NO_P),
    "dih_cmap": cmap,
    "dih_restricted": term("dihedrals", (0, 1, 2, 3), "10 70 5"),
    "dih_table": term("dihedrals", (0, 1, 2, 3), "8 0 5"),
    "dispcorr_allener": mdp(DispCorr="AllEner"),
    "dispcorr_allenerpres": mdp(DispCorr="AllEnerPres"),
    "disres": once("distance_restraints", [((0, 3), "1 0 1 0.8 1.0 1.2 1.0")], disre="simple"),
    "electric_field": mdp(electric_field_x="0.1 0 0 0"),
    "epsilon_surface": mdp(coulombtype="PME", epsilon_surface=1),
    "ewald_geometry": mdp(coulombtype="PME", ewald_geometry="3dc"),
    "free_energy": mdp(free_energy="yes", couple_moltype="TRI_A", couple_lambda1="none", couple_intramol="yes", init_lambda=0.5, nstdhdl=100, calc_lambda_neighbors=0),
    "imd": mdp(IMD_group="G96_A"),
    "integrator_bd": mdp(integrator="bd", bd_fric=1000, tcoupl="No", **NO_P),
    "integrator_md-vv": mdp(integrator="md-vv", **NO_P),
    "integrator_sd": mdp(integrator="sd", tcoupl="No"),
    "intermolecular_interactions+box_tilted": lambda b: (*tilted(pcoupl="C-rescale")(b)[:3], BETWEEN),
    "lj_potential_switch": mdp(vdw_modifier="Potential-switch", rvdw_switch=0.9),
    "lincs_out_of_range": mdp(lincs_iter=9),
    "module_colvars": colvars,
    "mts": mdp(mts="yes", mts_levels=2, mts_level2_factor=2, mts_level2_forces="dihedral"),
    "orires": once("orientation_restraints", [(p, f"1 1 {i} 3 1.0 1.0 1.0") for i, p in enumerate(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)), 1)], orire="yes", orire_fc=1, orire_fitgrp="G96_A"),
    "pairs_ljc_nb": term("pairs_nb", (0, 3), "1 0.1 -0.1 0.1 0.001"),
    "p_parrinello-rahman_anisotropic+box_tilted": tilted(pcoupltype="anisotropic", ref_p="1 1 1 0 0 0", compressibility="3e-4 3e-4 3e-4 0 0 0"),
    "p_parrinello-rahman_surface-tension+box_tilted": tilted(pcoupltype="surface-tension", ref_p="0 1", compressibility="3e-4 3e-4"),
    "parameter_not_finite": term("bonds", (0, 2), "6 nan 100"),
    "polarization": term("polarization", (0, 2), "1 0.001"),
    "pressure_off_diagonal": mdp(pcoupl="Berendsen", tau_p=5, pcoupltype="anisotropic", ref_p="1 1 1 0 0 0", compressibility="3e-4 3e-4 3e-4 1e-5 0 0"),
    "pull_constraint": pulling({"type": "constraint"}),
    "pull_coords_over_32": pulling(*[{}] * 33),
    "pull_cosine": pulling({"dim": "N N Y"}, pull_group1_pbcatom=-1),
    "pull_groups_over_64": pulling(*[{"geometry": "angle", "groups": tuple(f"G{4 * i + k}" for k in (1, 2, 3, 4))} for i in range(17)], n=68, beads=1),
    "pull_start_absolute_angle": lambda b: pulling({"geometry": "angle", "groups": (0, "G1", "G2", "G3"), "origin": " ".join(f"{q + 0.5:.3f}" for q in b.x[0])}, n=3)(b),
    "pull_transformation": pulling({}, {"geometry": "transformation", "expression": "2*x1", "groups": ()}),
    "rotation": mdp(rotation="yes", rot_ngroups=1, rot_group0="G96_A", rot_type0="iso", rot_vec0="0 0 1", rot_rate0=0.01, rot_k0=100),
    "shake_shared_side": large(4, [("constraints", pair, "1 0.30") for pair in ((0, 1), (1, 2), (0, 2), (1, 3), (0, 3))], constraint_algorithm="shake"),
    "shells": shells,
    "swap": swap,
    "t_berendsen": mdp(tcoupl="berendsen"),
    "t_group_few_dof": one_bead,
    "t_groups_over_8": with_groups(9, 1),
    "t_nose-hoover": mdp(tcoupl="nose-hoover"),
    "site_parents_over_64": large(66, [("virtual_sitesn", (65,), "1 " + " ".join(str(i) for i in range(1, 66)))], site=True),
    "types_over_2048": lambda b: (retype(b, 2060), {}, "", ""),
    "vdwtype_pme": mdp(vdwtype="PME", ewald_rtol_lj=0.001),
    "walls": mdp(pbc="xy", nwall=2, wall_type="9-3", wall_r_linpot=0.5, wall_atomtype="T000 T000", wall_density="5 5", **NO_P),
}

# Taken since V79.2, and what the log has to say about it
TAKEN = {
    "coulomb_p3m": mdp(coulombtype="P3M-AD"),
    "energy_groups_over_1": mdp(energygrps="SOLV G96_A"),
    "intermolecular_interactions": lambda b: (b, {}, "", BETWEEN),
    "periodic_molecules": mdp(periodic_molecules="yes"),
    "shake": mdp(constraint_algorithm="shake"),
    "state_b_unused": term("bonds", (0, 2), "6 0.7 100 0.5 300"),
}
SAYS = {"energy_groups_over_1": r"energygrps: this run doesn't calculate the energies between groups", "state_b_unused": r"the topology has a state B, and free-energy = no: the run uses state A",
        "shake": r"SHAKE: the constraints are solved with LINCS, with lincs-order (?:[89]|\d\d) and lincs-iter (?:[3-9]|\d\d)$"}

# The word in front of the engine's reason ("code: why", contract section 10): it never changes, so a crash or a stop for another reason doesn't count as a refusal.
CODES = {"acceleration": "acceleration", "annealing": "annealing", "awh": "awh", "bead_constraints_over_12": "constraints", "bead_exclusions_over_1023": "exclusions", "beads_over_2M": "size",
         "com_angular": "comm-mode", "com_groups_over_4": "comm-grps", "com_linear-acceleration-correction": "comm-mode", "cos_acceleration": "cos-acceleration", "cutoff_out_of_range": "rvdw",
         "deform": "deform", "dispcorr_allener": "dispcorr", "dispcorr_allenerpres": "dispcorr", "electric_field": "electric-field|module", 
         "epsilon_surface": "ewald-geometry", "ewald_geometry": "ewald-geometry", "free_energy": "free-energy", "integrator_bd": "integrator", "integrator_md-vv": "integrator",
         "integrator_sd": "integrator", "intermolecular_interactions+box_tilted": "intermolecular", "lj_potential_switch": "vdw-modifier", "lincs_out_of_range": "lincs", "mts": "mts",
         "imd": "imd", "module_colvars": "module", "p_parrinello-rahman_anisotropic+box_tilted": "tilted-box", "p_parrinello-rahman_surface-tension+box_tilted": "tilted-box",
         "pull_start_absolute_angle": "pull-start", "rotation": "rotation", "shells": "shells", "swap": "swap", "parameter_not_finite": "topology|free-energy", "pressure_off_diagonal": "pressure-tensor", "pull_constraint": "pull-constraint", "pull_coords_over_32": "pull",
         "pull_cosine": "pull-cosine", "pull_groups_over_64": "pull", "pull_transformation": "pull-transformation", "shake_shared_side": "constraint-algorithm", "site_parents_over_64": "sites",
         "t_berendsen": "tcoupl", "t_group_few_dof": "tc-grps", "t_groups_over_8": "tc-grps", "t_nose-hoover": "tcoupl", "types_over_2048": "types", "vdwtype_pme": "vdwtype", "walls": "pbc"}
FORCE_FIELD = "interaction"                          # all others: an interaction of the topology that the engine doesn't have


def reason(name, text):
    """The engine's reason if it is the right one, else nothing."""
    m = re.search(rf"(?:^|[\s:])(?:{CODES.get(name, FORCE_FIELD)}): [^\n]+", text, re.M)
    return m.group(0).strip(" :\n")[:300] if m else ""


def make(states, out, wanted, rows=ROWS):
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)                                                                                     # some features need or write another file here
    table, wrong = json.load(open(HERE / "support.json"))["engines"]["v79"], 0
    for name in wanted:
        b, changes, _ = load(states, "TERM_1")
        b, more, groups_text, top = rows[name](b)
        stem = out / name
        write(b, stem, settings(changes, {"nsteps": 1000, **more}), pairs=name != "types_over_2048")
        text = pathlib.Path(f"{stem}.top").read_text()
        if top:
            text = top(text) if callable(top) else text + top[3:] if top.startswith("END") else text.replace("[ moleculetype ]", top + "[ moleculetype ]", 1)
            pathlib.Path(f"{stem}.top").write_text(text)
        args = []
        if groups_text:
            pathlib.Path(f"{stem}.ndx").write_text(index({"System": np.arange(b.n)}) + groups_text)
            args = ["-n", f"{stem}.ndx"]
        try:
            grompp(stem, *args, "-r", f"{stem}.g96", warnings=9)
        except SystemExit as e:
            reason = [q.strip() for q in str(e).splitlines() if q.strip() and not q.startswith(("---", "For more", "website"))]
            print(f"{name:48s}NOT MADE: {' '.join(reason[-6:])[:400]}")
            wrong += 1
            continue
        for q in ("top", "g96", "mdp", "ndx"):
            pathlib.Path(f"{stem}.{q}").unlink(missing_ok=True)
        for q in ("colvars.dat", "imdgroup.gro", "rotref.0.trr"):
            pathlib.Path(q).unlink(missing_ok=True)
        c = census.census(f"{stem}.tpr")
        extra = [f for f in c["features"] if f not in table["accept"]] + ["+".join(g) for g in table["not_together"] if set(g) <= set(c["features"])]
        json.dump({"name": name, "tpr_sha256": c["sha256"], "features": sorted(c["features"]), "refused": extra}, open(f"{stem}.json", "w"), indent=1)
        good = extra == [name] if rows is ROWS else not extra and name in c["features"]
        wrong += not good
        print(f"{name:48s}{'ok' if good else 'has ' + ', '.join(extra)}", flush=True)
    if rows is not ROWS:
        print(f"{len(wanted) - wrong} of {len(wanted)} inputs that the engine takes only since V79.2")
        return wrong
    left = sorted({*table["refuse"], *map("+".join, table["not_together"])} - set(ROWS))
    print(f"{len(wanted) - wrong} of {len(wanted)} inputs with exactly one unsupported feature. On the list without an input: {', '.join(left) or 'none'}. Never in a .tpr: {len(table['refuse_without_test'])}")
    return wrong + len(left)


def tables(folder):
    """Files for tabulated terms: without them stock's mdrun stops before the engine gets to see the input."""
    folder.mkdir()
    for kind, begin, end in ("b", 0, 3), ("a", 0, 180), ("d", -180, 180):
        x = np.linspace(begin, end, 361)
        np.savetxt(folder / f"table_{kind}0.xvg", np.c_[x, 1e-3 * x ** 2, -2e-3 * x], fmt="%.6f")
    return ["-tableb", *sorted(map(str, folder.iterdir()))]


def run(out, receipt):
    env = {**os.environ, "GMX_MAXBACKUP": "-1", **dict(q.split("=", 1) for q in os.environ.get("ENGINE", "GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0").split())}
    cases, bad = {}, 0
    for tpr in sorted(out.glob("*.tpr")):
        with tempfile.TemporaryDirectory() as d:
            try:
                p = subprocess.run([os.environ.get("GMX", "gmx"), "-quiet", "mdrun", "-s", str(tpr), "-deffnm", "run", "-ntmpi", "1", "-nsteps", "200", "-pin", "off",
                                    *(tables(pathlib.Path(d) / "tables") if tpr.stem.endswith("_table") else [])], cwd=d, env=env, capture_output=True, text=True, timeout=300)
                code, text = p.returncode, p.stderr + p.stdout
            except subprocess.TimeoutExpired:
                code, text = 0, ""
            files = [q.name for q in pathlib.Path(d).iterdir() if q.is_file() and q.suffix != ".log" and q.stat().st_size]
        info = json.load(open(tpr.with_suffix(".json")))
        why = reason(info["name"], text)
        cases[info["name"]] = {"tpr_sha256": info["tpr_sha256"], "exit_code": code, "reason": why, "files_written": len(files)}
        good = code != 0 and why and not files
        bad += not good
        print(f"{info['name']:48s}{'refused' if good else 'WRONG'}  code {code}, {len(files)} files, {cases[info['name']]['reason'][:120]}", flush=True)
    json.dump({"image_sha256": os.environ.get("IMAGE_SHA256", ""), "cases": cases}, open(receipt, "w"), indent=1)
    return bad


def take(out, receipt):
    cases, bad = {}, 0
    for tpr in sorted(out.glob("*.tpr")):
        info, steps = json.load(open(tpr.with_suffix(".json"))), int(census.Census(tpr).ir["nsteps"])
        with tempfile.TemporaryDirectory() as d:
            w = pathlib.Path(d)
            code, _, path, route = start(w, tpr, 600, False)
            log = "".join(f.read_text(errors="replace") for f in (w / "out.00", w / "run.log") if f.exists())
            try:
                e = energies(w / "run.edr")
                facts = {"all_steps": step_of(w / "run.cpt") == steps == int(e.steps[-1]), "energies_finite": bool(np.isfinite(e.value).all())}
            except (Exception, SystemExit) as why:         # a file is missing or can't be read
                facts, log = {"files_readable": False}, f"{log}\n{type(why).__name__}: {why}"
        facts.update(nothing_repeated=repeats(path) == 0, says_so=bool(re.search(SAYS.get(info["name"], ""), log, re.M)))
        cases[info["name"]] = {"tpr_sha256": info["tpr_sha256"], "exit_code": code, "path_end": path, "route": route, "facts": facts}
        good = code == 0 and all(facts.values()) and " flags=0x0 " in path
        bad += not good
        print(f"{info['name']:48s}{'taken' if good else 'WRONG'}  code {code}, not true: {', '.join(k for k, v in facts.items() if not v) or 'nothing'} | {path[:160]}" + ("" if good else f"\n{log[-1500:]}"), flush=True)
    json.dump({"image_sha256": os.environ.get("IMAGE_SHA256", ""), "cases": cases}, open(receipt, "w"), indent=1)
    return bad + (set(cases) != set(TAKEN))


def importer(program, out, accepted):
    """The host part of the engine alone (import_check.cu): every input of this file has to be refused with its code, every other .tpr has to be taken."""
    bad = 0
    for tpr in sorted(out.glob("*.tpr")) + sorted(q for a in accepted for q in ([a] if a.is_file() else a.glob("*.tpr"))):
        name, wanted = tpr.stem, tpr.parent == out
        p = subprocess.run([str(program), str(tpr)], capture_output=True, text=True)
        said = (p.stdout + p.stderr).strip().split("\t")
        good = bool(reason(name, said[-1])) if wanted and said[1:2] == ["refused"] else not wanted and said[1:2] == ["ok"]
        bad += not good
        print(f"{name:48s}{'right' if good else 'WRONG'}  {'code ' + CODES.get(name, FORCE_FIELD) if wanted else 'has to be taken'} | {' '.join(said[1:])[:200] or f'code {p.returncode}'}", flush=True)
    return bad


if __name__ == "__main__":
    if sys.argv[1:2] == ["make"] and len(sys.argv) > 3:
        sys.exit(make(pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve(), sys.argv[4:] or list(ROWS)))
    if sys.argv[1:2] == ["make-taken"] and len(sys.argv) == 4:
        sys.exit(make(pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve(), list(TAKEN), TAKEN))
    if sys.argv[1:2] == ["take"] and len(sys.argv) == 4:
        sys.exit(take(pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]))
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 4:
        sys.exit(run(pathlib.Path(sys.argv[2]).resolve(), sys.argv[3]))
    if sys.argv[1:2] == ["importer"] and len(sys.argv) > 3:
        sys.exit(importer(pathlib.Path(sys.argv[2]).resolve(), pathlib.Path(sys.argv[3]).resolve(), [pathlib.Path(q).resolve() for q in sys.argv[4:]]))
    sys.exit(__doc__)
