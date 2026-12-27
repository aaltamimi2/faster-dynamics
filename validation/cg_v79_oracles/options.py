#!/usr/bin/env python3
"""Nothing may be dropped silently: two small systems, changed in one setting or one line of the topology at a time. The program has to refuse such an input and say why, or to be right.

    GMX=.../gmx python3 -B options.py SYSTEMS OUT [NAME ...]      SYSTEMS: what systems.py wrote (small_box, small_mesh). Writes OUT/opt_NAME/run.tpr and what has to happen
Then: suite.py prepare KIT OUT; O=RUNS bash KIT/run.sh PROGRAM; suite.py judge RUNS KIT. Every input runs 24 steps, all of them judged."""
import re
import shutil
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refused import line, tail  # noqa: E402
from systems import grompp  # noqa: E402

B, M = "small_box", "small_mesh"                                        # reaction field, C-rescale, triangles and rods; mesh, Parrinello-Rahman (semi-isotropic), triangles and sites
NVT, NVE = {"pcoupl": "no"}, {"pcoupl": "no", "tcoupl": "no"}
RIGHT, EITHER = "right", "either"                                       # has to run and be right; or: may be refused, but if it runs, it has to be right. Any other text: is refused, with a
#                                                                         reason that has this pattern
TWO = {"tc-grps": "RING_1 Rest", "tau-t": "1.0 1.0", "ref-t": "300 300"}
PULL = {"pull": "yes", "pull-ngroups": 2, "pull-ncoords": 1, "pull-group1-name": "One", "pull-group2-name": "Two", "pull-coord1-type": "umbrella", "pull-coord1-geometry": "distance",
        "pull-coord1-groups": "1 2", "pull-coord1-k": 200, "pull-coord1-start": "yes"}


def molecules(old, new):
    """Another list of molecules."""
    def edit(top):
        head, last = top.split("[ molecules ]")
        assert old in last, last
        return head + "[ molecules ]" + last.replace(old, new)
    return edit


def swap(old, new):
    def edit(top):
        assert old in top, old
        return top.replace(old, new, 1)
    return edit


def both(*edits):
    def edit(top):
        for e in edits:
            top = e(top)
        return top
    return edit


def split(option, n):
    """The beads in n groups for an option that takes groups; molecules stay whole (the first 35 beads are in molecules)."""
    return {option: " ".join(f"Part{k}" for k in range(n))}


OPTIONS = {
    # ---- time
    "init_step": (M, {"init-step": 1003}, None, RIGHT),
    "tinit": (M, {"tinit": 500.0}, None, RIGHT),
    "late_start": (B, {"init-step": 40000000, "tinit": 100.0}, None, RIGHT),
    "dt_5fs": (M, {"dt": 0.005}, None, RIGHT),
    "dt_30fs": (B, {"dt": 0.03}, None, RIGHT),
    "new_velocities": (M, {"gen-vel": "yes", "gen-temp": 280}, None, RIGHT),
    "continuation": (M, {"continuation": "yes"}, None, RIGHT),
    "simulation_part": (B, {"simulation-part": 4}, None, RIGHT),
    "user_numbers": (B, {"userint1": 4, "userreal1": 1.5}, None, RIGHT),
    # ---- lists: the engine has its own, whatever the input says
    "nstlist_1": (M, {"nstlist": 1}, None, RIGHT),
    "nstlist_100": (B, {"nstlist": 100}, None, RIGHT),
    "own_rlist": (M, {"verlet-buffer-tolerance": -1, "rlist": 1.2}, None, RIGHT),
    "no_buffer": (B, {"verlet-buffer-tolerance": -1, "rlist": 1.1}, None, RIGHT),
    "tight_buffer": (B, {"verlet-buffer-tolerance": 1e-5}, None, RIGHT),
    # ---- temperature
    "periods_automatic": (M, {"nsttcouple": -1, "nstpcouple": -1}, None, RIGHT),
    "periods_3_7": (M, {"nsttcouple": 3, "nstpcouple": 7}, None, RIGHT),
    "periods_1_1": (B, {"nsttcouple": 1, "nstpcouple": 1}, None, RIGHT),
    "one_group_free": (B, {**NVT, **TWO, "tau-t": "-1 1.0"}, None, RIGHT),
    "tau_t_zero": (B, {**NVT, **TWO, "tau-t": "0 1.0"}, None, EITHER),
    "ref_t_zero": (B, {**NVT, **TWO, "ref-t": "0 300"}, None, EITHER),
    "berendsen_two_groups": (M, {**NVT, **TWO, "tcoupl": "berendsen", "ref-t": "310 290", "nsttcouple": 1}, None, "tcoupl"),
    "tiny_tau_t": (B, {**NVT, "tau-t": 0.05, "nsttcouple": 2}, None, RIGHT),
    "eight_groups": (B, {**NVT, **split("tc-grps", 8), "tau-t": "1 0.9 0.8 0.7 0.6 0.5 0.4 0.3", "ref-t": "300 301 302 303 304 305 306 307"}, None, RIGHT),
    "nine_groups": (B, {**NVT, **split("tc-grps", 9), "tau-t": "1 " * 9, "ref-t": "300 " * 9}, None, "group|temperature|coupl"),
    "andersen": (B, {**NVT, "tcoupl": "andersen-massive"}, None, "tcoupl|thermostat|ndersen"),
    "own_ensemble_temperature": (B, {"ensemble-temperature-setting": "constant", "ensemble-temperature": 305}, None, EITHER),
    "nve": (M, NVE, None, RIGHT),
    # ---- pressure
    "no_thermostat": (M, {"tcoupl": "no"}, None, RIGHT),
    "only_z": (M, {"compressibility": "0 2e-4"}, None, RIGHT),
    "only_xy": (M, {"compressibility": "3e-4 0"}, None, RIGHT),
    "crescale_only_z": (B, {"pcoupltype": "semiisotropic", "compressibility": "0 3e-4", "ref-p": "1 1"}, None, RIGHT),
    "stiff_box": (B, {"compressibility": 0}, None, EITHER),
    "negative_pressure": (M, {"ref-p": "-80 -20"}, None, RIGHT),
    "fast_barostat": (B, {"tau-p": 0.4, "nstpcouple": 2}, None, RIGHT),
    "tau_p_below_25_steps": (B, {"tau-p": 0.3, "nstpcouple": 10}, None, RIGHT),
    "crescale_two_temperatures": (B, {**TWO, "ref-t": "300 320"}, None, EITHER),
    "crescale_aniso": (B, {"pcoupltype": "anisotropic", "compressibility": "3e-4 2e-4 1e-4 0 0 0", "ref-p": "1 3 -2 0 0 0"}, None, "aniso|pcoupl|barostat|escale"),
    "mttk": (B, {"pcoupl": "MTTK"}, None, "pcoupl|barostat|MTTK"),
    # ---- centre of mass
    "com_none": (M, {"comm-mode": "none"}, None, RIGHT),
    "com_never": (B, {"nstcomm": 0}, None, RIGHT),
    "com_every_step": (M, {"nstcomm": 1}, None, RIGHT),
    "com_every_3": (B, {"nstcomm": 3}, None, RIGHT),
    "com_of_some": (B, {"comm-grps": "RING_1", "nstcomm": 2}, None, RIGHT),
    "com_four_groups": (B, {**split("comm-grps", 4), "nstcomm": 2}, None, RIGHT),
    "com_five_groups": (B, {**split("comm-grps", 5), "nstcomm": 2}, None, "group|comm|centre|center|COM"),
    "com_angular": (B, {"comm-mode": "angular"}, None, "comm|angular"),
    "com_acceleration": (B, {"comm-mode": "linear-acceleration-correction"}, None, "comm|accel"),
    # ---- pairs
    "rvdw_smaller": (M, {"rvdw": 0.9, "rcoulomb": 1.2}, None, RIGHT),
    "rvdw_larger": (M, {"rvdw": 1.2, "rcoulomb": 1.0}, None, EITHER),
    "rvdw_larger_rf": (B, {"rvdw": 1.2, "rcoulomb": 1.0}, None, EITHER),
    "rvdw_too_small": (B, {"rvdw": 0.7, "rcoulomb": 0.7}, None, "rvdw|cutoff|cut-off"),
    "plain_cutoff": (B, {"coulombtype": "Cut-off"}, None, EITHER),
    "rf_eps_1": (B, {"epsilon-rf": 1}, None, RIGHT),
    "rf_eps_equal": (B, {"epsilon-rf": 15}, None, RIGHT),
    "rf_eps_78": (B, {"epsilon-rf": 78, "epsilon-r": 2.5}, None, RIGHT),
    "eps_r_1": (M, {"epsilon-r": 1}, None, RIGHT),
    "eps_r_infinite": (B, {"epsilon-r": 0}, None, EITHER),
    "coulomb_modifier_none": (B, {"coulomb-modifier": "None"}, None, RIGHT),
    "coulomb_modifier_none_mesh": (M, {"coulomb-modifier": "None"}, None, RIGHT),
    "vdwtype_shift": (B, {"vdwtype": "Shift", "rvdw-switch": 0.9}, None, RIGHT),
    "vdwtype_switch": (B, {"vdwtype": "Switch", "rvdw-switch": 0.9}, None, "witch|vdw"),
    "switch_from_zero": (M, {"vdw-modifier": "Force-switch", "rvdw-switch": 0.0}, None, RIGHT),
    "switch_near_the_end": (B, {"vdw-modifier": "Force-switch", "rvdw-switch": 1.08}, None, RIGHT),
    "vdw_no_shift": (M, {"vdw-modifier": "None"}, None, RIGHT),
    "tail_energy": (B, {"DispCorr": "Ener"}, None, RIGHT),
    "tail_both": (M, {"DispCorr": "EnerPres"}, None, RIGHT),
    "tail_all_energy": (B, {"DispCorr": "AllEner"}, None, "isp"),
    "p3m": (M, {"coulombtype": "P3M-AD"}, None, EITHER),
    "all_waves": (M, {"coulombtype": "Ewald"}, None, RIGHT),
    "rtol_coarse": (M, {"ewald-rtol": 1e-3}, None, RIGHT),
    "rtol_fine": (M, {"ewald-rtol": 1e-8}, None, RIGHT),
    "order_3": (M, {"pme-order": 3}, None, RIGHT),
    "order_12": (M, {"pme-order": 12}, None, RIGHT),
    "own_mesh": (M, {"fourier-nx": 18, "fourier-ny": 25, "fourier-nz": 32}, None, RIGHT),
    "coarse_mesh": (M, {"fourierspacing": 0.4}, None, RIGHT),
    "slab_correction": (M, {"ewald-geometry": "3dc"}, None, "geometry|3dc|wald|slab"),
    "surface_epsilon": (M, {"epsilon-surface": 1.0}, None, "urface|wald|epsilon"),
    "steps_of_two_sizes": (M, {"mts": "yes", "mts-level2-factor": 2, "nstcalcenergy": 2, "nstenergy": 2, "nstfout": 2, "nstxout": 2, "nstvout": 2, "nstlog": 2}, None, "mts|ultiple|MTS"),
    # ---- box
    "no_box": (B, {**NVT, "pbc": "no", "comm-mode": "none", "coulombtype": "Cut-off", "nstlist": 10}, None, "pbc|periodic"),
    "periodic_in_xy": (B, {**NVT, "pbc": "xy", "nwall": 0}, None, "pbc|periodic"),
    "periodic_molecules": (B, {"periodic-molecules": "yes"}, None, EITHER),
    # ---- constraints, frozen beads
    "lincs_order_2": (B, {"lincs-order": 2}, None, EITHER),
    "lincs_12_4": (M, {"lincs-order": 12, "lincs-iter": 4}, None, RIGHT),
    "lincs_iter_8": (B, {"lincs-iter": 8}, None, EITHER),
    "lincs_warnangle": (B, {"lincs-warnangle": 60}, None, RIGHT),
    "morse_for_all": (M, {"morse": "yes"}, None, "orse|interaction"),
    "frozen_along_z": (B, {**NVT, "freezegrps": "RING_1", "freezedim": "N N Y", "comm-mode": "none"}, None, RIGHT),
    "frozen_with_com": (B, {**NVT, "freezegrps": "BEAD_1", "freezedim": "Y Y Y"}, None, RIGHT),
    "two_frozen_groups": (B, {**NVT, "freezegrps": "RING_1 BEAD_1", "freezedim": "Y N N Y Y Y", "comm-mode": "none"}, None, RIGHT),
    "heavy_light_beads": (B, {"mass-repartition-factor": 2}, None, EITHER),
    # ---- forces from elsewhere: a program that doesn't know them must not leave them out
    "colvars": (B, {"colvars-active": "true", "colvars-configfile": "colvars.dat"}, None, "olvars|module|MDModule"),
    "density_guided": (B, {"density-guided-simulation-active": "true", "density-guided-simulation-group": "RING_1", "density-guided-simulation-reference-density-filename": "ref.mrc"}, None,
                       "ensity|module|MDModule"),
    "rotation": (B, {"rotation": "yes", "rot-ngroups": 1, "rot-group0": "RING_1", "rot-type0": "iso", "rot-vec0": "0 0 1", "rot-pivot0": "1 1 1", "rot-rate0": 1.0, "rot-k0": 200}, None, "otation"),
    "swap_ions": (M, {"swapcoords": "Z", "swap-frequency": 10, "split-group0": "SITES_1", "split-group1": "RING_1", "solvent-group": "BEAD_1", "coupl-steps": 10, "iontypes": 1, "iontype0-name": "ION_1",
                      "iontype0-in-A": -1, "iontype0-in-B": -1, "cyl0-r": 1.0, "cyl0-up": 0.8, "cyl0-down": 0.8, "cyl1-r": 1.0, "cyl1-up": 0.8, "cyl1-down": 0.8, "threshold": 1}, None, "wap"),
    "interactive": (B, {"IMD-group": "RING_1"}, None, EITHER),
    "pull_external": (B, {**PULL, "pull-coord1-type": "external-potential", "pull-coord1-potential-provider": "someone"}, None, "xternal|pull"),
    "awh": (B, {**PULL, "pull-coord1-type": "external-potential", "pull-coord1-potential-provider": "awh", "awh": "yes", "awh-potential": "convolved", "awh-nbias": 1, "awh1-ndim": 1, "awh1-dim1-coord-index": 1,
                "awh1-dim1-start": 0.3, "awh1-dim1-end": 1.1, "awh1-dim1-force-constant": 1000, "awh1-dim1-diffusion": 1e-4, "awh1-error-init": 5, "nstcalcenergy": 10, "nstenergy": 10}, None, "(?i)awh|xternal"),
    "pull_flat": (B, {**PULL, "pull-coord1-type": "flat-bottom", "pull-coord1-start": "no", "pull-coord1-init": 0.2}, None, RIGHT),
    "pull_transformation": (B, {**PULL, "pull-ncoords": 2, "pull-coord2-type": "umbrella", "pull-coord2-geometry": "transformation", "pull-coord2-expression": "x1*x1", "pull-coord2-k": 100,
                                "pull-coord2-init": 0.5}, None, EITHER),
    # ---- topology: lists of molecules
    "no_copies": (B, {}, tail("ROD_1 0"), RIGHT),
    "listed_twice": (B, {}, molecules("BEAD_1 83", "BEAD_1 40\nBEAD_1 43"), RIGHT),
    "gen_pairs": (B, {}, both(swap("[ defaults ]\n1 2 no", "[ defaults ]\n1 2 yes"), line("pairs", 1, 4, 1, molecule="ROD_1"), line("pairs", 1, 5, 1, molecule="ROD_1")), RIGHT),
    "bead_without_lj": (B, {}, swap("T1 54 0.0 A 0.42 2.35", "T1 54 0.0 A 0.0 0.0"), RIGHT),
    # ---- topology: one more line in a molecule
    "bond_5": (B, {}, line("bonds", 1, 4, 5, molecule="ROD_1"), RIGHT),
    "bond_10_tight": (B, {}, line("bonds", 1, 4, 10, 0.1, 0.2, 0.3, 800.0, molecule="ROD_1"), RIGHT),
    "bond_twice": (B, {}, line("bonds", 1, 4, 6, 0.9, 300.0, molecule="ROD_1"), RIGHT),
    "bond_b_state": (B, {}, line("bonds", 1, 4, 6, 0.9, 300.0, 0.5, 900.0, molecule="ROD_1"), EITHER),
    "bead_b_state": (B, {}, swap("1 T0 1 ION_1 B1 1 1 72", "1 T0 1 ION_1 B1 1 1 72 T3 0 72"), EITHER),
    "bond_table": (B, {}, line("bonds", 1, 4, 8, 0, 100.0, molecule="ROD_1"), "able|nteraction"),
    "bond_table_9": (B, {}, line("bonds", 1, 4, 9, 0, 100.0, molecule="ROD_1"), "able|nteraction"),
    "angle_table": (B, {}, line("angles", 1, 2, 4, 8, 0, 100.0, molecule="ROD_1"), "able|nteraction"),
    "angle_linear": (B, {}, line("angles", 1, 2, 4, 9, 0.5, 100.0, molecule="ROD_1"), "inear|nteraction"),
    "torsion_table": (B, {}, line("dihedrals", 1, 2, 3, 5, 8, 0, 10.0, molecule="ROD_1"), "able|nteraction"),
    "pairs_nb": (B, {}, line("pairs_nb", 1, 4, 1, 0.3, -0.3, 0.45, 2.0, molecule="ROD_1"), "airs|nteraction|14"),
    "pair_2": (B, {}, line("pairs", 1, 4, 2, 0.5, 0.3, -0.3, 0.45, 2.0, molecule="ROD_1"), RIGHT),
    "angle_restraint_z": (B, {}, line("angle_restraints_z", 1, 4, 1, 60.0, 50.0, 1, molecule="ROD_1"), "estraint|nteraction"),
    "polarization": (B, {}, line("polarization", 1, 4, 1, 0.001, molecule="ROD_1"), "olari|nteraction"),
    "torsion_restraint_flat": (B, {}, line("dihedral_restraints", 1, 2, 3, 4, 1, 100.0, 20.0, 60.0, molecule="ROD_1"), RIGHT),
    "torsion_multiple": (B, {}, both(line("dihedrals", 1, 2, 3, 4, 9, 30.0, 3.0, 1, molecule="ROD_1"), line("dihedrals", 1, 2, 3, 4, 9, 60.0, -2.0, 6, molecule="ROD_1")), RIGHT),
    "restraint_one_axis": (B, {}, line("position_restraints", 1, 1, 0, 0, 900.0, molecule="ROD_1"), RIGHT),
    "restraint_on_a_site": (B, {}, line("position_restraints", 5, 1, 500.0, 500.0, 500.0, molecule="RING_1"), EITHER),
    "restraint_and_frozen": (B, {**NVT, "freezegrps": "RING_1", "freezedim": "Y Y N", "comm-mode": "none"}, line("position_restraints", 2, 1, 500.0, 500.0, 500.0, molecule="RING_1"), RIGHT),
    "constraint_and_spring": (B, {}, line("bonds", 1, 2, 6, 0.35, 2000.0, molecule="ROD_1"), RIGHT),
}
RUN_FILES = {**dict.fromkeys(("bond_table", "bond_table_9"), "t_b0.xvg"), "angle_table": "t_a0.xvg", "torsion_table": "t_d0.xvg", "density_guided": "ref.mrc"}   # without them mdrun itself stops before the engine is asked


def file_for_mdrun(name):
    """A table of a spring, of an angle or of a torsion (x, V, -dV/dx), or an even density in a box of 5 nm."""
    if name == "ref.mrc":
        n, h = 10, bytearray(1024)
        struct.pack_into("<10i", h, 0, n, n, n, 2, 0, 0, 0, n, n, n)
        struct.pack_into("<6f3i3f2i", h, 40, 50.0, 50.0, 50.0, 90.0, 90.0, 90.0, 1, 2, 3, 0.0, 1.0, 0.1, 1, 0)
        h[208:216] = b"MAP DD\0\0"
        return bytes(h) + struct.pack(f"<{n ** 3}f", *[0.1] * n ** 3)
    first, last, step, at, k = {"t_b0.xvg": (0, 4000, 0.0005, 0.4, 1.0), "t_a0.xvg": (0, 720, 0.25, 120.0, 1e-3), "t_d0.xvg": (-720, 720, 0.25, 0.0, 1e-4)}[name]
    return "".join(f"{i * step:.4f} {0.5 * k * (i * step - at) ** 2:.8e} {-k * (i * step - at):.8e}\n" for i in range(first, last + 1)).encode()


EXTRA = {"colvars": ("colvars.dat", "colvar {\n  name d\n  distance {\n    group1 { atomNumbers 1 }\n    group2 { atomNumbers 20 }\n  }\n}\nharmonic {\n  colvars d\n  centers 1.0\n  forceConstant 100\n}\n")}


def write(source, out, names=(), say=print):
    """Returns what grompp itself didn't take."""
    lost = []
    for name in names or OPTIONS:
        base, mdp, edit, expect = OPTIONS[name]
        s, d = Path(source) / base, Path(out) / f"opt_{name}"
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        for k in ("conf.gro", "ref.gro"):
            shutil.copyfile(s / k, d / k)
        top, n = (s / "topol.top").read_text(), int((s / "conf.gro").read_text().split("\n")[1])
        (d / "topol.top").write_text(edit(top) if edit else top)
        index = (s / "index.ndx").read_text()
        at = {k.split("]")[0].strip(): [int(w) for w in k.split("]")[1].split()] for k in index.split("[")[1:]}
        groups = {"Rest": sorted(set(range(1, n + 1)) - set(at["RING_1"])), "One": at["RING_1"][:4], "Two": at["RING_1"][5:9]}
        for k in (4, 5, 8, 9):                                         # the molecules in front, up to the ions, stay in one group
            first = max(at["RING_1"][-1], *(at[q][-1] for q in ("ROD_1", "SITES_1") if q in at))
            if f"Part{k - 1}" in " ".join(map(str, mdp.values())) and f"Part{k}" not in " ".join(map(str, mdp.values())):
                cut = [first + round((n - first) * j / (k - 1)) for j in range(k)]
                groups |= {"Part0": range(1, first + 1), **{f"Part{j + 1}": range(cut[j] + 1, cut[j + 1] + 1) for j in range(k - 1)}}
        (d / "index.ndx").write_text(index.rstrip() + "\n" + "".join(f"[ {k} ]\n" + "\n".join(map(str, v)) + "\n" for k, v in groups.items()))
        have = dict(w.split(" = ", 1) for w in (s / "grompp.mdp").read_text().strip().split("\n"))
        (d / "grompp.mdp").write_text("".join(f"{k} = {v}\n" for k, v in {**have, "nsteps": 24, **mdp}.items()))
        if name in EXTRA:
            (d / EXTRA[name][0]).write_text(EXTRA[name][1])
        try:
            grompp(d, d / "run.tpr", False, 20)
        except SystemExit as err:
            text = str(err)
            shutil.rmtree(d)
            lost.append(f"{name}: {' '.join(re.sub(r'-{5,}', '', text[text.rfind('ERROR') if 'ERROR' in text else -500:]).split())[:260]}")
            say(f"{name}: grompp refuses it: {lost[-1].split(': ', 1)[1]}", flush=True)
            continue
        (d / "expect").write_text(expect + "\n")
        if name in RUN_FILES:
            (d / "files").mkdir()
            (d / "files" / RUN_FILES[name]).write_bytes(file_for_mdrun(RUN_FILES[name]))
        say(f"{name}: written", flush=True)
    return lost


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    write(sys.argv[1], sys.argv[2], sys.argv[3:])
