"""Systems, stages and limits of the drift and parity kit for AA-v3, and the one function that turns a start file into the input of a stage.

  kit.py list                                    table of the runs with their lengths and the card time to expect
  kit.py input SYSTEM STAGE STATE|- OUT.tpr      input of a stage; STATE: a .trr whose last frame has positions, velocities and box (- : the state of the start file)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import gmxfiles, tpr

AA = Path(__file__).resolve().parents[2]
INPUTS = AA / ".work/aa_v3/opus/inputs"

# eq: ns at constant pressure in front of the other stages (0: the start file is in equilibrium already); nvt, npt: ns; npme: PME every N steps
# us: microseconds per step to expect on an RTX 4080 (measured at 17:22 on 2026-12-24 or scaled from that); ref: what the averages are compared with
SYSTEMS = {
    "dhfr":    dict(atoms=23716, eq=1.0, nvt=1.0, npt=5.0, npme=2, us=82, ref="stock", what="protein, TIP3P, 11 Na+; AMBER99SB-ILDN; two temperature groups"),
    "dhfr4":   dict(atoms=31152, eq=1.0, nvt=1.0, npt=3.0, npme=2, us=100, ref="stock", what="the same protein in TIP4P-Ew (four sites)"),
    "opc":     dict(atoms=28000, eq=0.3, nvt=1.0, npt=3.0, npme=2, us=85, ref="literature", what="7,000 OPC waters (four sites), tail correction, 298.15 K"),
    "tip4pew": dict(atoms=28000, eq=0.3, nvt=1.0, npt=3.0, npme=1, us=90, ref="literature", what="7,000 TIP4P-Ew waters (four sites), tail correction, 298.15 K"),
    "crambin": dict(atoms=19605, eq=0.3, nvt=1.0, npt=5.0, npme=1, us=80, ref="stock", what="protein, TIP3P; CHARMM with CMAP; HECBioSim"),
    "gbp":     dict(atoms=69866, eq=0.3, nvt=1.0, npt=3.0, npme=1, us=242, ref="stock", what="protein, TIP3P, 1 Cl-; CHARMM with CMAP; HECBioSim"),
    "ddao":    dict(atoms=21089, eq=0.0, nvt=5.0, npt=10.0, npme=2, us=71, ref="stock", what="undecanoic acid, TIP3P; CHARMM; 2 fs"),
    "ddao4":   dict(atoms=21089, eq=0.0, nvt=5.0, npt=10.0, npme=2, us=79, ref="stock", what="the same with 4 fs, hydrogens x 3, LINCS 6/2"),
    "popc":    dict(atoms=53472, eq=0.0, nvt=1.0, npt=22.0, npme=2, us=190, ref="public", what="200 POPC, TIP3P, 0.1 M NaCl; CHARMM36; semi-isotropic pressure"),
    "dhfr_dd": dict(atoms=16822, eq=1.0, nvt=1.0, npt=3.0, npme=2, us=68, ref="stock", what="the protein of dhfr in a rhombic dodecahedron, same distance between images"),
}
STAGES = ("eq", "nve", "nvt", "probe", "npt")
if os.environ.get("KIT_REHEARSAL") == "tilted":                           # three small tilted boxes: TIP4P water with a dodecahedron, CMAP with an octahedron, position restraints and semi-isotropic pressure with a hexagonal prism
    q = AA / ".work/aa_v3/lyra/inputs/tilted"; SYSTEMS = {n: dict(SYSTEMS[like], atoms=k, base=q / f"{n}.tpr", what="rehearsal", set={"nsttcouple": 10, "nstpcouple": 10, "nstcomm": 20}) for n, like, k in (("dodecahedron", "dhfr4", 5056), ("octahedron", "crambin", 4296), ("prism", "dhfr4", 4660))}
elif os.environ.get("KIT_REHEARSAL"):                                       # two boxes of 3 nm for a rehearsal on the CPU: a peptide in four-site water, semi-isotropic, and one with CMAP, isotropic
    q = AA / ".work/aa_v3/shared/reference"; SYSTEMS = {"mini4": dict(SYSTEMS["dhfr4"], atoms=3542, base=q / "a99/npt_semi.tpr", what="rehearsal", set={"nsttcouple": 10, "nstpcouple": 10, "nstcomm": 20}), "mini3": dict(SYSTEMS["crambin"], atoms=2620, base=q / "c27/npt_iso.tpr", what="rehearsal", set={"nsttcouple": 10, "nstpcouple": 10, "nstcomm": 20})}
NVE_PS, PROBE_PS = 500.0, 100.0
NO, V_RESCALE, C_RESCALE = 0, 6, 5                                        # numbers of the coupling types in a run input file


def length(system, stage):
    """ps; 0: the system doesn't have this stage"""
    q = SYSTEMS[system]
    return {"eq": 1000 * q["eq"], "nve": NVE_PS, "nvt": 1000 * q["nvt"], "npt": 1000 * q["npt"], "probe": 0.0 if system.startswith("ddao") else PROBE_PS}[stage]


def changes(system, stage, dt, steps=None):
    """Settings that a stage changes in the start file. Everything else stays as it is."""
    n = int(round(length(system, stage) / dt)) if steps is None else steps
    per = lambda ps: max(1, int(round(ps / dt)))                           # steps between two records that are ps apart
    c = {"nsteps": n, "init-step": 0, "tinit": 0.0, "nstxout-compressed": 0}
    c["ld-seed"] = 7000 + 100 * list(SYSTEMS).index(system) + STAGES.index(stage)      # a seed of its own for every run
    # energies every 0.2 ps (long runs: 0.4 or 1 ps; ddao keeps 0.2, that is every step of its barostat), x, v and f 10 times per run, at steps that also have energies
    e = 10 if steps is not None else per(0.2 if stage != "npt" or system.startswith("ddao") else 1.0 if system == "popc" else 0.4); f = n if stage == "eq" else max(e, n // 10 // e * e)
    c |= {"nstlog": max(e, n // 10 // e * e), "nstenergy": e, "nstcalcenergy": e, "nstxout": f, "nstvout": f, "nstfout": f, "continuation": stage != "eq"} | SYSTEMS[system].get("set", {})
    if stage == "nve":  c |= {"tcoupl": NO, "nsttcouple": -1, "pcoupl": NO, "nstpcouple": -1}
    if stage == "nvt":  c |= {"pcoupl": NO, "nstpcouple": -1}
    if stage in ("nve", "nvt") and dt < 0.003: c |= {"lincs-iter": 2}      # one iteration heats the solute by about 0.5 kJ/mol/ns per constraint (KIRA, 2026-12-24), in stock as well
    x = {("popc", "npt"): 100.0, ("ddao", "nve"): 2.0, ("ddao4", "nve"): 2.0}.get((system, stage))              # ps between frames for the shape of the bilayer and for g(O-O)
    if x: c |= {"nstxout-compressed": per(x) if steps is None else 10}
    if stage == "probe": c |= {"nstenergy": 10, "nstcalcenergy": 10, "nsttcouple": 10, "nstpcouple": 10}
    return c


def base(system):
    return SYSTEMS[system].get("base", INPUTS / system / "base.tpr")


def make_input(system, stage, state, out, steps=None, seed=0):
    """state: None or a .trr; seed: added to the stage's own seed. Returns the topology of the written file."""
    t = tpr.read(base(system)); c = changes(system, stage, t.ir.dt, steps); c["ld-seed"] += seed; x = v = box = None
    if stage == "eq" or t.ir.continuation or state is not None: pass
    else: raise SystemExit(f"{system} {stage}: the start file isn't in equilibrium, run its eq stage first")
    if state is not None:
        q = gmxfiles.last_state(state); x, v, box = q["x"], q["v"], q["cell"]
        if len(x) != t.natoms: raise SystemExit(f"{state} has {len(x)} atoms, the start file {t.natoms}")
    if stage in ("nve", "nvt"): c = {k: w for k, w in c.items() if not (k == "nsttcouple" and w == t.ir.nsttcouple)}
    tpr.edit(base(system), out, c, x=x, v=v, box=box); return all_atoms(Path(out))


def all_atoms(path):
    """The start files of ddao limit the compressed output to the solute; the water structure needs all atoms. Sets everybody's group number to 0"""
    t = tpr.read(path); g = t.group["xtc"]
    if not g.any(): return t
    d = path.read_bytes(); old = len(g).to_bytes(4, "big") + g.astype("u1").tobytes()
    if d.count(old) != 1: raise SystemExit(f"{path}: the group of the compressed output isn't where it should be")
    path.write_bytes(d.replace(old, old[:4] + bytes(len(g)))); t = tpr.read(path)
    if t.group["xtc"].any(): raise SystemExit(f"{path}: the group of the compressed output didn't change")
    return t


def table():
    tot = 0; print(f"{'system':8s} {'atoms':>6s} " + " ".join(f"{s:>7s}" for s in STAGES) + "   minutes on the card   (ns per stage)")
    for s, q in SYSTEMS.items():
        dt = 0.004 if s == "ddao4" else 0.002; m = sum(length(s, k) for k in STAGES) / dt * q["us"] / 6e7; tot += m
        print(f"{s:8s} {q['atoms']:6d} " + " ".join(f"{length(s, k) / 1000:7.2f}" for k in STAGES) + f"   {m:6.1f}   {q['what']}")
    print(f"together {tot:.0f} minutes; without npt {sum((sum(length(s, k) for k in STAGES[:4])) / (0.004 if s == 'ddao4' else 0.002) * q['us'] / 6e7 for s, q in SYSTEMS.items()):.0f} minutes")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["list"]: table()
    elif a[:1] == ["input"] and len(a) == 5: print(tpr.summary(make_input(a[1], a[2], None if a[3] == "-" else a[3], a[4])))
    else: raise SystemExit(__doc__)
