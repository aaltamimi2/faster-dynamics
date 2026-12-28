#!/usr/bin/env python3
"""Runs with PLUMED: makes the cases, runs them on the engine, and scores them for the release gate.

    plumed_kit.py list
    plumed_kit.py make STATES OUT [CASE ...]           run inputs, scripts and index files; STATES/BOX/{box.json,start.top,run.g96 or em.g96} from archetypes.py and equilibrate.sh
    plumed_kit.py run OUT [CASE ...]                   the engine's runs with all stops and restarts (GMX5X_* settings are passed on)
    plumed_kit.py check OUT [CASE ...] [--json CARD.json]
    plumed_kit.py selftest STATES OUT [CASE ...]               the whole kit without an engine and without dynamics, with planted errors; 3 min on two cores

The judge doesn't repeat the dynamics, so chaos plays no part. It takes the frames of the engine's own run and computes them again:

    forces, virial      unmodified GROMACS without PLUMED and with a finer mesh (mdrun -rerun; virials of five frames from runs of zero steps, because a rerun doesn't write them), plus the forces and the
                        3 x 3 virial that PLUMED itself (plumed driver, double precision) gives for these frames.
                        For a bias on virtual sites: unmodified GROMACS with and without PLUMED.
    COLVAR, HILLS       plumed driver with the same script. It knows no card and calculates networks with LibTorch, so the ways that are new in V79.1 are judged by the old ones. Frames come at every step at which PLUMED prints or adds a hill, so the driver rebuilds the whole history of the bias.
                        NL_STRIDE has to be a multiple of the steps between frames: the driver can renew a neighbour list only at a frame, and an older list gives other contacts.

Numbers: colvar, bias, hills    largest deviation of a column, relative to its largest value, beyond the digits that were printed
         lost_lines, lost_hills  steps that are missing or there twice (the step of a restart is printed twice, as by stock)
         bias_force              1 - projection of (engine - stock without PLUMED) on PLUMED's forces: 0 if the bias is there once, on the right beads, in the right direction, at the right step
         relF                    rms deviation of all forces, relative to the rms force; pairs right at the cutoff are left out (at_cutoff)
         virial                  largest deviation of the nine elements, relative to the largest element of the bias virial
         pressure                pressure against 2 / 3V (kinetic energy - virial), in bar
         exit_code               0 if the launcher ends with 99 after SIGTERM and the same command then finishes the run, and if a run that PLUMED stops ends with 0, as a finished one
         overrun                 steps that a run still made after PLUMED's stop flag
         card_faults             how often, in all starts, the universal loop repeated steps after a flag that then didn't come again: a short fault of the card, or a race between our own kernels. Also those that the engine doesn't count, see uncounted()
         on_card                 starts in which PLUMED left something else to the card than ON_CARD says. All other numbers would be right, too, if everything had stayed in PLUMED
         network                 starts in which PLUMED calculated a PYTORCH_MODEL in another way than the case is for: by itself, after a comparison with LibTorch (PLUMED.OUT says so), or in LibTorch as V79.0 did

Every case in which PLUMED leaves something to the card is there twice. NAME.cpu runs as V79.0 did, with GMX5X_PLUMED_CARD=0 GMX5X_PLUMED_MODEL=0. Each run is judged by itself: their forces are rounded in
different ways, so after some hundred steps they have nothing in common.

Environment: GMX (engine and stock are the same program), LAUNCHER = command of the release (".../gmx5x_hpc_run.sh" or "apptainer run --nv IMAGE.sif", for stop_and_resume), PLUMED (default plumed), PLUMED_KERNEL,
             ENGINE = settings that switch the engine on (default GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0)."""
import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from archetypes import settings  # noqa: E402

KT = 300 * 0.0083144626
BAR = 16.605391                                     # kJ/mol/nm^3 in bar
CUTOFF = 1.1                                        # nm, in all boxes of archetypes.py
LIMITS = {"colvar": 1e-5, "bias": 1e-5, "hills": 1e-5, "lost_lines": 0, "lost_hills": 0, "bias_force": 5e-3, "relF": 2e-5, "virial": 1e-2, "pressure": 0.1, "exit_code": 0, "overrun": 1, "card_faults": 0, "on_card": 0, "network": 0}

# ---------------------------------------------------------------------------------------------------------------- scripts
# PLUMED stops when a variable leaves its grid, so the grids hold every value that can occur: half the box (7.3 nm), 4,835 contacts (all space around the chain filled with
# the slab), and 3.93 for the model (the sum of its last weights).
FILM = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
SLAB: GROUP NDX_FILE=groups.ndx NDX_GROUP=SLAB
CHAIN: GROUP NDX_FILE=groups.ndx NDX_GROUP=CHAIN
SURF: GROUP NDX_FILE=groups.ndx NDX_GROUP=SURF
HEADS: GROUP NDX_FILE=groups.ndx NDX_GROUP=HEADS
TAILS: GROUP NDX_FILE=groups.ndx NDX_GROUP=TAILS
SOLV: GROUP NDX_FILE=groups.ndx NDX_GROUP=SOLV
WHOLEMOLECULES ENTITY0=SLAB ENTITY1=CHAIN
c_slab: COM ATOMS=SLAB
c_chain: COM ATOMS=CHAIN
rg: GYRATION TYPE=RADIUS ATOMS=CHAIN
d: DISTANCE ATOMS=c_slab,c_chain COMPONENTS
dz: COMBINE ARG=d.z PERIODIC=NO
"""
PAIR = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
WHOLEMOLECULES ENTITY0={0} ENTITY1={1}
c1: COM ATOMS={0}
c2: COM ATOMS={1}
d: DISTANCE ATOMS=c1,c2 COMPONENTS
"""

METAD_2D = FILM + """asph: GYRATION TYPE=ASPHERICITY ATOMS=CHAIN
acyl: GYRATION TYPE=ACYLINDRICITY ATOMS=CHAIN
wall: UPPER_WALLS ARG=rg AT=1.2 KAPPA=100.0 EXP=2
ree: DISTANCE ATOMS={first},{last} NOPBC
contacts: COORDINATION GROUPA=CHAIN GROUPB=SLAB R_0=0.9 NN=6 MM=12 NLIST NL_CUTOFF=2.5 NL_STRIDE=100
nc: MATHEVAL ARG=contacts FUNC=x/1000 PERIODIC=NO
TT: COORDINATION GROUPA=TAILS GROUPB=TAILS R_0=0.55 NN=6 MM=12 NLIST NL_CUTOFF=0.80 NL_STRIDE=500
TW: COORDINATION GROUPA=TAILS GROUPB=SOLV R_0=0.55 NN=6 MM=12 NLIST NL_CUTOFF=0.80 NL_STRIDE=500
HW: COORDINATION GROUPA=HEADS GROUPB=SOLV R_0=0.55 NN=6 MM=12 NLIST NL_CUTOFF=0.80 NL_STRIDE=500
demix: COMBINE ARG=TT,TW COEFFICIENTS=1.0,-1.0 PERIODIC=NO
metad: METAD ...
    ARG=dz,nc
    PACE=100
    HEIGHT=5
    SIGMA=0.3,0.05
    GRID_MIN=-8,-0.5
    GRID_MAX=8,6
    GRID_BIN=320,390
    CALC_RCT
    FILE=HILLS
...
PRINT STRIDE=50 FILE=COLVAR ARG=* FMT=%12.6f
DUMPMASSCHARGE FILE=mcfile
ENDPLUMED
nothing below this line may be read
"""
WALKERS = FILM + """metad: METAD ARG=dz PACE=100 HEIGHT=3 BIASFACTOR=70 TEMP=300 SIGMA=0.1 GRID_MIN=-8 GRID_MAX=8 GRID_BIN=1600 WALKERS_N=2 WALKERS_ID={walker} WALKERS_DIR=../walkers WALKERS_RSTRIDE=200
low: LOWER_WALLS ARG=dz AT=1.0 KAPPA=500
PRINT STRIDE=50 FILE=COLVAR ARG=dz,metad.bias,low.bias FMT=%.9g
"""
ML_CV = FILM + """contacts: COORDINATION GROUPA=CHAIN GROUPB=SLAB R_0=0.9 NN=6 MM=12 NLIST NL_CUTOFF=2.5 NL_STRIDE=100
nc: CUSTOM ARG=contacts FUNC=x/1000 PERIODIC=NO
ml: PYTORCH_MODEL FILE=model.ptc ARG=dz,nc,rg
metad: METAD ARG=ml.node-0 PACE=100 HEIGHT=3 BIASFACTOR=200 TEMP=300 SIGMA=0.05 GRID_MIN=-4 GRID_MAX=4 GRID_BIN=1600 FILE=HILLS
high: UPPER_WALLS ARG=rg AT=1.2 KAPPA=100 EXP=2
low: LOWER_WALLS ARG=ml.node-0 AT=2.0 KAPPA=50
PRINT STRIDE=50 FILE=COLVAR ARG=* FMT=%.9g
"""
OPES = FILM + """opes: OPES_METAD ARG=dz PACE=100 BARRIER=40 TEMP=300 SIGMA=0.1 FILE=HILLS STATE_WFILE=STATE STATE_WSTRIDE=1000
high: UPPER_WALLS ARG=dz AT=3.0 KAPPA=500
PRINT STRIDE=50 FILE=COLVAR ARG=* FMT=%.9g
"""
NPT = PAIR + """r: DISTANCE ATOMS=c1,c2
pull: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 SLOPE=300,-200,500
press: RESTRAINT ARG=r AT=0 SLOPE=600
PRINT STRIDE={every} FILE=COLVAR ARG=* FMT=%.9g
"""
VOLUME = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
v: VOLUME
squeeze: RESTRAINT ARG=v AT=0 SLOPE=0.3
PRINT STRIDE={every} FILE=COLVAR ARG=* FMT=%.9g
"""
ENERGY = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
e: ENERGY
scale: RESTRAINT ARG=e AT=0 SLOPE=0.02
PRINT STRIDE={every} FILE=COLVAR ARG=* FMT=%.12g
"""
RESUME = FILM + """metad: METAD ARG=dz PACE=500 HEIGHT=3 BIASFACTOR=70 TEMP=300 SIGMA=0.1 GRID_MIN=-8 GRID_MAX=8 GRID_BIN=1600 FILE=HILLS
high: UPPER_WALLS ARG=rg AT=1.2 KAPPA=100 EXP=2
PRINT STRIDE=500 FILE=COLVAR ARG=dz,rg,metad.bias,high.bias FMT=%.9g
"""
SPARSE = """RESTART
UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
SLAB: GROUP NDX_FILE=groups.ndx NDX_GROUP=SLAB
CHAIN: GROUP NDX_FILE=groups.ndx NDX_GROUP=CHAIN
HEADS: GROUP NDX_FILE=groups.ndx NDX_GROUP=HEADS
WHOLEMOLECULES ENTITY0=CHAIN
rg: GYRATION ATOMS=CHAIN
end: DISTANCE ATOMS={first},{last}
z: ZDISTANCES GROUPA={first} GROUPB=HEADS MIN={{BETA=10}}
slow: RESTRAINT ARG=end AT=0 SLOPE=50 STRIDE=10
PRINT STRIDE=5 FILE=COLVAR ARG=rg,end,z.min,slow.bias FMT=%.9g
"""
SITES = """UNITS LENGTH=nm ENERGY=kj/mol TIME=ps
d: DISTANCE ATOMS={site_a},{site_b} COMPONENTS
pull: RESTRAINT ARG=d.x,d.y,d.z AT=0,0,0 SLOPE=60,-40,80
PRINT STRIDE={every} FILE=COLVAR ARG=* FMT=%.9g
"""
STOP = PAIR + """now: TIME
COMMITTOR ARG=now STRIDE=50 BASIN_LL1=29.99 BASIN_UL1=1e6 FILE=basin
PRINT STRIDE=50 FILE=COLVAR ARG=d.x,d.y,d.z FMT=%.9g
"""

NEVER = {"nstxout-compressed": 0, "nstlog": 1000}
ISO = {"pcoupl": "Berendsen", "tau-p": 4}
# The judge's mesh for the charges. With that of the run input, stock's own error (6e-4 of the forces) would count as one of the engine, which sums them more accurately.
FINE = {"fourierspacing": 0.08, "pme-order": 8}
PR = {"pcoupl": "Parrinello-Rahman", "tau-p": 12}
# box, script, settings, steps between frames, runs: (walker, last step), checks
# energy_cv needs a box without rigid bonds: constraint forces answer to the scaled forces, so there the virial is not simply 1.02 times the old one.
CASES = {
    "metad_2d":         ("FILM_1", METAD_2D, {}, 50, [(0, 2000)], "colvar bias hills lost_lines lost_hills bias_force relF virial pressure"),
    "wt_metad_walkers": ("FILM_1", WALKERS, {}, 50, [(0, 1000), (1, 1000), (0, 2000)], "colvar bias hills lost_lines lost_hills bias_force relF"),
    "ml_cv_walls":      ("FILM_1", ML_CV, {}, 50, [(0, 1000)], "colvar bias hills lost_lines lost_hills bias_force relF virial network"),
    "opes":             ("FILM_1", OPES, {}, 50, [(0, 2000)], "colvar bias hills lost_lines lost_hills bias_force relF"),
    "npt_bias_virial":  ("POLY_1", NPT, ISO, 20, [(0, 500)], "colvar bias bias_force relF virial pressure"),
    "npt_tilted":       ("GEL_1", NPT, PR, 20, [(0, 500)], "colvar bias bias_force relF virial pressure"),
    "volume_bias":      ("POLY_1", VOLUME, {}, 20, [(0, 500)], "colvar bias relF virial pressure"),
    "energy_cv":        ("POLY_1", ENERGY, {}, 20, [(0, 500)], "colvar bias bias_force relF virial pressure"),
    "sparse_steps":     ("FILM_1", SPARSE, {}, 5, [(0, 200)], "colvar bias bias_force relF lost_lines"),
    "bias_on_sites":    ("RING_1", SITES, {}, 20, [(0, 500)], "colvar bias bias_force relF"),
    "stop_and_resume":  ("FILM_1", RESUME, {}, 500, [(0, "stop"), (0, 50000)], "colvar bias hills lost_lines lost_hills exit_code"),
    "stop_flag":        ("POLY_1", STOP, {}, 50, [(0, "flag")], "colvar exit_code overrun"),
}
# What PLUMED leaves to the card: centres or gyration tensors, their beads together, sums over contacts. The other cases have none of them, or a tilted box, where all stays in PLUMED.
ON_CARD = {"metad_2d": (3, 3696, 4), "wt_metad_walkers": (3, 3696, 0), "ml_cv_walls": (3, 3696, 1), "opes": (3, 3696, 0), "npt_bias_virial": (2, 200, 0), "sparse_steps": (1, 120, 0), "stop_and_resume": (3, 3696, 0),
           "stop_flag": (2, 200, 0)}
AS_BEFORE = {"GMX5X_PLUMED_CARD": "0", "GMX5X_PLUMED_MODEL": "0"}
CASES.update({f"{name}.cpu": CASES[name] for name in ON_CARD})
LEAVES, ALONE = "PLUMED leaves to the card: {} centres or gyration tensors of {} beads together, {} sums over contacts", "PLUMED calculates all its variables on the CPU"
NATIVE = {"GMX5X_REQUIRE_NATIVE": "1"}                 # for every start of the launcher, stronger than ENGINE: from V79.2 on it would hand what the engine refuses to GROMACS's own code, slowly and with exit code 0
ENGINE = "GMX5X_NATIVE=graph GMX5X_FULL=1 GMX_DD_SINGLE_RANK=0"
FLAG_STEP, LENGTH = 1500, {"stop": 50000, "flag": 5000}


# ------------------------------------------------------------------------------------------------------------------ files
def digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def copy_folder(source, target):
    """Plain files only, without permissions, which some network drives refuse."""
    target.mkdir()
    for f in source.iterdir():
        shutil.copyfile(f, target / f.name)


def call(args, cwd=None, env=None, stdin=None, may_fail=False):
    p = subprocess.run([*map(str, args)], input=stdin, capture_output=True, text=True, cwd=cwd, env={**os.environ, "GMX_MAXBACKUP": "-1", **(env or {})})
    if p.returncode and not may_fail:
        sys.exit(f"{' '.join(map(str, args[:3]))} failed in {cwd}:\n" + "\n".join(s for s in (p.stderr + p.stdout).splitlines()[-25:] if "seed" not in s.lower()))
    return p


def gmx(*args, **more):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("GMX5X_")}                  # stock: no setting of the engine
    p = subprocess.run([os.environ.get("GMX", "gmx"), "-quiet", *map(str, args)], input=more.get("stdin"), capture_output=True, text=True, cwd=more.get("cwd"), env={**clean, "GMX_MAXBACKUP": "-1"})
    if p.returncode:
        sys.exit(f"gmx {args[0]} failed in {more.get('cwd')}:\n" + "\n".join(s for s in p.stderr.splitlines()[-25:] if "seed" not in s.lower()))
    return p.stdout


def frames(path):
    """Step, time, box and the arrays x, v, f (None if absent) of every frame of a .trr file."""
    with open(path, "rb") as f:
        while len(head := f.read(8)) == 8:
            if int.from_bytes(head[:4], "big") != 1993:
                raise ValueError(f"{path}: not a .trr file")
            size = int.from_bytes(f.read(4), "big")
            f.read((size + 3) // 4 * 4)
            n = np.frombuffer(f.read(52), ">i4")
            real = ">f8" if n[2] == 72 else ">f4"
            t = np.frombuffer(f.read(2 * int(real[2])), real)[0]
            if n[0] or n[1] or n[3] or n[4] or n[5] or n[6]:
                raise ValueError(f"{path}: unknown content")
            part = [np.frombuffer(f.read(int(b)), real).reshape(-1, 3) if b else None for b in (n[2], *n[7:10])]
            yield int(n[11]), float(t), *part


def write_frame(f, step, t, h, x, v=None, force=None):
    size = [0 if q is None else 12 * len(q) for q in (x, v, force)]
    f.write(np.array([1993, 13, 12], ">i4").tobytes() + b"GMX_trn_file" + np.array([0, 0, 36, 0, 0, 0, 0, *size, len(x), step, 0], ">i4").tobytes() + np.array([t, 0], ">f4").tobytes())
    for q in (h, x, v, force):
        if q is not None:
            f.write(np.asarray(q, ">f4").tobytes())


def table(path):
    """A PLUMED file as {column: [text]}. Repeated headers of restarts are fine as long as the columns stay the same."""
    names, rows = None, []
    for line in open(path):
        if line.startswith("#! FIELDS"):
            if names not in (None, line.split()[2:]):
                raise ValueError(f"{path}: the columns change")
            names = line.split()[2:]
        elif line.strip() and not line.startswith("#"):
            rows.append(line.split())
    if names is None or any(len(r) != len(names) for r in rows):
        raise ValueError(f"{path}: broken lines")
    return {n: [r[i] for r in rows] for i, n in enumerate(names)}


def resolution(text):
    """Value of the last printed digit."""
    m = re.fullmatch(r"[-+]?\d+(?:\.(\d*))?(?:[eE]([-+]?\d+))?", text)
    return 10.0 ** (int(m.group(2) or 0) - len(m.group(1) or "")) if m else math.inf


def energies(files, dt):
    """{name: {step: value}} of energy files."""
    names = "Potential Kinetic-En. Pressure Volume".split() + [f"Vir-{a}{b}" for a in "XYZ" for b in "XYZ"]
    found = {n: {} for n in names}
    for edr in files:
        gmx("energy", "-f", edr, "-o", pathlib.Path(edr).with_suffix(".xvg"), "-dp", "-xvg", "none", stdin="\n".join(names) + "\n\n")
        for r in np.loadtxt(pathlib.Path(edr).with_suffix(".xvg"), ndmin=2):
            if len(r) != len(names) + 1:
                raise ValueError(f"{edr}: {len(r) - 1} columns, not {len(names)}")
            for n, q in zip(names, r[1:]):
                found[n][round(r[0] / dt)] = q
    return found


def zero_steps(folder, d, trr, wanted, prepare=None):
    """Unmodified GROMACS at single frames: a run of zero steps for each, zero.STEP.edr and its forces in zero.STEP.trr."""
    mdp = re.sub(r"(?m)^nstfout = .*$", "", (folder / "judge.mdp").read_text()) + "nstfout = 1\n"
    ref = ["-r", folder / "ref.g96"] if (folder / "ref.g96").exists() else []
    for step, t, h, x, v, _ in frames(trr):
        if step in wanted:
            with open(d / "zero.trr", "wb") as f:
                write_frame(f, step, t, h, x, v)
            (d / "zero.mdp").write_text(re.sub(r"(?m)^(nst(x|v)out|nsteps) = .*$", r"\1 = 0", re.sub(r"(?m)^nst(energy|calcenergy) = .*$", r"nst\1 = 1", mdp)) + f"init-step = {step}\n")
            gmx("grompp", "-f", "zero.mdp", "-c", folder / "conf.g96", "-t", "zero.trr", "-p", folder / "topol.top", "-o", "zero.tpr", "-po", "zero.out.mdp", "-maxwarn", 2, *ref, cwd=d)
            gmx("mdrun", "-s", "zero.tpr", "-deffnm", f"zero.{step}", "-ntmpi", 1, "-ntomp", os.environ.get("OMP_NUM_THREADS", "4"), "-nb", "cpu", "-pin", "off", *(prepare(step) if prepare else ()), cwd=d)


def some(steps, n=5):
    return sorted({steps[round(i * (len(steps) - 1) / (n - 1))] for i in range(n)})


# ----------------------------------------------------------------------------------------------------------------- making
def layout(box):
    """Index groups and the beads that the scripts name, counted from 1."""
    kinds, at, first = box["kinds"], 1, {}
    molecules = []
    for k, count in box["run"]:
        n = len(kinds[k]["beads"])
        for _ in range(count):
            molecules.append((kinds[k], at))
            first.setdefault(kinds[k]["name"], at)
            at += n
    beads = lambda test, part=lambda n: range(n): [a + i for k, a in molecules if test(k["name"]) for i in part(len(k["beads"]))]
    groups, names = {}, {}
    if any(k["name"] == "SUB_A" for k in kinds):
        surf = lambda n: n.startswith("SURF_")
        groups = {"SLAB": beads(lambda n: n == "SUB_A"), "CHAIN": beads(lambda n: n == "CHAIN_F"), "SURF": beads(surf), "HEADS": beads(surf, lambda n: [0]), "TAILS": beads(surf, lambda n: range(1, n)), "SOLV": beads(lambda n: n == "SOLV")}
        names = {"first": groups["CHAIN"][0], "last": groups["CHAIN"][-1]}
    big = max(kinds, key=lambda k: len(k["beads"]))
    a = [q for k, q in molecules if k is big]
    n = len(big["beads"])
    if len(a) > 1:
        names["parts"] = f"{a[0]}-{a[0] + min(n, 100) - 1}", f"{a[len(a) // 2]}-{a[len(a) // 2] + min(n, 100) - 1}"
    else:                                                                            # one network: beads that hang together at two places
        names["parts"] = f"{a[0]}-{a[0] + 9}", f"{a[0] + n // 2}-{a[0] + n // 2 + 9}"
    sites = lambda section, function: [a + t[1][0] for k, a in molecules for t in k["terms"] if t[0] == section and t[2].split()[0] == function]
    linear, bent = sites("virtual_sites2", "1"), sites("virtual_sites3", "3")
    if linear and bent:
        names["site_a"], names["site_b"] = linear[0], bent[len(bent) // 2]
    return groups, names


def make(states, out, wanted):
    for name in wanted:
        box, script, change, every, runs, _ = CASES[name]
        if odd := [q for q in re.findall(r"NL_STRIDE=(\d+)", script) if int(q) % every]:
            sys.exit(f"{name}: a neighbour list of {odd[0]} steps doesn't fit to frames every {every} steps, the judge would use older lists than the run")
        source, folder = states / box, out / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        b = json.load(open(source / "box.json"))
        groups, names = layout(b)
        text = "".join(f"[ {g} ]\n" + "\n".join(" ".join(map(str, i[s:s + 15])) for s in range(0, len(i), 15)) + "\n" for g, i in groups.items())
        last = max(LENGTH.get(r[1], r[1]) for r in runs)
        period = {"nstxout": every, "nstvout": every, "nstfout": every, "nstenergy": every, "nstcalcenergy": every if every < 100 else 100, "nsteps": last}
        lines = settings(b["changes"], {**NEVER, **period, **change})
        inputs = {"run": ("topol.tpr", lines), "judge": ("judge.tpr", {**lines, **(FINE if lines.get("coulombtype") == "PME" else {})})}
        start = next(q for q in (source / "run.g96", source / "em.g96") if q.exists())
        state = ["-t", source / "run.cpt"] if (source / "run.cpt").exists() else []
        ref = ["-r", source / "start.g96"] if "refcoord-scaling" in b["changes"] else []
        for stem, (tpr, text_of) in inputs.items():
            (folder / f"{stem}.mdp").write_text("".join(f"{k} = {v}\n" for k, v in text_of.items()))
            gmx("grompp", "-f", folder / f"{stem}.mdp", "-c", start, "-p", source / "start.top", "-o", folder / tpr, "-po", folder / "out.mdp", "-maxwarn", 2, *state, *ref)
        shutil.copyfile(start, folder / "conf.g96")
        shutil.copyfile(source / "start.top", folder / "topol.top")
        if ref:
            shutil.copyfile(source / "start.g96", folder / "ref.g96")
        for stop in {r[1] for r in runs if isinstance(r[1], int) and r[1] < last}:
            gmx("convert-tpr", "-s", folder / "topol.tpr", "-nsteps", stop, "-o", folder / f"until_{stop}.tpr")
        charge = [(a[1], a[2]) for k, c in b["run"] for _ in range(c) for a in b["kinds"][k]["beads"]]
        (folder / "masses").write_text("#! FIELDS index mass charge\n" + "".join(f"{i} {m:.9g} {q:.9g}\n" for i, (m, q) in enumerate(charge)))
        for w in sorted({r[0] for r in runs}):
            (folder / f"w{w}").mkdir()
            (folder / f"w{w}/plumed.dat").write_text(script.format(*names["parts"], walker=w, every=every, **names))
            (folder / f"w{w}/groups.ndx").write_text(text)
            if "model.ptc" in script:
                shutil.copyfile(HERE / "model.ptc", folder / f"w{w}/model.ptc")
        (folder / "walkers").mkdir()
        json.dump({"case": name, "box": box, "every": every, "dt": 0.02, "beads": b["beads"], "tpr_sha256": digest(folder / "topol.tpr"), "script_sha256": digest(folder / "w0/plumed.dat")}, open(folder / "case.json", "w"), indent=1)
        print(f"{name:21s}{box:7s}{b['beads']:7d} beads, frames every {every} steps, runs {runs}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- running
def step_of(cpt):
    return int(re.search(r"^\s*step = (\d+)", gmx("dump", "-cp", cpt), re.M).group(1))


def last_start(log):
    """The log from the engine's first line of the last start on; lines of earlier starts can still stand before it. It has to be read before the next start, which writes over the log from the last checkpoint on."""
    text = log.read_text(errors="replace") if log.exists() else ""
    begin = max(text.rfind("\nGMX5X_ROUTE "), 0) or max(text.rfind("\nGMX5X_PATH loop="), 0)
    return text[begin:] if begin else ""


def uncounted(text):
    """Repeats that V79.1 only notes in the log, with card_faults=0 at the end: a flag that is gone after the repeat while there are forces above 8,192 kJ/(mol nm), because such steps can't be repeated exactly;
    and blocks of the mesh that waited in vain for others of the same launch, after which it goes on with separate launches. From V79.2 RC2 on also a flag that came up in a step that had to begin again anyway, because
    the box had left the range of the plans: most likely harmless, but another flag could hide there. A test may have none of them: somebody has to look at such a run first."""
    return len(re.findall(r"^GMX5X_V79 step \d+: .*(?: didn't come again when the same steps were repeated, but | didn't come again\. It came up when step |The same steps again, and the mesh gets separate launches)", text, re.M))


def closing(output, log):
    """The line with which the engine ends, and the one that names its loop. V78's loop ends in its output, the universal loop in the log. Flags that it didn't count stand behind it: uncounted_repeats."""
    now = last_start(log)
    path, route = re.findall(r"^GMX5X_PATH_END .*$", output.read_text(errors="replace") + "\n" + now, re.M), re.findall(r"^GMX5X_ROUTE .*$", now, re.M)
    return path[-1].strip() + f" uncounted_repeats={uncounted(now)}" * (uncounted(now) > 0) if path else "", route[-1].strip() if route else ""


def who_calculated(w):
    """Who calculated the variables in the last start: what the engine says about PLUMED (nothing in V79.0), and how many networks PLUMED calculates by itself, after the same numbers as from LibTorch."""
    said = re.findall(r"^GMX5X_V79 (PLUMED (?:leaves to the card|calculates all its variables).*)$", last_start(w / "run.log"), re.M)
    out = (w / "PLUMED.OUT").read_text(errors="replace") if (w / "PLUMED.OUT").exists() else ""
    return {"variables": said[-1].strip() if said else "", "own_networks": len(re.findall(r": the same as LibTorch at \d+ points", out))}


def wanted_line(name):
    """What the engine has to say about PLUMED in this case. The real line goes on after a full stop if something is on the card."""
    return LEAVES.format(*ON_CARD[name]) if name in ON_CARD else ALONE + ": GMX5X_PLUMED_CARD=0" * name.endswith(".cpu")


def repeats(line):
    """How often steps were repeated, from a closing line: card_faults and uncounted_repeats. Infinite if card_faults isn't there but should be. V78's loop repeats nothing and doesn't have the field."""
    p = dict(re.findall(r"(\w+)=(\S+)", line))
    return float(p.get("card_faults", 0 if p and p.get("loop") != "universal" else math.inf)) + float(p.get("uncounted_repeats", 0))


def begin_part(folder, i, walker):
    """Keeps what run i finds at its start, for the replay. Returns the step at which it begins."""
    w = folder / f"w{walker}"
    copy_folder(folder / "walkers", folder / f"walkers.{i}")
    if (w / "HILLS").exists():
        shutil.copyfile(w / "HILLS", w / f"HILLS.{i}")
    return step_of(w / "run.cpt") if (w / "run.cpt").exists() else 0


def run(folder):
    """The runs of one case. parts.json keeps where each of them began and how it ended."""
    name, parts = folder.name, []
    before = AS_BEFORE if name.endswith(".cpu") else {}
    threads = os.environ.get("OMP_NUM_THREADS", "4")                                                  # the launcher sets 1 if the variable is missing, and mdrun refuses two different numbers
    env = {**os.environ, "GMX_MAXBACKUP": "-1", "OMP_NUM_THREADS": threads, **dict(q.split("=", 1) for q in os.environ.get("ENGINE", ENGINE).split()), **before}
    for walker, until in CASES[name][4]:
        w = folder / f"w{walker}"
        begin = begin_part(folder, len(parts), walker)
        tpr = folder / f"until_{until}.tpr"
        args = ["-s", tpr if tpr.exists() else folder / "topol.tpr", "-deffnm", "run", "-plumed", "plumed.dat", "-ntmpi", "1", "-ntomp", threads, "-pin", "off"]
        if name.startswith("stop_and_resume"):                                                        # the same command twice, as a queue would start it
            args = [*shlex.split(os.environ["LAUNCHER"]), "mdrun", "--cpt-file", "run.cpt", *args]
        else:
            args = [os.environ.get("GMX", "gmx"), "-quiet", "mdrun", *args, *(["-cpi", "run.cpt"] if begin else [])]
        with open(w / f"out.{len(parts)}", "w") as log:
            p = subprocess.Popen([*map(str, args)], cwd=w, env={**env, **NATIVE}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            if until == "stop":                                                                      # let it write 20 frames, then ask it to stop
                target, limit = 20 * 36 * json.load(open(folder / "case.json"))["beads"], time.time() + 600
                while p.poll() is None and time.time() < limit and (not (w / "run.trr").exists() or (w / "run.trr").stat().st_size < target):
                    time.sleep(0.05)
                if p.poll() is None:
                    p.send_signal(signal.SIGTERM)
            code = p.wait()
        parts.append({"walker": walker, "begin": begin, "code": code, "until": until, "path_end": closing(w / f"out.{len(parts)}", w / "run.log")[0], **who_calculated(w)})
        json.dump(parts, open(folder / "parts.json", "w"))
        print(f"{name:21s}walker {walker} from step {begin}: exit code {code}", flush=True)
        if code != (99 if until == "stop" else 0):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------- judging
def judge(folder):
    """Stock's forces and energies without PLUMED, and PLUMED's own replay, for every run of a case."""
    info, parts = json.load(open(folder / "case.json")), json.load(open(folder / "parts.json"))
    for i, p in enumerate(parts):
        w, d = folder / f"w{p['walker']}", folder / f"judge.{i}"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir()
        # A replay begins with the last frame up to the restart: PLUMED adds no hill at the first step that it sees, and here it is in the file already.
        low, high = p["begin"] // info["every"] * info["every"], end_of(parts, i)
        steps = []
        with open(d / "frames.trr", "wb") as f:
            for step, t, h, x, v, force in frames(w / "run.trr"):
                if low <= step <= high and step % info["every"] == 0 and step not in steps:
                    steps.append(step)
                    write_frame(f, step, t, h, x, v)
        json.dump(steps, open(d / "steps.json", "w"))
        (d / "plumed.dat").write_text((w / "plumed.dat").read_text().replace("../walkers", "walkers"))
        for q, to in (("groups.ndx", "groups.ndx"), ("model.ptc", "model.ptc"), (f"HILLS.{i}", "HILLS")):
            if (w / q).exists():
                shutil.copyfile(w / q, d / to)
        copy_folder(folder / f"walkers.{i}", d / "walkers")
        rerun = lambda name, *more: gmx("mdrun", "-s", "../judge.tpr", "-rerun", "frames.trr", "-deffnm", name, "-ntmpi", 1, "-ntomp", os.environ.get("OMP_NUM_THREADS", "4"), "-nb", "cpu", "-pin", "off", *more, cwd=d)
        rerun("stock")
        if "virial" in CASES[folder.name][5]:
            zero_steps(folder, d, d / "frames.trr", some(steps))
        if folder.name == "bias_on_sites":
            rerun("both", "-plumed", "plumed.dat")
            (d / "COLVAR").unlink()
        if folder.name != "energy_cv":
            call([os.environ.get("PLUMED", "plumed"), "--no-mpi", "driver", "--plumed", "plumed.dat", "--itrr", "frames.trr", "--trajectory-stride", 0, "--timestep", info["dt"], "--kt", KT, "--mc", "../masses",
                  "--dump-forces", "forces", "--dump-forces-fmt", "%.10g", "--dump-full-virial", *(["--restart"] if p["begin"] else [])], cwd=d, env={"GMX5X_PLUMED_MODEL": "0"})
        (d / "frames.trr").unlink()


def end_of(parts, i):
    """Last step of a run: where the same walker went on."""
    return next((q["begin"] for q in parts[i + 1:] if q["walker"] == parts[i]["walker"]), math.inf)


def bias_forces(path, n):
    """Virial and forces of every frame that plumed driver has written."""
    with open(path) as f:
        while line := f.readline():
            if int(line) != n:
                raise ValueError(f"{path}: {line.strip()} beads instead of {n}")
            vir = np.array([float(q) for q in f.readline().split()])
            yield vir.reshape(3, 3), np.array([f.readline().split()[1:4] for _ in range(n)], float)


def at_cutoff(d, x, h):
    """What pairs right at the cutoff add to a difference d of forces: their forces, their virial, the number of beads concerned. The rounding of the positions decides whether such a pair counts, so within 3 units in the
    last place it may fall on either side, as in the judge of single steps. Each bead is looked at on its own: the engine computes a pair once for each of its beads, and in a tilted box the two can round differently.
    With 25,900 beads there is such a pair in every third frame, and one of 0.6 kJ/mol/nm is enough for a relF of 3e-5."""
    out, virial, n = np.zeros_like(d), np.zeros((3, 3)), 0
    beads = np.nonzero(abs(d).max(1) > 0.02)[0]
    if len(beads) > 1000:                                                                             # so many beads aren't the work of single pairs
        return out, virial, n
    x, near = x.astype(float), 3 * np.spacing(np.float32(abs(x).max()))
    for i in beads:
        r = x[i] - x
        for m in (2, 1, 0):
            r -= np.round(r[:, m] / h[m, m])[:, None] * h[m]
        length = np.linalg.norm(r, axis=1)
        for j in np.nonzero(abs(length - CUTOFF) < near)[0]:
            u = r[j] / length[j]
            force = np.clip((d[i] - out[i]) @ u, -1, 1) * u
            out[i] += force
            virial -= 0.25 * np.outer(r[j], force)
            n += 1
    return out, virial, n


def columns(engine, own, dt, begin=0, end=math.inf, twice=()):
    """Largest relative deviation of every column over the steps from begin to end that both tables have. A step of a restart is there twice: the first line belongs to the run before it."""
    at = {}
    for i, t in enumerate(engine["time"]):
        at.setdefault(round(float(t) / dt), []).append(i)
    out = {}
    for name in own:
        if name == "time":
            continue
        if name not in engine:
            out[name] = math.inf
            continue
        top = worst = 0.0
        for t, q in zip(own["time"], own[name]):
            s = round(float(t) / dt)
            top = max(top, abs(float(q)))
            if not begin <= s <= end or s not in at or (s in twice and len(at[s]) < 2):
                continue
            e = engine[name][at[s][-1 if s == begin else 0]]
            worst = max(worst, abs(float(e) - float(q)) - 1.01 * resolution(e) - 1.01 * resolution(q)) if math.isfinite(float(e)) else math.inf
        out[name] = worst / top if top else (0.0 if not worst else math.inf)
    return out


def missing(times, wanted, dt, twice=()):
    """Steps that are missing, there too often or not expected at all."""
    wanted, n = set(wanted), {}
    for t in times:
        s = round(float(t) / dt)
        n[s] = n.get(s, 0) + 1
    return len(wanted - set(n)) + sum(max(0, c - (0 if s not in wanted else 2 if s in twice else 1)) for s, c in n.items())


def score(folder, energies=energies):
    """All numbers of one case."""
    info, parts, name = json.load(open(folder / "case.json")), json.load(open(folder / "parts.json")), folder.name
    dt, script = info["dt"], (folder / "w0/plumed.dat").read_text()
    value, single = {c: 0.0 for c in CASES[name][5].split()}, 0

    def worst(key, q):
        if key in value:
            value[key] = max(value[key], float(q) if q == q else math.inf)

    pace, printed = (int(m.group(1)) if (m := re.search(p, script)) else 0 for p in (r"PACE=(\d+)", r"PRINT STRIDE=(\d+)"))
    hills = lambda w: w / "HILLS" if "WALKERS_DIR" not in script else folder / f"walkers/HILLS.{w.name[1:]}"
    for i, p in enumerate(parts):
        w, d = folder / f"w{p['walker']}", folder / f"judge.{i}"
        steps = json.load(open(d / "steps.json"))
        end, engine, twice = end_of(parts, i), {}, set()
        for s, _, h, x, _, f in frames(w / "run.trr"):                                                # the frame of a restart may be there twice; the later one has the bias of the later run
            if s in set(steps) and f is not None:
                if s in engine:
                    twice.add(s)
                if s not in engine or s == p["begin"]:
                    engine[s] = f.astype(float), x, h
        stock = {s: f.astype(float) for s, _, _, _, _, f in frames(d / "stock.trr")}
        if name == "energy_cv":
            bias = {s: (None, 0.02 * stock[s]) for s in steps}
        elif name == "bias_on_sites":
            bias = {s: (None, f - stock[s]) for s, _, _, _, _, f in frames(d / "both.trr")}
        else:
            bias = dict(zip(steps, bias_forces(d / "forces", info["beads"])))
        top = max((q[1] ** 2).sum() for q in bias.values()) or None                                    # None: a bias on the volume alone has no forces
        for s in steps:
            if s < p["begin"] or (s == end and s not in twice):
                continue
            if s not in engine:
                worst("relF", math.inf)
                worst("bias_force", math.inf)
                continue
            change, own = engine[s][0] - stock[s], bias[s][1]
            pairs, _, n = at_cutoff(change - own, *engine[s][1:])
            change, single = change - pairs, single + n
            worst("relF", math.sqrt(((change - own) ** 2).sum() / (stock[s] ** 2).sum()))
            square = (own ** 2).sum()
            if top and square > 0.01 * top:                                                                   # a much weaker bias than in the other frames says little about its size
                worst("bias_force", abs((change * own).sum() / square - 1))
        if top is None:
            worst("bias_force", math.inf)
        if "virial" in value or name == "energy_cv":
            e, e0 = energies([w / "run.edr"], dt), energies([d / f"zero.{s}.edr" for s in some(steps)], dt)
            tensor = lambda q, s: np.array([[q[f"Vir-{a}{b}"].get(s, math.nan) for b in "XYZ"] for a in "XYZ"])
            own = {s: 0.02 * tensor(e0, s) if name == "energy_cv" else 0.5 * bias[s][0] for s in some(steps)}
            size = max(abs(q).max() for q in own.values())
            for s in own:
                v, f0 = tensor(e, s), next(f for *_, f in frames(d / f"zero.{s}.trr"))
                pairs = at_cutoff(engine[s][0] - f0 - bias[s][1], *engine[s][1:])[1] if s in engine else 0
                worst("virial", abs(v - pairs - tensor(e0, s) - own[s]).max() / size)
                worst("pressure", abs(e["Pressure"].get(s, math.nan) - 2 / (3 * e["Volume"].get(s, math.nan)) * (e["Kinetic-En."].get(s, math.nan) - np.trace(v)) * BAR))
        mine = table(w / "COLVAR")
        if name == "energy_cv":
            for t, q, b in zip(mine["time"], mine["e"], mine["scale.bias"]):
                worst("colvar", abs(float(q) / e["Potential"].get(round(float(t) / dt), math.nan) - 1))
                worst("bias", abs(float(b) / (0.02 * float(q)) - 1))
            continue
        restarts = {q["begin"] for q in parts if q["walker"] == p["walker"] and q["begin"]}
        for column, q in columns(mine, table(d / "COLVAR"), dt, p["begin"], end, restarts).items():
            worst("bias" if column.endswith(("bias", "rct", "zed", "neff", "nker")) else "colvar", q)
        if "hills" in value:
            for column, q in columns(table(hills(w)), table(d / ("HILLS" if "WALKERS_DIR" not in script else f"walkers/{hills(w).name}")), dt).items():
                worst("hills", q)
    for walker in sorted({p["walker"] for p in parts}):                                               # nothing lost and nothing twice over the whole run of a walker
        w, restarts = folder / f"w{walker}", {p["begin"] for p in parts if p["walker"] == walker and p["begin"]}
        last = max(s for s, *_ in frames(w / "run.trr"))
        if "lost_lines" in value:
            worst("lost_lines", missing(table(w / "COLVAR")["time"], range(0, last + 1, printed), dt, restarts))
        if "lost_hills" in value:
            worst("lost_hills", missing(table(hills(w))["time"], range(pace, last + 1, pace), dt))
        if "overrun" in value:
            worst("overrun", last - FLAG_STEP if last >= FLAG_STEP else math.inf)
    if "exit_code" in value:
        value["exit_code"] = sum(p["code"] != (99 if p["until"] == "stop" else 0) for p in parts)
    path = [p.get("path_end", "") for p in parts]
    value["card_faults"] = sum(map(repeats, path))
    value["on_card"] = sum(p.get("variables", "").split(". ")[0] != wanted_line(name) for p in parts)
    if "network" in value:
        value["network"] = sum(p.get("own_networks", 0) != (0 if name.endswith(".cpu") else script.count("PYTORCH_MODEL")) for p in parts)
    return {"script_sha256": info["script_sha256"], "tpr_sha256": info["tpr_sha256"], "path_end": path, "variables": [p.get("variables", "") for p in parts], "beads_at_cutoff": single, "checks": {c: {"value": float(f"{q:.3g}"), "limit": LIMITS[c]} for c, q in value.items()}}


def check(folder):
    """A case that can't be judged, because a run ended too soon or a file is missing, fails with all its numbers; the other cases are judged all the same."""
    try:
        judge(folder)
        result = score(folder)
    except (Exception, SystemExit) as error:
        print(f"{folder.name}: not judged, {type(error).__name__}: {error}", flush=True)
        info, parts = (json.load(open(folder / q)) if (folder / q).exists() else {} for q in ("case.json", "parts.json"))
        result = {"script_sha256": info.get("script_sha256", ""), "tpr_sha256": info.get("tpr_sha256", ""), "path_end": [p.get("path_end", "") for p in parts], "beads_at_cutoff": 0,
                  "checks": {c: {"value": math.inf, "limit": LIMITS[c]} for c in [*CASES[folder.name][5].split(), "card_faults", "on_card"]}, "error": f"{type(error).__name__}: {error}"[:500]}
    show(folder.name, result)
    return result


def show(name, result):
    bad = [c for c, q in result["checks"].items() if not q["value"] <= q["limit"]]
    print(f"{name:21s}{'FAIL' if bad else 'PASS'}  " + "  ".join(f"{c} {q['value']:g}{' (limit ' + format(q['limit'], 'g') + ')' if c in bad else ''}" for c, q in result["checks"].items()) + (f"  (pairs right at the cutoff left out at {n} beads)" if (n := result["beads_at_cutoff"]) else ""), flush=True)


# ------------------------------------------------------------------------------------------------------- without an engine
def pretend(folder, states):
    """Writes what an engine would leave behind, without dynamics: frames that move smoothly, and unmodified GROMACS with its own PLUMED interface (mdrun -rerun -plumed) for forces, energies, COLVAR and HILLS."""
    info, name, parts = json.load(open(folder / "case.json")), folder.name, []
    every, rng = info["every"], np.random.default_rng(7)
    box = json.load(open(states / info["box"] / "box.json"))
    rows, part = {"POSITION": [], "BOX": []}, None
    for line in open(next(q for q in (states / info["box"] / "run.g96", states / info["box"] / "em.g96") if q.exists())):
        word = line.strip()
        part = word if word in rows else None if word == "END" else part
        if part and word != part:
            rows[part].append([float(q) for q in (line[-46:-31], line[-31:-16], line[-16:-1])] if part == "POSITION" else [float(q) for q in line.split()])
    x0, e = np.array(rows["POSITION"]), rows["BOX"][0] + [0] * 6
    h0 = np.array([[e[0], e[3], e[4]], [e[5], e[1], e[6]], [e[7], e[8], e[2]]])
    size = np.concatenate([[len(box["kinds"][k]["beads"])] * (c * len(box["kinds"][k]["beads"])) for k, c in box["run"]])
    sway = rng.normal(0, 0.004, x0.shape) * (np.array([k["name"] != "x" for k in box["kinds"]])[0])

    mass = np.array([a[1] for k, c in box["run"] for _ in range(c) for a in box["kinds"][k]["beads"]])
    speed = rng.normal(size=x0.shape) * np.sqrt(np.where(mass > 0, KT / np.maximum(mass, 1), 0))[:, None]

    def frame(s, walker):
        a = 2 * math.pi * s / 1300 + walker
        x = x0 + sway * math.sin(5 * a)
        x[size >= 100] += [0.05 * math.sin(a), 0.05 * math.cos(2 * a), 0.12 * math.sin(3 * a)]
        g = 1 + 2e-4 * math.sin(a)
        frac = x @ np.linalg.inv(h0)
        return h0 * g, ((frac - np.floor(frac)) if s % 200 < 100 else frac) @ h0 * g                    # now and then all beads go into the box, as at a search step

    for walker, until in CASES[name][4]:
        w, i = folder / f"w{walker}", len(parts)
        begin = max((p["end"] for p in parts if p["walker"] == walker), default=0)
        end = {"stop": 20 * every, "flag": FLAG_STEP}.get(until, 40 * every if name.startswith("stop_and_resume") else until)
        copy_folder(folder / "walkers", folder / f"walkers.{i}")
        if (w / "HILLS").exists():
            shutil.copyfile(w / "HILLS", w / f"HILLS.{i}")
        with open(w / "in.trr", "wb") as f:
            for s in range(begin, end + 1, every):
                h, x = frame(s, walker)
                write_frame(f, s, s * info["dt"], h, x, speed)
        (w / "now.dat").write_text(("RESTART\n" if begin else "") + (w / "plumed.dat").read_text())
        gmx("mdrun", "-s", "../judge.tpr", "-rerun", "in.trr", *(["-plumed", "now.dat"] if name != "energy_cv" else []), "-deffnm", f"part{i}", "-ntmpi", 1, "-ntomp", os.environ.get("OMP_NUM_THREADS", "2"), "-nb", "cpu", "-pin", "off", cwd=w)
        with open(w / "run.trr", "ab") as f:
            f.write((w / f"part{i}.trr").read_bytes())
        (w / f"part{i}.trr").unlink()
        if "virial" in CASES[name][5]:                                                                 # energies and virials of a rerun aren't complete
            zero_steps(folder, w, w / "in.trr", some(list(range(begin, end + 1, every))), (lambda s: past(w, s, info["dt"])) if name != "energy_cv" else None)
            gmx("eneconv", "-f", *sorted(w.glob("zero.*.edr"), key=lambda q: int(q.name.split(".")[1])), "-o", w / "run.edr")
        if name == "energy_cv":                                                                        # stock's interface doesn't know PLUMED's ENERGY, so its effect is written by hand
            e = energies([w / "run.edr"], info["dt"])["Potential"]
            (w / "COLVAR").write_text("#! FIELDS time e scale.bias scale.force2\n" + "".join(f" {s * info['dt']:f} {q:.12g} {0.02 * q:.12g} 0.0004\n" for s, q in e.items()))
            change_frames(w / "run.trr", lambda s, f: 1.02 * f)
        (w / "in.trr").unlink()
        parts.append({"walker": walker, "begin": begin, "end": end, "code": 99 if until == "stop" else 0, "until": until, "path_end": "GMX5X_PATH_END loop=universal flags=0x0 card_faults=0",
                      "variables": wanted_line(name) + ". The first time" * (name in ON_CARD), "own_networks": (w / "plumed.dat").read_text().count("PYTORCH_MODEL") * (not name.endswith(".cpu"))})
        json.dump(parts, open(folder / "parts.json", "w"))


def past(w, step, dt):
    """The bias as it was at a step: PLUMED restarts from the hills before it, in a folder of its own."""
    d = w / "past"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    text, script = "", (w / "plumed.dat").read_text()
    if (w / "HILLS").exists():
        text = "".join(q for q in open(w / "HILLS") if q.startswith("#") or float(q.split()[0]) < (step - 0.5) * dt)
        (d / "HILLS").write_text(text)
        script = "RESTART\n" + script
    for q in ("HILLS", "COLVAR", "groups.ndx", "model.ptc", "mcfile"):
        script = script.replace(f"FILE={q}", f"FILE={'' if q in ('groups.ndx', 'model.ptc') else 'past/'}{q}")
    (d / "plumed.dat").write_text(script)
    return "-plumed", "past/plumed.dat"


def change_frames(path, what):
    """Rewrites the forces of a .trr file."""
    kept = [(s, t, h, x, v, what(s, f.astype(float))) for s, t, h, x, v, f in frames(path)]
    with open(path, "wb") as f:
        for q in kept:
            write_frame(f, *q)


def change_lines(path, what):
    lines = open(path).read().splitlines()
    head = [q for q in lines if q.startswith("#")]
    pathlib.Path(path).write_text("\n".join(head[:1] + what([q.split() for q in lines if not q.startswith("#")])) + "\n")


def tilt_energies(folder, how):
    """An engine that books the bias virial wrongly: how(virial, bias virial, name) for each element."""
    d, n = folder / "judge.0", json.load(open(folder / "case.json"))["beads"]
    own = {s: 0.5 * v for s, (v, _) in zip(json.load(open(d / "steps.json")), bias_forces(d / "forces", n))} if (d / "forces").exists() else {}

    def wrong(files, dt):
        e = energies(files, dt)
        if "run.edr" in str(files[0]):
            for s in e["Pressure"]:
                b = own[s] if own else 0.02 * np.array([[e[f"Vir-{a}{c}"][s] for c in "XYZ"] for a in "XYZ"])
                how(e, s, b)
        return e
    return wrong


def add_virial(e, s, b, factor=1.0, pressure=True):
    for i, a in enumerate("XYZ"):
        for j, c in enumerate("XYZ"):
            e[f"Vir-{a}{c}"][s] += factor * b[i, j]
    if pressure:
        e["Pressure"][s] -= factor * 2 / (3 * e["Volume"][s]) * np.trace(b) * BAR


def spoil(out):
    """Planted errors: (what the engine does wrong, case, damage, the check that has to notice; None: nothing is wrong, and no check may complain)."""
    biased = {}

    def fb(case, i=0):
        if (case, i) not in biased:
            d = out / case / f"judge.{i}"
            biased[case, i] = dict(zip(json.load(open(d / "steps.json")), (f for _, f in bias_forces(d / "forces", json.load(open(out / case / "case.json"))["beads"]))))
        return biased[case, i]
    forces = lambda case, what: (lambda f: change_frames(f / "w0/run.trr", lambda s, q: what(q, fb(case), s)))
    lines = lambda path, what: (lambda f: change_lines(f / path, lambda r: [" ".join(q) for q in what(r)]))
    column = lambda r, i, new: [[*q[:i], new(k, q), *q[i + 1:]] for k, q in enumerate(r)]
    parts = lambda a, b, most=-1: (lambda f: (f / "parts.json").write_text((f / "parts.json").read_text().replace(a, b, most)) and None)
    codes = lambda a, b: parts(f'"code": {a}', f'"code": {b}')

    def further(f):
        s, t, h, x, v, q = list(frames(f / "w0/run.trr"))[-1]
        with open(f / "w0/run.trr", "ab") as g:
            write_frame(g, 5000, 100.0, h, x, v, q)

    def lose(low, high, sides=2):
        """Takes away the forces of the pairs with a distance between these two among the first 2,000 beads, or only the force on one of the two."""
        def damage(f):
            kept = list(frames(f / "w0/run.trr"))
            with open(f / "w0/run.trr", "wb") as g:
                for s, t, h, x, v, q in kept:
                    i, j = np.triu_indices(2000, 1)
                    r = x[j].astype(float) - x[i]
                    for m in (2, 1, 0):
                        r -= np.round(r[:, m] / h[m, m])[:, None] * h[m]
                    length, q = np.linalg.norm(r, axis=1), q.astype(float)
                    for k in np.nonzero((length > low) & (length < high))[0]:
                        q[i[k]] -= 0.61 * r[k] / length[k]
                        q[j[k]] += 0.61 * r[k] / length[k] * (sides == 2)
                    write_frame(g, s, t, h, x, v, q)
        return damage
    return [("some pairs lost just inside the cutoff", "npt_bias_virial", lose(CUTOFF - 1e-3, CUTOFF - 1e-5), "relF"),
            ("pairs right at the cutoff that only one program counts", "npt_bias_virial", lose(CUTOFF - 2e-6, CUTOFF + 2e-6), None),
            ("pairs right at the cutoff that act on one of their beads only", "npt_bias_virial", lose(CUTOFF - 2e-6, CUTOFF + 2e-6, 1), None),
            ("no bias force", "npt_bias_virial", forces("npt_bias_virial", lambda q, b, s: q - b[s]), "bias_force"),
            ("bias force twice", "npt_bias_virial", forces("npt_bias_virial", lambda q, b, s: q + b[s]), "bias_force"),
            ("bias force on the next bead", "npt_bias_virial", forces("npt_bias_virial", lambda q, b, s: q - b[s] + np.roll(b[s], 1, 0)), "bias_force"),
            ("one of the biased beads left out", "metad_2d", forces("metad_2d", lambda q, b, s: q - b[s] * (np.arange(len(q)) == np.abs(b[s]).sum(1).argmax())[:, None]), "bias_force"),
            ("bias force of the frame before", "metad_2d", forces("metad_2d", lambda q, b, s: q - b[s] + b[max(0, s - 50)]), "bias_force"),
            ("bias virial left out", "npt_bias_virial", lambda f: tilt_energies(f, lambda e, s, b: add_virial(e, s, b, -1.0)), "virial"),
            ("bias virial without the factor 1/2", "npt_bias_virial", lambda f: tilt_energies(f, lambda e, s, b: add_virial(e, s, b)), "virial"),
            ("bias virial transposed", "npt_bias_virial", lambda f: tilt_energies(f, lambda e, s, b: add_virial(e, s, b.T - b)), "virial"),
            ("bias virial not in the pressure", "npt_bias_virial", lambda f: tilt_energies(f, lambda e, s, b: e["Pressure"].__setitem__(s, e["Pressure"][s] + 2 / (3 * e["Volume"][s]) * np.trace(b) * BAR)), "pressure"),
            ("energy bias not in the virial", "energy_cv", lambda f: tilt_energies(f, lambda e, s, b: None), "virial"),
            ("energy bias not on the forces", "energy_cv", lambda f: change_frames(f / "w0/run.trr", lambda s, q: q / 1.02), "bias_force"),
            ("energy of the frame before", "energy_cv", lines("w0/COLVAR", lambda r: column(r, 1, lambda k, q: r[max(0, k - 1)][1])), "colvar"),
            ("positions of the frame before", "metad_2d", lines("w0/COLVAR", lambda r: column(r, 1, lambda k, q: r[max(0, k - 1)][1])), "colvar"),
            ("a value that is not a number", "metad_2d", lines("w0/COLVAR", lambda r: column(r, 2, lambda k, q: "nan" if k == 7 else q[2])), "colvar"),
            ("a hill lost", "metad_2d", lines("w0/HILLS", lambda r: r[:4] + r[5:]), "lost_hills"),
            ("a hill twice", "metad_2d", lines("w0/HILLS", lambda r: r[:5] + r[4:]), "lost_hills"),
            ("a line lost at the restart", "stop_and_resume", lines("w0/COLVAR", lambda r: r[:19] + r[22:]), "lost_lines"),
            ("bias forgotten at the restart", "stop_and_resume", lines("w0/COLVAR", lambda r: column(r, 3, lambda k, q: "0" if k > 20 else q[3])), "bias"),
            ("exit code 0 after SIGTERM", "stop_and_resume", codes(99, 0), "exit_code"),
            ("exit code 99 after PLUMED's stop", "stop_flag", codes(0, 99), "exit_code"),
            ("steps repeated in the first of two starts", "stop_and_resume", parts("card_faults=0", "card_faults=1", 1), "card_faults"),
            ("steps with large forces repeated, not counted by the engine", "opes", parts(" card_faults=0", " card_faults=0 uncounted_repeats=1"), "card_faults"),
            ("repeated steps not counted by the engine", "wt_metad_walkers", parts(" card_faults=0", "", 1), "card_faults"),
            ("bias on the volume left out", "volume_bias", lambda f: tilt_energies(f, lambda e, s, b: add_virial(e, s, b, -1.0)), "virial"),
            ("PLUMED's stop flag ignored", "stop_flag", further, "overrun"),
            ("hills of the other walker not read", "wt_metad_walkers", lines("w1/COLVAR", lambda r: column(r, 2, lambda k, q: "0")), "bias"),
            ("one of four sums over contacts stayed in PLUMED", "metad_2d", parts("4 sums", "3 sums"), "on_card"),
            ("nothing on the card", "opes", parts(LEAVES.format(3, 3696, 0), ALONE), "on_card"),
            ("nothing on the card in the first of two starts", "stop_and_resume", parts(LEAVES.format(3, 3696, 0), ALONE, 1), "on_card"),
            ("an engine that says nothing about PLUMED", "volume_bias", parts(ALONE, ""), "on_card"),
            ("a PLUMED that can't leave anything to the card", "sparse_steps", parts(LEAVES.format(1, 120, 0), ALONE + ": this one can't leave centres and contacts to the card"), "on_card"),
            ("centres of a tilted box on the card", "npt_tilted", parts(ALONE, LEAVES.format(2, 20, 0)), "on_card"),
            ("centres on the card in spite of the switch", "npt_bias_virial.cpu", parts(ALONE + ": GMX5X_PLUMED_CARD=0", LEAVES.format(2, 200, 0)), "on_card"),
            ("network still in LibTorch", "ml_cv_walls", parts('"own_networks": 1', '"own_networks": 0'), "network"),
            ("network not in LibTorch in spite of the switch", "ml_cv_walls.cpu", parts('"own_networks": 0', '"own_networks": 1'), "network")]


def selftest(states, out, names):
    """Every case from pretended runs, then every planted error. Returns the number of surprises. A case takes up to 260 MB and is deleted after its tests."""
    bad = 0
    honest = lambda f: tilt_energies(f, lambda e, s, b: add_virial(e, s, b)) if f.name == "energy_cv" else energies
    for name in names:
        free, need = shutil.disk_usage(states if not out.exists() else out).free / 2**30, float(os.environ.get("FREE_GB", 2))
        if free < need:
            print(f"STOP: {free:.1f} GiB free, FREE_GB asks for {need:g}", flush=True)
            return bad + 1
        make(states, out, [name])
        f = out / name
        pretend(f, states)
        judge(f)
        result = score(f, honest(f))
        show(name, result)
        bad += any(not q["value"] <= q["limit"] for q in result["checks"].values())
        for text, case, damage, check in spoil(out):
            if case != name:
                continue
            kept = {q: q.read_bytes() for q in [f / "parts.json", *f.glob("w?/COLVAR"), *f.glob("w?/HILLS"), *f.glob("w?/run.trr")]}
            wrong = damage(f)
            result = score(f, wrong if callable(wrong) else honest(f))
            result, pairs = result["checks"], result["beads_at_cutoff"]
            for q, data in kept.items():
                q.write_bytes(data)
            found = [c for c, q in result.items() if not q["value"] <= q["limit"]]
            good = check in found if check else pairs and not found
            bad += not good
            print(f"{('found ' if check else 'passed') if good else 'MISSED' if check else 'ALARM '}  {name:21s}{text}: " + (", ".join(f"{c} {result[c]['value']:g}" for c in found) if check else f"{pairs} beads, relF {result['relF']['value']:g}"), flush=True)
        shutil.rmtree(f)
    print(f"{'PASS' if not bad else 'FAIL'}: {bad} surprises", flush=True)
    return bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("list", "make", "run", "check", "selftest"))
    a.add_argument("paths", nargs="*")
    a.add_argument("--json")
    a = a.parse_args()
    if a.command == "list":
        for name, (box, _, change, every, runs, checks) in CASES.items():
            print(f"{name:21s}{box:7s} runs {runs}, frames every {every} steps: {checks}")
        return 0
    k = 2 if a.command in ("make", "selftest") else 1
    folders, wanted = [pathlib.Path(p).resolve() for p in a.paths[:k]], a.paths[k:] or list(CASES)
    if a.command == "make":
        make(*folders, wanted)
        return 0
    if a.command == "selftest":
        return selftest(*folders, wanted)
    if a.command == "run":
        return sum(not run(folders[0] / c) for c in wanted)
    results = {c: check(folders[0] / c) for c in wanted}
    if a.json:
        config = call([os.environ.get("PLUMED", "plumed"), "--no-mpi", "config", "show"]).stdout
        version = call([os.environ.get("PLUMED", "plumed"), "--no-mpi", "info", "--version"]).stdout.split()[-1]
        json.dump({"image_sha256": os.environ.get("IMAGE_SHA256", ""), "plumed": {"version": version, "libtorch": "has libtorch on" in config}, "cases": results}, open(a.json, "w"), indent=1)
    return sum(any(not q["value"] <= q["limit"] for q in r["checks"].values()) for r in results.values())


if __name__ == "__main__":
    sys.exit(main())
