#!/usr/bin/env python3
"""kira_v79_straight_test.py OUT PROGRAM...    210 molecules of four beads that have nothing but a dihedral over a nearly straight angle, in stock and in builds of orion_v79_md.

One outer bead or both sit 1e-6 to 1e-2 nm from the axis through the other two. No start velocities and a time step of 1e-7 ps: nothing moves, only the velocities collect the forces. All
places are multiples of 2^-20 nm in a box of 16 nm, exact in FP32 and on the engine's integer grid. Thermostat and barostat run every 4 steps, but with time constants and a compressibility
at which they change nothing. So stock's 24 steps have energies and virial (0, 24), only the virial (4, 8, ... 20: plain C kernels, too) or neither (SIMD kernels, another rule close to the
axis). Compared are the forces of the frames at steps 0, 6, 12, 18, 24 (own launch of the terms) and what the velocities gain between them (terms in the update, on steps with the virial, too).
With OUT/md.tpr and OUT/st.trr of an earlier run nothing of GROMACS is needed, so it also runs on a rented card. Exit code 1 if a force is off by more than 1e-3 of the largest of its molecule.
RULE=soft: for a build with kSoftAlways, which departs from stock inside the limit in steps with the virial and for functions 2 and restraints; only the rest has to agree then."""
import math, os, pathlib, subprocess, sys

import numpy as np

sys.path.insert(0, os.environ.get("TESTS", str(pathlib.Path(__file__).resolve().parent)))
from orion_v79_stock_parity import read_trr  # noqa: E402

GMX = os.environ.get("GMX_NEW", "/tmp/gmx5x-v73-cpu-7Xcp3nM6/v140/build/bin/gmx")
SOFT = os.environ.get("RULE", "stock") == "soft"
out, programs = pathlib.Path(sys.argv[1]), sys.argv[2:]
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(25122026)
EACH, EDGE, SETS = 10, 16.0, 3
KINDS = (1, 9, 4, 3, 5, 2, "restraint")  # functions of [ dihedrals ]
ORDINARY = 5  # so many of them have a SIMD kernel in stock
whole = lambda v: np.rint(v * 2.0 ** 20) / 2.0 ** 20

top = ["[ defaults ]", "1 1 no 1.0 1.0", "[ atomtypes ]", "P 72.0 0.0 A 0.0862 0.000931"]
places, near = [], []
cells = rng.permutation(216)
for number, kind in enumerate(k for k in KINDS for _ in range(SETS)):
    numbers = lambda n: " ".join(f"{v:.4f}" for v in rng.uniform(-30, 30, n))
    if kind == "restraint":
        term = ["[ dihedral_restraints ]", f"1 2 3 4 1 {rng.uniform(-180, 180):.4f} {rng.uniform(0, 30):.4f} {rng.uniform(5, 50):.4f}"]
    elif kind == 2:
        term = ["[ dihedrals ]", f"1 2 3 4 2 {rng.uniform(-180, 180):.4f} {rng.uniform(5, 50):.4f}"]
    elif kind in (3, 5):
        term = ["[ dihedrals ]", f"1 2 3 4 {kind} {numbers(6 if kind == 3 else 4)}"]
    else:
        term = ["[ dihedrals ]", f"1 2 3 4 {kind} {rng.uniform(-180, 180):.4f} {rng.uniform(5, 50):.4f} {rng.integers(1, 5)}"]
    top += ["[ moleculetype ]", f"M{number} 1", "[ atoms ]"] + [f"{i} P 1 M{number} B{i} {i} 0.0 72.0" for i in range(1, 5)] + ["[ bonds ]"] + term + ["[ exclusions ]", "1 2 3 4", "2 3 4", "3 4"]
    for m in range(EACH):
        axis, ends = rng.integers(3), rng.integers(3)
        cell = cells[number * EACH + m]
        middle = whole((np.array([cell % 6, cell // 6 % 6, cell // 36]) + 0.5) * EDGE / 6)

        def place(along, away):
            turn, v = rng.uniform(-math.pi, math.pi), np.zeros(3)
            v[axis], v[(axis + 1) % 3], v[(axis + 2) % 3] = along, away * math.cos(turn), away * math.sin(turn)
            return whole(v)
        close = lambda: 10.0 ** (rng.uniform(-3.55, -3.2) if rng.random() < 0.4 else rng.uniform(-6, -2))  # the two limits are at 10^-3.46 and 10^-3.31 nm
        off = (close() if ends != 1 else rng.uniform(0.1, 0.4), close() if ends != 0 else rng.uniform(0.1, 0.4))
        length = whole(rng.uniform(0.25, 0.45))
        j = middle + place(-length / 2, 0.0)
        k = j + place(length, 0.0)
        x = [j + place(rng.uniform(0.1, 0.45) * rng.choice([-1, 1]), off[0]), j, k, k + place(rng.uniform(0.1, 0.45) * rng.choice([-1, 1]), off[1])]
        places += x
        near.append(min(np.linalg.norm(np.cross(x[0] - j, k - j)), np.linalg.norm(np.cross(x[3] - k, k - j))) / length)
near = np.array(near)
ordinary = np.arange(len(near)) < ORDINARY * SETS * EACH
top += ["[ system ]", "nearly straight", "[ molecules ]"] + [f"M{n} {EACH}" for n in range(len(KINDS) * SETS)]
(out / "topol.top").write_text("\n".join(top) + "\n")
(out / "start.gro").write_text("nearly straight\n%d\n" % len(places) + "".join("%5d%-5s%5s%5d%15.10f%15.10f%15.10f\n" % (i // 4 + 1, "M", f"B{i % 4 + 1}", i + 1, *x) for i, x in enumerate(places))
                               + "%15.10f%15.10f%15.10f\n" % (EDGE, EDGE, EDGE))
(out / "md.mdp").write_text("""integrator = md
dt = 0.0000001
nsteps = 24
cutoff-scheme = Verlet
verlet-buffer-tolerance = -1
rlist = 1.35
nstlist = 10
coulombtype = reaction-field
rcoulomb = 1.1
epsilon-r = 15
epsilon-rf = 0
rvdw = 1.1
vdw-modifier = Potential-shift
constraints = none
gen-vel = no
comm-mode = none
nstxout = 6
nstvout = 6
nstfout = 6
nstenergy = 100
nstcalcenergy = 100
nstlog = 100
tcoupl = v-rescale
nsttcouple = 4
tc-grps = System
tau-t = 1e9
ref-t = 300
pcoupl = C-rescale
pcoupltype = isotropic
nstpcouple = 4
tau-p = 1e5
ref-p = 1
compressibility = 1e-30
ld-seed = 7
""")
plain = {k: v for k, v in os.environ.items() if not k.startswith("GMX5X")}
plain.update(OMP_NUM_THREADS="1")


def run(name, command, env):
    env = dict(env, CUDA_VISIBLE_DEVICES="") if command[0] == GMX else env
    r = subprocess.run(command, cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, errors="replace")
    (out / f"{name}.txt").write_text(r.stdout)
    if r.returncode:
        raise SystemExit(f"{name}: exit code {r.returncode}\n" + r.stdout[-1500:])
    return r.stdout


made = (out / "md.tpr").exists() and (out / "st.trr").exists()
if not made: run("grompp", [GMX, "-quiet", "-nobackup", "grompp", "-f", "md.mdp", "-c", "start.gro", "-p", "topol.top", "-o", "md.tpr", "-po", "out.mdp", "-maxwarn", "3"], plain)
if not made: run("stock", [GMX, "-quiet", "-nobackup", "mdrun", "-s", "md.tpr", "-deffnm", "st", "-ntmpi", "1", "-ntomp", "1", "-nb", "cpu", "-bonded", "cpu"], plain)

FRAMES = (0, 6, 12, 18, 24)
# (what, frames of forces) and (what, begin of the interval)
FORCES = (("forces, energies and virial", (0, 24)), ("forces, virial only", (12,)), ("forces, neither", (6, 18)))
GAINS = "velocities, steps of all kinds"


def measured(name):
    frames = {f["step"]: f for f in read_trr(str(out / name))}
    if sorted(frames) != list(FRAMES): raise SystemExit(f"{name}: frames {sorted(frames)}")
    still = np.stack([frames[s]["x"].astype(float) for s in FRAMES])
    if np.abs(still - still[0]).max() > 1e-6: raise SystemExit(f"{name}: beads moved by {np.abs(still - still[0]).max():.1e} nm")
    got = {what: np.stack([frames[s]["f"] for s in steps]).astype(float).reshape(len(steps), -1, 12) for what, steps in FORCES}
    got[GAINS] = np.stack([frames[b]["v"].astype(float) - frames[a]["v"].astype(float) for a, b in zip(FRAMES, FRAMES[1:])]).reshape(4, -1, 12) * 72.0 / 1e-7 / 6
    return got


stock = measured("st.trr")
hard, soft = math.sqrt(1.1920929e-07), math.sqrt(2 * 1.1920929e-07)
beyond = near >= soft
size = np.max([np.abs(v).max(axis=(0, 2)) for v in stock.values()], axis=0) + 1.0  # largest force of a molecule
print("%d molecules, closest bead below %.2e nm from the axis: %d, up to %.2e nm: %d, further away: %d; functions 1, 9, 4, 3, 5: %d, function 2 and restraints: %d; largest force %.3g kJ/(mol nm)"
      % (len(near), hard, (near < hard).sum(), soft, ((near >= hard) & ~beyond).sum(), beyond.sum(), ordinary.sum(), (~ordinary).sum(), size.max()))
a, b = stock["forces, virial only"][0], stock["forces, neither"][0]
print("stock itself: in %d molecules the forces of a step with the virial and of one without differ" % (np.abs(a - b).max(axis=1) / size > 1e-3).sum())
bad = 0
for program in programs:
    for way in ("ride", "apart"):
        env = dict(plain, GMX5X_TERMS=way, GMX5X_PAIRS=os.environ.get("GMX5X_PAIRS", "all"))
        run("us", [os.path.realpath(program), "-s", "md.tpr", "-deffnm", "us"], env)
        ours, line = measured("us.trr"), []
        for what in ours:
            off = np.where(np.isfinite(ours[what]).all(axis=(0, 2)), np.abs(ours[what] - stock[what]).max(axis=(0, 2)) / size, np.inf)
            wrong, must = off > 1e-3, beyond | (ordinary & (what == FORCES[2][0])) if SOFT else np.ones(len(near), bool)
            bad += int((wrong & must).sum())
            line.append(f"{what}: " + ", ".join(f"{t} {int(wrong[g].sum())} of {g.sum()} differ" for t, g in (("ordinary", ordinary), ("function 2 and restraints", ~ordinary)))
                        + (f", beyond the limit {int(wrong[beyond].sum())}" if wrong.any() else "") + f" (largest {off.max():.1e})")
        print(f"{pathlib.Path(program).name}, terms {way}\n  " + "\n  ".join(line))
print("FAIL" if bad else "PASS")
sys.exit(bad != 0)
