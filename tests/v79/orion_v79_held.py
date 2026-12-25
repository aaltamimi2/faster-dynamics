#!/usr/bin/env python3
"""CG-V79: made-up boxes with 1,734 charges and an excluded pair of charges on a constraint in every ring molecule. (ORION)

  orion_v79_held.py OUT [NAME ...]        minimization on the CPU (2 threads), no dynamics

  HELD_22    22 nm, 12 aggregates of about 48 molecules
  HELD_15    15 nm, 8 aggregates of about 72: the same molecules and charges, but a much faster step
  PLAIN_22, PLAIN_15   the control: the same boxes with the whole charge on one bead of each ring. 1,156 charges, still on constraints, but no excluded pair of charges.
  BOND_22, BOND_15     the control for the constraints: both half charges, but springs instead of constraints in the ring (10 fs)

OUT/NAME/ gets start.top, eq.tpr (5 fs, 100,000 steps from the minimized box with random velocities at 300 K) and prod.mdp, with which grompp makes the run input afterwards.
Runs of V77 with such a pair have stopped with 0x80000, others haven't. V78 has the same lists of charges, V79's universal loop has others.
Environment: MARTINI_ITP, FLUID and GMX as for validation/cg_v79_qual/archetypes.py, whose builder this uses.
"""
import math, os, pathlib, sys
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for folder in (HERE.parents[1] / "validation" / "cg_v79_qual", HERE):
    if (folder / "archetypes.py").exists():
        sys.path.insert(0, str(folder))
        break
import archetypes as a  # noqa: E402
import boxes  # noqa: E402

MOLECULES = 578
# as in the runs that stopped: grid method, eight steps between two shortenings of the lists are set at run time
PROD = {**boxes.PME, "tau-p": 12, "nstlog": 50000, "nstenergy": 50000, "nstxout-compressed": 0, "nsteps": 500000000, "ld-seed": 71001}
EQ = {**PROD, "dt": 0.005, "tau-p": 4, "nsteps": 100000, "nstlog": 10000}


def ring(half, how):
    """A ring of three beads with a tail of four. The charge is on the two beads away from the tail."""
    k = a.molecule("RAMPH_A", "TC5 TQ1 TQ1 C1 C1 C1 C1")
    k.beads[1][2], k.beads[2][2] = (0.5, 0.5) if half else (1, 0)
    d, h = 0.282, 0.282 * math.sqrt(3) / 2
    x = np.array([[0, 0, 0], [-d / 2, 0, h], [d / 2, 0, h], [0, 0, -0.40], [0, 0, -0.87], [0, 0, -1.34], [0, 0, -1.81]])
    a.rigid(k, range(3), x, how=how, force=30000)
    for i, j, r, f in ((0, 3, 0.40, 5000), (3, 4, 0.47, 3800), (4, 5, 0.47, 3800), (5, 6, 0.47, 3800)):
        a.tie(k, i, j, r, f)
    k.terms += [("angles", (1, 0, 3), "2 150 50"), ("angles", (2, 0, 3), "2 150 50"), ("angles", (0, 3, 4), "2 180 25"), ("angles", (3, 4, 5), "2 180 25"), ("angles", (4, 5, 6), "2 180 25")]
    a.exclude(k, (0, 1, 2, 3))
    return k, x


def box(edge, grid, half=True, how="constraints"):
    """Aggregates on a lattice, tails inwards."""
    def make():
        b = a.Builder(np.diag([edge] * 3), 115)
        kind, shape = ring(half, how)
        n = np.array(grid)
        centres = [(np.array(q) + 0.5 + 0.25 * (sum(q) % 2) * (n < 3)) / n * edge for q in np.ndindex(*grid)]
        for centre, members in zip(centres, np.array_split(np.arange(MOLECULES), len(centres))):
            radius = 1.81 + 0.40 * math.sqrt(len(members) / 4 / math.pi) # the tails' ends get about 0.4 nm each
            r = b.water - centre
            r -= edge * np.round(r / edge)
            b.free &= np.linalg.norm(r, axis=1) > radius - 0.3
            for w in a.fibonacci(len(members)):
                u = a.unit(np.cross(w, b.rng.normal(size=3)))
                b.put(kind, shape @ np.stack([u, np.cross(w, u), w]) + centre + radius * w)
        b.ions()
        return b.finish(), dict(boxes.PME), f"{MOLECULES} charged rings with tails in {len(centres)} aggregates"
    return make


SIZES = {"22": (22.0, (3, 2, 2)), "15": (15.0, (2, 2, 2))}
for size, (edge, grid) in SIZES.items():
    a.BOXES[f"HELD_{size}"] = box(edge, grid)
    a.BOXES[f"PLAIN_{size}"] = box(edge, grid, half=False)
    a.BOXES[f"BOND_{size}"] = box(edge, grid, how="bonds")


def start(folder, name):
    """eq.tpr from the minimized box, with velocities from the Maxwell distribution."""
    lines = (folder / "em.g96").read_text().split("\n")
    at = lines.index("POSITION") + 1
    end = lines.index("END", at)
    masses = {"SOLV": [72.0], "ION_P": [36.0], "ION_M": [36.0], "RAMPH_A": [36.0] * 3 + [72.0] * 4}
    top = (folder / "start.top").read_text().split("[ molecules ]\n")[1].split()
    m = np.concatenate([np.tile(masses[k], int(c)) for k, c in zip(top[::2], top[1::2])])
    if len(m) != end - at:
        sys.exit(f"{name}: {len(m)} masses for {end - at} beads")
    v = np.random.default_rng(7100).normal(size=(len(m), 3)) * np.sqrt(0.00831446 * 300 / m)[:, None]
    v -= (v * m[:, None]).sum(0) / m.sum()
    velocity = [f"{s[:24]}{p[0]:15.9f}{p[1]:15.9f}{p[2]:15.9f}" for s, p in zip(lines[at:end], v)]
    rest = lines[end + 1:]
    if "VELOCITY" in rest:
        rest = rest[rest.index("END", rest.index("VELOCITY")) + 1:]
    (folder / "eq.g96").write_text("\n".join(lines[:end + 1] + ["VELOCITY"] + velocity + ["END"] + rest))
    slow = {"dt": 0.01} if name.startswith("BOND") else {}
    for stage, more in (("prod", {**PROD, **slow}), ("eq", EQ)):
        (folder / f"{stage}.mdp").write_text("".join(f"{k} = {v}\n" for k, v in a.settings({}, more).items()))
    boxes.gmx("grompp", "-f", folder / "eq.mdp", "-c", folder / "eq.g96", "-p", folder / "start.top", "-o", folder / "eq.tpr", "-po", folder / "out.mdp", "-maxwarn", 1)
    (folder / "out.mdp").unlink()


def main():
    a.FORCE = a.Parameters(os.environ["MARTINI_ITP"])
    source = boxes.read(os.environ["FLUID"])
    a.FLUID = source.x, np.diag(source.h)
    out = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:] or ["HELD_15", "HELD_22"]:
        a.build(out, name)
        start(out / name, name)
        print(name, "ready", flush=True)


if __name__ == "__main__":
    main()
