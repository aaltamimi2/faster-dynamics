#!/usr/bin/env python3
"""CG-V79, inputs that the importer turns into others (ORION): against stock in double precision, two steps, as in orion_v79_stock_parity.py

  orion_v79_between_test.py PROGRAM OUT [CASE ...]

between    [ intermolecular_interactions ]: harmonic and restraint potentials, angles, torsions between single beads, one pair almost half a box apart
periodic   periodic-molecules = yes: a chain that is bonded to itself through the side of the box, once with bonds, once with constraints
shake      constraint-algorithm = shake: chains and triangles; we solve them with LINCS. shake-start: velocities that don't fit the constraints yet, only for gmx mdrun, which corrects
           them in front of our loop (part `between` of orion_v79_mdrun_test.py)
p3m        coulombtype = P3M-AD
state-b    a topology with a state B (types, charges, masses, bonds, constraints), while free-energy = no: state A counts
refused    interactions between molecules in a tilted box; SHAKE with a tetrahedron of constraints; CMAP, in files of format 122 and of today
"""
import pathlib, re, sys
import numpy as np
import orion_v79_stock_parity as P

HOLD = {"continuation": "yes", "gen-vel": "no", "lincs-order": "8", "lincs-iter": "2"}
P.CASES = {
    "between": ("cube", True, {}), "between-brick": ("brick", True, {**P.SEMI, "pcoupl": "Berendsen"}),
    "periodic": ("cube", True, {"periodic-molecules": "yes"}), "periodic-hexagonal": ("hexagonal", True, {"periodic-molecules": "yes", **P.SEMI}),
    "periodic-constraints": ("cube", True, {"periodic-molecules": "yes", **HOLD}),
    "shake": ("cube", True, {**HOLD, "lincs-order": "4", "lincs-iter": "1", "constraint-algorithm": "shake", "shake-tol": "1e-11"}),
    "shake-skewed": ("skewed", True, {**HOLD, "constraint-algorithm": "shake", "shake-tol": "1e-11", **P.SEMI}),
    "state-b": ("cube", True, {**HOLD}),
    "p3m": ("cube", True, {"coulombtype": "P3M-AD", "epsilon-r": "15", "pme-order": "8", "fourierspacing": "0.07", "ewald-rtol": "1e-5"}),
}
START = {"shake-start": ("cube", True, {"constraint-algorithm": "shake", "shake-tol": "1e-6"})}
P.CASES.update(START)
HELD = {"x": 4e-6, "v": 2e-4, "p": 0.1}  # constraints: both solvers stop somewhere
LINCS = {"periodic-constraints": "8/2", "state-b": "8/2", **{k: "8/3" for k in ("shake", "shake-skewed", "shake-start")}}  # what the line GMX5X_PATH has to say: more than the input asks for in place of SHAKE


def beads(out):
    lines = (out / "start.gro").read_text().splitlines()
    n = int(lines[1])
    x = np.array([[float(l[20 + 12 * k:32 + 12 * k]) for k in range(3)] for l in lines[2:2 + n]])
    b = [float(v) for v in lines[2 + n].split()]
    return lines, x, np.array([[b[0], 0, 0], [b[5], b[1], 0], [b[7], b[8], b[2]]])


def apart(x, box, i, j):
    d = x[j] - x[i]
    for k in (2, 1, 0):
        d = d - np.rint(d[..., k:k + 1] / box[k, k]) * box[k]
    return d


def distance(x, box, i, j):
    return float(np.linalg.norm(apart(x, box, i, j)))


def near(x, box, i, taken, low=0.4, high=0.75):
    """The nearest bead of i that is free and not too close"""
    r = np.linalg.norm(apart(x, box, i, np.arange(len(x))), axis=1)
    return next(int(j) for j in np.argsort(r) if j not in taken and low < r[j] < high)


def walk(x, box, start, n, taken):
    while start in taken:
        start += 1
    path = [start]
    taken.add(start)
    while len(path) < n:
        path.append(near(x, box, path[-1], taken))
        taken.add(path[-1])
    return path


def between(out):
    _, x, box = beads(out)
    taken, lines = set(), ["[ intermolecular_interactions ]", "[ bonds ]"]
    for start in (5, 100, 200):
        i, j = walk(x, box, start, 2, taken)
        lines.append(f"{i + 1} {j + 1} 6 {0.9 * distance(x, box, i, j):.4f} 1250")
        i, j = walk(x, box, start + 20, 2, taken)
        lines.append(f"{i + 1} {j + 1} 10 0.2 0.3 0.4 500")
    r = np.linalg.norm(apart(x, box, 7, np.arange(len(x))), axis=1)
    far = int(np.argmax(np.where(r < 0.47 * min(np.diag(box)), r, 0)))
    lines += [f"8 {far + 1} 6 {0.95 * r[far]:.4f} 200", "[ angles ]"]
    for start, kind in ((50, "1 110 80"), (150, "2 120 45"), (250, "2 140 25")):
        lines.append(" ".join(str(k + 1) for k in walk(x, box, start, 3, taken)) + f" {kind}")
    lines.append("[ dihedrals ]")
    for start, kind in ((70, "1 30 3 1"), (170, "2 10 50"), (270, "1 180 2 2")):
        lines.append(" ".join(str(k + 1) for k in walk(x, box, start, 4, taken)) + f" {kind}")
    with open(out / "topol.top", "a") as f:
        f.write("\n".join(lines) + "\n")
    return f"{len(lines) - 4} terms, one over {r[far]:.2f} nm"


def molecules(out, parts):
    """Makes molecules of single NET_1 beads. parts: (name, list of beads, text of the topology with one-based numbers)"""
    lines, x, box = beads(out)
    first = [k for _, group, _ in parts for k in group]
    order = first + [k for k in range(len(x)) if k not in set(first)]
    top = (out / "topol.top").read_text()
    whole = int(re.search(r"\nNET_1 (\d+)\n", top.split("[ molecules ]")[1])[1])
    assert max(first) < whole and len(set(first)) == len(first)
    text = "".join(f"[ moleculetype ]\n{name} 1\n[ atoms ]\n" + "".join(f"{k + 1} A 1 {name[:5]} B {k + 1} 0.0 72.0\n" for k in range(len(group))) + body for name, group, body in parts)
    head, tail = top.split("[ system ]")
    tail = tail.replace(f"NET_1 {whole}\n", "".join(f"{name} 1\n" for name, _, _ in parts) + f"NET_1 {whole - len(first)}\n")
    (out / "topol.top").write_text(head + text + "[ system ]" + tail)
    (out / "start.gro").write_text("\n".join(lines[:2] + [lines[2 + k] for k in order] + lines[2 + len(x):]) + "\n")


def periodic(out, held):
    """A chain along x whose last bead is bonded to the first one through the side of the box"""
    _, x, box = beads(out)
    n, single = round(box[0, 0] / 0.5), len([1 for l in (out / "start.gro").read_text().splitlines() if l[5:10].strip() == "NET_1"])
    line, chain = np.array([0.0, box[1, 1] / 2, box[2, 2] / 2]), []
    for k in range(n):
        place = line + np.array([(k + 0.5) / n * box[0, 0], 0, 0])
        r = np.linalg.norm(apart(np.vstack([x, place]), box, len(x), np.arange(single)), axis=1)
        chain.append(next(int(j) for j in np.argsort(r) if j not in chain))
    pairs = [(k, (k + 1) % n) for k in range(n)]
    length = [distance(x, box, chain[a], chain[b]) for a, b in pairs]
    if held:
        body = "[ constraints ]\n" + "".join(f"{a + 1} {b + 1} 1 {l:.9f}\n" for (a, b), l in zip(pairs, length))
    else:
        body = "[ bonds ]\n" + "".join(f"{a + 1} {b + 1} 1 {0.95 * l:.5f} 2500\n" for (a, b), l in zip(pairs, length)) + "[ angles ]\n" \
               + "".join(f"{k + 1} {(k + 1) % n + 1} {(k + 2) % n + 1} 2 150 30\n" for k in range(n)) + "[ dihedrals ]\n" + "".join(f"{k + 1} {(k + 1) % n + 1} {(k + 2) % n + 1} {(k + 3) % n + 1} 1 20 1.5 1\n" for k in range(0, n, 2))
    turn = sum(apart(x, box, chain[a], chain[b]) for a, b in pairs)
    assert abs(turn[0] - box[0, 0]) < 1e-6, turn  # once through the box
    molecules(out, [("LINE", chain, body)])
    return f"{n} beads, bonded once around the box"


def shake(out, whole=False):
    _, x, box = beads(out)
    single = len([1 for l in (out / "start.gro").read_text().splitlines() if l[5:10].strip() == "NET_1"])
    x, taken, parts = x[:single], set(), []
    for start in (3, 60, 120):
        c = walk(x, box, start, 4, taken)
        parts.append((f"CHAIN{len(parts)}", c, "[ constraints ]\n" + "".join(f"{k + 1} {k + 2} 1 {distance(x, box, c[k], c[k + 1]):.9f}\n" for k in range(3))))
    for start in (30, 90):
        a = walk(x, box, start, 2, taken)
        r = np.linalg.norm(apart(x, box, a[0], np.arange(single)), axis=1) + np.linalg.norm(apart(x, box, a[1], np.arange(single)), axis=1)
        for _ in range(2 if whole else 1):
            a.append(next(int(j) for j in np.argsort(r) if j not in taken))
            taken.add(a[-1])
        parts.append((f"RING{len(parts)}", a, "[ constraints ]\n" + "".join(f"{i + 1} {j + 1} 1 {distance(x, box, a[i], a[j]):.9f}\n" for i in range(len(a)) for j in range(i))))
    molecules(out, parts)
    return f"{len(parts)} molecules"


def state_b(out):
    _, x, box = beads(out)
    single = len([1 for l in (out / "start.gro").read_text().splitlines() if l[5:10].strip() == "NET_1"])
    x, taken, parts = x[:single], set(), []
    for start in (3, 60, 120):
        c = walk(x, box, start, 4, taken)
        l = [distance(x, box, c[k], c[k + 1]) for k in range(3)]
        parts.append((f"CHAIN{len(parts)}", c, f"[ bonds ]\n1 2 1 {0.95 * l[0]:.5f} 1250 0.60 4000\n2 3 2 {l[1]:.5f} 3000 0.40 9000\n[ constraints ]\n3 4 1 {l[2]:.9f} {0.9 * l[2]:.9f}\n"
                      "[ angles ]\n1 2 3 2 120 25 90 80\n[ dihedrals ]\n1 2 3 4 1 30 2 1 90 7 1\n"))
    molecules(out, parts)
    top = (out / "topol.top").read_text()
    head, tail = top.split("[ moleculetype ]\nCHAIN0")
    assert head.count("1 C 1 ION_1 B 1 1.0 54.0") == 1
    head = head.replace("1 C 1 ION_1 B 1 1.0 54.0", "1 C 1 ION_1 B 1 1.0 54.0 B 0.25 90.0")
    tail = re.sub(r"\n(\d) A 1 (CHAIN?) B (\d) 0.0 72.0", r"\n\1 A 1 \2 B \3 0.0 72.0 D 0.5 36.0", tail)
    (out / "topol.top").write_text(head + "[ moleculetype ]\nCHAIN0" + tail)
    assert tail.count(" D 0.5 36.0") == 12
    return "3 chains and all ions have a state B"


def cmap(out):
    """A chain of five beads with a correction map: only to be refused by its name, whatever the version of the file"""
    _, x, box = beads(out)
    single = len([1 for l in (out / "start.gro").read_text().splitlines() if l[5:10].strip() == "NET_1"])
    c = walk(x[:single], box, 3, 5, set())
    molecules(out, [("CHAIN", c, "[ bonds ]\n" + "".join(f"{k + 1} {k + 2} 1 0.5 1250\n" for k in range(4)) + "[ cmap ]\n1 2 3 4 5 1\n")])
    top = (out / "topol.top").read_text()
    grid = "\\\n".join(" ".join(f"{0.1 * ((7 * i + 3 * k) % 5):.1f}" for k in range(12)) for i in range(12))
    (out / "topol.top").write_text(top.replace("[ moleculetype ]", "[ cmaptypes ]\nA A A A A 1 12 12\\\n" + grid + "\n[ moleculetype ]", 1))
    return "a chain with CMAP"


CHANGE = {"refused-cmap": cmap, "refused-cmap-now": cmap, "state-b": state_b, "between": between, "between-brick": between, "periodic": lambda o: periodic(o, False), "periodic-hexagonal": lambda o: periodic(o, False), "periodic-constraints": lambda o: periodic(o, True),
          "shake": shake, "shake-skewed": shake, "shake-start": shake, "p3m": lambda o: "", "refused-between": between, "refused-shake": lambda o: shake(o, True)}
plain = P.make_system


def make(out, shape, charged, seed=7):
    plain(out, shape, charged, seed)
    SAID[out.name] = CHANGE[out.name](out)
    if out.name not in P.CASES or P.CASES[out.name][2].get("gen-vel") != "no":
        return
    lines = (out / "start.gro").read_text().splitlines()  # constraints hold in these positions, and grompp makes velocities only for a start without them
    n = int(lines[1])
    v = np.random.default_rng(seed).normal(0.0, (2.494 / 60.0) ** 0.5, (n, 3))
    (out / "start.gro").write_text("\n".join(lines[:2] + [l + "".join(f"{c:12.8f}" for c in w) for l, w in zip(lines[2:2 + n], v)] + lines[2 + n:]) + "\n")


SAID = {}
P.make_system = make


def main():
    program, root = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    names, failed = sys.argv[3:] or [*(k for k in P.CASES if k not in START), "refused"], 0
    print(f"{'case':22s}" + "".join(f"{k:>10s}" for k in P.LIMIT))
    for name in names:
        if name == "refused":
            for case, shape, change, word, stock in (("refused-between", "dodecahedron", {}, "intermolecular", P.GMX), ("refused-shake", "cube", {**HOLD, "constraint-algorithm": "shake"}, "constraint-algorithm", P.GMX),
                                                     ("refused-cmap", "cube", {}, "interaction", P.GMX), ("refused-cmap-now", "cube", {}, "interaction", P.NEW)):
                out = root / case
                out.mkdir(parents=True, exist_ok=True)
                make(out, shape, True)
                P.grompp(out, change, stock=stock)
                code, text = P.run(out, "ours", program, "-s", "md.tpr", "-deffnm", "us", ok=False), (out / "ours.txt").read_text()
                good = code == 3 and f"refused: {word}:" in text and not (out / "us.trr").exists()
                failed += not good
                print(f"{case:22s} exit {code}: " + next((l for l in text.splitlines() if "refused" in l), "no refusal")[:170] + f"  {'PASS' if good else 'FAIL'}", flush=True)
            continue
        limits = dict(P.LIMIT)
        if "constraints" in name or "shake" in name or name == "state-b":
            P.LIMIT.update(HELD)
        if name == "p3m":
            P.LIMIT.update({"f0": 2e-5, "E": 1e-5, "p": 0.05})  # the meshes of both programs
        try:
            worst, bad = P.case(program, root, name)
            path = re.search(r"GMX5X_PATH .*", "".join(f.read_text(errors="replace") for f in (root / name / "ours.txt", root / name / "us.log") if f.exists()))
            runs = path and re.search(r" lincs=(\S+)", path[0])
            if not path or (runs and runs[1]) != LINCS.get(name):
                bad.append(f"the log says lincs={runs and runs[1]} instead of {LINCS.get(name)}" if path else "no line GMX5X_PATH")
            log = root / name / "us.log"  # of mdrun: GROMACS's own SHAKE may give up at the start if shake-tol is too small for single precision, and then nothing else says why
            if log.exists() and ("GROMACS's own SHAKE" in log.read_text(errors="replace")) != (name in START):
                bad.append("the note about shake-tol at the start is missing" if name in START else "a note about shake-tol that doesn't belong here")
            text = "".join(f"{v:10.1e}" for v in worst.values())
        except Exception as e:
            text, bad = "", [str(e)[:500]]
        P.LIMIT.clear(), P.LIMIT.update(limits)
        failed += bool(bad)
        print(f"{name:22s}{text}  {SAID.get(name, '')}  {'FAIL' if bad else 'PASS'}" + "".join(f"\n      {b}" for b in bad[:6]), flush=True)
    print(f"FAIL: {failed}" if failed else "PASS")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
