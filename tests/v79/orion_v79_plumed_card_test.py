#!/usr/bin/env python3
"""CG-V79: centres, gyration tensors and contacts that PLUMED leaves to the card, against PLUMED's own calculation (ORION)

  orion_v79_plumed_card_test.py PROGRAM OUT [values | forces | stays | restarts | VARIABLE ...]

PROGRAM         tests/v79/orion_v79_md.cu, built with -DWITH_PLUMED tests/v79/orion_v79_plumed.cpp
PLUMED_KERNEL   a PLUMED with our patch for the card
values   all variables together, 60 steps with new lists and new orders: PLUMED calculates everything itself, too, in every step (GMX5X_PLUMED_CARD=2)
forces   each variable by itself under a force: three steps with the card and three without (GMX5X_PLUMED_CARD=0)
stays    what the card can't do has to stay with PLUMED, and nothing may change then
restarts a run that starts again from step 30 goes on with the same bits, although PLUMED begins with its comparison again
"""
import os, pathlib, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orion_v79_plumed_test as base
from orion_v79_stock_parity import ENV, SEMI, read_trr, run

GROUPS = "UNITS LENGTH=nm ENERGY=kj/mol TIME=ps\nWHOLEMOLECULES ENTITY0=1-30\nA: GROUP ATOMS=1-30\nB: GROUP ATOMS=31-230\nC: GROUP ATOMS=1-230\n"
CENTRES = "a: COM ATOMS=A\nb: COM ATOMS=B\n"
WEIGHTS = ",".join(str(1 + (7 * k) % 5) for k in range(30))
VARIABLES = {  # name: (lines of PLUMED, arguments with a force, slopes, labels that the card has to take)
    "com": (CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n", "v.x,v.y,v.z", "300,-200,500", "a b"),
    "distance": (CENTRES + "v: DISTANCE ATOMS=a,b\n", "v", "700", "a b"),
    "angle": (CENTRES + "c: CENTER ATOMS=231-260\nv: ANGLE ATOMS=a,b,c\n", "v", "900", "a b c"),
    "torsion": (CENTRES + "c: CENTER ATOMS=231-260\nd: CENTER ATOMS=300\nv: TORSION ATOMS=a,b,c,d\n", "v", "900", "a b c d"),
    "fixed_point": (CENTRES + "f: FIXEDATOM AT=2.0,3.0,1.0\nv: DISTANCE ATOMS=a,f COMPONENTS\nw: DISTANCE ATOMS=b,f COMPONENTS\n", "v.x,v.y,w.z", "300,-200,500", "a b"),
    "weights": (f"a: CENTER ATOMS=A WEIGHTS={WEIGHTS}\nb: CENTER ATOMS=B MASS\nv: DISTANCE ATOMS=a,b COMPONENTS\n", "v.x,v.y,v.z", "300,-200,500", "a b"),
    "zbead": ("b: COM ATOMS=B\nv: ZDISTANCES GROUPA=b GROUPB=A LOWEST HIGHEST LOWMEM\n", "v.lowest,v.highest", "400,-300", "b"),
    **{t.lower(): (f"v: GYRATION TYPE={t} ATOMS=A\n", "v", s, "v") for t, s in
       (("RADIUS", "900"), ("TRACE", "0.5"), ("GTPC_1", "900"), ("GTPC_2", "900"), ("GTPC_3", "900"), ("ASPHERICITY", "900"), ("ACYLINDRICITY", "900"), ("KAPPA2", "5000"), ("RGYR_1", "900"),
        ("RGYR_2", "900"), ("RGYR_3", "900"))},
    "masses": ("v: GYRATION ATOMS=C MASS_WEIGHTED\na: COM ATOMS=C\nb: COM ATOMS=231-300\nd: DISTANCE ATOMS=a,b COMPONENTS\n", "v,d.x,d.y,d.z", "900,300,-200,500", "v a b"),
    "contacts": ("v: COORDINATION GROUPA=A GROUPB=B R_0=0.6 NN=6 MM=12 NLIST NL_CUTOFF=1.5 NL_STRIDE=10\n", "v", "40", "v"),
    "cut": ("v: COORDINATION GROUPA=A GROUPB=B SWITCH={RATIONAL R_0=0.55 NN=6 MM=12 D_MAX=0.80 NOSTRETCH} NLIST NL_CUTOFF=1.0 NL_STRIDE=10\n", "v", "40", "v"),
    "no_list": ("v: COORDINATION GROUPA=A GROUPB=B R_0=0.6\n", "v", "40", "v"),
    "one_group": ("v: COORDINATION GROUPA=C R_0=0.6 NN=8 MM=16 NLIST NL_CUTOFF=1.3 NL_STRIDE=7\n", "v", "20", "v"),
    "itself": ("v: COORDINATION GROUPA=C GROUPB=C R_0=0.55 NLIST NL_CUTOFF=1.2 NL_STRIDE=10\n", "v", "20", "v"),
    "odd": ("v: COORDINATION GROUPA=A GROUPB=B D_0=0.1 R_0=0.5 NN=5 MM=9 NLIST NL_CUTOFF=1.5 NL_STRIDE=10\n", "v", "40", "v"),
}
STAYS = {  # name: (lines, arguments, slopes, labels that the card may take, why)
    "nopbc": (CENTRES + "v: DISTANCE ATOMS=a,b NOPBC\n", "v", "700", ""),
    "pair": ("v: COORDINATION GROUPA=1-30 GROUPB=31-60 PAIR R_0=2.6\n", "v", "40", ""),
    "exponential": ("v: COORDINATION GROUPA=A GROUPB=B SWITCH={EXP R_0=0.6 D_MAX=1.5} NLIST NL_CUTOFF=1.5 NL_STRIDE=10\n", "v", "40", ""),
    "centre_of_centres": (CENTRES + "c: CENTER ATOMS=a,b\nv: DISTANCE ATOMS=c,300\n", "v", "700", ""),
    "unknown_action": (CENTRES + "v: DISTANCE ATOMS=a,b\nw: FIT_TO_TEMPLATE REFERENCE=ref.pdb TYPE=SIMPLE\n", "v", "700", ""),
    "position": (CENTRES + "p: POSITION ATOM=a\nv: DISTANCE ATOMS=a,b\n", "v,p.x", "700,300", "b"),
}
LONG = {"nsteps": "60", "nstlist": "10", "nsttcouple": "10", "nstpcouple": "10", "nstcomm": "10", "nstcalcenergy": "10", "nstenergy": "20", "nstlog": "20", "nstxout": "30", "nstvout": "30", "nstfout": "30"}


def go(program, out, part, script, card, *options, ok=True):
    (out / part).mkdir(exist_ok=True)
    (out / part / "plumed.dat").write_text(script)
    for f in ("COLVAR", "md.plumed.log"):
        if (out / part / f).exists():
            (out / part / f).replace(out / part / f"old_{f}")
    ENV["GMX5X_PLUMED_CARD"] = str(card)
    code = run(out / part, "log", program, "-s", "../md.tpr", "-deffnm", "md", "-plumed", "plumed.dat", *options, ok=ok)
    del ENV["GMX5X_PLUMED_CARD"]
    log = out / part / "md.plumed.log"
    return code, (out / part / "log.txt").read_text(), log.read_text() if log.exists() else ""


def taken(log):
    return {w for line in re.findall(r"The engine calculates on its card:(.*)", log) for w in line.split()} - {"nothing"}


def values(program, root):
    lines, labels = [], []
    for k, (name, (text, args, slopes, card)) in enumerate(VARIABLES.items()):
        for label in sorted({l.split(":")[0] for l in text.splitlines()}, key=len, reverse=True):
            text = re.sub(rf"(?<![\w.]){label}(?=[:,. \n]|$)", f"{name}_{label}", text)
        lines.append(text)
        labels += [f"{name}_{l}" for l in card.split()]
    script = GROUPS + "".join(lines) + "PRINT ARG=* FILE=COLVAR FMT=%.9g\n"
    out    = base.prepare(root, "values", script, "cube", {**SEMI, **LONG})
    code, text, log = go(program, out, "both", script, 2)
    yield code == 0, "all variables, every step calculated twice", text.strip().splitlines()[-1][:120]
    yield taken(log) == set(labels), f"the card has all {len(labels)} of them", " ".join(sorted(set(labels) ^ taken(log)))
    count, worst = {}, {}
    for label, here, there in re.findall(r"(\w+): (\S+) here, (\S+) on the engine's card", log):
        count[label] = count.get(label, 0) + 1
        worst[label] = max(worst.get(label, 0.0), abs(float(here) - float(there)) / max(1.0, abs(float(here))))
    for label, far in re.findall(r"(\w+): \S+ \S+ \S+ here, (\S+) nm from there on the engine's card", log):
        count[label] = count.get(label, 0) + 1
        worst[label] = max(worst.get(label, 0.0), float(far))
    yield all(count.get(l) == 61 for l in labels), "each one in all 61 steps", " ".join(f"{l}:{count.get(l)}" for l in labels if count.get(l) != 61)
    most = max(worst, key=worst.get) if worst else "none"
    yield bool(worst) and worst[most] < 1e-9, "largest difference", f"{worst.get(most, 9):.1e} ({most})"


def forces(program, root, name, lines, args, slopes, card, shape="cube", settings=SEMI):
    n      = len(args.split(","))
    script = GROUPS + lines + f"r: RESTRAINT ARG={args} AT={','.join(['0'] * n)} SLOPE={slopes}\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"
    out    = base.prepare(root, name, script, shape, settings)
    (out / "with").mkdir(exist_ok=True), (out / "without").mkdir(exist_ok=True)
    if "ref.pdb" in script:
        for part in ("with", "without"):
            (out / part / "ref.pdb").write_text("ATOM      1  X   RES     1       1.000   1.000   1.000  1.00  1.00\nEND\n")
    a, text, log = go(program, out, "with", script, 1)
    b, other, no = go(program, out, "without", script, 0)
    run(out, "free", program, "-s", "md.tpr", "-deffnm", "free")
    notes = []
    if taken(log) != set(card.split()):
        notes.append(f"the card has {taken(log)} instead of {card.split()}")
    if taken(no):
        notes.append(f"GMX5X_PLUMED_CARD=0, but the card has {taken(no)}")
    f, g, free = (read_trr(out / p) for p in ("with/md.trr", "without/md.trr", "free.trr"))
    far = [max(abs(p[k] - q[k]).max() for p, q in zip(f, g)) for k in ("x", "v", "f")]
    size, bias = max(abs(q["f"]).max() for q in g), max(abs(q["f"] - r["f"]).max() for q, r in zip(g, free))
    p, q = base.energies(out / "with"), base.energies(out / "without")
    pressure = max(abs(s[k] - t[k]) for s, t in zip(p, q) for k in t if k.startswith("Pres"))
    c, d = base.table(out / "with/COLVAR"), base.table(out / "without/COLVAR")
    numbers = (abs(c - d) / np.maximum(1.0, abs(d))).max() if c.shape == d.shape and c.size else 9.0
    if len(f) != len(g) or len(g) < 3:
        notes.append(f"{len(f)} and {len(g)} frames")
    for what, value, limit in (("x", far[0], 1e-6), ("v", far[1], 1e-6), ("f", far[2] / size, 1e-6), ("pressure", pressure, 0.02), ("COLVAR", numbers, 1e-6)):
        if not value <= limit:
            notes.append(f"{what}: {value:.1e} instead of at most {limit:.0e}")
    if bias < 1.0:
        notes.append(f"the bias does nothing: {bias:.1e}")
    return not notes, name, f"x {far[0]:.1e} v {far[1]:.1e} f {far[2]:.1e} of {size:.0f} (bias {bias:.0f}), pressure {pressure:.1e} bar, COLVAR {numbers:.1e}" + "".join("\n       " + n for n in notes)


def restarts(program, root):
    lines  = GROUPS + "".join(re.sub(r"\bv\b", f"v{k}", VARIABLES[n][0].replace(CENTRES, "")) for k, n in enumerate(("distance", "gtpc_1", "contacts", "cut", "itself", "odd")))
    script = lines.replace("v0:", CENTRES + "v0:") + "r: RESTRAINT ARG=v0,v1,v2,v3,v4,v5 AT=0,0,0,0,0,0 SLOPE=700,900,40,40,20,40\nPRINT ARG=* FILE=COLVAR FMT=%.9g\n"
    out    = base.prepare(root, "restarts", script, "cube", {**SEMI, **LONG, "tau-p": "100"})
    code, text, log = go(program, out, "with", script, 1, "-restart", "30", ok=False)
    yield code == 0 and "restart at step 30: same bits" in text, "a restart at step 30: same bits", " ".join(text.strip().splitlines()[-1:])[:150]
    yield taken(log) == {"a", "b", *(f"v{k}" for k in range(1, 6))}, "with all variables on the card", " ".join(sorted(taken(log)))


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    program, root = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
    names, failed, count = sys.argv[3:] or ["values", "forces", "stays", "restarts"], 0, 0

    def results():
        for name in names:
            if name in ("values", "restarts"):
                yield from (values if name == "values" else restarts)(program, root)
            for n, v in {**(VARIABLES if name == "forces" else STAYS if name == "stays" else {}), **{k: v for k, v in {**VARIABLES, **STAYS}.items() if k == name}}.items():
                try:
                    yield forces(program, root, n, *v)
                except (RuntimeError, ValueError, IndexError) as e:
                    yield False, n, str(e)[-300:]
            if name == "stays":
                yield forces(program, root, "tilted", CENTRES + "v: DISTANCE ATOMS=a,b COMPONENTS\n", "v.x,v.y,v.z", "300,-200,500", "", "dodecahedron", {"pcoupl": "Berendsen"})
    for good, what, more in results():
        print("ok  " if good else "FAIL", f"{what:46s} {more}", flush=True)
        failed += not good
        count += 1
    print(f"{'FAIL' if failed else 'PASS'}: {count - failed} of {count}")
    return failed != 0


if __name__ == "__main__":
    sys.exit(main())
