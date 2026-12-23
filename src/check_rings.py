#!/usr/bin/env python3
"""Do the constraints of a bulk system match what V76.1 was certified with? Reads the output of `gmx dump -s`.

Usage:  gmx dump -s prod.tpr 2>/dev/null | python3 check_rings.py
        python3 check_rings.py a.dump b.dump ...

It checks ONLY the conditions on constraints and rigid rings. All other conditions of the certificate still apply.
Rings in a system without any charged bead are covered only from V76.1 on: with a pressure tolerance of 0.5 bar, V73 failed the
energy drift test with such rings (SURF1149), and V76 failed it in neutral bulk without rings (System B).

Exit code: 0 = no constraints, or rings as certified; 1 = not covered; 2 = input not readable.
"""
import collections
import re
import sys

MIN_BEADS, MAX_TYPES = 32768, 16


def read(lines):
    """Molecule blocks, for every molecule type its charges and interactions, and the electrostatics"""
    blocks, types, cur, ntypes, total, coulomb, end = [], {}, None, None, None, None, False
    for l in lines:
        if m := re.match(r"\s+atom\[\s*\d+\]=\{type=.*?\bq=\s*([-+.\deE]+)", l):
            types[cur]["q"].append(float(m[1]))
        elif m := re.match(r"\s+\d+ type=\d+ \((\w+)\)((?:\s+\d+)+)\s*$", l):
            types[cur]["inter"].append((m[1], tuple(map(int, m[2].split()))))
        elif m := re.match(r"\s+moltype\s+=\s+(\d+)", l):
            blocks.append([int(m[1]), None])
        elif m := re.match(r"\s+#molecules\s+=\s+(\d+)", l):
            blocks[-1][1] = int(m[1])
        elif m := re.match(r"\s+moltype \((\d+)\):", l):
            cur = int(m[1])
            types[cur] = {"name": "?", "q": [], "inter": []}
        elif (m := re.match(r'\s+name="(.*)"\s*$', l)) and cur is not None and types[cur]["name"] == "?":
            types[cur]["name"] = m[1]
        elif m := re.match(r"\s+atnr=(\d+)", l):
            ntypes = int(m[1])
        elif m := re.match(r"\s+#atoms\s+=\s+(\d+)", l):
            total = int(m[1])
        elif m := re.match(r"\s+coulombtype\s+=\s+(\S+)", l):
            coulomb = m[1]
        elif l.startswith("Group statistics"):
            end = True
    if not end or not blocks or ntypes is None or total is None or coulomb is None or any(n is None or t not in types for t, n in blocks):
        raise ValueError("this is not the complete output of gmx dump -s")
    if sum(n * len(types[t]["q"]) for t, n in blocks) != total:
        raise ValueError("the number of beads does not add up")
    return blocks, types, ntypes, total, coulomb


def groups(pairs):
    """Connected groups of constraints: (beads, constraints)"""
    near = collections.defaultdict(set)
    for a, b in pairs:
        near[a].add(b)
        near[b].add(a)
    left, out = set(near), []
    while left:
        todo, g = [left.pop()], set()
        while todo:
            a = todo.pop()
            g.add(a)
            todo += near[a] - g
        left -= g
        out.append((len(g), sum(a in g for a, _ in pairs)))
    return out


def judge(blocks, types, ntypes, total, coulomb):
    used = [(n, types[t]) for t, n in blocks if n > 0]
    names = {k for _, t in used for k, _ in t["inter"]}
    charged = sum(n * sum(q != 0 for q in t["q"]) for n, t in used)
    rings, bad = 0, []
    if not names & {"CONSTR", "CONSTRNC", "SETTLE"}:
        return True, "no constraints: this check does not apply"
    for n, t in used:
        pairs = [a for k, a in t["inter"] if k in ("CONSTR", "CONSTRNC")]
        if len({frozenset(p) for p in pairs}) != len(pairs):
            bad.append(f"molecule {t['name']}: the same two beads are constrained twice")
        for beads, cons in groups(pairs):
            if (beads, cons) == (3, 3):
                rings += n
            else:
                bad.append(f"molecule {t['name']}: a group of {beads} beads with {cons} constraints is not a closed ring of three")
    for k in sorted(names):
        if k.startswith("VSITE"):
            bad.append(f"virtual sites ({k})")
        elif k in ("SETTLE", "CONSTRNC"):
            bad.append(f"{k}: V76 refuses this type")
    dihedrals = bool(names & {"PDIHS", "PIDIHS"})
    if not charged and dihedrals:
        bad.append("no charged beads, but proper dihedrals: not tested together with rings")
    if not charged and coulomb != "Reaction-Field":
        bad.append(f"no charged beads, and coulombtype {coulomb}: tested only with Reaction-Field")
    if total < MIN_BEADS:
        bad.append(f"{total} beads: fewer than {MIN_BEADS}")
    if ntypes > MAX_TYPES:
        bad.append(f"{ntypes} bead types: more than {MAX_TYPES}")
    if bad:
        return False, "NOT COVERED: " + "; ".join(dict.fromkeys(bad))
    row = "row 2c, needs screen_dihedrals.py" if dihedrals else "row 2b" if charged else "neutral, V76.1 or later only"
    return True, f"rings as certified ({row}): {rings} rings, {charged} charged beads, {total} beads, {ntypes} types"


def main():
    worst = 0
    for name in sys.argv[1:] or ["-"]:
        try:
            with (sys.stdin if name == "-" else open(name)) as f:
                ok, text = judge(*read(f))
            worst = max(worst, 0 if ok else 1)
        except (OSError, ValueError, KeyError, IndexError, UnicodeDecodeError) as e:
            worst, text = 2, f"NOT READABLE: {e}"
        print(text if name == "-" else f"{name}: {text}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
