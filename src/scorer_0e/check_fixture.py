#!/usr/bin/env python3
"""Is this input file suitable for the part of Phase 0E that its molecule stands for? Reads the output of `gmx dump -s`.

usage: gmx dump -s prod.tpr 2>/dev/null | python3 check_fixture.py MOLECULE
       MOLECULE = SURF1149 (neutral, rings), SURF102 (charged, rings) or SURF103 (charged, no constraints)

Exit code: 0 = suitable, 1 = not suitable, 2 = input not readable. The stiffness of the molecule is checked separately (fast_modes.py).
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_rings as R  # noqa: E402

MOLECULES = {"SURF1149": (False, True), "SURF102": (True, True), "SURF103": (True, False)}      # charges, rings
ALLOWED = {"BONDS", "ANGLES", "IDIHS", "CONSTR"}      # bonds and angles of type 1, impropers of type 2
MAX_BEADS, MAX_CHARGED, MAX_Q, MIN_RINGS = 113830, 16384, 4.0, 100
WANT = {"integrator": "md", "dt": 0.02, "cutoff-scheme": "Verlet", "rvdw": 1.1, "rcoulomb": 1.1, "epsilon-r": 15, "ref-t": 300}
LINCS = {"lincs-order": 8, "lincs-iter": 2, "lincs-warnangle": 90}


def same(got, want):
    try:
        return abs(float(got) - want) < 1e-6
    except (TypeError, ValueError):
        return got == want


def judge(lines, molecule):
    charges, rings = MOLECULES[molecule]
    blocks, types, ntypes, total = R.read(lines)
    head = {}
    for l in lines:
        if l.startswith("header:"):
            break
        if (m := re.match(r"\s+([a-zA-Z][\w-]*)\s*[=:]\s*(.*?)\s*$", l)) and m[1] not in head:
            head[m[1]] = m[2]
    used = [(n, types[t]) for t, n in blocks if n > 0]
    q = [(n, c) for n, t in used for c in t["q"] if c != 0]
    M, net, top = sum(n for n, _ in q), sum(n * c for n, c in q), max((abs(c) for _, c in q), default=0.0)
    names = {k for _, t in used for k, _ in t["inter"]}
    n_ring, bad = 0, []
    for n, t in used:
        for beads, cons in R.groups([a for k, a in t["inter"] if k == "CONSTR"]):
            if (beads, cons) == (3, 3):
                n_ring += n
            else:
                bad.append(f"molecule {t['name']}: a group of {beads} beads with {cons} constraints is not a closed ring of three")
    if names - ALLOWED:
        bad.append("not allowed: " + ", ".join(sorted(names - ALLOWED)))
    if "ANGLES" not in names:
        bad.append("no type 1 angles")
    if not R.MIN_BEADS <= total <= MAX_BEADS:
        bad.append(f"{total} beads: must be {R.MIN_BEADS} to {MAX_BEADS}")
    if ntypes > R.MAX_TYPES:
        bad.append(f"{ntypes} bead types: more than {R.MAX_TYPES}")
    if charges != bool(M):
        bad.append(f"{M} charged beads")
    if M > MAX_CHARGED or top > MAX_Q or abs(net) > 1e-3:
        bad.append(f"charges: {M} beads, largest {top:g} e, sum {net:g} e")
    if rings and n_ring < MIN_RINGS or not rings and "CONSTR" in names:
        bad.append(f"{n_ring} rigid rings" if rings else "constraints")
    for k, w in {**WANT, **(LINCS if rings else {})}.items():
        if not same(head.get(k, "").split()[0] if head.get(k) else None, w):
            bad.append(f"{k} is {head.get(k)}, not {w}")
    text = f"{total} beads, {ntypes} types, {n_ring} rings, {M} charged beads, interactions {', '.join(sorted(names))}, {head.get('coulombtype')}, {head.get('pcoupl')}"
    return not bad, (f"suitable for {molecule}: {text}" if not bad else f"NOT SUITABLE as {molecule}: {'; '.join(dict.fromkeys(bad))} ({text})")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MOLECULES:
        print(__doc__)
        return 2
    try:
        ok, text = judge(sys.stdin.read().splitlines(True), sys.argv[1])
    except (ValueError, KeyError, IndexError, UnicodeDecodeError) as e:
        print(f"NOT READABLE: {e}")
        return 2
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
