#!/usr/bin/env python3
"""Did the runs of Phase 0E take the intended path through V73? Reads the engine's start lines in md.log.

usage: check_logs.py MOLECULE md.log [md.log ...]
       MOLECULE = SURF1149 (neutral, rings), SURF102 (charged, rings) or SURF103 (charged, no constraints)

Every `GMX5X_NATIVE active` line must show the settings below. pad=0 is the pair kernel for systems with constraints, any other value the packed
kernel for large bulk without constraints. V73 does not print which variant of the bonded kernel it uses: that follows from the input alone
(no type 2 angles and no proper dihedrals: the smaller one), see check_fixture.py.

Exit code: 0 = all as intended, 1 = at least one line differs, 2 = a log without a start line.
"""
import re
import sys

COMMON = {"mode": "graph", "ci": "4", "cells": "2", "full": "1", "mask": "atom", "geometry": "1x1", "nstlist": "50", "prune": "4"}
MOLECULES = {"SURF1149": {"n": "67704", "q_all_zero": "1", "pad": "0"}, "SURF102": {"n": "67683", "q_all_zero": "0", "pad": "0"},
         "SURF103": {"n": "67850", "q_all_zero": "0", "pad": "not 0"}}


def check(text, molecule):
    """(number of start lines, differences)"""
    lines = re.findall(r"(?m)^\s*GMX5X_NATIVE active (.*)$", text)
    bad = []
    for k, line in enumerate(lines, 1):
        got = dict(re.findall(r"(\w+)=(\S+)", line))
        for key, want in {**COMMON, **MOLECULES[molecule]}.items():
            ok = got.get(key) == want if want != "not 0" else re.fullmatch(r"[1-9]\d*", got.get(key, "")) is not None
            if not ok:
                bad.append(f"start {k}: {key}={got.get(key)}, expected {want}")
    return len(lines), bad


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in MOLECULES:
        print(__doc__)
        return 2
    worst = total = 0
    for f in sys.argv[2:]:
        n, bad = check(open(f, errors="replace").read(), sys.argv[1])
        total += n
        worst = max(worst, 2 if n == 0 else 1 if bad else 0)
        for b in bad or ([] if n else ["no start line of V73"]):
            print(f"{f}: {b}")
    print(f"{len(sys.argv) - 2} logs, {total} starts: {'all as intended' if not worst else 'NOT as intended'}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
