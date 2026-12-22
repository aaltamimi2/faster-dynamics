#!/usr/bin/env python3
"""Version 2. How often does a proper dihedral of a Martini molecule meet a straight angle at 20 fs and 300 K? Reads .itp files; needs only numpy.

The force of a proper dihedral grows as 1/sin(angle) for each of its two inner angles, without limit at 180 degrees. The estimate is
    rate = CAL * sum over dihedrals and their inner angles of (k * n)^2 * p(180),     p(180) = exp(-U(180)/kT) / integral of exp(-U/kT) sin(angle)
with the force constant k in kJ/mol, the multiplicity n and the angle potential U. An inner angle without a potential counts as free, unless all three
distances are fixed by bonds or constraints. Equal four-bead dihedrals (type 9) are added up before squaring. Improper dihedrals are not rated: they
get a remark unless both inner angles belong to such rigid triangles.

CAL is chosen so that the estimate was not below any of nine measurements with an FP64 integrator without engine code (vacuum, 20 fs, 300 K):

    molecule, change        measured, events per molecule and us      estimate / measured
    SURF1137, k = 1         68 +- 7                                   1.5
    SURF1137, k = 2 (real)  275 +- 12                                 1.5
    SURF1137, k = 4         1030 +- 20                                1.6
    SURF1137, k = 8         3220 +- 70                                2.0
    SURF1137, n = 2         930 +- 20                                 1.7
    SURF1137, n = 3         1370 +- 50                                2.6
    SURF1033, k = 3 (real)  0.77 +- 0.2                               1.0
    SURF1033, k = 12        3.5 +- 1.3                                3.6
    SURF674, k = 2 (real)   0 events in 20.8 molecule-us              0.03 expected

Version 1 used k instead of (k * n)^2. It was too low by up to a factor of 3.5 for stiff dihedrals and for multiplicities above 1.
In water, the inner angles of SURF1033 followed the same distribution as assumed here (7 samples beyond 170 degrees, 6.1 expected).

Rule for V76 certificates that cover proper dihedrals: the sum of molecules * us * rate over all molecule types is <= 0.5, and there is no remark.

Usage: screen_dihedrals.py file.itp [file.itp ...]
"""
import re
import sys

import numpy as np

KT = 0.00831446261815324 * 300
CAL = 0.030                                         # events per molecule and ns
LIMIT = 0.5                                         # expected events in one run
TH = np.radians(np.linspace(0, 180, 20001))


def p180(funct, th0, k):
    u = 0.5 * k * ((TH - np.radians(th0)) ** 2 if funct == 1 else (np.cos(TH) - np.cos(np.radians(th0))) ** 2)
    w = np.exp(-(u - u.min()) / KT)
    return w[-1] / float(np.sum(w * np.sin(TH)) * (TH[1] - TH[0])), u[-1] - u.min()


def read(path):
    mols, sec, cur = [], None, None
    for raw in open(path, errors="replace"):
        s = raw.split(";")[0].strip()
        if not s:
            continue
        if s.startswith("#"):
            if cur is not None and re.match(r"#\s*(if|else|include)", s):
                cur["notes"].add("conditional or included lines are not resolved")
            continue
        m = re.match(r"\[\s*(\w+)\s*\]", s)
        if m:
            sec = m.group(1).lower()
            if sec in ("moleculetype", "system", "molecules"):
                cur = None
            continue
        q = s.split()
        if sec == "moleculetype" and cur is None:
            cur = {"name": q[0], "angles": {}, "dih": [], "dist": set(), "constraints": 0, "notes": set()}
            mols.append(cur)
        elif cur is None:
            continue
        elif sec == "angles":
            a = tuple(int(v) for v in q[:3])
            a = min(a, a[::-1])
            if a in cur["angles"]:
                cur["notes"].add(f"angle {a} is defined twice")
            cur["angles"][a] = (int(q[3]), [float(v) for v in q[4:6]])
        elif sec == "dihedrals":
            cur["dih"].append(([int(v) for v in q[:4]], int(q[4]), [float(v) for v in q[5:]]))
        elif sec in ("bonds", "constraints"):
            cur["dist"].add(frozenset(int(v) for v in q[:2]))
            cur["constraints"] += sec == "constraints"
    return mols


def screen(m):
    """(rate per molecule and us, number of proper dihedrals, lowest cost of a straight inner angle, remarks)"""
    total, low, note, amp = 0.0, None, set(m["notes"]), {}
    n = 0

    def rigid(t):                                      # three beads with all three distances fixed cannot become straight
        return all(frozenset(q) in m["dist"] for q in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])))
    for at, fn, p in m["dih"]:
        if fn == 2:                                    # improper: the same 1/sin, so it is only safe across rigid triangles
            if not (rigid(at[:3]) and rigid(at[1:])):
                note.add(f"improper {tuple(at)} is not rated, its inner angles are not fixed")
            continue
        n += 1
        if fn not in (1, 9):
            note.add(f"dihedral type {fn} is not rated")
        elif len(p) < 3:
            note.add(f"dihedral {tuple(at)} has no parameters")
        else:
            key = tuple(min(at, at[::-1]))
            amp[key] = amp.get(key, 0.0) + abs(p[1] * p[2])
    for at, a in amp.items():
        for t in (at[:3], at[1:]):
            g = m["angles"].get(min(t, t[::-1]))
            if g is None:
                if rigid(t):
                    continue
                note.add(f"angle {t} has no potential")
                pr, u = 0.5, 0.0
            elif g[0] not in (1, 2) or len(g[1]) < 2:
                note.add(f"angle type {g[0]} is not rated")
                continue
            else:
                pr, u = p180(g[0], *g[1])
            total += a * a * pr
            low = u if low is None else min(low, u)
    return total * CAL * 1000, n, low, sorted(note)


def main(files):
    rows = []
    for f in files:
        for m in read(f):
            rate, n, low, note = screen(m)
            rows.append((rate, m["name"], n, m["constraints"], low, "; ".join(note)))
    print("events per molecule and us | covered up to, molecules x us | molecule | proper dihedrals | constraints | lowest cost of a straight angle, kJ/mol | remarks")
    for rate, name, n, c, low, note in sorted(rows, key=lambda r: r[0]):
        room = "any" if rate == 0 else f"{LIMIT / rate:.3g}"
        print(f"{rate:12.3g} | {room if not note else 'see remark'} | {name} | {n} | {c} | {'-' if low is None else format(low, '.1f')} | {note}")


if __name__ == "__main__":
    main(sys.argv[1:])
