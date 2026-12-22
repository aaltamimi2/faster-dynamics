#!/usr/bin/env python3
"""Tests of check_fixture.py on altered copies of real input files. usage: test_check_fixture.py SURF1149.dump SURF102.dump SURF103.dump"""
import contextlib
import io
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_fixture as F  # noqa: E402

T = dict(zip(("SURF1149", "SURF102", "SURF103"), (Path(p).read_text() for p in sys.argv[1:4])))
bad = 0


def sub(t, a, b, n=0):
    t, k = re.subn(a, b, t, count=n, flags=re.M)
    assert k, a
    return t


def case(name, molecule, text, want, word=""):
    global bad
    try:
        ok, msg = F.judge(text.splitlines(True), molecule)
    except ValueError as e:
        ok, msg = None, str(e)
    good = ok is want and word in msg
    bad += not good
    print(f"{'ok ' if good else 'BAD'} {name}: {msg[:150]}")


for r, t in T.items():
    case(f"{r} as delivered", r, t, True)
    for o in T:
        if o != r:
            case(f"{r} input in the molecule {o}", o, t, False)
c, n, p = T["SURF102"], T["SURF1149"], T["SURF103"]
case("one proper dihedral", "SURF102", sub(c, r"\(ANGLES\)((?: +\d+){3})$", r"(PDIHS)\1  7", 1), False, "PDIHS")
case("one type 2 angle", "SURF103", sub(p, r"\(ANGLES\)", "(G96ANGLES)", 1), False, "G96ANGLES")
case("all angles of type 2", "SURF103", sub(p, r"\(ANGLES\)", "(G96ANGLES)"), False, "no type 1 angles")
case("a virtual site", "SURF1149", sub(n, r"\(BONDS\)", "(VSITE3OUT)", 1), False, "VSITE3OUT")
case("a ring with a side missing", "SURF1149", sub(n, r"^.*\(CONSTR\).*\n", "", 1), False, "not a closed ring")
case("a ring with a side missing, charged", "SURF102", sub(c, r"^.*\(CONSTR\).*\n", "", 1), False, "not a closed ring")
case("one bond as a constraint", "SURF103", sub(p, r"\(BONDS\)", "(CONSTR)", 1), False, "constraints")
case("one charge changed", "SURF102", sub(c, r"q= ?-1\.0000\de\+00", "q=-9.00000e-01", 1), False, "charges")
case("neutral molecule with a charged bead", "SURF1149", sub(n, r"q= 0\.00000e\+00", "q= 1.00000e+00", 1), False, "charged beads")
case("seventeen bead types", "SURF103", sub(p, r"atnr=\d+", "atnr=17", 1), False, "bead types")
for k, v in (("dt", "0.01"), ("rcoulomb", "1.2"), ("epsilon-r", "2.5"), ("lincs-order", "4"), ("lincs-iter", "1"), ("lincs-warnangle", "30"), ("integrator", "sd")):
    case(f"{k} = {v}", "SURF102", sub(c, rf"^( +{k} +=) .*$", rf"\1 {v}", 1), False, k)
case("lincs-order = 4 without constraints", "SURF103", sub(p, r"^( +lincs-order +=) .*$", r"\1 4", 1), True)
case("a line of the settings missing", "SURF102", sub(c, r"^ +epsilon-r +=.*\n", "", 1), False, "epsilon-r is None")
for nm, t in (("cut off in the middle", c[: len(c) // 2]), ("cut off before the last part", c[: c.index("Group statistics")]), ("empty", "")):
    case(nm, "SURF102", t, None)
with contextlib.redirect_stdout(io.StringIO()):
    keep, sys.argv = sys.argv, ["x", "OTHER"]
    rc = F.main()
    sys.argv = keep
bad += rc != 2
print(f"unknown molecule: exit {rc}")
print(f"{bad} wrong")
sys.exit(1 if bad else 0)
