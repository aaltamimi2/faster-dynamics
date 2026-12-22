#!/usr/bin/env python3
"""Tests of check_logs.py on real start lines of V73 and on altered copies. usage: test_check_logs.py PLAIN.log  (a run of a large charged bulk system)"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_logs as C  # noqa: E402

text = Path(sys.argv[1]).read_text(errors="replace")
real = re.search(r"(?m)^\s*GMX5X_NATIVE active .*$", text).group(0)
wrong = 0


def case(name, t, molecule, starts, n_bad):
    global wrong
    k, bad = C.check(t, molecule)
    ok = k == starts and len(bad) == n_bad
    wrong += not ok
    print(f"{'ok ' if ok else 'BAD'} {name}: {k} starts, {bad}")


def put(t, **kw):
    for k, v in kw.items():
        t, n = re.subn(rf"\b{k}=\S+", f"{k}={v}", t)
        assert n == 1, k
    return t


a = put(real, n=67850)
r = put(a, n=67683, pad=0)
z = put(r, n=67704, q_all_zero=1)
case("the real line of another system", real, "SURF103", 1, 1)
case("SURF103 as intended", a, "SURF103", 1, 0)
case("SURF102 as intended", r, "SURF102", 1, 0)
case("SURF1149 as intended", z, "SURF1149", 1, 0)
case("three starts", "\n".join([r] * 3), "SURF102", 3, 0)
case("half list in the second of two starts", z + "\n" + put(z, full=0), "SURF1149", 2, 1)
case("half list", put(z, full=0), "SURF1149", 1, 1)
case("SURF103 without the packed kernel", put(a, pad=0), "SURF103", 1, 1)
case("SURF102 with the packed kernel", put(r, pad=12288), "SURF102", 1, 1)
case("neutral run offered as charged", put(z, n=67683), "SURF102", 1, 1)
case("another molecule", r, "SURF1149", 1, 2)
for k, v in (("ci", 8), ("prune", 5), ("nstlist", 40), ("mode", "direct"), ("cells", 1)):
    case(f"{k}={v}", put(r, **{k: v}), "SURF102", 1, 1)
case("a value is missing", re.sub(r" full=\S+", "", r), "SURF102", 1, 1)
case("pad is not a number", put(a, pad="x"), "SURF103", 1, 1)
case("no start line", "nothing here", "SURF102", 0, 0)
print(f"{wrong} wrong")
sys.exit(1 if wrong else 0)
