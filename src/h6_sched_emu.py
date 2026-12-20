#!/usr/bin/env python3
"""h6_sched_emu/1 (LYRA): emulate the engine's list-audit launches and compare with the H6 boundary count B.

Mirrors src/aa_md_cli.cu (a2b54da4):
  epoch loop  l.1028-1055: epochs = nsteps // nstlist; per epoch st = 0..nstlist-1, s = ep*nstlist + st;
              audit iff st == nstlist-1 (isLastOfEpoch) or ((st+1) % P == 0 and not last) or s is a spot step.
  tail loop   l.1079-1099: s = epochs*nstlist .. nsteps inclusive, st = s - tailStart;
              audit iff s == nsteps or s is a spot step or (st+1) % P == 0.
One launchAuditBoundaryCheck = one audit_passes increment (the water audit kernel adds 1 per launch).
B is imported from src/aa_dyn_score.py boundary_count (the pinned scorer), never re-typed.

Usage: python3 -B h6_sched_emu.py validate <archive_root> <out.json>
       python3 -B h6_sched_emu.py plan <out.json>
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

# v1.1 (path fix only, no logic change): committed in src/, the scorer sits beside this file; the v1 path
# (parents[2]/src) only worked from .work/lyra/ and pointed outside the worktree from src/.
_HERE = Path(__file__).resolve().parent
SRC = next((c for c in (_HERE / "aa_dyn_score.py", _HERE.parents[1] / "src" / "aa_dyn_score.py") if c.is_file()),
           _HERE / "aa_dyn_score.py")


def load_B():
    spec = importlib.util.spec_from_file_location("aa_dyn_score_ro", SRC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.boundary_count


def emu_passes(nsteps, nstlist, P, spots=()):
    spots = set(int(s) for s in spots)
    n = 0
    epochs = nsteps // nstlist
    for ep in range(epochs):
        for st in range(nstlist):
            s = ep * nstlist + st
            last = st == nstlist - 1
            before = P > 0 and (st + 1) % P == 0 and not last
            if last or before or s in spots:
                n += 1
    t0 = epochs * nstlist
    for s in range(t0, nsteps + 1):
        st = s - t0
        if s == nsteps or s in spots or (P > 0 and (st + 1) % P == 0):
            n += 1
    return n


def emu_fast(nsteps, nstlist, P, spots=()):
    """Closed form of emu_passes (checked against it); spots add 1 each unless already audited."""
    epochs = nsteps // nstlist
    per = (nstlist - 1) // P + 1
    r = nsteps - epochs * nstlist
    tail = (r + 1) // P + (1 if (r + 1) % P else 0)
    extra = 0
    for s in set(int(x) for x in spots):
        if s < 0 or s > nsteps:
            continue
        if s < epochs * nstlist:
            st = s % nstlist
            if st == nstlist - 1 or (st + 1) % P == 0:
                continue
        else:
            st = s - epochs * nstlist
            if s == nsteps or (st + 1) % P == 0:
                continue
        extra += 1
    return epochs * per + tail + extra


def cmd_validate(root, out):
    B = load_B()
    root = Path(root)
    rows, ok = [], True
    for d in sorted(root.glob("*/*/g1_*")):
        f = d / "run_summary.json"
        if not f.is_file():
            continue
        s = json.loads(f.read_text())
        if "nstlist" not in s or "prune_stride" not in s or not isinstance(s.get("audit_passes"), int):
            rows.append(dict(run=str(d.relative_to(root)), mode=s.get("mode"), skipped="summary predates nstlist/prune_stride/audit_passes"))
            continue
        nsteps, nl, P, ap = int(s["nsteps"]), int(s["nstlist"]), int(s["prune_stride"]), s.get("audit_passes")
        spots = sorted({int(m.group(1)) for p in d.iterdir() for m in [re.match(r"spot_(\d+)\.json$", p.name)] if m})
        e_slow = emu_passes(nsteps, nl, P, spots)
        e_fast = emu_fast(nsteps, nl, P, spots)
        b = B(nsteps, nl, P)
        row = dict(run=str(d.relative_to(root)), mode=s.get("mode"), nsteps=nsteps, nstlist=nl, prune_stride=P,
                   spots=spots, audit_passes=ap, emu=e_slow, emu_closed_form=e_fast, B=b,
                   emu_equals_recorded=(ap == e_slow), emu_closed_equal=(e_fast == e_slow), recorded_ge_B=(ap is not None and ap >= b))
        ok &= row["emu_equals_recorded"] and row["emu_closed_equal"] and row["recorded_ge_B"]
        rows.append(row)
    checked = [r for r in rows if "skipped" not in r]
    res = dict(tool="h6_sched_emu/1", scorer=str(SRC.name), runs=rows, n_checked=len(checked),
               n_skipped=len(rows) - len(checked), all_ok=bool(ok and checked))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    for r in rows:
        if "skipped" in r:
            print(f"{r['run']:<22} {r['mode']!s:<8} SKIPPED: {r['skipped']}")
            continue
        print(f"{r['run']:<22} {r['mode']:<8} n={r['nsteps']:>7} ({r['nstlist']},{r['prune_stride']}) spots={r['spots']} "
              f"recorded={r['audit_passes']} emu={r['emu']} B={r['B']} eq={r['emu_equals_recorded']}")
    print("ALL_OK" if res["all_ok"] else "MISMATCH")
    return 0 if res["all_ok"] else 2


def cmd_plan(out):
    B = load_B()
    scheds = [(25, 5), (40, 8), (50, 10), (40, 10), (50, 8)]
    # exhaustive small-n identity check: emu(no spots) == B + 1 (the final s == nsteps audit) for every n >= 1
    ident = {}
    for nl, P in scheds:
        bad = [n for n in range(1, 4001) if emu_passes(n, nl, P) != B(n, nl, P) + 1 or emu_fast(n, nl, P) != emu_passes(n, nl, P)]
        ident[f"{nl}/{P}"] = dict(n_checked=4000, violations=len(bad), first=bad[:5])
    lengths = {"G1-NVE m3d": 50000, "G1-NVT m3d": 260000, "G1-NPT m3d": 1010000, "G2-NPT g2d": 1150000, "G2-NVT g2d": 5150000}
    table = {f"{nl}/{P}": {k: dict(B=B(n, nl, P), emu_no_spots=emu_fast(n, nl, P), per_epoch=(nl - 1) // P + 1,
                                    divides=(nl % P == 0)) for k, n in lengths.items()} for nl, P in scheds}
    res = dict(tool="h6_sched_emu/1", identity_emu_eq_B_plus_final=ident, planned=table,
               note="lengths are placeholders equal to the m3d/g2d plans; M5 plans must restate their own")
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(ident))
    for k, v in table.items():
        print(k, {kk: (vv["B"], vv["emu_no_spots"]) for kk, vv in v.items()})
    return 0 if all(v["violations"] == 0 for v in ident.values()) else 2


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "validate" and len(sys.argv) == 4:
        sys.exit(cmd_validate(sys.argv[2], sys.argv[3]))
    if len(sys.argv) >= 2 and sys.argv[1] == "plan" and len(sys.argv) == 3:
        sys.exit(cmd_plan(sys.argv[2]))
    print(__doc__)
    sys.exit(1)
