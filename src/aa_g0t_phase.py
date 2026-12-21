#!/usr/bin/env python3
"""aa_g0t_phase/1 (LYRA): AA-M5 L5-8 (G0-T spot phases, pre-registered 0930, approved by NEON) plus audit-count checks
that extend L5-7 (H6x), scored from the engine's own records: run_summary.json (nstlist, prune_stride, nsteps,
audit_passes) and the spot_<step>.json files (cumulative audit_passes at the spot).

Phases of a spot step s (st = s mod nstlist, inside a full epoch, s >= 1):
  max_outer : st == nstlist - 1 (the step before an outer rebuild; spec §5.6 "maximal outer-list age")
  pre_prune : (st + 1) mod P == 0 and st < nstlist - 1 (the step before a prune; §5.6 "maximal inner-list age")
  other     : neither ("one at any other step")
  tail      : at or beyond the last full epoch (s >= (nsteps // nstlist) * nstlist): counts for no class
L5-8 PASS iff a run has at least one spot of each of max_outer, pre_prune and other.
H6x PASS iff run_summary audit_passes == h6_sched_emu.emu_passes(nsteps, nstlist, P, spots) (exact).
H6s (per spot) PASS iff spot_<s>.json audit_passes == the emulated count of audits at steps <= s (the audit of step
s runs before its forces and the spot dump follows the forces). Descriptive on runs scored before this tool.

Usage (worktree root, python3 -B):
  aa_g0t_phase.py check RUN_DIR... --out OUT.json
  aa_g0t_phase.py selftest --out OUT.json
"""
import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

TOOL = "aa_g0t_phase/1"
_HERE = Path(__file__).resolve().parent


def _load_emu():
    spec = importlib.util.spec_from_file_location("h6_sched_emu", _HERE / "h6_sched_emu.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EMU = _load_emu()


def classify(s, nsteps, nstlist, P):
    full_end = (nsteps // nstlist) * nstlist
    if s < 1:
        return "step0"
    if s >= full_end:
        return "tail"
    st = s % nstlist
    if st == nstlist - 1:
        return "max_outer"
    if P > 0 and (st + 1) % P == 0:
        return "pre_prune"
    return "other"


def passes_through(s_max, nsteps, nstlist, P, spots=()):
    """Audits at steps <= s_max of a run of nsteps (the engine predicate, as h6_sched_emu.emu_passes)."""
    spots = set(int(x) for x in spots)
    n = 0
    epochs = nsteps // nstlist
    for ep in range(epochs):
        for st in range(nstlist):
            s = ep * nstlist + st
            if s > s_max:
                return n
            last = st == nstlist - 1
            before = P > 0 and (st + 1) % P == 0 and not last
            if last or before or s in spots:
                n += 1
    t0 = epochs * nstlist
    for s in range(t0, nsteps + 1):
        if s > s_max:
            return n
        st = s - t0
        if s == nsteps or s in spots or (P > 0 and (st + 1) % P == 0):
            n += 1
    return n


def score_schedule(nsteps, nstlist, P, spots):
    cls = {int(s): classify(int(s), nsteps, nstlist, P) for s in spots}
    have = {c: sorted(s for s, k in cls.items() if k == c) for c in ("max_outer", "pre_prune", "other", "tail", "step0")}
    missing = [c for c in ("max_outer", "pre_prune", "other") if not have[c]]
    return dict(classes={str(s): k for s, k in sorted(cls.items())}, missing=missing, L5_8="PASS" if not missing else "FAIL")


def score_run(d):
    d = Path(d)
    sm = json.loads((d / "run_summary.json").read_text())
    nsteps, nstlist, P = int(sm["nsteps"]), int(sm["nstlist"]), int(sm.get("prune_stride") or 0)
    spots = sorted(int(m.group(1)) for f in d.iterdir() if (m := re.fullmatch(r"spot_(\d+)\.json", f.name)))
    res = dict(run=d.parent.name + "/" + d.name, mode=sm.get("mode"), nsteps=nsteps, nstlist=nstlist, prune_stride=P, spots=spots)
    res.update(score_schedule(nsteps, nstlist, P, spots))
    ap = sm.get("audit_passes")
    emu = EMU.emu_passes(nsteps, nstlist, P, spots)
    res["H6x"] = dict(audit_passes=ap, emulated=emu, B=EMU.load_B()(nsteps, nstlist, P),
                      verdict="PASS" if isinstance(ap, int) and ap == emu else ("N/A" if not isinstance(ap, int) else "FAIL"))
    per = []
    for s in spots:
        sj = json.loads((d / f"spot_{s}.json").read_text())
        got, want = sj.get("audit_passes"), passes_through(s, nsteps, nstlist, P, spots)
        per.append(dict(step=s, audit_passes=got, emulated=want, ok=(got == want)))
    res["H6s"] = dict(spots=per, verdict="PASS" if per and all(p["ok"] for p in per) else ("N/A" if not per else "FAIL"))
    return res


def selftest():
    cases = [  # (name, nsteps, nstlist, P, spots, expected L5-8)
        ("suggested_40_8", 260000, 40, 8, (119, 127, 100), "PASS"),
        ("suggested_50_10", 260000, 50, 10, (99, 129, 124), "PASS"),
        ("new_25_5", 260000, 25, 5, (99, 104, 112), "PASS"),
        ("gated_spots_25_5", 260000, 25, 5, (99, 124, 249), "FAIL"),
        ("gated_spots_40_8", 260000, 40, 8, (99, 124, 249), "FAIL"),
        ("gated_spots_50_10", 260000, 50, 10, (99, 124, 249), "FAIL"),
        ("tail_spots_do_not_count", 110, 25, 5, (99, 104, 105), "FAIL"),
        ("step0_does_not_count", 260000, 25, 5, (0, 99, 104), "FAIL"),
        ("two_classes_only", 260000, 40, 8, (119, 159, 127), "FAIL"),
    ]
    out = []
    for name, n, L, P, sp, want in cases:
        r = score_schedule(n, L, P, sp)
        out.append(dict(case=name, expect=want, got=r["L5_8"], classes=r["classes"], ok=(r["L5_8"] == want)))
    rng = random.Random(12345)
    bad = 0
    for _ in range(3000):
        L = rng.choice((10, 20, 25, 40, 50, 64))
        P = rng.choice([p for p in (0, 2, 4, 5, 8, 10) if p < L])
        n = rng.randint(1, 600)
        sp = sorted(rng.sample(range(0, n + 1), k=min(3, n + 1)))
        if passes_through(n, n, L, P, sp) != EMU.emu_passes(n, L, P, sp):
            bad += 1
        s = rng.randint(0, n)
        brute = 0  # independent brute force of audits at steps <= s
        ep_all = n // L
        for t in range(0, s + 1):
            if t < ep_all * L:
                st = t % L
                hit = st == L - 1 or (P > 0 and (st + 1) % P == 0 and st != L - 1) or t in sp
            else:
                st = t - ep_all * L
                hit = t == n or t in sp or (P > 0 and (st + 1) % P == 0)
            brute += 1 if hit else 0
        if passes_through(s, n, L, P, sp) != brute:
            bad += 1
    gate_m3 = [passes_through(s, 260000, 25, 5, (99, 124, 249)) for s in (99, 124, 249)]
    return dict(cases=out, cases_ok=sum(c["ok"] for c in out), n_cases=len(out), random_mismatches=bad,
                m3_spot_expectations_25_5=dict(zip(("99", "124", "249"), gate_m3)),
                selftest="PASS" if all(c["ok"] for c in out) and bad == 0 else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "selftest"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    res = dict(tool=TOOL, tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               h6_sched_emu_sha256=hashlib.sha256((_HERE / "h6_sched_emu.py").read_bytes()).hexdigest())
    if a.mode == "selftest":
        res.update(selftest())
        rc = 0 if res["selftest"] == "PASS" else 1
        msg = f"selftest {res['selftest']} cases {res['cases_ok']}/{res['n_cases']} random mismatches {res['random_mismatches']} m3 expectations {res['m3_spot_expectations_25_5']}"
    else:
        runs = [score_run(r) for r in a.runs]
        res["runs"] = runs
        res["summary"] = {r["run"]: dict(L5_8=r["L5_8"], missing=r["missing"], H6x=r["H6x"]["verdict"], H6s=r["H6s"]["verdict"]) for r in runs}
        rc = 0 if all(r["L5_8"] == "PASS" and r["H6x"]["verdict"] == "PASS" and r["H6s"]["verdict"] == "PASS" for r in runs) else 1
        msg = "; ".join(f"{k}: L5-8 {v['L5_8']}{' (missing ' + ','.join(v['missing']) + ')' if v['missing'] else ''} H6x {v['H6x']} H6s {v['H6s']}" for k, v in res["summary"].items())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{TOOL}: {msg} | {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
