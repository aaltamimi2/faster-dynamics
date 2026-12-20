#!/usr/bin/env python3
"""l511_check/1 (LYRA): L5-11 list-buffer certification from aa_md_cli run_summary.json (NEON-approved 2026-12-20,
LYRA 1009 section 3; results already seen when proposed: the four m5p smokes).

For every audited run, with rc = float(1.2) (the engine's p.rc) and buffer = rlist - rc:
  I  : 2 * d_max_inner_nm                              <= rlist_inner    - rc   (water O, inner list)
  O  : 2 * d_max_outer_water_o_nm                      <= rlist_outer    - rc   (water O, outer OO list)
  SW : d_max_outer_solute_nm + d_max_outer_water_o_nm  <= rlist_outer_sw - rc   (solute-water outer list)
Verdict: FAIL if any evaluated condition is violated; else INCOMPLETE if audit_enabled is not true or a field is
missing (binaries before aa_md_cli c85ff1ef lack the split outer fields); else PASS. Margin = (buffer - lhs) / buffer.

Usage: python3 -B l511_check.py check <out.json> <run_summary.json>...
       python3 -B l511_check.py selftest <out.json>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TOOL = "l511_check/1"
RC = float(np.float32(1.2))


def score(d):
    res = {"conditions": {}}
    if d.get("audit_enabled") is not True:
        res["verdict"] = "INCOMPLETE"
        res["why"] = "audit_enabled is not true (displacements not measured)"
        return res
    terms = {
        "I": (("d_max_inner_nm",), 2.0, "rlist_inner"),
        "O": (("d_max_outer_water_o_nm",), 2.0, "rlist_outer"),
        "SW": (("d_max_outer_solute_nm", "d_max_outer_water_o_nm"), 1.0, "rlist_outer_sw"),
    }
    missing = []
    for name, (fields, k, rl) in terms.items():
        if any(f not in d for f in fields) or rl not in d:
            missing.append(name)
            res["conditions"][name] = {"status": "unmeasured", "missing": [f for f in (*fields, rl) if f not in d]}
            continue
        lhs = k * float(d[fields[0]]) if len(fields) == 1 else float(d[fields[0]]) + float(d[fields[1]])
        buf = float(d[rl]) - RC
        ok = lhs <= buf
        res["conditions"][name] = {"lhs_nm": lhs, "buffer_nm": buf, "margin": (buf - lhs) / buf if buf > 0 else None,
                                   "status": "ok" if ok else "VIOLATED"}
    bad = [n for n, c in res["conditions"].items() if c["status"] == "VIOLATED"]
    res["verdict"] = "FAIL" if bad else ("INCOMPLETE" if missing else "PASS")
    if bad:
        res["violated"] = bad
    if missing:
        res["unmeasured"] = missing
    return res


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cmd_check(out, files):
    rows = []
    for f in files:
        d = json.loads(Path(f).read_text())
        r = score(d)
        r.update(run=f"{Path(f).parent.parent.name}/{Path(f).parent.name}", sha256=_sha(f), mode=d.get("mode"),
                 water_mode=d.get("water_mode"), nstlist=d.get("nstlist"), prune_stride=d.get("prune_stride"))
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("run", "verdict", "nstlist", "prune_stride")}
                         | {n: (c.get("margin"), c["status"]) for n, c in r["conditions"].items()}), flush=True)
    res = dict(tool=TOOL, tool_sha256=_sha(__file__), rc=RC, n=len(rows), rows=rows,
               all_pass=bool(rows) and all(r["verdict"] == "PASS" for r in rows))
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print("ALL_PASS" if res["all_pass"] else "NOT_ALL_PASS")
    return 0 if res["all_pass"] else 2


def cmd_selftest(out):
    base = dict(audit_enabled=True, rlist_inner=1.2800000429153442, rlist_outer=1.5800000429153442,
                rlist_outer_sw=1.7200000286102295, d_max_inner_nm=0.0333, d_max_outer_water_o_nm=0.15,
                d_max_outer_solute_nm=0.30)
    cases = {
        "P1_clean": (dict(base), "PASS"),
        "P2_no_solute": (dict(base, d_max_outer_solute_nm=0.0), "PASS"),
        "N1_inner": (dict(base, d_max_inner_nm=0.0401), "FAIL"),
        "N2_outer_O": (dict(base, d_max_outer_water_o_nm=0.191), "FAIL"),
        "N3_sw": (dict(base, d_max_outer_solute_nm=0.38), "FAIL"),
        "N4_audit_off": (dict(base, audit_enabled=False), "INCOMPLETE"),
        "N5_no_split_fields": ({k: v for k, v in base.items() if k not in ("d_max_outer_water_o_nm", "d_max_outer_solute_nm")},
                               "INCOMPLETE"),
        "N6_no_split_but_inner_violated": ({k: v for k, v in dict(base, d_max_inner_nm=0.05).items()
                                            if k not in ("d_max_outer_water_o_nm", "d_max_outer_solute_nm")}, "FAIL"),
    }
    rows, ok = [], True
    for name, (d, want) in cases.items():
        got = score(d)["verdict"]
        rows.append(dict(case=name, want=want, got=got))
        ok &= got == want
    res = dict(tool=TOOL, tool_sha256=_sha(__file__), mode="selftest", rc=RC, cases=rows, pass_=ok)
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(rows), "\nSELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 2


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "selftest":
        out = sys.argv[2]
        if Path(out).exists():
            raise SystemExit(f"refusing to overwrite {out}")
        return cmd_selftest(out)
    if len(sys.argv) >= 4 and sys.argv[1] == "check":
        out = sys.argv[2]
        if Path(out).exists():
            raise SystemExit(f"refusing to overwrite {out}")
        return cmd_check(out, sys.argv[3:])
    raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.exit(main())
