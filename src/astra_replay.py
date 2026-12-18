#!/usr/bin/env python3
"""Check raw Phase 4 artifacts after a run or archive restore, without MD.

Default mode hashes all primary output files, replays numerical and timing
checks, and verifies trajectory and checkpoint digests. Add --decode to
recompute all structural observables with the recorded stock executables
or an explicitly named local GROMACS decoder. A reproducible failed check
remains a failed check. Use --require-pass to make it set the exit code.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from astra_crosscheck import PRIMARY, VERSIONS
from astra_replicas import PAIRS
import verify_equiv as eq


def match(old, fresh, name="report"):
    """Compare serialized values, preserving all decisions and array lengths."""
    if isinstance(old, dict) and isinstance(fresh, dict):
        eq.require(old.keys() == fresh.keys(), f"Fields changed at {name}")
        for k in old:
            match(old[k], fresh[k], name + "/" + k)
    elif isinstance(old, list) and isinstance(fresh, list):
        eq.require(len(old) == len(fresh), f"Array length changed at {name}")
        for i, (a, b) in enumerate(zip(old, fresh)):
            match(a, b, name + "/" + str(i))
    elif isinstance(old, float) and isinstance(fresh, float):
        # NumPy reductions differ slightly across CPUs. The original
        # thresholds are applied within compare() before this check.
        eq.require(math.isclose(old, fresh, rel_tol=1e-10, abs_tol=1e-12), f"Changed number at {name}")
    else:
        eq.require(type(old) is type(fresh) and old == fresh, f"Changed value at {name}")


def check_report(base, ref, cand, gate, args, *, outer=None, dst=None):
    dst = dst or base
    recorded = eq.read_json(dst / f"{gate}_{cand}.json")
    data = eq.compare(gate, base / ref, base / cand, decoder=args.gmx,
                      outer_control=base / outer if outer and base.name == "A" else None)
    if outer and base.name == "B":
        data["outer_diagnostics"] = eq.compare(
            gate, base / outer, base / cand, decoder=args.gmx)[gate]
    # Normalize tuples and paths to permit checking a relocated archive.
    data = json.loads(json.dumps(data, allow_nan=False))
    for field in ("candidate", "stock", "ensemble_reference"):
        if field in data:
            for obj in (data, recorded):
                obj[field] = Path(*Path(obj[field]).parts[-3:]).as_posix()
    if gate == "timing":
        trials = [base / tag / f"time{i:02d}" for i in range(1, 4) for tag in (ref, cand)]
        data["order"] = [trial.parent.name for trial in trials]
        pin = ["thread pinning disabled" in (p / "console.txt").read_text(errors="replace") for p in trials]
        eq.require(all(x == pin[0] for x in pin), "Pinning changed between trials")
        data["pinning_disabled_by_gromacs"] = pin[0]
    match(recorded, data, f"{base.parent.name}/{base.name}/{cand}/{gate}")
    return data


def check_pair(key, version, args):
    base = eq.ROOT / "results/astra_gpu" / version / key
    primary = version == PRIMARY[key][0]
    stock, label = ("stock-port", PRIMARY[key][1]) if primary else ("stock-f4", key.lower() + "48cross")
    zero = [eq.load_run(base / n / "step0", "step0") for n in (stock, label)]
    for gate in ("step0", "step1", "step5", "step10", "short", "outputs", "timing"):
        eq.require(check_report(base, stock, label, gate, args)["ok"], "Invalid initial validation or timing")
    if args.decode:
        eq.require(check_report(base, stock, label, "checkpoint", args)["ok"], "Bad checkpoint")
    for trial, name in zip(zero, (stock, label)):
        for rep in range(1, 4):
            eq.same_configuration(trial, eq.load_run(base / name / f"time{rep:02d}", "time"))
    print(f"{version} {key} short checks and six timing trials reproduced", flush=True)
    if key == "B" and not primary:
        return []
    runs = [(stock, label, "stock-outer" if primary else "stock-outer50", base)] if key == "A" else [
        (stock + "50", label + "x50", "stock-outer50", base),
        *((s, c, None, base / "repeat20") for s, c in PAIRS)]
    failures = []
    for ref, cand, outer, dst in runs:
        for trial, name in zip(zero, (ref, cand)):
            eq.same_configuration(trial, eq.load_run(base / name / "thermo", "thermo"))
        for gate in (("thermo", "structure") if args.decode else ("thermo",)):
            doc = check_report(base, ref, cand, gate, args, outer=outer, dst=dst)
            bad = doc[gate]["failures"]
            if bad:
                failures.append((version, key, cand, gate, bad))
            print(version, key, cand, gate, "reproduced", "FAIL" if bad else "PASS", bad, flush=True)
    return failures


def check_refresh(version, args):
    """Replay A sensitivity arms independently from the fixed speed tests."""
    base = eq.ROOT / "results/astra_gpu" / version / "A"
    primary = version == PRIMARY["A"][0]
    stock, outer, timed = (("stock-port", "stock-outer", PRIMARY["A"][1]) if primary
                           else ("stock-f4", "stock-outer50", "a48cross"))
    reference = eq.load_run(base / timed / "step0", "step0")
    for tag, stride in ([("a48fresh", 1)] if primary else []) + [("a48p4", 4)]:
        start = eq.load_run(base / tag / "step0", "step0")
        current = eq.load_run(base / tag / "thermo", "thermo")
        eq.same_configuration(start, current)
        options = reference.meta["flags"]
        eq.require(current.meta["build"] == reference.meta["build"]
                   and current.meta["flags"] == dict(options, native=dict(options["native"], prune=stride))
                   and current.meta["nsteps"] == 2_500_000, "Invalid refresh sensitivity arm")
        for gate in ("step0", "step1", "step5", "step10", "short", "outputs"):
            eq.require(check_report(base, stock, tag, gate, args)["ok"], "Failed refresh prerequisites")
        if args.decode:
            eq.require(check_report(base, stock, tag, "checkpoint", args)["ok"], "Bad checkpoint")
        for gate in (("thermo", "structure") if args.decode else ("thermo",)):
            doc = check_report(base, stock, tag, gate, args, outer=outer)
            print(version, tag, gate, "sensitivity reproduced, static failures", doc[gate]["failures"],
                  "tuned failures", doc["tuned_stock_diagnostics"][gate]["failures"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-releases", action="store_true")
    p.add_argument("--decode", action="store_true")
    p.add_argument("--gmx", type=Path, help="optional local stock decoder executable")
    p.add_argument("--require-pass", action="store_true", help="exit 1 on reproduced primary failures")
    args = p.parse_args()
    if args.gmx:
        args.gmx = args.gmx.resolve(strict=True)
        eq.require(args.decode and args.gmx.is_file(), "Use a valid decoder with --decode")
    failures = []
    for key, (version, _) in PRIMARY.items():
        for v in (VERSIONS if args.all_releases else (version,)):
            failures.extend(check_pair(key, v, args))
            if key == "A" and args.all_releases:
                check_refresh(v, args)
    print("Raw replay complete. Structural recomputation", "enabled" if args.decode else "disabled")
    print("Reproduced primary failures", json.dumps(failures))
    return int(args.require_pass and bool(failures))


if __name__ == "__main__":
    sys.exit(main())
