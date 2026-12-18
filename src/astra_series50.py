#!/usr/bin/env python3
"""Reproduce and check the three 50 ns aggregate trajectories for B.

Decode only on the host with the archived outputs. The default action
cross-checks the small series against the full two-arm gate and its
independent outer-list control. No gate decision uses this summary.
"""
import argparse
import json
import math
from pathlib import Path

import astra_replicas as repeats
import neon_struct_metrics as metrics
import verify_equiv as eq


BASE = eq.ROOT / "results/astra_gpu/main/B"
OUT = BASE / "series50"
NAMES = ("stock-port50", "stock-outer50", "native48x50")


def same_check(old, new):
    """Allow double reduction roundoff across NumPy builds. Decisions must match."""
    if isinstance(old, dict):
        return isinstance(new, dict) and old.keys() == new.keys() and all(
            same_check(value, new[k]) for k, value in old.items())
    if isinstance(old, float) and isinstance(new, float):
        return math.isclose(old, new, rel_tol=1e-12, abs_tol=1e-14)
    return type(old) is type(new) and old == new


def decode(names):
    stock = eq.load_run(BASE / NAMES[0] / "thermo", "thermo")
    binary = stock.meta["build"]["gmx"]
    eq.require(eq.sha256(Path(binary)) == stock.meta["build"]["gmx_sha256"], "Changed decoder")
    OUT.mkdir(exist_ok=True)
    for name in names:
        run = eq.load_run(BASE / name / "thermo", "thermo")
        if name != NAMES[0]:
            eq.compatible(stock, run)
        eq.require(run.meta["nsteps"] == 2_500_000 and not run.meta["resetstep"], "Changed duration")
        doc = metrics.analyze_system_b(run.path / "md.xtc", binary)
        eq.require(doc["steps"] == eq.cadence(2_500_000, 10_000, False), "Incomplete trajectory")
        repeats.record(OUT / f"{name}.json", doc)
        print(name, repeats.series_stats(doc), flush=True)


def check():
    gate = eq.read_json(BASE / "structure_native48x50.json")
    data = [eq.read_json(OUT / f"{name}.json") for name in NAMES]
    summary = {}
    for name, doc in zip(NAMES, data):
        run = eq.read_json(BASE / name / "thermo/run.json")
        eq.require(run["tpr_sha256"] == gate["tpr_sha256"] and run["mdp_sha256"] == gate["mdp_sha256"]
                   and run["device"] == gate["device"] and run["nsteps"] == 2_500_000,
                   f"Inconsistent 50 ns trajectory at {name}")
        eq.require(doc["steps"] == eq.cadence(run["nsteps"], 10_000, False)
                   and doc["times_ps"] == [s * eq.DT for s in doc["steps"]]
                   and doc["nframes"] == run["metrics"]["xtc_frames"] == 251, "Wrong frames")
        summary[name] = dict(xtc_sha256=run["sha256"]["md.xtc"], **repeats.series_stats(doc))
    eq.require(len({row["xtc_sha256"] for row in summary.values()}) == len(NAMES), "Duplicate XTC")
    for idx, k in enumerate(("structure", "outer_diagnostics")):
        original = gate[k]
        replay = metrics.compare_struct("B", data[idx], data[-1])
        eq.require(all(x["ok"] and x["step"] == 2_500_000 for x in original["checkpoints"]),
                   f"Failed {k} checkpoint")
        eq.require(original["summaries"] == [data[idx]["summary"], data[-1]["summary"]],
                   f"Different {k} raw series summaries")
        for field in ("checks", "failures", "ok"):
            eq.require(same_check(original[field], replay[field]), f"Different {k} {field}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decode", nargs="+", choices=NAMES)
    args = parser.parse_args()
    if args.decode:
        decode(args.decode)
    else:
        summary = check()
        repeats.record(OUT / "summary.json", summary)
        print(json.dumps(summary, indent=2))
