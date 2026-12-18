#!/usr/bin/env python3
"""Run one fixed native configuration through the stock-main verification path.

Choose a new label whenever the fork or its flags change. Pilot trials are
one-shot screens. Only time trials use the stock confirmation clock sampler.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import astra_confirm
import astra_sweep
import verify_equiv as eq

ROOT = eq.ROOT
GATE = ("step0", "step1", "step5", "step10", "short", "outputs", "checkpoint")


def flags(args):
    out = ["--ntomp", str(args.ntomp), "--pin", "on", "--bonded", "gpu", "--update", "cpu",
           "--native", "direct" if args.direct else "graph", "--ci", str(args.ci),
           "--cells", str(args.cells or (1 if args.system == "A" else 2)), "--prune", str(args.prune)]
    if not args.half:
        out.append("--full-list")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("system", choices=("A", "B"))
    ap.add_argument("label")
    ap.add_argument("modes", nargs="+", choices=GATE + (
        "gate", "nsys", "cycles", "twin", "pilot", "time", "thermo", "all", "structure", "timing"))
    ap.add_argument("--fork", choices=("native", "native-a", "native-ref"), default="native")
    ap.add_argument("--version", choices=("main", "v2026.4", "v2025.6"), default="main",
                    help="stock TPR and reference suite for the pinned main fork")
    ap.add_argument("--stock", default="stock-port")
    ap.add_argument("--stock-outer", action="store_true",
                    help="also use stock-outer for A thermo/structure, retaining tuned-stock diagnostics")
    ap.add_argument("--ci", type=int, default=4, choices=(1, 4, 8))
    ap.add_argument("--cells", type=int, choices=(1, 2))
    ap.add_argument("--prune", type=int, default=4)
    ap.add_argument("--ntomp", type=int, default=8)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--reset", type=int, default=5000)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    key = args.system
    suite = ROOT / "results/astra_gpu" / args.version
    eq.require(not args.stock_outer or key == "A" and args.stock == "stock-port",
               "Use the paired A stock labels for the two-control comparison")
    eq.require(args.dry_run or ROOT == Path("/workspace/gmx5x-lab"), "Remote-only GPU benchmark")
    for name in (args.label, args.stock):
        eq.require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name)
                   and name != "input", "Invalid label")
    eq.require(not args.label.startswith("neutral") and args.label != args.stock, "Invalid candidate")
    eq.require(args.repeat >= 1 and args.first >= 1 and args.ntomp > 0, "Invalid run size")
    eq.require(args.prune in eq.native_strides(key), "Unsupported prune interval")
    eq.require(args.steps is None or len(args.modes) == 1 and args.modes[0] in ("pilot", "time", "thermo"),
               "Choose one mode for an explicit length")
    modes = [part for m in args.modes for part in (GATE if m == "gate" else [m])]
    eq.require(len(set(modes)) == len(modes), "Duplicate mode")
    cmd = flags(args)
    binary = ROOT / "build" / args.fork / "bin/gmx"
    base = suite / key
    out = base / args.label
    reference = base / args.stock
    for mode in modes:
        if args.dry_run:
            print(json.dumps(dict(system=key, mode=mode, flags=cmd, label=args.label, fork=args.fork,
                                  version=args.version)))
            continue
        if mode == "pilot":
            eq.require(not (out / "time01").exists(), "Use a fresh pilot label")
            row = astra_sweep.pilot(suite, binary, key, args.label, cmd, args.steps or 30000, args.reset)
            eq.write_json(out / "pilot.json", row)
            print(json.dumps(row), flush=True)
            eq.require(not row["error"] and bool(row["ns_day"]), "Pilot failed")
            continue
        if mode not in ("checkpoint", "structure", "timing", "all"):
            length = args.steps or ({"A": 1250000, "B": 1000000}[key] if mode == "thermo" else 2000000)
            for rep in (range(args.first, args.first+args.repeat) if mode == "time" else (1,)):
                astra_confirm.perform(key, args.version, args.label, cmd, mode, rep, length, args.reset,
                                      binary=binary)
        if mode in GATE or mode in ("structure", "timing", "all") or (
                mode == "thermo" and (reference / mode / "run.json").is_file()):
            outer = base / "stock-outer" if args.stock_outer and mode in ("thermo", "structure", "all") else None
            report = eq.compare(mode, reference, out, outer_control=outer)
            eq.write_json(base / f"{mode}_{args.label}.json", report)
            print(f"{mode} ok={report['ok']}", flush=True)
            eq.require(report["ok"], f"{mode} outside tolerance")


if __name__ == "__main__":
    main()
