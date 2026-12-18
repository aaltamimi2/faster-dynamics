#!/usr/bin/env python3
"""Confirm the same CUDA binary against a secondary release and its own TPR.

Use fresh directories for both sides, including GROMACS main where an older
patch already has a complete three-repeat timing series. No prior clock sample
is eligible for use as one of the new stock legs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import astra_confirm
import astra_native_runs
import astra_phase4
import verify_equiv as eq

PRIMARY = {"A": ("v2026.4", "a48paired"), "B": ("main", "native48")}
VERSIONS = ("main", "v2026.4", "v2025.6")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=PRIMARY)
    p.add_argument("version", choices=VERSIONS)
    p.add_argument("action", choices=("plan", "gate", "time"))
    args = p.parse_args()
    key, version = args.key, args.version
    primary, tag = PRIMARY[key]
    eq.require(version != primary, "Use astra_phase4.py for the primary reference")
    folder = eq.ROOT / "results/astra_gpu"
    base = folder / version / key
    baseline = eq.read_json(base / "baseline.json")
    best = baseline["series"][baseline["best_measured_stock"]]
    labels = ("stock-f4", key.lower() + "48cross")
    ref = eq.read_json(folder / primary / key / tag / "step0/run.json")
    count = 2_000_000 if key == "A" else 1_200_000
    commands = [astra_phase4.command(best, False), astra_phase4.command(ref, True)]
    if args.action == "plan":
        print(version, key, labels, commands, count)
        return
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote-only GPU comparisons")
    inp = eq.prepared(base / "input")
    eq.require(inp["stock"] == best["build"] and baseline["tpr_sha256"] == inp["tpr_sha256"]
               and inp["snapshot"]["mdp_sha256"] == ref["mdp_sha256"]
               and baseline["device"] == ref["device"], "Inconsistent snapshot, TPR, or reference")
    for idx, source in enumerate((best, ref)):
        binary = source["build"]
        for item in ("gmx", "lib"):
            eq.require(eq.sha256(Path(binary[item])) == binary[item + "_sha256"], "Binary changed")
        for gate in astra_native_runs.GATE:
            if gate == "checkpoint":
                continue
            folder = base / labels[idx] / gate
            if args.action == "gate" and not folder.exists():
                astra_confirm.perform(key, version, labels[idx], commands[idx], gate, 1,
                                      count, 0, binary=Path(binary["gmx"]))
            run = eq.load_run(folder, gate)
            eq.require(run.meta["flags"] == source["flags"] and run.meta["build"] == binary
                       and run.meta["device"] == ref["device"], f"Changed controls at {folder}")
    for gate in astra_native_runs.GATE:
        result = eq.compare(gate, base / labels[0], base / labels[1])
        dst = base / f"{gate}_{labels[1]}.json"
        if args.action == "gate" and not dst.exists():
            eq.write_json(dst, result)
        eq.require(result["ok"] and eq.read_json(dst) == result, f"Failed or changed gate {gate}")
    print(version, key, "all secondary prechecks passed", flush=True)
    if args.action == "time":
        astra_phase4.paired(argparse.Namespace(
            key=key, candidate=labels[1], stock=labels[0], version=version, steps=count,
            reset=5000, dry_run=False))


if __name__ == "__main__":
    main()
