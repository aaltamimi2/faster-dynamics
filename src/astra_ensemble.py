#!/usr/bin/env python3
"""Run the 50 ns paired controls using the builds and flags from step zero."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

import astra_confirm
import astra_phase4 as phase4
import verify_equiv as eq

STEPS = 2_500_000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("system", choices=("A", "B"))
    p.add_argument("candidate")
    p.add_argument("actions", nargs="+", choices=("stock", "outer", "native", "check"))
    p.add_argument("--version", choices=("main", "v2025.6", "v2026.4"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    key = args.system
    version = args.version or {"A": "v2026.4", "B": "main"}[key]
    eq.require(key == "A" or version == "main", "System B uses the main production TPR")
    eq.require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,51}", args.candidate)
               and not args.candidate.startswith(("stock", "neutral", "input")), "Unsafe label")
    # Main B already has 20 ns trials. Use the existing secondary stock
    # builds for the two further membrane seeds, including main's outer run.
    cross = key == "A" and version != "v2026.4"
    stock_label = "stock-f4" if cross else "stock-port"
    labels = {"stock": stock_label + ("50" if key == "B" else ""),
              "outer": "stock-outer50" if cross or key == "B" else "stock-outer",
              "native": args.candidate + ("x50" if key == "B" else "")}
    base = eq.ROOT / "results/astra_gpu" / version / key
    if args.dry_run:
        print(version, key, labels, STEPS)
        return
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote-only GPU verification")
    stock, candidate = [eq.load_run(base / name / "step0", "step0")
                        for name in (stock_label, args.candidate)]
    eq.initial(stock, candidate)
    eq.require(stock.meta["build"] == eq.prepared(base / "input")["stock"], "Mismatch with grompp")
    f = stock.meta["flags"]
    eq.require((f["ntomp"], f["update"]) == phase4.TUNED[version, key], "Expected tuned reference")

    def checked(action):
        reference = candidate if action == "native" else stock
        run = eq.load_run(base / labels[action] / "thermo", "thermo")
        eq.require(run.meta["nsteps"] == STEPS and run.meta["resetstep"] == 0, "Wrong duration")
        if action == "outer":
            tuned = checked("stock")
            eq.compatible(tuned, run)
            eq.require(run.meta["build"] == tuned.meta["build"]
                       and run.meta["command"] == tuned.meta["command"]
                       and run.meta["flags"] == dict(tuned.meta["flags"], stock_outer_control=True)
                       and run.meta["env"] == dict(tuned.meta["env"], GMX_DISABLE_DYNAMICPRUNING="1"),
                       "Invalid static outer-list control")
        else:
            eq.same_configuration(reference, run)
        return run

    for action in args.actions:
        if action == "check":
            for family in labels:
                checked(family)
            ref = base / labels["stock"]
            outer = base / labels["outer"]
            new = base / labels["native"]
            ok = True
            for gate in ("thermo", "structure"):
                report = eq.compare(gate, ref, new, outer_control=outer if key == "A" else None)
                if key == "B":
                    # B keeps the tuned stock as primary. Retain a second independent diagnostic.
                    alt = eq.compare(gate, outer, new)
                    report["outer_diagnostics"] = alt[gate]
                eq.write_json(base / f"{gate}_{new.name}.json", report)
                print(key, gate, report["ok"], report[gate]["failures"], flush=True)
                ok &= report["ok"]
            eq.require(ok, "50 ns ensemble outside the predeclared bounds")
        else:
            ref = candidate if action == "native" else stock
            phase4.check_build(ref)
            flags = phase4.command(ref.meta, action == "native")
            if action == "outer":
                flags.append("--stock-outer-control")
            folder = base / labels[action] / "thermo"
            if not folder.exists():
                astra_confirm.perform(key, version, labels[action], flags, "thermo", 1, STEPS, 0,
                                      binary=Path(ref.meta["build"]["gmx"]))
            checked(action)


if __name__ == "__main__":
    main()
