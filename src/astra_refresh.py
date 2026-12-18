#!/usr/bin/env python3
"""Run the three predeclared A inner-list sensitivity pairs, without timing.

No control simulations are launched here. All three original TPRs, control
measurements and gate criteria are reused. Keep every observed comparison.
"""
import argparse
from pathlib import Path

import astra_confirm
from astra_matched_pairs import A_PAIRS
from astra_native_runs import GATE
from astra_phase4 import command, check_build
import verify_equiv as eq

LABEL = "a48p4"
NSTEPS = 2_500_000


def settings(original):
    cfg = original["flags"]
    eq.require(cfg["native"] == dict(prune=8, ci=4, cells=1, full=1, mode="graph"),
               "Expected the predefined eight-step A reference")
    return dict(cfg, native=dict(cfg["native"], prune=4))


def run(version, tag, seed, execute):
    base = eq.ROOT / "results/astra_gpu" / version / "A"
    stock, outer = (("stock-port", "stock-outer") if version == "v2026.4"
                    else ("stock-f4", "stock-outer50"))
    sp = eq.read_json(base / tag / "step0/run.json")
    flags = settings(sp)
    args = command(dict(sp, flags=flags), True)
    print(version, seed, stock, outer, LABEL, NSTEPS, args, flush=True)
    inp = eq.read_json(base / "input/input.json")
    eq.require(int(inp["resolved"]["ld-seed"]) == seed
               and sp["tpr_sha256"] == inp["tpr_sha256"]
               and sp["mdp_sha256"] == eq.snapshot("A")["mdp_sha256"], "Wrong inputs")
    if not execute:
        return
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Use only the assigned host")
    original = eq.load_run(base / tag / "step0", "step0")
    check_build(original)
    tuned = eq.load_run(base / stock / "thermo", "thermo")
    static = eq.load_run(base / outer / "thermo", "thermo")
    eq.check_outer_reference(tuned, static)
    eq.require(tuned.meta["nsteps"] == NSTEPS, "Incompatible prior controls")
    binary = Path(sp["build"]["gmx"])
    dest = base / LABEL
    for gate in (*GATE, "thermo", "structure"):
        if gate not in ("structure", "checkpoint"):
            folder = dest / gate
            if not folder.exists():
                astra_confirm.perform("A", version, LABEL, args, gate, 1, NSTEPS, 0, binary=binary)
            current = eq.load_run(folder, gate)
            eq.require(current.meta["flags"] == flags and current.meta["build"] == sp["build"]
                       and current.meta["tpr_sha256"] == sp["tpr_sha256"]
                       and current.meta["device"] == sp["device"], "Unexpected configuration")
        ensemble = gate in ("thermo", "structure")
        result = eq.compare(gate, base / stock, dest, outer_control=base / outer if ensemble else None)
        path = base / f"{gate}_{LABEL}.json"
        if path.exists():
            eq.require(eq.read_json(path) == result, "Recorded result differs")
        else:
            eq.write_json(path, result)
        if ensemble:
            print(version, gate, "static failures", result[gate]["failures"], "tuned failures",
                  result["tuned_stock_diagnostics"][gate]["failures"], flush=True)
        else:
            eq.require(result["ok"], f"{version} {gate} did not pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Run the fixed cohort on the assigned GPU")
    args = parser.parse_args()
    for triple in A_PAIRS:
        run(*triple, args.execute)
