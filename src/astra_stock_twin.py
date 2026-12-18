#!/usr/bin/env python3
"""Independent stock B repeat. Preserve raw RDF and aggregate diagnostics."""
from pathlib import Path
import sys
import tempfile

from astra_confirm import perform
import neon_struct_metrics as sm
import verify_equiv as eq


def main():
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote validation only")
    base = eq.ROOT / "results/astra_gpu/main/B"
    stock = base / "stock-port"
    twin = base / "stock-twin"
    if sys.argv[1:] == ["run"]:
        perform("B", "main", twin.name, ["--ntomp", "16", "--pin", "on", "--bonded", "gpu",
                                              "--update", "gpu"], "thermo", 1, 1000000, 0)
        return
    eq.require(sys.argv[1:] == ["analyze"], "Expected run or analyze")
    tempfile.tempdir = str(eq.ROOT / "results")
    gmx = eq.read_json(base / "input/input.json")["stock"]["gmx"]
    a, b = [eq.load_run(label / "thermo", "thermo") for label in (stock, twin)]
    eq.same_configuration(a, b)
    eq.compatible(a, b)
    for label in (stock, twin, base / "native02"):
        run = eq.load_run(label / "thermo", "thermo")
        eq.require(run.meta["nsteps"] == 1000000, "Expected 20 ns")
        series = sm.analyze_system_b(run.path / "md.xtc", gmx)
        eq.require(series["steps"] == eq.cadence(1000000, 10000, False), "Missing frames")
        eq.write_json(base / f"struct_{label.name}_20ns.json", series)
        print(label.name, len(series["steps"]), "frames", flush=True)
    for gate in ("thermo", "structure"):
        report = eq.compare(gate, stock, twin)
        eq.write_json(base / f"{gate}_stock-twin.json", report)
        print(gate, "ok", report["ok"], "failures", report[gate]["failures"], flush=True)


if __name__ == "__main__":
    main()
