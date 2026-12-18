#!/usr/bin/env python3
"""Check COM velocities immediately before and after the scheduled step 100."""
import argparse
from pathlib import Path
import re
import subprocess

import astra_phase4 as phase4
import neon_struct_metrics as sm
import verify_equiv as eq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--system", choices=("A", "B"), default="A")
    parser.add_argument("--version", choices=("main", "v2026.4"), default="main")
    args = parser.parse_args()
    eq.require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,51}", args.label), "Invalid label")
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote diagnostic only")
    root = eq.ROOT
    key = args.system
    suite = root / "results/astra_gpu" / args.version
    base = suite / key
    decoder = root / "build" / args.version / "bin/gmx"
    result = {}
    for tag, native in (("stock-port", False), (args.label, True)):
        before = eq.load_run(base / tag / "short", "short")
        eq.require(before.meta["nsteps"] == 100, "Wrong pre-removal length")
        phase4.check_build(before)
        binary = before.meta["build"]["gmx"]
        if not native:
            eq.require(Path(binary) == decoder, "Stock and checkpoint decoder differ")
        label = tag + "-postcm"
        options = phase4.command(before.meta, native)
        cmd = [root / "src/bench_harness.sh", "run", "--suite", suite, "--system", key,
               "--gmx", binary, "--device", "gpu", "--label", label,
               "--mode", "short", "--steps", "101", *options]
        directory = base / label / "short"
        if not (directory / "run.json").is_file():
            subprocess.run(cmd, check=True)
        after = eq.load_run(directory, "short")
        eq.same_configuration(before, after)
        eq.require(after.meta["nsteps"] == 101, "Wrong post-removal length")
        states = [sm.analyze_cpt(key, r.path / "md.cpt", str(decoder)) for r in (before, after)]
        eq.require([s["step"] for s in states] == [100, 101], "Wrong checkpoint steps")
        result[tag] = states
        print(tag, [s["v_cm_norm_nm_ps"] for s in states], flush=True)
    directory = root / "results/astra_ablation" / key
    directory.mkdir(parents=True, exist_ok=True)
    eq.write_json(directory / f"stopcm_{args.label}_spec3.json", result)
    for states in result.values():
        eq.require(all(s["ok"] for s in states) and states[1]["v_cm_norm_nm_ps"] <= 1.e-6,
                   "Post-removal velocity or checkpoint geometry outside tolerance")


if __name__ == "__main__":
    main()
