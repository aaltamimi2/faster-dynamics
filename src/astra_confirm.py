#!/usr/bin/env python3
"""Stock and neutral-RF profiles and clean repeats with immutable shared TPRs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

import astra_sweep
import verify_equiv as eq

ROOT = eq.ROOT
THREADS = sorted(set(astra_sweep.THREADS + (3, 5, 6, 7, 9, 10, 12, 14)))


def perform(key, version, label, flags, mode, rep, steps, reset, *, binary=None):
    suite = ROOT / "results" / ("astra_sysC" if key == "C" else "astra_gpu") / version
    neutral = label.startswith("neutral")
    fork = "neutral-main" if version == "main" else "neutral-rf"
    if binary is None:
        binary = ROOT / "build" / (fork if neutral else version) / "bin/gmx"
    cmd = [ROOT / "src/bench_harness.sh", "run", "--suite", suite, "--gmx", binary, "--system", key,
           "--device", "gpu", "--label", label, "--mode", mode, *flags]
    if neutral:
        eq.require(version in ("v2026.4", "main"), "Unknown neutral-RF fork")
        cmd += ["--neutral-rf"]
    base = suite / key / label
    folder = base / (f"time{rep:02d}" if mode == "time" else mode)
    if mode == "time":
        cmd += ["--steps", str(steps), "--resetstep", str(reset), "--repeat", "1", "--first", str(rep)]
    elif mode == "thermo" or (key == "C" and mode in ("short", "cycles", "nsys")):
        cmd += ["--steps", str(steps)]
    if folder.exists():
        raise SystemExit(f"Run already exists: {folder}")
    if mode == "time":
        # Sample asynchronously at 1 Hz, outside mdrun, identically on all timing trials.
        base.mkdir(exist_ok=True)
        with (base / (folder.name + "-clocks.csv")).open("x") as log:
            sample = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,uuid,clocks.sm,clocks.mem,"
                                       "temperature.gpu,power.draw,pstate,utilization.gpu,utilization.memory",
                                       "--format=csv", "--loop=1"], stdout=log)
            try:
                subprocess.run(cmd, check=True)
                eq.require(sample.poll() is None, "Lost clock sampler")
            finally:
                sample.terminate()
                sample.wait(timeout=10)
        run = eq.load_run(folder, "time")
        eq.require(run.metrics["seconds"] >= eq.MIN_SECONDS, "Insufficient duration for timing")
    else:
        subprocess.run(cmd, check=True)
    return folder


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", choices=("v2026.4", "v2025.6", "main"), default="v2026.4")
    p.add_argument("--system", choices=("A", "B", "both"), default="both")
    p.add_argument("--a", default="bguc6")
    p.add_argument("--b", default="bgug16")
    p.add_argument("--variants", default="stock,neutral",
                   help="comma-separated subset of stock, neutral, default")
    p.add_argument("--modes", default="cycles,nsys")
    p.add_argument("--tag", default="best")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--a-steps", type=int, default=350000)
    p.add_argument("--b-steps", type=int, default=250000)
    p.add_argument("--reset", type=int, default=5000)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    eq.require(args.dry_run or ROOT == Path("/workspace/gmx5x-lab"), "Remote-only GPU benchmark")
    variants = args.variants.split(",")
    eq.require(set(variants) <= {"stock", "neutral", "default"} and len(set(variants)) == len(variants),
               "Unknown or repeated variant")
    eq.require(args.tag.isalnum() and 1 <= args.first <= 99 and 1 <= args.repeat <= 99,
               "Invalid benchmark tag or repeat count")
    modes = args.modes.split(",")
    eq.require(args.repeat == 1 or modes == ["time"], "Only timing trials may be repeated")
    start = time.monotonic()
    for rep in range(args.first, args.first + args.repeat):
        for key in ("AB" if args.system == "both" else args.system):
            requested = args.a if key == "A" else args.b
            choice = dict(astra_sweep.matrix(key, THREADS))
            steps = args.a_steps if key == "A" else args.b_steps
            for mode in modes:
                for variant in (variants if rep % 2 else variants[::-1]):
                    label = variant + "-" + args.tag
                    flags = choice["default" if variant == "default" else requested]
                    if args.dry_run:
                        print(json.dumps([key, args.version, label, flags, mode, rep, steps, args.reset]))
                        continue
                    perform(key, args.version, label, flags, mode, rep, steps, args.reset)
                    print(f"Elapsed {time.monotonic() - start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
