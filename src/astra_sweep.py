#!/usr/bin/env python3
"""Sequential pilot grid for stock single-rank offload and thread selection.

The warm pilot is shorter than a claimable result. Re-measure default and
best using clean time01..time03 directories and the same production length.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from verify_equiv import ROOT, require

THREADS = (1, 2, 4, 8, 16, 32)


def matrix(system, threads=THREADS):
    yield "default", ["--ntomp", "0", "--pin", "auto", "--default-offload"]
    # A cannot offload vsites or triangles. Record the explicit rejection.
    if system == "A":
        yield "forcegpu", ["--ntomp", "4", "--pin", "on", "--bonded", "gpu", "--update", "gpu"]
    for n in threads:
        prefix = ["--ntomp", str(n), "--pin", "on"]
        yield f"auto{n}", prefix + ["--default-offload"]
        if system == "A" or n >= 4:
            yield f"cpu{n}", prefix + ["--nb", "cpu", "--bonded", "cpu", "--update", "cpu"]
        for bonded in ("cpu", "gpu"):
            for update in (("cpu",) if system == "A" else ("gpu", "cpu")):
                name = "b" + bonded[0] + "u" + update[0]
                options = prefix + ["--bonded", bonded, "--update", update]
                yield name + str(n), options
                if update == "gpu":
                    yield name + "graph" + str(n), options + ["--graph"]


def pilot(suite, gmx, system, label, args, steps, warmup):
    directory = suite / system / label / "time01"
    path = directory / "run.json"
    if not directory.exists():
        cmd = [ROOT / "src/bench_harness.sh", "run", "--suite", suite, "--gmx", gmx,
               "--system", system, "--label", label, "--mode", "time", "--steps", str(steps),
               "--resetstep", str(warmup), "--device", "gpu", "--repeat", "1", *args]
        start = time.monotonic()
        status = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(f"{system} {label} {time.monotonic()-start:.2f}s {status.stdout.strip().splitlines()[-1]}",
              flush=True)
    meta = json.loads(path.read_text()) if path.exists() else None
    if not meta:
        console = directory / "console.txt"
        error = console.read_text(errors="replace") if console.is_file() else ""
        error = error.partition("Fatal error:")[-1].partition("For more information")[0].strip()
        return dict(system=system, label=label, ns_day="", us_step="", seconds="",
                    requested=" ".join(args), error=" ".join(error.split())[-200:])
    require(meta["nsteps"] == steps and meta["resetstep"] == warmup
            and meta["build"]["gmx"] == str(gmx), "Inconsistent pilot receipt")
    metrics = meta["metrics"]
    return dict(system=system, label=label, ns_day=metrics["ns_day"], us_step=metrics["us_step"],
                seconds=metrics["seconds"], requested=" ".join(args), error="")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("version", choices=("v2026.4", "v2025.6", "main"))
    ap.add_argument("--tag", choices=("pilot", "refine", "confirm"), default="pilot")
    ap.add_argument("--system", choices=("A", "B", "both"), default="both")
    ap.add_argument("--steps", type=int, default=4500)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--configs", help="comma-separated configuration keys")
    args = ap.parse_args()
    require(ROOT == Path("/workspace/gmx5x-lab"), "Run the GPU sweep only on the allocated host")
    require(0 < args.warmup < args.steps, "Invalid warmup")
    suite = ROOT / "results/astra_gpu" / args.version
    gmx = ROOT / "build" / args.version / "bin/gmx"
    jobs = []
    for key in ("AB" if args.system == "both" else args.system):
        threads = THREADS if not args.configs else sorted(set(THREADS + (3, 5, 6, 7, 9, 10, 12, 14)))
        for name, options in matrix(key, threads):
            if not args.configs or name in args.configs.split(","):
                jobs.append((key, args.tag + "-" + name, options))
    require(len(jobs) > 0, "No configurations selected")
    random.Random(35029).shuffle(jobs)
    report = suite / f"{args.tag}-{args.system}.tsv"
    rows = []
    print(f"Start {len(jobs)} trials", datetime.datetime.now(datetime.timezone.utc), flush=True)
    for key, label, options in jobs:
        row = pilot(suite, gmx, key, label, options, args.steps, args.warmup)
        rows.append(row)
        rows.sort(key=lambda r: (r["system"], -float(r["ns_day"] or 0)))
        with report.with_suffix(".tmp").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(report.with_suffix(".tmp"), report)
    print("Done:", report, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(str(exc))
