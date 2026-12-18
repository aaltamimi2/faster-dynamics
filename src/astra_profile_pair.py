#!/usr/bin/env python3
"""Capture or recheck separate, untimed profiles for the final paired configurations."""
import argparse
import csv
from pathlib import Path
import re
import sys

import astra_confirm
from astra_crosscheck import PRIMARY
import astra_phase4
from astra_profile_table import kernel_summary
import astra_release_audit as audit
import verify_equiv as eq

FILES = {"cycles": ("cycles.tsv", 5000), "nsys": ("nsys-stats.csv", 2000)}


def capture(key):
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote capture only")
    version, name = PRIMARY[key]
    base = audit.BASE / version / key
    manifest = {}
    for native, tag in enumerate(("stock-port", name)):
        step = eq.load_run(base / tag / "step0", "step0")
        timer = eq.load_run(base / tag / "time01", "time")
        eq.same_configuration(step, timer)
        astra_phase4.check_build(step)
        options = astra_phase4.command(step.meta, bool(native))
        for mode, (filename, n) in FILES.items():
            folder = base / tag / mode
            if not folder.exists():
                astra_confirm.perform(key, version, tag, options, mode, 1, n, 0,
                                      binary=Path(step.meta["build"]["gmx"]))
            run = eq.load_run(folder, mode)
            eq.same_configuration(step, run)
            eq.require(run.meta["nsteps"] == n and run.meta["resetstep"] == 0,
                       "Incorrect diagnostic duration")
            for file in (filename, "run.json", "command.json"):
                artifact = folder / file
                manifest[str(artifact.relative_to(base))] = eq.sha256(artifact)
            if mode == "nsys":
                for item in ("timeline.nsys-rep", "profiler.version"):
                    path = folder / item
                    eq.require(path.stat().st_size > 0, "Missing raw profiler evidence")
                    manifest[str(path.relative_to(base))] = eq.sha256(path)
    output = base / f"profiles_{name}.json"
    if output.exists():
        eq.require(eq.read_json(output) == manifest, "Diagnostic manifest changed")
    else:
        eq.write_json(output, manifest)
    print(version, key, len(manifest), "profile artifacts", flush=True)


def summary(key):
    version, name = PRIMARY[key]
    base = audit.BASE / version / key
    manifest = eq.read_json(base / f"profiles_{name}.json")
    eq.require(len(manifest) == 16, "Incomplete profile manifest")
    for label in ("stock-port", name):
        timer = audit.receipt(base / label / "time01")
        for mode, (filename, n) in FILES.items():
            folder = base / label / mode
            for f in (filename, "run.json", "command.json"):
                eq.require(eq.sha256(folder / f) == manifest[f"{label}/{mode}/{f}"],
                           f"Changed diagnostic file {f}")
            meta = audit.receipt(folder)
            if mode == "nsys":
                for raw in ("timeline.nsys-rep", "profiler.version"):
                    expected = manifest[f"{label}/{mode}/{raw}"]
                    if (folder / raw).exists():
                        eq.require(eq.sha256(folder / raw) == expected, f"Changed {raw}")
            eq.require(meta["kind"] == mode and meta["nsteps"] == n and meta["resetstep"] == 0
                       and all(timer[k] == meta[k] for k in
                               ("build", "device", "flags", "system", "tpr_sha256", "mdp_sha256")),
                       "Diagnostic and timing configurations differ")
        totals, runs = {}, {}
        for kernel, ns, calls in kernel_summary(base / label / "nsys/nsys-stats.csv"):
            short = re.split(r"[<(]", kernel)[0].split("::")[-1].split()[-1]
            totals[short] = totals.get(short, 0) + ns
            runs[short] = runs.get(short, 0) + calls
        steps = FILES["nsys"][1] + 1
        # The upstream prefix changed from nbnxn in 2026 to nbnxm on main.
        interactions = sum(c for k, c in runs.items() if k.startswith(("nbnxn_kernel_Elec", "nbnxm_kernel_Elec"))
                           or k in ("lj", "ljI16Kernel"))
        eq.require(interactions == steps, f"Incomplete nonbonded profile at {label}")
        for k in sorted(totals, key=totals.get, reverse=True):
            yield [key, version, label, k, runs[k], totals[k], f"{totals[k]/(1000*steps):.6f}"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture", "summary"))
    args = p.parse_args()
    if args.action == "summary":
        t = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        t.writerow(["system", "stock_version", "label", "kernel", "calls", "total_ns", "us_per_step"])
    for system in ("A", "B"):
        if args.action == "capture":
            capture(system)
        else:
            t.writerows(summary(system))
