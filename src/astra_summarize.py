#!/usr/bin/env python3
"""Revalidate clean repeats, sort measured medians and summarize clocks.

Each report is per-system and per-grompp input. Rates across different TPRs
can be compared descriptively but are never paired here.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics

import verify_equiv as eq


def clock_stats(file: Path, uuid: str) -> dict:
    with file.open(newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        title = next(reader)
        eq.require(title[:2] == ["timestamp", "uuid"] and len(title) == 9, "Bad clock headers")
        samples = list(reader)
    eq.require(all(len(s) == 9 and s[1] == uuid for s in samples), "Unknown clock source")
    eq.require(len(samples) >= 3, "Missing clock observations")
    # Omit the first and last samples, which can be from outside mdrun.
    rows = samples[1:-1]
    stats = {"samples": len(samples), "sha256": eq.sha256(file)}
    for column, name in [(2, "sm_MHz"), (3, "mem_MHz"), (4, "degC"), (5, "W"), (7, "gpu_pct")]:
        values = [float(s[column].split()[0]) for s in rows]
        stats[name] = [min(values), statistics.median(values), max(values)]
    stats["states"] = sorted({s[6] for s in rows})
    return stats


def report(root: Path, names: list[str]) -> dict:
    prepared = eq.prepared(root / "input")
    labels = {}
    reference = None
    for name in names:
        eq.require(name and Path(name).name == name and name not in labels, "Bad label")
        runs, stats = eq.timing(root / name)
        current = runs[0]
        if reference is None:
            reference = current
        else:
            eq.compatible(reference, current)
        clocks = [clock_stats(run.path.with_name(run.path.name + "-clocks.csv"),
                              run.meta["device"]["uuid"]) for run in runs]
        labels[name] = dict(**stats, stock=current.meta["build"] == prepared["stock"],
                            build=current.meta["build"], flags=current.meta["flags"],
                            env=current.meta["env"], clocks=clocks, outer=current.metrics["outer_list"],
                            counters=[r.metrics["cycles"] for r in runs],
                            commands=[r.meta["command"] for r in runs],
                            run_hashes=[eq.sha256(r.path / "run.json") for r in runs])
    stock = [key for key in labels if labels[key]["stock"]]
    eq.require(bool(stock), "Need a verified stock series")
    winner = max(stock, key=lambda name: labels[name]["median_ns_day"])
    return dict(system=prepared["system"], mdp_sha256=reference.meta["mdp_sha256"],
                tpr_sha256=prepared["tpr_sha256"], device=reference.meta["device"],
                nsteps=reference.meta["nsteps"], resetstep=reference.meta["resetstep"],
                best_measured_stock=winner, target_us_step=labels[winner]["median_us_step"]/5,
                timing_only=True, series=labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", type=Path)
    p.add_argument("labels", nargs="+", help="series within each system directory")
    p.add_argument("--system", choices=("A", "B", "both"), default="both")
    p.add_argument("--out", default="baseline.json")
    args = p.parse_args()
    eq.require(Path(args.out).name == args.out and args.out.endswith(".json"), "Bad report name")
    for key in ("AB" if args.system == "both" else args.system):
        root = args.suite / key
        summary = report(root, args.labels)
        eq.write_json(root / args.out, summary)
        print(key, summary["best_measured_stock"], "5x target %.3f us" % summary["target_us_step"])
        for name, stats in summary["series"].items():
            print(f'{key} {name:20} {stats["median_ns_day"]:.3f} ns/day '
                  f'({stats["median_us_step"]:.3f} us/step) {stats["ns_day"]}', flush=True)


if __name__ == "__main__":
    main()
