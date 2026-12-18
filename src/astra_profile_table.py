#!/usr/bin/env python3
"""Summarize kernel time for the fixed 2,000-step Nsight diagnostic runs.

Overlapping kernels cannot be added to infer wall time. Never use profile
timings or one-shot pilots in a ratio of confirmed run medians.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    "lj": ("compact::lj", "ljI16Kernel", "nbLjRowKernel"),
    "prune": ("PruneKernel", "fastPrune", "splitInner", "filterInner"),
    "predict": ("centerPrune",),
    "convert": ("compressRows",),
    "search": ("findFour", "findNeighbors", "uniformStrips", "findAtomRows"),
    "coupling": ("fusedLeapFrogZeroFAndCouple", "postCoupleScaleAndStopCm", "advanceEpochAndPrefetchRng"),
    "pack": ("packU32Ghost", "unpackU32ToX"),
    "sort": ("RadixSort", "::gather(", "::makeKeys(", "::putInBox("),
    "bonded": ("bondedKernel",),
}


def kernel_summary(file):
    with file.open(encoding="utf-8") as fp:
        lines = iter(fp)
        if not any(s.startswith("Time (%),Total Time (ns),Instances,") for s in lines):
            raise ValueError(f"Missing summary at {file}")
        for row in csv.reader(lines):
            if not row or len(row) != 9 or not row[1].isdigit():
                break
            yield row[8], int(row[1]), int(row[2])


def summarize(file):
    tot = dict.fromkeys(GROUPS, 0)
    count = dict.fromkeys(GROUPS, 0)
    for name, ns, runs in kernel_summary(file):
        for group, parts in GROUPS.items():
            if any(part in name for part in parts):
                tot[group] += ns
                count[group] += runs
                break
    n = count["lj"]
    if n != 2001:
        raise ValueError(f"Expected 2,001 primary LJ calls at {file}, saw {n}")
    return [n, count["prune"], *(f"{ns/n/1000:.3f}" for ns in tot.values())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="*", help="B labels, e.g. native18 native21")
    args = p.parse_args()
    base = ROOT / "results/astra_gpu/main/B"
    labels = args.runs or sorted(d.name for d in base.iterdir()
                                 if re.fullmatch(r"native[0-9]+", d.name) and int(d.name[6:]) >= 18
                                 and (d / "nsys/nsys-stats.csv").exists())
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(["build", "steps", "prunes", *(f"{g}_us_per_step" for g in GROUPS)])
    for lab in labels:
        writer.writerow([lab, *summarize(base / lab / "nsys/nsys-stats.csv")])


if __name__ == "__main__":
    main()
