#!/usr/bin/env python3
"""Fixed three-pair, 20 ns System B sensitivity analysis.

Use the same TPR and the natural numerical spread of GPU replays. This is
not a reseeded ensemble. Every trial is retained, including the first
aggregate merger. No pass/fail decision is formed by selecting replicas.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import astra_confirm
import astra_phase4 as phase4
import neon_struct_metrics as sm
import verify_equiv as eq

PAIRS = (("stock-port", "native48"), ("stock-twin", "native48r2"), ("stock-rep3", "native48r3"))
STEPS = 1_000_000


def series_stats(row):
    """Count frames with a single hydrophobic core and record transition times."""
    result = {}
    for tag in ("tail06", "tail07"):
        counts = row["series"][tag + "_N_clusters"]
        one = [i for i, v in enumerate(counts) if v == 1]
        times = row["times_ps"]
        result[tag] = {
            "one_core_frames": len(one), "frames": len(counts),
            "transitions_ps": [times[i] for i in range(1, len(counts)) if counts[i] != counts[i-1]],
            "last_count": counts[-1], "N_agg_w_mean": row["summary"][tag + "_N_agg_w_mean"],
        }
    return result


def record(path, data):
    if path.exists():
        eq.require(eq.read_json(path) == data, f"Existing results differ at {path}")
    else:
        eq.write_json(path, data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "analyze", "all", "plan"))
    args = p.parse_args()
    if args.action == "plan":
        print(PAIRS, STEPS)
        return
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Remote-only sensitivity runs")
    base = eq.ROOT / "results/astra_gpu/main/B"
    reference = [eq.load_run(base / label / "step0", "step0") for label in PAIRS[0]]
    eq.initial(*reference)
    eq.require(reference[0].meta["build"] == eq.prepared(base / "input")["stock"], "Wrong reference")
    decoder = reference[0].meta["build"]["gmx"]
    out = base / "repeat20"
    out.mkdir(exist_ok=True)
    tempfile.tempdir = str(eq.ROOT / "results")
    summary = {"pairs": [], "same_tpr": reference[0].meta["tpr_sha256"], "nsteps": STEPS,
               "seeds_changed": False, "trajectories": {}}
    for rep, names in enumerate(PAIRS, start=1):
        pair = {}
        for idx, label in enumerate(names):
            ref = reference[idx]
            phase4.check_build(ref)
            folder = base / label / "thermo"
            if args.action != "analyze" and not folder.exists():
                eq.require(label in ("native48r2", "native48r3", "stock-rep3"),
                           "The three original 20 ns trajectories must already exist")
                flags = phase4.command(ref.meta, bool(idx))
                astra_confirm.perform("B", "main", label, flags, "thermo", 1, STEPS, 0,
                                      binary=Path(ref.meta["build"]["gmx"]))
            trial = eq.load_run(folder, "thermo")
            eq.same_configuration(ref, trial)
            eq.require(trial.meta["nsteps"] == STEPS and trial.meta["resetstep"] == 0, "Wrong duration")
            pair[label] = trial
        if args.action == "run":
            continue
        for label, trial in pair.items():
            stats = sm.analyze_system_b(trial.path / "md.xtc", decoder)
            eq.require(stats["steps"] == eq.cadence(STEPS, 10_000, False), "Incomplete XTC cadence")
            record(out / f"{label}.json", stats)
            summary["trajectories"][label] = {
                "xtc_sha256": eq.sha256(trial.path / "md.xtc"), **series_stats(stats),
            }
        comparisons = {"trial": rep, "stock": names[0], "candidate": names[1]}
        for gate in ("thermo", "structure"):
            if rep == 1:
                first = eq.read_json(base / f"{gate}_{names[1]}.json")
                eq.require(first["tpr_sha256"] == summary["same_tpr"], "Changed TPR at first comparison")
            result = eq.compare(gate, *(base / name for name in names))
            if rep == 1:
                eq.require(first["ok"] == result["ok"] and
                           first[gate]["failures"] == result[gate]["failures"], "First gate changed")
            record(out / f"{gate}_{names[1]}.json", result)
            comparisons[gate] = {"ok": result["ok"], "failures": result[gate]["failures"]}
        summary["pairs"].append(comparisons)
        print(comparisons, flush=True)
    if args.action != "run":
        record(out / "summary.json", summary)


if __name__ == "__main__":
    main()
