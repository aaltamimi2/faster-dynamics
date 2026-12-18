#!/usr/bin/env python3
"""Describe between-run spread without changing a trial's gate decisions."""
from __future__ import annotations

import argparse
import json
from math import sqrt
from statistics import mean, stdev

from astra_release_audit import BASE, FORK, source_audit
from verify_equiv import read_json, require

A_PAIRS = (("v2026.4", "a48paired", -211815044), ("main", "a48cross", -433132573),
           ("v2025.6", "a48cross", -273055765))


def paired(rows):
    """One unit per paired replay. Do not treat individual frames as independent."""
    require(len(rows) == 3, "Expected all three predeclared pairs")
    stock = [x["stock"] for x in rows]
    native = [x["candidate"] for x in rows]
    diff = [b - a for a, b in zip(stock, native)]
    return dict(stock=stock, native=native, delta=diff, mean_stock=mean(stock),
                mean_native=mean(native), mean_delta=mean(diff),
                sd_delta=stdev(diff), se_delta=stdev(diff) / sqrt(len(diff)),
                individual_ok=[bool(x["ok"]) for x in rows])


def analyze(key, *, sensitivity=False):
    build = source_audit()
    require(not sensitivity or key == "A", "The refresh comparison is defined for A only")
    if key == "A":
        labels = [(BASE / version / key, "a48p4" if sensitivity else label, seed)
                  for version, label, seed in A_PAIRS]
        note = ("Fifty ns per trajectory. Each stock release prepared one TPR with its own automatic "
                "seed. The same TPR was used on each side. Release and seed vary together.")
    else:
        folder = BASE / "main/B/repeat20"
        summary = read_json(folder / "summary.json")
        labels = [(folder, pair["candidate"], 723370) for pair in summary["pairs"]]
        note = ("Twenty ns per trajectory. Repeated identical TPR, initial state and seed. "
                "These repeats measure numerical sensitivity and are not independent random seeds.")
    original, thermo, structure, tuned = [], [], [], []
    for folder, name, seed in labels:
        t, s = [read_json(folder / f"{gate}_{name}.json") for gate in ("thermo", "structure")]
        require(t["candidate"].endswith("/" + name)
                and all(t[field] == s[field] for field in ("candidate", "stock", "tpr_sha256",
                                                          "mdp_sha256", "device")),
                "Mismatched thermodynamics and structure records")
        require(t["thermo"]["duration_ns"] == (50 if key == "A" else 20), "Wrong integration window")
        root = folder if key == "A" else folder.parent
        before = read_json(root / "input/input.json")
        require(int(before["resolved"]["ld-seed"]) == seed and before["tpr_sha256"] == t["tpr_sha256"],
                "Changed TPR or seed")
        run = read_json(root / name / "thermo/run.json")
        require(run["build"]["lib_sha256"] == build["lib_sha256"]
                and run["tpr_sha256"] == t["tpr_sha256"], "Wrong candidate binary or TPR")
        thermo.append(t["thermo"])
        structure.append(s["structure"])
        record = dict(candidate=name, release=root.parent.name, tpr_sha256=t["tpr_sha256"],
                      seed=seed, stock=t.get("ensemble_reference", t["stock"]),
                      thermo_failures=t["thermo"]["failures"], structure_failures=s["structure"]["failures"])
        if key == "A":
            require(run["flags"]["native"]["prune"] == (4 if sensitivity else 8),
                    "Unexpected inner-list refresh schedule")
            tuned.append(t["tuned_stock_diagnostics"]["thermo"])
            record["tuned_thermo_failures"] = tuned[-1]["failures"]
            record["tuned_structure_failures"] = s["tuned_stock_diagnostics"]["structure"]["failures"]
        original.append(record)
    require(len(set(x["tpr_sha256"] for x in original)) == (3 if key == "A" else 1),
            "Inconsistent per-pair TPR digests")
    terms = {k: paired([row["means"][k] for row in thermo]) for k in thermo[0]["means"]}
    structural = {k: paired([row["checks"][k] for row in structure])
                  for k, val in structure[0]["checks"].items()
                  if {"stock", "candidate", "ok", "stock_se"} <= val.keys()}
    result = dict(system=key, note=note, original=original, terms=terms, structural=structural,
                  tuned_means={k: paired([row["means"][k] for row in tuned])
                               for k in tuned[0]["means"]} if tuned else {})
    if sensitivity:
        regular = analyze("A")
        for a, b in zip(original, regular["original"]):
            require(all(a[k] == b[k] for k in ("release", "seed", "stock", "tpr_sha256")),
                    "Mismatched TPR or control in the refresh comparison")
        result["note"] += " Four-step refresh diagnostic only. No speed claim or new acceptance test."
        result["stride_4_minus_8"] = contrast(result, regular)
    return result


def contrast(four, eight):
    """Compare the two native trajectories without treating them as stock controls."""
    values = {}
    for name in ("Improper Dih.", "LJ (SR)", "Angle", "Density", "S_CG", "conserved_drift_per_bead_ns"):
        group = "structural" if name == "S_CG" else "terms"
        a, b = four[group][name], eight[group][name]
        require(len(a["native"]) == len(b["native"]) == 3 and a["stock"] == b["stock"],
                "The refresh cohorts must share three stock controls")
        diff = [f - e for f, e in zip(a["native"], b["native"])]
        values[name] = dict(delta=diff, mean_delta=mean(diff), se_delta=stdev(diff) / sqrt(len(diff)))
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("A", "B"))
    p.add_argument("--save", action="store_true")
    p.add_argument("--sensitivity", action="store_true", help="Compare the three four-step A runs")
    args = p.parse_args()
    data = analyze(args.key, sensitivity=args.sensitivity)
    if args.save:
        suffix = "_stride4" if args.sensitivity else ""
        path = FORK / f"paired_physics_{args.key}{suffix}.json"
        if path.exists():
            require(read_json(path) == data, "Existing paired result differs")
        else:
            with path.open("x") as out:
                out.write(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for k, v in {**data["terms"], **data["structural"]}.items():
        if k in ("Improper Dih.", "APL", "S_CG", "Temperature", "tail06_N_agg_w", "tail07_N_agg_w"):
            print(k, v["mean_stock"], v["mean_native"], v["mean_delta"], v["se_delta"], v["individual_ok"])
