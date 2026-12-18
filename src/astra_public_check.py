#!/usr/bin/env python3
"""Recompute RF timings and cross-check the portable summaries from a clean Git checkout.

Python standard library only. Checks published numbers and file digests. Raw-run
verification is separate and requires the private archive and astra_report.py.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RF = ROOT / "results/public_v70"
PATCH = "5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7"
LIB = "c1ca82ba2cce0159f1493952740b8cd87b64a6281eee95116ee1150b531baf69"
UPSTREAM = "05a553da8ab70cec2657bb669adbc3927ba42d64"
VERSIONS = ("main", "v2026.4", "v2025.6")
PRIMARY = {"A": "v2026.4", "B": "main"}
MDP = {
    "A": ("sc_membrane_1x1_cg/mdp/05_prod_unrestr.mdp",
          "835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4"),
    "B": ("sp2_surf1268_rf/prod.mdp",
          "cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda"),
}
# 86,400 s/day * 0.020 ps/step * 0.001 ns/ps
NS_DAY = 1.728


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    def unique(items):
        obj = dict(items)
        need(len(items) == len(obj), f"Duplicate key in {path.name}")
        return obj

    def finite(s):
        value = float(s)
        need(math.isfinite(value), f"Non-finite field in {path.name}")
        return value

    return json.loads(path.read_bytes(), object_pairs_hook=unique,
                      parse_constant=finite, parse_float=finite)


def check_rates(runs, n, reset, counts, *, rf):
    need(len(runs) == 3, "Expected three trials per arm")
    seconds, process, complete = (("measured_s", "process_s", "complete_ns_day") if rf else
                                  ("seconds", "process_seconds", "process_ns_day"))
    rates, whole = [], []
    for trial in runs:
        wall = trial[seconds]
        rate = trial["ns_day"]
        elapsed = trial[process]
        need(30 <= wall <= elapsed + 0.1 and rate > 0, "Invalid trial duration")
        need(abs(wall - (n - reset + 1) * NS_DAY / rate) < (0.001 if rf else 0.002),
             "Rate inconsistent with measured wall time")
        need(all(trial[k] == v for k, v in counts.items()), "Missing output")
        need(math.isclose(n * NS_DAY / elapsed, trial[complete], rel_tol=1e-12),
             "Whole-process rate mismatch")
        rates.append(rate)
        whole.append(trial[complete])
    return median(rates), median(whole), min(rates), max(rates)


def rf_trials(row, key, version):
    need(row["system"] == key and row["version"] == version, "Unexpected RF pairing")
    need(row["mdp_sha256"] == MDP[key][1] and re.fullmatch("[0-9a-f]{64}", row["tpr_sha256"]),
         "Invalid RF input hash")
    n = 1200000 if key == "B" and version != "main" else 2000000
    need(row["nsteps"] == n and row["resetstep"] == 5000, "Different RF trial length")
    strides = (5000, 25000, 25000) if key == "A" else (25000, 10000, 50000)
    counts = {k: 1 + n // stride for k, stride in zip(("edr", "xtc", "log"), strides)}
    a, b = [check_rates(arm, n, 5000, counts, rf=True) for arm in row["trials"]]
    locked = row["locked"]
    need(set(locked) == set(VERSIONS) and max(locked, key=locked.get) == PRIMARY[key],
         "Primary differs from the timing lock")
    metrics = dict(stock=a[0], native=b[0], paired_ratio=b[0]/a[0],
                   locked_ratio=b[0]/max(locked.values()), complete_process_ratio=b[1]/a[1],
                   worst_cross_ratio=b[2]/a[3])
    for field, expected in metrics.items():
        need(math.isclose(row[field], expected, rel_tol=1e-12), f"RF mismatch in {field}")
    ok = min(metrics["paired_ratio"], metrics["locked_ratio"]) >= 5
    need(ok == row["timing_threshold_met"], "Timing verdict mismatch")
    z = row["step0"]
    need(z["atoms"] == (5259 if key == "A" else 67566) and z["relative_force_l2"] <= 5e-5
         and z["force_rms_atom"] <= 5e-4 and z["virial_relative_l2"] <= 1e-4,
         "Step-zero summary inconsistent with tolerances")
    return ok


def rf_smoke(system, primary):
    smoke = load(ROOT / f"results/astra_sysC/rf-smoke/test1{system}/summary.json")
    need(smoke["ok"] and smoke["archived_tpr"] and smoke["system"] == system and
         smoke["builds"][1]["lib_sha256"] == LIB and
         all(smoke[k] == primary[k] for k in ("mdp_sha256", "tpr_sha256")), "Smoke inputs differ")
    steps = smoke["steps"]
    need(sorted(map(int, steps)) == [0, 1, 5, 10, 100, 101, 25000], "Incomplete RF smoke schedule")
    need(steps["0"]["relative_force_l2"] <= 5e-5 and steps["0"]["force_rms_atom"] <= 5e-4,
         "RF smoke force check failed")
    for n in ("100", "101", "25000"):
        states = steps[n]["checkpoints"]
        need(len(states) == 2 and all(state["ok"] and state["step"] == int(n) for state in states),
             "RF checkpoint mismatch")
        if n == "101":
            need(all(state["v_cm_norm_nm_ps"] <= 1e-6 for state in states), "Stop-CM failed")
    count = steps["25000"]["native"]["counters"]
    need(count["graphs"] == 4 and count["replays"] == (999 if system == "A" else 497),
         "Unexpected RF graph counters")


def verify_rf():
    patch = ROOT / "patches/gromacs-05a553da8a-gmx5x-v70-rf.patch"
    verdict = load(RF / "verdict.json")
    src = verdict["source"]
    need(sha256(patch.read_bytes()).hexdigest() == src["patch_sha256"] == PATCH and
         src["lib_sha256"] == LIB and src["pin"] == UPSTREAM, "Wrong V70 sources")
    speed, physics = {}, {}
    for key, primary in PRIMARY.items():
        mdp, digest = MDP[key]
        need(sha256((ROOT / "benchmarks" / mdp).read_bytes()).hexdigest() == digest, "RF MDP changed")
        lock = None
        for version in VERSIONS:
            row = load(RF / f"timing_{key}_{version}.json")
            ok = rf_trials(row, key, version)
            if lock is None:
                lock = row["locked"]
            need(row["locked"] == lock, "Inconsistent locked stock medians")
            if version == primary:
                need(all(row[k] == v for k, v in verdict["timings_ns_day"][key].items()),
                     "Primary verdict differs from the trial summary")
                rf_smoke(key, row)
                speed[key] = ok
            print(f'{key} {version:8s}  stock {row["stock"]:10.3f}  V70 {row["native"]:10.3f} ns/day'
                  f'  paired {row["paired_ratio"]:.4f}x  locked {row["locked_ratio"]:.4f}x')
        items = verdict["membrane_50ns_failures" if key == "A" else "surfactant_failures"]
        need(len(items) == (3 if key == "A" else 4), "Missing ensemble trials")
        physics[key] = [not (r["primary"]["thermo"] or r["primary"]["structure"]) for r in items]
    fast, valid = all(speed.values()), all(all(a) for a in physics.values())
    need(physics == verdict["primary_ensemble_trial_passes"] and
         fast == verdict["measured_speed_at_least_5x_both"] and
         valid == verdict["all_primary_ensemble_checks_passed"] and
         (fast and valid) == verdict["speed_and_all_primary_checks_passed"], "Wrong RF verdict")
    print("RF speed threshold met on both systems", fast)
    print("All primary ensemble comparisons passed", valid, physics)


if __name__ == "__main__":
    verify_rf()
    print("RF publication checks passed. No new simulations or raw trajectory checks were performed.")
