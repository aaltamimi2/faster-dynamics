#!/usr/bin/env python3
"""Confirm stock System C rates after GPU PME load balancing, pin fastest denominator."""
from __future__ import annotations
import argparse
import csv
import datetime
import json
import re
from pathlib import Path
import astra_c_sweep as sweep
import astra_confirm as confirm
import verify_equiv as eq

TREE = sweep.TREE
VERSIONS = sweep.VERSIONS
STEPS = 110000
RESET = 20000
REPEATS = 3
SCHEDULE = ("default", "tuned")
GRID = dict(sweep.grid())


def selection():
    grid = TREE / "grid.tsv"
    with grid.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    eq.require(len(rows) == len(VERSIONS) * len(GRID) and
               {(r["version"], r["label"]) for r in rows} == {(v, "grid-" + k) for v in VERSIONS for k in GRID},
               "Screening matrix incomplete or duplicated")
    for row in rows:
        eq.require(row["system"] == "C" and row["requested"] == " ".join(GRID[row["label"][5:]]),
                   "Incorrect configuration names")
    choices = {}
    for v in VERSIONS:
        options = [r for r in rows if r["version"] == v and r["ns_day"] and r["label"] != "grid-default"]
        best = max(options, key=lambda r: float(r["ns_day"]))
        choices[v] = dict(default="default", tuned=best["label"][5:])
    plan = {"steps": STEPS, "reset": RESET, "repeats": REPEATS, "grid_sha256": eq.sha256(grid), "choices": choices}
    lock = TREE / "stock-plan.json"
    if not lock.exists():
        with lock.open("x") as f:
            json.dump(plan, f, indent=2)
    eq.require(plan == eq.read_json(lock), "Stock plan changed")
    return choices


def pme_details(folder):
    log = (folder / "md.log").read_text(errors="replace")
    history = re.findall(r"step (\d+): timed with pme grid (\d+) +(\d+) +(\d+), coulomb cutoff ([.\d]+)", log)
    optimal = re.findall(r"optimal pme grid (\d+) +(\d+) +(\d+), coulomb cutoff ([.\d]+)", log)
    if history:
        eq.require(optimal, "PME tuning without final grid")
    return {"last_tuning_step": max([int(r[0]) for r in history] or [0]),
            "pme": optimal[-1] if optimal else ("192", "192", "192", "1.100"),
            "graph_lines": [line.strip() for line in log.splitlines() if "graph" in line.lower()
                            and ("CUDA" in line or "GPU" in line or "GMX_" in line)]}


def baseline(name, variant, plan):
    label = TREE / name / "C" / ("locked-" + variant)
    runs, result = eq.timing(label)
    eq.require(len(runs) == REPEATS and
               all(r.meta["nsteps"] == STEPS and r.meta["resetstep"] == RESET for r in runs), "Incorrect trial lengths")
    pme = [pme_details(r.path) for r in runs]
    eq.require(all(x["last_tuning_step"] < RESET for x in pme), "Tuning overlaps measurement")
    result.update(config=plan[name][variant], trials=pme,
                  process_seconds=[r.meta["process_seconds"] for r in runs],
                  lib_sha256=runs[0].meta["build"]["lib_sha256"],
                  tpr_sha256=runs[0].meta["tpr_sha256"], mdp_sha256=runs[0].meta["mdp_sha256"],
                  uuid=runs[0].meta["device"]["uuid"], commands=[r.meta["command"] for r in runs])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", default=",".join(VERSIONS))
    p.add_argument("--modes", default="time", help="time,step0,cycles,nsys")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    eq.require(eq.ROOT == Path("/workspace/gmx5x-lab"), "Run only on the reserved benchmark host")
    plan = selection()
    print("Pinned plan", plan, flush=True)
    for name in args.versions.split(","):
        eq.require(name in VERSIONS, "Invalid version")
        for mode in args.modes.split(","):
            eq.require(mode in ("time", "step0", "cycles", "nsys"), "Unexpected mode")
            if mode=="time":
                variants=SCHEDULE
            else:
                locked=eq.read_json(TREE/name/"stock-confirm.json")
                variants=(max(SCHEDULE,key=lambda k:locked[k]["median_ns_day"]),)
            for rep in range(1, 1+(REPEATS if mode=="time" else 1)):
                for variant in variants:
                    label = "locked-" + variant
                    flags = GRID[plan[name][variant]]
                    path = TREE / name / "C" / label / (f"time{rep:02d}" if mode == "time" else mode)
                    if args.resume and path.exists():
                        eq.load_run(path, mode)
                        continue
                    print(datetime.datetime.now(datetime.timezone.utc).isoformat(), name, mode, rep, variant,
                          flags, flush=True)
                    confirm.perform("C", name, label, flags, mode, rep,
                                    STEPS if mode == "time" else 15000, RESET)
            if mode == "time":
                result = {v: baseline(name,v,plan) for v in SCHEDULE}
                dst = TREE / name / "stock-confirm.json"
                if dst.exists():
                    eq.require(json.loads(json.dumps(result)) == eq.read_json(dst), "Stock receipt changed")
                else:
                    with dst.open("x") as f:
                        json.dump(result,f,indent=2,allow_nan=False)
                print(name, {v: row["median_ns_day"] for v,row in result.items()}, flush=True)
    files = [TREE / v / "stock-confirm.json" for v in VERSIONS]
    if all(f.is_file() for f in files):
        arms = [(eq.read_json(f)[arm]["median_ns_day"], f.parent.name, arm) for f in files for arm in SCHEDULE]
        rate, version, arm = max(arms)
        frozen = dict(version=version, variant=arm, config=plan[version][arm], median_ns_day=rate,
                      target_ns_day=5*rate, target_us_step=eq.DT*86400000/(5*rate),
                      confirm_sha256={f.parent.name:eq.sha256(f) for f in files})
        path = TREE / "stock-locked.json"
        if not path.exists():
            with path.open("x") as f:
                json.dump(frozen,f,indent=2)
        eq.require(eq.read_json(path)==frozen, "Baseline changed after freeze")
        print("Stock winner and target", frozen, flush=True)


if __name__=="__main__":
    main()
