#!/usr/bin/env python3
"""Check the transferred V70 receipts independently of GPU-side log replay.

Always report the benchmark speed and ensemble comparisons separately.
The small receipts do not replace the archived trajectory and log checks.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from astra_crosscheck import PRIMARY, VERSIONS
from verify_equiv import ROOT, SYSTEMS, cadence, check_native_selection, read_json, require, snapshot

BASE = ROOT / "results/astra_gpu"
FORK = ROOT / "results/astra_native/native48"
PIN = "05a553da8ab70cec2657bb669adbc3927ba42d64"
PATCH = "5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7"

def reference_device():
    """The six matched suites must all use the GPU in the original B timing lock."""
    return read_json(BASE / "main/B/baseline.json")["device"]



def source_audit():
    require((FORK / "commit").read_text().strip() == PIN, "Wrong fork commit")
    patch = (FORK / "applied.patch").read_bytes()
    require(sha256(patch).hexdigest() == (FORK / "patch.sha256").read_text().split()[0] == PATCH,
            "Wrong V70 patch")
    inputs = read_json(FORK / "native-inputs.json")
    # The working sources are now used by the separate PME experiment.
    # Bind V70 to its immutable patch and its build-time content hashes.
    names = set()
    for name, want in inputs.items():
        if not name.startswith("src/gromacs/gmx5x/"):
            continue
        header = f"diff --git a/{name} b/{name}\n".encode()
        require(patch.count(header) == 1, f"Missing or repeated V70 file {name}")
        lines = patch.split(header, 1)[1].split(b"diff --git ",1)[0].splitlines(keepends=True)
        require(len(lines) >= 6 and lines[0].startswith(b"new file mode ") and
                lines[2] == b"--- /dev/null\n" and lines[3] == f"+++ b/{name}\n".encode() and
                lines[4] == f"@@ -0,0 +1,{len(lines)-5} @@\n".encode() and
                all(line.startswith(b"+") for line in lines[5:]), f"Invalid V70 addition {name}")
        blob = b"".join(line[1:] for line in lines[5:])
        require(sha256(blob).hexdigest() == want, f"Source mismatch at {name}")
        names.add(name)
    require(len(names) == 28 and len(inputs) == patch.count(b"diff --git ") == 34,
            "Unexpected patch manifest")
    binary = {path: value for value, path in (s.split() for s in (FORK / "sha256").read_text().splitlines())}
    return {"pin": PIN, "patch_sha256": PATCH, "new_files": len(names),
            "gmx_sha256": binary["build/native/bin/gmx"],
            "lib_sha256": binary["build/native/lib/libgromacs.so"]}


def clock_stats(path, seconds, expected_uuid):
    with path.open() as f:
        rows = list(csv.reader(f, skipinitialspace=True))
    require(rows and rows[0][1] == "uuid" and len(rows) >= 0.90 * seconds, "Missing clock samples")
    require(all(len(row) == 9 and row[1] == expected_uuid for row in rows[1:]), "Clock sample GPU mismatch")
    active = [row for row in rows[1:] if float(row[7].split()[0]) > 0]
    require(active, "Missing GPU activity")
    def stats(i):
        x = [float(row[i].split()[0]) for row in active]
        return [min(x), median(x), max(x)]
    return dict(samples=len(rows) - 1, active=len(active), sm_mhz=stats(2), mem_mhz=stats(3),
                temp_c=stats(4), watts=stats(5))


def receipt(path):
    """Bind a small result to its pre-launch digests and settings."""
    data = read_json(path / "run.json")
    raw = (path / "command.json").read_bytes()
    require(sha256(raw).hexdigest() == data["sha256"]["command.json"], "Command receipt modified")
    started = json.loads(raw)
    require({"build", "command", "device", "env", "flags", "kind", "label", "mdp_sha256",
             "nsteps", "resetstep", "started", "system", "tpr_sha256"} <= started.keys()
            and all(data.get(k) == value for k, value in started.items()),
            "Settings changed between launch and completion")
    require(data["label"] == path.parent.name, "Wrong label in receipt")
    return data


def audit_timer(meta, key, count):
    require(meta["kind"] == "time" and meta["system"] == key and meta["nsteps"] == count
            and meta["resetstep"] == 5000, "Not a paired production timing")
    metrics, command, env = (meta[k] for k in ("metrics", "command", "env"))
    flags = meta["flags"]
    expected = [meta["build"]["gmx"], "mdrun", "-s", command[3], "-deffnm", "md", "-nsteps", str(count),
                "-ntmpi", "1", "-ntomp", str(flags["ntomp"]), "-pin", "on", "-nb", "gpu", "-bonded", "gpu",
                "-update", flags["update"], "-resetstep", "5000"]
    require(expected == command and command[3].endswith("/input/prod.tpr"), "Unapproved mdrun command")
    require(meta["device"]["uuid"] == env["CUDA_VISIBLE_DEVICES"]
            and meta["device"]["uuid"].startswith("GPU-")
            and int(env["OMP_NUM_THREADS"]) == flags["ntomp"]
            and not ({"GMX_DISABLE_DYNAMICPRUNING", "GMX_ENABLE_GPU_TIMING", "GMX_CYCLE_ALL",
                      "LD_PRELOAD", "GMX5X_LIST_AUDIT"} & env.keys()), "Ineligible timing environment")
    require(not metrics["nstlist_changes"], "Search period changed")
    sp = SYSTEMS[key]
    require(metrics["energy_frames"] == len(cadence(count, sp.energy_stride, True))
            and metrics["xtc_frames"] == len(cadence(count, sp.xtc_stride, False))
            and metrics["log_steps"] == list(cadence(count, sp.log_stride, True)), "Output cadence changed")
    check_native_selection(meta, metrics)
    seconds = metrics["seconds"]
    expected_seconds = (count - 5000 + 1) * 1.728 / metrics["ns_day"]
    require(30.0 <= seconds <= meta["process_seconds"] + 0.1
            and abs(expected_seconds - seconds) < 0.001, "Throughput inconsistent with wall clock")
    return dict(ns_day=metrics["ns_day"], measured_s=seconds, process_s=meta["process_seconds"],
                complete_ns_day=count * 1.728 / meta["process_seconds"], edr=metrics["energy_frames"],
                xtc=metrics["xtc_frames"], log=len(metrics["log_steps"]))


def check_inputs(roots, pinned, key, version, tpr, mdp):
    path = f"/workspace/gmx5x-lab/results/astra_gpu/{version}/{key}/input/prod.tpr"
    require(all(run["command"][3] == path and run["tpr_sha256"] == tpr
                and run["mdp_sha256"] == mdp and run["system"] == key
                and run["kind"] == "step0" and run["nsteps"] == 0 for run in roots),
            "Timing references do not share the prepared input")
    require(roots[1]["flags"] == pinned["flags"] and roots[1]["build"] == pinned["build"],
            "Candidate flags or build changed between releases")
    def environment(run):
        return {k: v for k, v in run["env"].items() if k != "LD_PRELOAD"}
    require(environment(roots[1]) == environment(pinned), "Candidate environment changed between releases")


def audit_pair(key, version, source):
    primary = version == PRIMARY[key][0]
    names = ["stock-port", PRIMARY[key][1]] if primary else ["stock-f4", key.lower() + "48cross"]
    count = 2_000_000 if primary or key == "A" else 1_200_000
    base = BASE / version / key
    inp = snapshot(key)
    baseline = read_json(base / "baseline.json")
    require(baseline["device"] == reference_device(), "GPU differs from the V70 timing lock")
    ref = baseline["series"][baseline["best_measured_stock"]]
    paired = read_json(base / f"timing_{names[1]}.json")
    require(paired["order"] == names * 3 and paired["ok"], "Unexpected timing sequence")
    roots = [receipt(base / tag / "step0") for tag in names]
    require(roots[0]["flags"] == ref["flags"] and roots[0]["build"] == ref["build"], "Untuned baseline")
    require(all(roots[1]["build"][k] == source[k] for k in ("gmx_sha256", "lib_sha256")),
            "Wrong candidate build")
    trials = [[], []]
    previous = None
    tpr = baseline["tpr_sha256"]
    anchor_version, anchor_name = PRIMARY[key]
    anchor = receipt(BASE / anchor_version / key / anchor_name / "step0")
    check_inputs(roots, anchor, key, version, tpr, inp["mdp_sha256"])
    for i, tag in enumerate(paired["order"]):
        which, label = i % 2, f"time{i//2+1:02d}"
        path = base / tag / label
        data = receipt(path)
        require(data["env"] == {k: v for k, v in roots[which]["env"].items() if k != "LD_PRELOAD"},
                f"Unrecorded timing environment change at {path}")
        require(data["command"][3] == roots[which]["command"][3], "Changed TPR path")
        require(all(data[k] == roots[which][k] for k in ("device", "tpr_sha256", "build", "flags")),
                f"Configuration mismatch at {path}")
        require(data["mdp_sha256"] == inp["mdp_sha256"] and data["tpr_sha256"] == tpr and
                data["device"] == baseline["device"], "Snapshot, TPR or GPU changed")
        start, end = (datetime.fromisoformat(data[x]) for x in ("started", "finished"))
        require(end > start and (previous is None or start >= previous), "Overlapping or unordered trials")
        previous = end
        row = audit_timer(data, key, count)
        if which:
            row["gpu_loop"] = data["metrics"]["native"]["counters"]
        row["clocks"] = clock_stats(path.parent / f"{label}-clocks.csv", row["measured_s"], data["device"]["uuid"])
        trials[which].append(row)
    rates = [[r["ns_day"] for r in series] for series in trials]
    complete = [median(r["complete_ns_day"] for r in series) for series in trials]
    for values, side in zip(rates, ("stock", "candidate")):
        require(values == paired["timing"][side]["ns_day"], "Changed timing summary")
    stock, native = map(median, rates)
    ratio = native / stock
    require(abs(paired["timing"]["paired_ratio"] - ratio) < 1.e-9, "Wrong ratio of medians")
    gates = {}
    for kind in ("step0", "step1", "step5", "step10", "short", "outputs", "checkpoint"):
        obj = read_json(base / f"{kind}_{names[1]}.json")
        require(obj["ok"] and (kind != "checkpoint" or obj[kind]["ok"]) and obj["gate"] == kind
                and [Path(obj[k]).name for k in ("stock", "candidate")] == names
                and obj["tpr_sha256"] == tpr and obj["mdp_sha256"] == inp["mdp_sha256"]
                and obj["device"] == baseline["device"], f"Unverified {kind}")
        gates[kind] = obj[kind]
    locked = {}
    for v in VERSIONS:
        b = read_json(BASE / v / key / "baseline.json")
        locked[v] = b["series"][b["best_measured_stock"]]["median_ns_day"]
    default = read_json(BASE / "v2026.4" / key / "primary_default_timing.json")["timing"]["candidate"]
    return dict(system=key, version=version, gpu=baseline["device"]["name"], nsteps=count, resetstep=5000, names=names,
                tpr_sha256=tpr, mdp_sha256=inp["mdp_sha256"], trials=trials, stock=stock, native=native,
                locked=locked, paired_ratio=ratio, locked_ratio=native / max(locked.values()),
                complete_process_ratio=complete[1] / complete[0], default_ratio=native / default["median_ns_day"],
                pinning_disabled_by_gromacs=paired["pinning_disabled_by_gromacs"],
                worst_cross_ratio=min(rates[1]) / max(rates[0]), step0=gates["step0"],
                timing_threshold_met=min(ratio, native / max(locked.values())) >= 5.)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("A", "B", "source"))
    p.add_argument("--version", choices=VERSIONS)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    source = source_audit()
    if args.key == "source":
        print(json.dumps(source))
        return
    version = args.version or PRIMARY[args.key][0]
    row = audit_pair(args.key, version, source)
    if args.save:
        dst = FORK / f"timing_{args.key}_{version}.json"
        with dst.open("x") as out:
            out.write(json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in row.items() if k not in ("trials", "step0")}, indent=2))


if __name__ == "__main__":
    main()
