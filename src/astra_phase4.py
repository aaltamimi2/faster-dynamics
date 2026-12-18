#!/usr/bin/env python3
"""Run isolated, interleaved stock/native confirmation trials on the same TPR.

Requires a successful step-0 record for each executable. Reuse the exact flags
and fingerprints from it. A prior complete trial is reusable only when every
setting matches the current trial and the run still verifies. A partial trial
is never replaced automatically.
"""
import argparse
from datetime import datetime
import json
import re
from pathlib import Path

import astra_confirm
import verify_equiv as eq

ROOT = eq.ROOT
TUNED = {("main", "A"): (8, "cpu"), ("main", "B"): (16, "gpu"),
         ("v2026.4", "A"): (6, "cpu"), ("v2026.4", "B"): (16, "gpu"),
         ("v2025.6", "A"): (8, "cpu"), ("v2025.6", "B"): (16, "gpu")}


def command(meta, native):
    f = meta["flags"]
    eq.require(f["device"] == "gpu" and f["pin"] == "on" and f["bonded"] == "gpu"
               and f.get("nb", "gpu") == "gpu"
               and not any(f.get(k) for k in ("default_offload", "stock_outer_control",
                                             "neutral_rf", "main_vsites")),
               "Unexpected stock or candidate command")
    eq.require(native == bool(f.get("native")), "Missing native path or native stock reference")
    out = ["--ntomp", str(f["ntomp"]), "--pin", "on", "--bonded", "gpu", "--update", f["update"]]
    if f.get("graph"):
        eq.require(not native and f["update"] == "gpu", "Stock CUDA Graphs require stock GPU update")
        out.append("--graph")
    if native:
        cfg = f["native"]
        eq.require(cfg["mode"] == "graph", "Confirm graph-mode candidates only")
        out += ["--native", "graph", "--ci", str(cfg["ci"]), "--cells", str(cfg["cells"]),
                "--prune", str(cfg["prune"])]
        if "splitj" in cfg:
            eq.require(meta.get("system")=="C", "Unsupported native charge partition override")
            out += ["--splitj",str(cfg["splitj"])]
        if cfg["full"]:
            out.append("--full-list")
    return out


def check_build(run):
    build = run.meta["build"]
    for key in ("gmx", "lib"):
        path = Path(build[key])
        eq.require(path.is_file() and eq.sha256(path) == build[key + "_sha256"],
                   f"Executable or library has changed since step 0: {path}")


def paired(args):
    key, version = args.key, args.version
    eq.require((version, key) in TUNED, "Missing reference for system")
    labels = [args.stock, args.candidate]
    eq.require(len(set(labels)) == 2 and all(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", label)
                                            and label != "input" for label in labels),
               "Use separate valid stock and candidate labels")
    base = ROOT / "results/astra_gpu" / version / key
    pair = [eq.load_run(base / label / "step0", "step0") for label in labels]
    eq.initial(*pair)
    eq.require(pair[0].meta["build"] == eq.prepared(base / "input")["stock"],
               "Reference binary differs from grompp")
    f = pair[0].meta["flags"]
    eq.require((f["ntomp"], f["update"]) == TUNED[(version, key)], "Untuned reference")
    eq.require(f["graph"] == (version == "v2025.6" and key == "B"), "Unexpected stock graph flags")
    baseline = eq.read_json(base / "baseline.json")
    best = baseline["series"][baseline["best_measured_stock"]]
    eq.require(f == best["flags"] and best["build"] == pair[0].meta["build"]
               and baseline["device"] == pair[0].meta["device"]
               and baseline["tpr_sha256"] == pair[0].meta["tpr_sha256"], "Preselected reference changed")
    cmds = [command(run.meta, bool(i)) for i, run in enumerate(pair)]
    if not args.dry_run:
        eq.require(ROOT == Path("/workspace/gmx5x-lab"), "Remote-only GPU confirmations")
        for run in pair:
            check_build(run)
    last_end = None
    pinning = []
    for rep in (1, 2, 3):
        for index in (0, 1):
            label = labels[index]
            run = pair[index]
            binary = Path(run.meta["build"]["gmx"])
            if args.dry_run:
                print(json.dumps(dict(label=label, repeat=rep, binary=str(binary),
                                      flags=cmds[index], steps=args.steps, reset=args.reset)))
                continue
            dest = base / label / f"time{rep:02d}"
            if not dest.exists():
                check_build(run)
                astra_confirm.perform(key, version, label, cmds[index], "time", rep,
                                      args.steps, args.reset, binary=binary)
            trial = eq.load_run(dest, "time")
            eq.same_configuration(run, trial)
            eq.require(trial.meta["nsteps"] == args.steps and trial.meta["resetstep"] == args.reset,
                       f"Timing settings changed at {dest}")
            start, end = (datetime.fromisoformat(trial.meta[k]) for k in ("started", "finished"))
            eq.require(end > start and (last_end is None or start >= last_end),
                       f"Runs were not interleaved stock then candidate at {dest}")
            last_end = end
            console = (dest / "console.txt").read_text(errors="replace")
            pinning.append("thread pinning disabled" in console)
            eq.require(pinning[-1] == pinning[0], f"CPU pinning behavior changed at {dest}")
    if args.dry_run:
        return
    result = eq.compare("timing", base / labels[0], base / labels[1])
    result["order"] = labels * 3
    result["pinning_disabled_by_gromacs"] = pinning[0]
    eq.write_json(base / f"timing_{labels[1]}.json", result)
    print(json.dumps(result["timing"]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("key", choices=("A", "B"))
    ap.add_argument("candidate")
    ap.add_argument("--stock", default="stock-port")
    ap.add_argument("--version", choices=("main", "v2026.4", "v2025.6"), default="main")
    ap.add_argument("--steps", type=int, default=2000000)
    ap.add_argument("--reset", type=int, default=5000)
    ap.add_argument("--dry-run", action="store_true")
    paired(ap.parse_args())
