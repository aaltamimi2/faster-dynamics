#!/usr/bin/env python3
"""Untimed B/C directed-contact and all-bead radial audit from checked GPU logs.

Each unordered pair is counted in both directions. The independently binned
1.08..1.12 nm shell densities omit topology exclusions and use N(N-1)/V as
their ideal-gas denominator. The force errors are from list omissions alone.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import re

from verify_equiv import ROOT, SYSTEMS, check_native_selection, read_json, require, sha256


def parse_rows(lines, nsteps, stride, atoms):
    ages = Counter(step % 50 % stride for step in range(nsteps + 1))
    out = []
    for line in lines:
        if not line.startswith("GMX5X_AUDIT "):
            continue
        data = line.split()
        require(len(data) == 30, "Unexpected audit schema")
        age, frames, total, missed, mismatched = map(int, data[1:6])
        loss, force2, peak, inv_v = map(float, data[6:10])
        shells = list(map(int, data[10:]))
        require(age == len(out) and frames == ages[age] > 0 and 0 <= missed <= total
                and not mismatched and not total % 2 and not missed % 2 and total > 0,
                "Inconsistent directed contacts, counts or list symmetry")
        require(all(math.isfinite(x) for x in (loss, force2, peak, inv_v))
                and force2 >= 0 and peak >= 0 and inv_v > 0 and all(x > 0 and not x % 2 for x in shells),
                "Invalid force or density statistics")
        require(age or missed == 0, "Newly refreshed list is missing an in-range contact")
        out.append(dict(age=age, frames=frames, contacts=total, missing=missed, ppm=1e6*missed/total,
                        missed_potential_mean=loss/frames, force_rms=math.sqrt(force2/(frames*atoms)),
                        force_max=peak, inverse_volume_sum=inv_v, shells=shells))
    require(len(out) == stride, "Incomplete sample across list ages")
    return out


def analyze(label, system="B", version="main"):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", label), "Invalid label")
    require(system in ("B", "C") and version in ("main", "v2025.6", "v2026.4"), "Unknown fixture")
    parent = ROOT / ("results/astra_sysC" if system=="C" else "results/astra_gpu")
    base = parent / version / system / label / "cycles"
    log = base / "console.txt"
    meta = read_json(base / "run.json")
    cmd = read_json(base / "command.json")
    require(meta["label"] == label and meta["flags"]["audit_list"] and meta["system"] == system
            and cmd == {key: meta[key] for key in cmd} and meta["sha256"]["console.txt"] == sha256(log),
            "Missing or altered audit record")
    check_native_selection(meta, meta["metrics"])
    config = meta["metrics"]["native"]["config"]
    n = SYSTEMS[system].atoms
    require(int(config["n"]) == n and int(config["nstlist"]) == 50, "Wrong atom count or schedule")
    if system=="C":
        inp=read_json(parent/version/system/"input"/"input.json")
        require(meta["kind"]=="cycles" and meta["mdp_sha256"]==SYSTEMS["C"].mdp_sha256 and
                meta["tpr_sha256"]==inp["tpr_sha256"] and meta["nsteps"]>=5000,
                "Incorrect C audit input")
    rows = parse_rows(log.read_text().splitlines(), meta["nsteps"], int(config["prune"]), n)
    total = sum(a["contacts"] for a in rows)
    missing = sum(a["missing"] for a in rows)
    denom = n*(n-1)*sum(a["inverse_volume_sum"] for a in rows)
    bins = []
    for i in range(20):
        a, b = 1.08+0.002*i, 1.08+0.002*(i+1)
        count = sum(row["shells"][i] for row in rows)
        bins.append(dict(r_nm=round((a+b)/2, 3), g=count / (denom * 4*math.pi/3*(b**3-a**3))))
    return dict(label=label, config=config, nsteps=meta["nsteps"], directed=total, missing=missing,
                ppm=1e6*missing/total, max_force=max(a["force_max"] for a in rows),
                rms_force=math.sqrt(sum(a["frames"]*a["force_rms"]**2 for a in rows)/(meta["nsteps"]+1)),
                g_shell=bins, rows=rows, console_sha256=sha256(log),
                library_sha256=meta["build"]["lib_sha256"], tpr_sha256=meta["tpr_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="+")
    parser.add_argument("--system", choices=("B","C"), default="B")
    parser.add_argument("--version", choices=("main","v2025.6","v2026.4"), default="main")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    for key in args.labels:
        report = analyze(key, args.system, args.version)
        if args.save:
            dest = (ROOT / "results/astra_sysC" / args.version / "C" / key / "contacts.json"
                    if args.system=="C" else ROOT / "results/astra_list" / f"contacts_{key}.json")
            with dest.open("x") as f:
                f.write(json.dumps(report, allow_nan=False, indent=2)+"\n")
        print(key, f"{report['missing']}/{report['directed']} directed, {report['ppm']:.4g} ppm, "
              f"RMS {report['rms_force']:.4g}, max {report['max_force']:.4g} kJ/mol/nm")
