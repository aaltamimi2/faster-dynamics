#!/usr/bin/env python3
"""Replay the recorded System C coordinate tests from two private archive volumes.

Use the final public checkout, Python 3.10+, NumPy, SciPy, MDAnalysis and zstd.
Run with python3 -B src/astra_c_xtc_replay.py --archive DIR --scratch DIR.
The original topology and a single XTC/TRR pair go to temporary storage.
Everything is removed on exit. No GROMACS installation or MD run is needed.
This checks stored coordinates only. It cannot verify checkpoint velocities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import numpy as np

import astra_c_public_check as reports
from astra_replay import match
import opus_c_metrics as metrics
import verify_equiv as eq

SOURCE = "01_source_01.tar.zst"
RUNS = "03_ensembles_01.tar.zst"
DIGESTS = {
    SOURCE: "1e052c44ae437c545b2829fc4718ffc486af6b1519658f033c764ebd32cbd076",
    RUNS: "99422dec5d2e675e88a80b2c81a45e082f90eeb49a2afcf65124597e8b939d7a",
}
SPEC = eq.SYSTEMS["C"]
BASE = "results/astra_sysC/main/C/"


def members(path, wanted):
    """Read bounded regular files only. Never extract an archive pathname."""
    eq.require(eq.sha256(path) == DIGESTS[path.name], "Wrong or modified volume")
    missing = set(wanted)
    with subprocess.Popen(["zstd", "-qd", "-c", "--", str(path)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as archive:
                for item in archive:
                    if item.name not in wanted:
                        continue
                    limit = (20 if path.name == SOURCE else 6)*1024**2
                    eq.require(item.name in missing and item.isfile() and 0 < item.size <= limit,
                               "Duplicate, oversized or non-regular member")
                    missing.remove(item.name)
                    data = archive.extractfile(item).read()
                    eq.require(len(data) == item.size, "Truncated member")
                    yield item.name, data
            while proc.stdout.read(1024**2):
                pass
            eq.require(proc.wait() == 0 and not missing, "Incomplete archive")
        finally:
            proc.stdout.close()


def topology(archive, scratch):
    """Select only the files pinned by the original manifest."""
    root = reports.ROOT/"benchmarks"/SPEC.directory
    index = root/"SHA256SUMS.txt"
    eq.require(eq.sha256(index) == SPEC.manifest_sha256 and eq.sha256(root/SPEC.mdp) == reports.MDP,
               "Changed System C manifest or production MDP")
    files = {n: h for h, n in (r.split("  ./", 1) for r in index.read_text().splitlines())}
    prefix = "benchmarks/" + SPEC.directory + "/"
    wanted = {prefix+n: n for n in files if n.endswith((".itp", ".top"))}
    for key, data in members(archive/SOURCE, wanted):
        name = wanted[key]
        eq.require(not Path(name).is_absolute() and ".." not in Path(name).parts
                   and hashlib.sha256(data).hexdigest() == files[name], "Changed topology")
        target = scratch/name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as f:
            f.write(data)
    return scratch/"system.top"


def decode(raw, trial, top, scratch, ns):
    from MDAnalysis.lib.formats.libmdaxdr import TRRFile, XTCFile

    eq.require(hashlib.sha256(raw).hexdigest() == trial["sha256"]["md.xtc"], "Different trajectory")
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        xtc, trr = (Path(folder)/name for name in ("frames.xtc", "decoded.trr"))
        xtc.write_bytes(raw)
        n = 0
        with XTCFile(str(xtc), "r") as src, TRRFile(str(trr), "w") as out:
            for frame in src:
                eq.require(len(frame.x) == SPEC.xtc_atoms and frame.prec == 1000 and
                           frame.step == n*SPEC.xtc_stride and frame.time == frame.step*eq.DT and
                           np.isfinite(frame.x).all() and np.isfinite(frame.box).all() and
                           min(frame.box.diagonal()) > 0 and
                           np.array_equal(frame.box, np.diag(frame.box.diagonal())),
                           "Unexpected coordinate record")
                out.write(frame.x, None, None, frame.box, frame.step, frame.time, 0., SPEC.xtc_atoms)
                n += 1
        eq.require(n == trial["xtc_frames"] == 5*ns+1, "Frame count mismatch")
        return json.loads(json.dumps(metrics.analyze_system_c(trr, top=top), allow_nan=False))


def compare_frames(fresh, saved, trial):
    """The source pathname differs between a temporary TRR and the original XTC."""
    if "stats_sha256" in trial:
        eq.require(hashlib.sha256(saved).hexdigest() == trial["stats_sha256"], "Different statistics")
    expected = json.loads(saved)
    for d in (fresh, expected):
        d.pop("source")
    match(expected, fresh, trial["label"])


def run(archive, scratch):
    eq.require(eq.sha256(Path(metrics.__file__)) == reports.ANALYSIS, "Changed structural analysis")
    campaigns = {ns: reports.load(reports.PUBLIC/f"{reports.TAG}-{suffix}.json")
                 for ns, suffix in ((20, "1000000-twin"), (50, "50ns-through-3"))}
    expected = {}
    for ns, record in campaigns.items():
        eq.require(record["mdp_sha256"] == reports.MDP and len(record["runs"]) == (5 if ns == 20 else 8),
                   "Wrong cohort")
        for arm, row in record["runs"].items():
            for suffix in ("thermo/md.xtc", "trajectory-stats.json"):
                expected[BASE+row["label"]+"/"+suffix] = (ns, arm, row)
    eq.require(len(expected) == 26, "Missing or duplicate trajectory")
    top = topology(archive, scratch)
    data, pending = {}, {}
    for name, raw in members(archive/RUNS, expected):
        ns, arm, row = expected[name]
        key = ns, arm
        if name.endswith(".xtc"):
            data[key] = decode(raw, row, top, scratch, ns)
        else:
            pending[key] = raw
        if key in data and key in pending:
            compare_frames(data[key], pending.pop(key), row)
            print(row["label"], data[key]["nframes"], "frames reproduced", flush=True)
    eq.require(not pending and len(data) == 13, "Unpaired frame record")
    total = failed = 0
    for ns, record in campaigns.items():
        scores = record["comparisons" if ns == 50 else "scores"]
        eq.require(len(scores) == 7, "Missing structural comparison")
        for pair, results in scores.items():
            left, right = pair.split("_to_")
            result = metrics.compare_struct("C", data[ns, left], data[ns, right])
            ref = results["structure"]
            eq.require(set(result["checks"]) == reports.STRUCTURE, "Different structural tests")
            match(ref["checks"], json.loads(json.dumps(result["checks"], allow_nan=False)), pair)
            checks_failed = result["failures"]
            match([k for k in ref["failures"] if not k.endswith("_checkpoint")], checks_failed, pair)
            total += len(result["checks"])
            failed += len(checks_failed)
            if checks_failed:
                print(ns, "ns", pair, "reproduced failures", ", ".join(checks_failed))
    print(sum(d["nframes"] for d in data.values()), "frames,", total, "checks reproduced,", failed,
          "failed physics checks. Checkpoints excluded.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True, help="Read-only System C archive directory")
    p.add_argument("--scratch", type=Path, required=True, help="Existing private workspace for temporary files")
    a = p.parse_args()
    source = a.archive.resolve(strict=True)
    work = a.scratch.resolve(strict=True)
    eq.require(source != work and source not in work.parents, "Keep scratch outside the archive")
    with tempfile.TemporaryDirectory(dir=work) as temp:
        run(source, Path(temp))


if __name__ == "__main__":
    main()
