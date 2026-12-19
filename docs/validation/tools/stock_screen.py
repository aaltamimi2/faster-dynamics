"""Public surfactant controls, with separate timing and stabilization windows.

The stock and patched trajectories have the same TPR and GPU model but use
different physical boards. A row links one input, never a same-host pair.
"""
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

from evidence import ROOT, check

DEFAULT = ROOT / "results/public_val_s5_stock_compare_20261219/paired_20.tsv"
# Manifest as deposited in 80c2393. Pin the four files together.
MANIFEST = "7abbf10cba78a4bc8a2eb1afcf208f8f68de8217f0dcbe0fea32217e96e419b1"
PACKET = {"paired_20.tsv", "paired_20_terms.tsv", "gate_recompute.tsv", "summary.json"}
LABELS = {"V71.3": "v713_p10", "V71.4": "v714_p10"}


@dataclass(frozen=True)
class StressControl:
    stock: float  # microseconds/day, first segment only
    ratio: float
    end: int  # ns, matched-window endpoint
    stable: bool


def packet(path):
    check(path.name == DEFAULT.name, "expected reviewed paired_20.tsv")
    index = (path.parent / "SHA256SUMS.txt").read_bytes()
    check(hashlib.sha256(index).hexdigest() == MANIFEST, "unreviewed stress manifest")
    contents = {}
    for line in index.decode("ascii").splitlines():
        digest, name = line.split()
        check(name in PACKET and name not in contents, "unexpected stress member")
        data = (path.parent / name).read_bytes()
        check(hashlib.sha256(data).hexdigest() == digest, f"digest mismatch for {name}")
        contents[name] = data.decode("utf-8")
    check(contents.keys() == PACKET, "missing stress evidence")
    return contents


def read(path, rows):
    if path is None:
        return None
    src = packet(Path(path))

    def tsv(name):
        return list(csv.DictReader(io.StringIO(src[name]), delimiter="\t", strict=True))

    summary = json.loads(src["summary.json"])
    trials = {r["run_id"]: r for r in summary["systems"]}
    short = tsv("paired_20.tsv")
    check(len(short) == len(trials) == len(rows) == 20 and len(short[0]) == 32, "stress key count")
    terms = tsv("paired_20_terms.tsv")
    check(
        len(terms) == len({(r["run_id"], r["term"]) for r in terms}) == 280
        and {r["run_id"] for r in terms} == set(trials),
        "missing energy terms",
    )
    gates = tsv("gate_recompute.tsv")
    check(
        len(gates) == 846
        and all(
            r["vera_ok"] == r["lyra_ok_exact"] == r["lyra_ok_eval_time"] == r["lyra_ok_6digit"]
            for r in gates
        ),
        "criterion disagreement",
    )
    check(
        summary["verdict"] == "BLOCK"
        and sum(r["sev"] == "BLOCK" for r in summary["findings"]) == 3
        and summary["stabilization"]["seam_frames"]["rewritten"] == 27,
        "retain the reproduction findings",
    )
    check(
        summary["speed"]["host_disclosure"]["distinct_boards_total"] == 3, "different boards required"
    )
    result = {}
    for t in short:
        key = t["run_id"]
        s = key.split("_")[1]
        check(
            key == f"SP2_{s}_v21" and s in rows and s not in result and key in trials,
            "unexpected or duplicate system",
        )
        r, q = rows[s], trials[key]
        check(
            t["engine_label"] == q["engine_label"] == LABELS[r["build"]]
            and int(t["natoms"]) == int(r["beads"]) == q["natoms"]
            and q["tpr_identical_to_patched"] is True,
            "build, site count or input mismatch",
        )
        gpu = q["gpu"]
        check(
            t["same_host"] == "no"
            and gpu["same_board"] is False
            and gpu["patched_name"] == gpu["stock_name"] == "NVIDIA GeForce RTX 4090",
            "expected two different RTX 4090 hosts",
        )
        end = int(t["T_end_ns"])
        win = q["window"]
        check(
            end == q["t_end_ns"]
            and end in (10, 15, 20)
            and win["t0_ps"] == 2000
            and win["t1_ps"] == 1000 * end
            and win["frames"] == int(t["window_frames"]) == 1 + 2 * (end - 2)
            and win["points"] == win["points_patched"],
            "window mismatch",
        )
        check(
            q["verdict_lyra"]
            == q["verdict_vera"]
            == t["stock_verdict_vera"]
            == t["stock_verdict_lyra_recompute"],
            "stabilization mismatch",
        )
        failures = set(q["failed_at_final_lyra"])
        check(
            failures == set(q["failed_at_final_vera"])
            and failures <= {"rel_half:Bond", "rel_half:G96Angle|Angle"}
            and (
                (q["verdict_lyra"] == "STABILIZED" and not failures)
                or (q["verdict_lyra"] == "NOT_STABILIZED" and end == 20 and failures)
            ),
            "failure inventory",
        )
        # TSV uses six significant digits. Recover the exact denominator from
        # the linked JSON to avoid rounding twice at a displayed boundary.
        stock, patch = q["ns_day_stock_seg1"], q["ns_day_patched_log"]
        ratio = q["ratio_patched_over_stock"]
        check(
            stock > 0
            and patch == float(r["log_ns_day"]) > 0
            and isclose(patch / stock, ratio, rel_tol=1e-12)
            and t["ns_day_stock_seg1"] == format(stock, ".6g")
            and t["ns_day_patched_log"] == format(patch, ".6g")
            and t["patched_over_stock"] == format(ratio, ".6g"),
            "throughput source mismatch",
        )
        result[s] = StressControl(stock / 1000, ratio, end, not failures)
    for build, label in LABELS.items():
        v = [result[key].ratio for key, r in rows.items() if r["build"] == build]
        reported = summary["speed"][label]["ratio"]
        for metric, x in zip(
            ("min", "median", "geo_mean", "max"), (min(v), median(v), geometric_mean(v), max(v))
        ):
            check(isclose(x, reported[metric], rel_tol=1e-12), f"{label} {metric} mismatch")
    check(sum(r.stable for r in result.values()) == 11, "stabilization count")
    return result
