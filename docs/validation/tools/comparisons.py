"""Validate optional public comparison records before drawing any panel.

A comparison must have a reviewed file digest and its own reference arm.
No ratios are inferred from other hosts, build versions or MD settings.
"""

import csv
import hashlib
import io
import math
from dataclasses import dataclass

from evidence import check


@dataclass(frozen=True)
class Comparison:
    stock: float  # microseconds/day
    ratio: float


# A missing source and a supplied but unreviewed source are different cases.
# Each entry binds the bytes of the public dataset to its schema and assertions.
REVIEWED = {}


def read(path, kind, rows):
    if path is None:
        return None
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    parser = REVIEWED.get((kind, digest))
    check(parser is not None, f"no reviewed {kind} comparison with SHA-256 {digest}")
    table = csv.reader(io.StringIO(data.decode("utf-8"), newline=""), strict=True)
    header = next(table, [])
    check(header and len(set(header)) == len(header), "invalid CSV header")
    records = [dict(zip(header, fields, strict=True)) for fields in table]
    pairs = parser(header, records, rows)
    check(pairs and set(pairs) == set(rows), "missing or unexpected comparison keys")
    check(
        all(math.isfinite(q) and q > 0 for r in pairs.values() for q in (r.stock, r.ratio)),
        "invalid comparison",
    )
    return pairs


def published_screen(rows):
    """The VAL-S5 audit explicitly separates cross-host rates from controlled timings."""
    from evidence import ROOT

    path = ROOT / "results/public_val_s5_stock_compare_20261219/paired_20.tsv"
    data = path.read_bytes()
    check(
        hashlib.sha256(data).hexdigest()
        == "9fb1b9b1238c4864b3fb809aedd62341a0edd262a52372c9c3a2b7193a81d5e6",
        "review the S5 stock audit before using new rates",
    )
    pairs = {}
    for r in csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t", strict=True):
        key = r["run_id"].split("_")[1]
        check(key in rows and key not in pairs and r["same_host"] == "no", "S5 system or host")
        row = rows[key]
        build = {"v713_p10": "V71.3", "v714_p10": "V71.4"}[r["engine_label"]]
        check(row["build"] == build and row["beads"] == r["natoms"], "S5 build or size")
        p, s, q = map(
            float, (r["ns_day_patched_log"], r["ns_day_stock_seg1"], r["patched_over_stock"])
        )
        check(
            s > 0
            and q > 0
            and abs(float(row["log_ns_day"]) - p) < 0.06
            and math.isclose(p / s, q, rel_tol=2e-5),
            "S5 rates",
        )
        pairs[key] = Comparison(s / 1000, q)
    check(len(pairs) == len(rows) == 20, "S5 incomplete")
    return pairs
