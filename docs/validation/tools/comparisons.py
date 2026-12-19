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
