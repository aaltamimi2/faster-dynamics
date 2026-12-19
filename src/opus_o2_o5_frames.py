#!/usr/bin/env python3
"""O2 probe fixtures and the C04 ghost-span scan (S3-3-OPUS-06, OPUS; offline, CPU only).

  export  --gro G --top T --inner R --outer O --label L --out FILE.bin
          positions (rounded to FP32, the HostSystem precision), box, symmetric exclusions (CSR) and the per-atom
          inner demand of src/opus_row_overflow_demand.py (OPUS-05, imported unchanged) for
          src/opus_o2_o5_host_test.cpp, which requires probeInnerDemand to reproduce every atom's count.
  padscan --n N... --rho R... --aspect A... --inner R --outer O --seed S --json FILE [--check-json OPUS05.json]
          homogeneous Poisson boxes Lx = Ly, Lz = A * Lx: maximum circular slot delta of the retained (inner) pairs in
          V71.3's first-rebuild order (demand tool's v713_rows), against the ghost spans 12288 (padFor, n <= 75000)
          and 16384 (kPad, C04-A/B). A delta above the span raises ListFailure::DeltaOverflow (8).
          --check-json: the cubic case with the same n, rho and seed must reproduce OPUS-05's inner_delta.
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opus_row_overflow_demand as dem  # noqa: E402  (OPUS-05, frozen; read-only import)

MAGIC = b"O2O5FRM1"
SPANS = (12288, 16384, 24576)


def export(a):
    xyz, box = dem.parse_gro(a.gro)
    moltypes, molecules = dem.parse_top(a.top)
    _, excl = dem.expand_topology(moltypes, molecules)
    n = len(xyz)
    xyz = xyz.astype(np.float32).astype(np.float64)  # the probe reads FP32 positions
    box = np.asarray(box, dtype=np.float64)
    inner = float(np.float32(a.inner))  # CgListConfig::inner is a float
    count = dem.demand(xyz, box, a.outer, inner, excl)[0].astype(np.int64)
    lo, hi = (excl[:, 0], excl[:, 1]) if len(excl) else (np.zeros(0, np.int64), np.zeros(0, np.int64))
    src = np.concatenate([lo, hi])
    dst = np.concatenate([hi, lo])
    key = np.unique(src * n + dst)
    src, dst = key // n, key % n
    start = np.zeros(n + 1, dtype=np.int64)
    np.add.at(start, src + 1, 1)
    start = np.cumsum(start)
    label = a.label.encode()
    with open(a.out, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<ii", n, len(dst)))
        f.write(struct.pack("<4d", box[0], box[1], box[2], inner))
        f.write(xyz.astype("<f4").tobytes())
        f.write(start.astype("<i4").tobytes())
        f.write(dst.astype("<i4").tobytes())
        f.write(count.astype("<i4").tobytes())
        f.write(struct.pack("<i", len(label)) + label)
    print("export %s: n=%d box=%.5f %.5f %.5f inner=%.8f excluded pairs %d, demand max %d (atom %d) mean %.3f"
          % (a.label, n, box[0], box[1], box[2], inner, len(excl), count.max(),
             int(count.argmax()), count.mean()))


def inner_delta(xyz, box, outer, inner):
    """Circular slot deltas of the pairs with d2 < inner^2: demand()'s delta[sel_in] without exclusions."""
    n = len(xyz)
    xw = np.mod(xyz, box)
    xw[xw >= box] = 0.0
    pairs = cKDTree(xw, boxsize=box).query_pairs(r=inner, output_type="ndarray").astype(np.int64)
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    dv = xw[hi] - xw[lo]
    dv -= box * np.rint(dv / box)
    sel = np.einsum("ij,ij->i", dv, dv) < inner * inner
    lo, hi = lo[sel], hi[sel]
    order, dims, bits = dem.v713_rows(xyz, box, outer)
    slot = np.empty(n, dtype=np.int64)
    slot[order] = np.arange(n)
    nh = n >> 1
    return np.abs((slot[hi] - slot[lo] + nh) % n - nh), dims, bits


def padscan(a):
    rows = []
    for aspect in a.aspect:
        for n in a.n:
            for rho in a.rho:
                lx = (n / rho / aspect) ** (1.0 / 3.0)
                box = np.array([lx, lx, aspect * lx])
                xyz = np.random.default_rng(a.seed).random((n, 3)) * box
                d, dims, bits = inner_delta(xyz, box, a.outer, a.inner)
                q = np.percentile(d, [99.99])
                row = {"n": n, "rho": rho, "aspect": aspect, "box": [float(b) for b in box], "grid": list(dims),
                       "cell_key_bits": bits, "pairs": int(len(d)), "max": int(d.max()), "p99.99": float(q[0]),
                       "pad_for_n": dem.pad_for(n), "pad_max16384": max(16384, dem.pad_for(n)),
                       "over": {str(s): int((d > s).sum()) for s in SPANS},
                       "ratio": {str(s): float(d.max()) / s for s in SPANS}}
                rows.append(row)
                print("padscan n=%6d rho=%5.2f Lz/Lx=%.2f box %6.3f x %6.3f grid %s %2d-bit | inner delta max %5d "
                      "p99.99 %7.1f | /12288 %.3f /16384 %.3f | pairs over 12288 %d, over 16384 %d"
                      % (n, rho, aspect, lx, aspect * lx, "x".join(map(str, dims)), bits, row["max"], row["p99.99"],
                         row["ratio"]["12288"], row["ratio"]["16384"], row["over"]["12288"], row["over"]["16384"]))
                sys.stdout.flush()
    res = {"outer_nm": a.outer, "inner_nm": a.inner, "seed": a.seed, "rows": rows}
    if a.check_json:
        ref = json.loads(Path(a.check_json).read_text())
        mine = [r for r in rows if r["n"] == ref["n"] and abs(r["rho"] - ref["rho"]) < 1e-9 * ref["rho"]
                and r["aspect"] == 1.0]
        ok = (len(mine) == 1 and mine[0]["max"] == ref["inner_delta"]["max"]
              and abs(mine[0]["p99.99"] - ref["inner_delta"]["p99.99"]) < 1e-9
              and all(mine[0]["over"][str(s)] == ref["inner_delta"]["over"][str(s)] for s in SPANS))
        res["check"] = {"reference": Path(a.check_json).name, "ok": ok}
        print("padscan check against %s (n=%d rho=%.4f cubic): %s" % (Path(a.check_json).name, ref["n"], ref["rho"],
                                                                      "reproduced" if ok else "MISMATCH"))
        if not ok:
            Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
            sys.exit(1)
    Path(a.json).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("export")
    e.add_argument("--gro", required=True)
    e.add_argument("--top", required=True)
    e.add_argument("--inner", type=float, required=True)
    e.add_argument("--outer", type=float, required=True)
    e.add_argument("--label", required=True)
    e.add_argument("--out", required=True)
    s = sp.add_parser("padscan")
    s.add_argument("--n", type=int, nargs="+", required=True)
    s.add_argument("--rho", type=float, nargs="+", required=True)
    s.add_argument("--aspect", type=float, nargs="+", default=[1.0])
    s.add_argument("--inner", type=float, required=True)
    s.add_argument("--outer", type=float, required=True)
    s.add_argument("--seed", type=int, default=20261219)
    s.add_argument("--json", required=True)
    s.add_argument("--check-json")
    a = ap.parse_args()
    export(a) if a.cmd == "export" else padscan(a)


if __name__ == "__main__":
    main()
