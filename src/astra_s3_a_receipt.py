#!/usr/bin/env python3
"""Verify the System A S3-RULE-01 performance result with the Python standard library.

The timing decision is the median of three alternating matched speedups on
one RTX 4080 SUPER. The six 64 ns production streams share a starting TPR.
Their thermal and structural checks are reported separately. This program
replays the timing decision and checks the diagnostic flags. It cannot
reconstruct energies or coordinates from the compact record.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median

COUNT = 3_200_000
RESET = 5000
RATE = 1_728_000
TERMS = {
    "mdp_sha256": "835a997d97a6fccdd3e648fa72a738857ef895b7f2cbe373f75982f53ad96ca4",
    "tpr_sha256": "6b62795f4f4fcc5c989c2b717f80f056d8f3217a834199f5a55e8c87a4adc7ec",
}
PROOF = dict(
    code_sha256="5169f417e6a60d5467bcf81296f75f1ad9bd0d25d24e92b990e0fc6ff12597bd",
    rule_sha256="740277d67d53c8537b21e81285d63bee47da0e62bc9f447230040943dec513dd",
    qualification_sha256="4018f1ca12481e198b5bd5ad2127e04ec6e9c34a38031322d727cf3537194cb6",
    patch_sha256="b592c9ffb7ab3a66aaa460c4ba1f7e4a6e40d6f5ebe732642ee0abba6650b0ce",
    evidence_sha256="e5ab6628302661ab48a3835db0bf9a3c7ca33fb68472789decfc0d608f114c7c",
)
LIB = {
    "stock": "889cf3ba0b9b1e7cdf99d17e2a62455221e6bf5de30560e397f494e40e9fd5f8",
    "candidate": "b06069d7c4302f013cc6aca64c22918f06ff1ed97c580f2a18d324bde3871319",
}
COUNTS = {
    "steps": 3200001,
    "searches": 128001,
    "prunes": 384001,
    "samples": 32001,
    "frames": 129,
}
ROOTS = ("plan.json", "report.json", "physics.json", "series.json")
SOURCES = {
    "physics.json": "700c3ba58bd6dbc7bc2c2d1d0055670c3fcc60e614b20a4962100abb1fdfe95e",
    "plan.json": "973363a906f92a04a3f61174a86c506586308d9885fbc5e517765f37cbaaaa87",
    "report.json": "0153ace2d5f48a7e700a28e128cbadba043954d88d656c1553805cdbdb377475",
    "series.json": "8c8804f14721fc226f55a78a2424e6a3897eaf7c90e79bef1d698cf5a8943099",
}
PORTABLE = "1182ed4cf91a94f2ac2a85123c8abc13f9ef94427012fd63afb3d6034072eabc"
SCOPE = "System A, RTX 4080 SUPER. Tuned stock v2026.4 (6 threads) and V72D p9 tri-early (8 threads), 20 fs, common TPR. Timing only. Thermal and structural comparisons use the same six time runs with reset at 5000. No independent seeds."
ORDER = [(arm, i) for i in (1, 2, 3) for arm in ("stock", "candidate")]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(p):
    require(p.is_file() and not p.is_symlink(), "regular input required")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unique(pairs):
    d = dict(pairs)
    require(len(d) == len(pairs), "duplicate JSON field")
    return d


def read(p):
    data = json.loads(p.read_bytes(), object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def summary(rows):
    require(
        [(r["arm"], r["rep"]) for r in rows] == ORDER, "six alternating runs required"
    )
    last = None
    for r in rows:
        stock = r["arm"] == "stock"
        require(
            r["steps"] == COUNT and r["reset"] == RESET and r["kind"] == "time",
            "different measurement window",
        )
        require(
            r["mode"] == ("stock" if stock else "tri-early")
            and r["stride"] == (0 if stock else 9),
            "different configuration",
        )
        require(
            r["ntomp"] == (6 if stock else 8) and r["library_sha256"] == LIB[r["arm"]],
            "wrong library or OpenMP threads",
        )
        require(all(r[k] == v for k, v in TERMS.items()), "wrong input")
        require(
            (r["energy_frames"], r["xtc_frames"], r["log_records"]) == (641, 129, 129),
            "wrong frame counts",
        )
        for k in (
            "run_sha256",
            "command_sha256",
            "clock_sha256",
            "xtc_sha256",
            "edr_sha256",
            "cpt_sha256",
        ):
            require(re.fullmatch("[0-9a-f]{64}", r[k]), "missing evidence hash")
        if not stock:
            require(
                r["counters"] == COUNTS
                and r["early"] == COUNT + 1
                and r["deferred_triangles"] == 0
                and r["energy_triangles"] == 0,
                "unexpected native work",
            )
            require(
                abs(r["inner_nm"] - 1.245) < 1e-5
                and abs(r["outer_nm"] - 1.411) < 1e-5
                and r["graphs"] > 0
                and r["replays"] >= r["graphs"],
                "wrong native configuration",
            )
        wall, rate, step = r["seconds"], r["ns_day"], r["us_step"]
        require(
            all(
                type(v) in (int, float) and math.isfinite(v) and v > 0
                for v in (wall, rate, step)
            ),
            "invalid timing",
        )
        require(
            wall >= 30
            and math.isclose(
                rate, (COUNT - RESET + 1) * 0.02 * 86.4 / wall, rel_tol=0.001
            )
            and math.isclose(rate * step, RATE, rel_tol=1e-5),
            "short run or inconsistent rate",
        )
        start, end = r["start_us"], r["finish_us"]
        require(
            type(start) is type(end) is int
            and 0 <= start < end
            and (last is None or start > last),
            "overlapping trials",
        )
        last = end
    require(len({r["run_sha256"] for r in rows}) == 6, "reused run")
    rates = [[r["ns_day"] for r in rows[i::2]] for i in range(2)]
    stock, trial = rates
    ratio = [c / s for s, c in zip(stock, trial)]
    for r, a, b in zip(ratio, rows[::2], rows[1::2]):
        require(
            math.isclose(r, a["us_step"] / b["us_step"], rel_tol=2.1e-5),
            "time and rate ratios disagree",
        )
    return dict(
        paired_ratios=ratio,
        paired_median=median(ratio),
        paired_min=min(ratio),
        paired_max=max(ratio),
        ratio_of_medians=median(trial) / median(stock),
        worst_cross=min(trial) / max(stock),
        meets_timing_target=median(ratio) >= 10,
        arms={
            arm: {
                key: {f.__name__: f(r[key] for r in rows[i::2]) for f in [mean, median]}
                for key in ["ns_day", "us_step"]
            }
            for i, arm in enumerate(("stock", "candidate"))
        },
    )


def diagnostics(pairs):
    require([p["rep"] for p in pairs] == [1, 2, 3], "missing diagnostic pair")
    out = []
    for p in pairs:
        t, s = p["thermo"], p["structure"]
        require(
            t["duration_ns"] == 64
            and t["production_length"] is True
            and t["blocks"] == 640
            and t["samples_per_run"] == 32000,
            "short readback",
        )
        require(
            t["means"] and t["std"] and s["checks"] and len(p["checkpoint_ok"]) == 2,
            "missing observables",
        )
        tf = []
        for group, suffix in (("means", ""), ("std", " std")):
            for k, v in t[group].items():
                delta = (
                    abs(v["candidate"] - v["stock"])
                    if group == "means"
                    else abs(v["candidate"] / v["stock"] - 1.0)
                )
                bound = v["limit" if group == "means" else "relative_limit"]
                require(
                    type(v["ok"]) is bool and v["ok"] == (delta <= bound),
                    "thermal flag mismatch",
                )
                if not v["ok"]:
                    tf.append(k + suffix)
        require(
            all(type(v) is bool for v in p["checkpoint_ok"]),
            "missing checkpoint verdict",
        )
        for k, v in s["checks"].items():
            value = (
                v["candidate"]
                if k.startswith("xtc_chol_")
                else abs(v["candidate"] - v["stock"])
            )
            require(
                type(v["ok"]) is bool and v["ok"] == (value <= v["limit"]),
                "structural flag mismatch",
            )
        sf = [k for k, v in s["checks"].items() if not v["ok"]]
        sf.extend(
            arm + "_checkpoint"
            for arm, ok in zip(("stock", "candidate"), p["checkpoint_ok"])
            if not ok
        )
        for group, fail in ((t, tf), (s, sf)):
            require(
                sorted(fail) == sorted(group["failures"]) and group["ok"] is (not fail),
                "inconsistent diagnostic failures",
            )
        out.append(
            dict(
                rep=p["rep"], thermal_failures=sorted(tf), structure_failures=sorted(sf)
            )
        )
    return out


def verify(data):
    require(
        data["scope"] == SCOPE
        and data["proof"] == PROOF
        and data["sources"] == SOURCES,
        "different experiment",
    )
    result = summary(data["runs"])
    require(data["statistics"] == result, "incorrect timing statistics")
    return {"timing": result, "diagnostic_only": diagnostics(data["diagnostic_pairs"])}


def export(folder):
    require(
        set(SOURCES) == set(ROOTS)
        and all(digest(folder / key) == SOURCES[key] for key in ROOTS),
        "unexpected readback",
    )
    plan, report, phys = (read(folder / k) for k in ROOTS[:3])
    require(all(plan[k] == v for k, v in PROOF.items()), "plan changed")
    require(
        report["plan_sha256"] == SOURCES["plan.json"]
        and phys["timing_sha256"] == SOURCES["report.json"]
        and phys["series_sha256"] == SOURCES["series.json"],
        "unbound records",
    )
    require(
        len(plan["order"]) == len(report["runs"]) == len(phys["legs"]) == 6,
        "incomplete order",
    )
    origin = datetime.fromisoformat(report["runs"][0]["started"])
    rows = []
    for i, (spec, row, leg) in enumerate(
        zip(plan["order"], report["runs"], phys["legs"]), 1
    ):
        require(
            row == read(folder / f"leg{i}.json")
            and leg["leg"] == i
            and leg["arm"] == row["arm"] == spec["arm"]
            and row["run_sha256"] == leg["run_sha256"],
            "changed leg",
        )
        require(
            row["log_steps"] == list(range(0, COUNT + 1, 25000)), "wrong log schedule"
        )
        base = {
            k: row[k]
            for k in (
                "arm",
                "rep",
                "mode",
                "stride",
                "ns_day",
                "us_step",
                "seconds",
                "mdp_sha256",
                "tpr_sha256",
                "run_sha256",
                "command_sha256",
                "clock_sha256",
                "energy_frames",
                "xtc_frames",
            )
        }
        for key, field in (("started", "start_us"), ("finished", "finish_us")):
            base[field] = round(
                (datetime.fromisoformat(row[key]) - origin).total_seconds() * 1e6
            )
        base.update({k + "_sha256": leg["hashes"][k] for k in ("edr", "xtc", "cpt")})
        base.update(
            kind=leg["kind"],
            steps=spec["steps"],
            reset=spec["reset"],
            log_records=len(row["log_steps"]),
            library_sha256=plan["builds"][spec["binary"]]["lib_sha256"],
            ntomp=int(spec["flags"][1]),
        )
        if row["arm"] == "candidate":
            d = row["dispatch"]
            c = row["native"]["counters"]
            cfg = row["native"]["config"]
            base.update(
                early=d["tri_early"],
                deferred_triangles=d["tri_reduced"],
                energy_triangles=d["tri_energy"],
                counters={k: c[k] for k in COUNTS},
                graphs=c["graphs"],
                replays=c["replays"],
                inner_nm=float(cfg["inner"]),
                outer_nm=float(cfg["outer"]),
            )
        rows.append(base)
    stats = summary(rows)
    require(
        all(report["statistics"][k] == v for k, v in stats.items() if k != "arms"),
        "disagrees with measured timing",
    )
    pairs = [
        dict(
            p,
            checkpoint_ok=[
                record["cpt"]["ok"] for record in phys["legs"][2 * i : 2 * i + 2]
            ],
        )
        for i, p in enumerate(phys["pairs"])
    ]
    result = dict(
        scope=SCOPE,
        proof=PROOF,
        sources=SOURCES,
        runs=rows,
        statistics=stats,
        diagnostic_pairs=pairs,
    )
    verify(result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument(
        "--from-raw",
        type=Path,
        help="Build a fresh compact file from the original verified folder",
    )
    args = cli.parse_args()
    if args.from_raw:
        blob = (
            json.dumps(export(args.from_raw), indent=2, sort_keys=True, allow_nan=False)
            + "\n"
        ).encode()
        require(
            hashlib.sha256(blob).hexdigest() == PORTABLE,
            "export differs from pinned receipt",
        )
        with args.receipt.open("xb") as f:
            f.write(blob)
    require(digest(args.receipt) == PORTABLE, "receipt digest mismatch")
    print(json.dumps(verify(read(args.receipt)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
