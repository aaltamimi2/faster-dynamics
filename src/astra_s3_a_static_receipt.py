#!/usr/bin/env python3
"""Verify the supplemental System A comparison against the original six runs.

The static control is a single reused 64 ns stock trajectory. A successful
verification authenticates the recorded comparisons, including failures.
Full trajectory and energy replay needs the archived raw files.
"""

import argparse
import importlib.util
import json
from pathlib import Path


def load_primary():
    # Also work under python -I -S, without PYTHONPATH or installed packages.
    spec = importlib.util.spec_from_file_location(
        "astra_s3_a_receipt", Path(__file__).with_name("astra_s3_a_receipt.py")
    )
    primary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(primary)
    return primary


paired = load_primary()
require = paired.require
SUPPLEMENT = "c288a629ed571f38ccd27c4d1f29537717588af97d6fd26615a9adeab3ddd272"
PINS = dict(
    static_series_sha256="a4d2cd1c4a255cfae5a7ab6c01061af26065c6bc26d9cef1f549ce5ae8d12b80",
    formula_sha256="4e4b77b6943bde5c912c844674d2879692651b305d15c427e1e450a1cc265ecb",
    score_sha256="0b778218169b68fa2d744b9b2e5372e11aa5bb27ac1e1e41dbe72a37cee20563",
    **paired.TERMS,
)
CONTROL = "4d4e7cfef14f97b50d4d5c5d82d1fa8cca477384693da324c9aa00cf1f0bc1a8"
GROUPS = (("thermo", "means", 20), ("thermo", "std", 4), ("structure", "checks", 10))


def verify(primary, extra):
    original = paired.verify(primary)
    require(
        extra["prior"] == paired.SOURCES
        and extra["formal_rescored"] == 3
        and extra["supplemental"] is True
        and extra["duration_ns"] == 64
        and all(extra[k] == h for k, h in PINS.items()),
        "wrong comparison or inputs",
    )
    ref = extra["control"]
    require(
        ref["label"] == "s3a-v72d-static-control"
        and ref["kind"] == "thermo"
        and ref["steps"] == paired.COUNT
        and ref["resetstep"] == 0
        and ref["run_sha256"] == CONTROL,
        "different static reference",
    )
    cpt = extra["cpt"]
    require(
        cpt["step"] == paired.COUNT
        and cpt["time_ps"] == 64000
        and cpt["system"] == "A"
        and cpt["natoms"] == 5259
        and cpt["ok"] is True
        and len(cpt["checks"]) == 4
        and all(v is True for v in cpt["checks"].values()),
        "static checkpoint",
    )
    comparisons = extra["comparisons"]
    require(len(comparisons) == len(paired.ORDER), "incomplete comparison")
    arms = {"stock": [], "candidate": []}
    for i, (item, run) in enumerate(zip(comparisons, primary["runs"])):
        arm, rep = paired.ORDER[i]
        rec = item["target"]
        require(
            item["supplemental"] is True
            and item["leg"] == i + 1
            and item["arm"] == arm
            and item["rep"] == rep
            and rec["steps"] == paired.COUNT
            and rec["kind"] == "time"
            and rec["resetstep"] == paired.RESET
            and rec["outer"] == ref["outer"]
            and rec["label"] == f"s3a-v72d-p9-tri-early-{arm}"
            and all(rec[k] == run[k] for k in ("run_sha256", "command_sha256"))
            and rec["hashes"] == {k: run[k + "_sha256"] for k in ("edr", "cpt", "xtc")},
            "target does not match timed leg",
        )
        pair = primary["diagnostic_pairs"][rep - 1]
        for section, group, count in GROUPS:
            checks = item[section][group]
            same_reference = comparisons[0][section][group]
            measured = pair[section][group]
            require(
                len(checks) == count
                and checks.keys() == same_reference.keys() == measured.keys(),
                "incomplete checks",
            )
            for k, v in checks.items():
                require(
                    v["stock"] == same_reference[k]["stock"]
                    and v["candidate"] == measured[k][arm],
                    "changed reference or target observable",
                )
        arms[arm].append(
            dict(
                rep=rep,
                thermo=item["thermo"],
                structure=item["structure"],
                checkpoint_ok=[cpt["ok"], pair["checkpoint_ok"][i % 2]],
            )
        )
    result = {
        "scope": "One shared static stock control. Diagnostic comparisons only.",
        "original_paired": original["diagnostic_only"],
    }
    for key, rows in arms.items():
        scores = paired.diagnostics(rows)
        result["static_vs_" + key] = dict(
            thermal_passed=72 - sum(len(p["thermal_failures"]) for p in scores),
            structure_passed=30 - sum(len(p["structure_failures"]) for p in scores),
            decisions=scores,
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired_receipt", type=Path)
    cli.add_argument("supplement", type=Path)
    args = cli.parse_args()
    require(
        paired.digest(args.paired_receipt) == paired.PORTABLE, "paired receipt digest"
    )
    require(paired.digest(args.supplement) == SUPPLEMENT, "supplement digest")
    print(
        json.dumps(
            verify(paired.read(args.paired_receipt), paired.read(args.supplement)),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
