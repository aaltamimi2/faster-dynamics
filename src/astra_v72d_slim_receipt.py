#!/usr/bin/env python3
"""Replay the S3-RULE-01 timing decision and the two System A diagnostic comparisons.

A standard-library check of one recorded experiment. The raw trajectories, clocks
and energy files stay with the private archive. The compact receipt binds their
hashes and rechecks the published decisions from the recorded summaries.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path
from statistics import mean, median


def load_rules():
    """Reuse the original diagnostic arithmetic without altering the V72D verifier."""
    path = Path(__file__).with_name("astra_s3_a_receipt.py")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "01954c3cf78f423485ed9f3ca44df512f0985fe0d075a5aca7c9249f26555437"
    ):
        raise ValueError("unexpected S3-RULE-01 checker")
    spec = importlib.util.spec_from_file_location("_paired", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rules = load_rules()
require, read, digest = rules.require, rules.read, rules.digest
PROOF = dict(
    rules.PROOF,
    code_sha256="a42dbda4343a84182f95cda01efabd3d7161ac7a35dc8335c24a66ad8564c075",
    qualification_sha256="01c31f980c007fc8adc4c4bb5706e597b71ecc21a0ec89d61af0c5805db3f7bd",
    patch_sha256="5d4edd425261cd37d367f1cec3a80fac3a05b7c36e1a91ebc29da9bfc8da2836",
)
LIB = {
    "stock": rules.LIB["stock"],
    "candidate": "e8e44d9505a26d49e654c2a3da31c19ea3aad0280bd0feb3ab7dca29c16c6748",
}
RAW = (*rules.ROOTS, "supplement.json", "nvcc.log.txt")
SOURCES = {
    "nvcc.log.txt": "03a699d6314225e394dc5094af4d0a7ab061753d2bf07f4efe94880b900916b2",
    "physics.json": "3e11f94cf7d83205e8dadc449a424acaf6e92ba1eaf6fc47d78b20f49fd3866e",
    "plan.json": "118c5698cfd270218ef2dec8a5859deae8da21ac78df343082431c86fce20ed1",
    "report.json": "edaa2c57a4d4ab918e97e866e43016f87be797c462f0494e6700b3144a0960c8",
    "series.json": "cead0422d21327b24f96cd8071712c2040b5e10371ac0d4ba9a35e3e79dadd1c",
    "supplement.json": "007780cdc08f276cdb111c8595532851a44242cd14f9b469b40bd837bc2e1151"
}
PORTABLE = "896ecd900877d91aa1d16af3d0789facbc099066d2110fad18671e65e90c41a4"
STATIC = {
    "source_sha256": "c288a629ed571f38ccd27c4d1f29537717588af97d6fd26615a9adeab3ddd272",
    "static_series_sha256": "a4d2cd1c4a255cfae5a7ab6c01061af26065c6bc26d9cef1f549ce5ae8d12b80",
    "formula_sha256": "4e4b77b6943bde5c912c844674d2879692651b305d15c427e1e450a1cc265ecb",
    "score_sha256": "0b778218169b68fa2d744b9b2e5372e11aa5bb27ac1e1e41dbe72a37cee20563",
}
CONTROL = "4d4e7cfef14f97b50d4d5c5d82d1fa8cca477384693da324c9aa00cf1f0bc1a8"
SCOPE = (
    "System A on one RTX 4080 SUPER. Performance of V72D-slim p9 tri-early with "
    "hoisting disabled versus tuned v2026.4. Six time runs share a TPR. The "
    "supplement reuses one earlier 64 ns stock trajectory with dynamic pruning "
    "disabled. Errors are correlated. Timing does not establish equivalence."
)
TRIAL = "v72d_slim"
RULES = (("thermo", "means", 20), ("thermo", "std", 4), ("structure", "checks", 10))
ABI = {"early": 3200001, "hoisted": 0, "inv_dt_checked": True}
FLAGS = ["--pin", "on", "--bonded", "gpu", "--update", "cpu"]
GRAPH = [
    "--native",
    "graph",
    "--ci",
    "4",
    "--cells",
    "1",
    "--prune",
    "9",
    "--full-list",
]
WORK = dict(rules.COUNTS, epochs=128001)
PROBE = {
    "source_sha256": "858dcced9643bcf52ccf5859439aa996118e808e82666aedda289a4b03ae3ebb",
    "instruction_checks_passed": 48,
    "arm_selection_median_us": {"8": -0.0639704630842025, "9": -0.029534296222865},
    "paired_hoist_threshold_us": -0.030000,
    "short_gates_passed": 70,
    "p9_tri_early": {
        "relative_force_l2": 1.09456380086171e-6,
        "force_rms_atom": 0.00023971928495996044,
        "virial_relative_l2": 2.1244915282514285e-05,
        "potential_delta_abs": 0.0390625,
        "step101_v_cm_norm_nm_ps": 1.477740073839659e-09,
        "restart_steps": [50, 75, 100],
    },
    "expected_refusals": 3,
    "resume_tests_passed": 12,
    "bitwise_comparisons_passed": 168,
    "graph_captures": 96,
    "budget": dict(
        argv=["1.4110000133514404", "1.2450000047683716", "9"],
        e_upper_sync=0.0015842972,
        e_upper_rolling=0.001623385,
        e_tol=0.00499999989,
        p_total_bar=0.499937981,
        p_tolerance_bar=0.5,
        stock_sha256="1ec84d9fa25fdb2a3a5c3171ebc541f24cb376be06d989d29055292e672b5107",
    ),
    "compiler_resource_pass": False,
    "key_010": {
        "scheduled_steps": 288000,
        "from_reset": 287550,
        "combined_stack_and_spills_bytes": 8,
    },
    "key_scope": "Host replay of the frozen schedule, including step zero and the final step. The test program measures compiler allocation separately.",
    "checker_exit": 1,
    "screen": "NEUTRAL",
    "scope": "Separate sm_89 compiler probe. Its failure remains open.",
}


def config(i):
    arm, rep = rules.ORDER[i]
    cand = arm == "candidate"
    return dict(
        key="A",
        tag="v2026.4",
        arm=arm,
        rep=rep,
        steps=rules.COUNT,
        reset=rules.RESET,
        label=f"s3a-{TRIAL}-p9-tri-early-{arm}",
        mode="tri-early" if cand else "stock",
        binary=TRIAL if cand else "v2026.4",
        prune=9 if cand else 0,
        flags=["--ntomp", "8" if cand else "6", *FLAGS, *(GRAPH if cand else [])],
    )


def check_config(r, i, prev):
    a = config(i)
    require(
        r["config"] == a and r["library_sha256"] == LIB[a["arm"]],
        "changed invocation or build",
    )
    require(
        r["kind"] == "time" and all(r[k] == v for k, v in rules.TERMS.items()),
        "wrong input",
    )
    require(
        (r["energy_frames"], r["xtc_frames"], r["log_records"]) == (641, 129, 129),
        "missing frames",
    )
    if a["arm"] == "candidate":
        g = r["native"]
        require(
            g["inv_dt_checked"] is True
            and all(type(g[k]) is type(v) and g[k] == v for k, v in ABI.items()),
            "different dispatch",
        )
        require(
            g["counters"] == WORK
            and 0 < g["graphs"] <= g["replays"]
            and abs(g["outer_nm"] - 1.411) < 1e-5
            and abs(g["inner_nm"] - 1.245) < 1e-5,
            "wrong native work",
        )
    else:
        require(r["native"] is None, "native stock leg")
    for k in ("run", "command", "clock", "xtc", "edr", "cpt"):
        require(re.fullmatch(r"[0-9a-f]{64}", r[k + "_sha256"]), "invalid digest")
    start, end = r["start_us"], r["finish_us"]
    require(
        type(start) is type(end) is int and prev < start < end,
        "overlapping or reversed runs",
    )
    wall, step, rate = r["seconds"], r["us_step"], r["ns_day"]
    require(
        all(
            type(x) in (float, int) and math.isfinite(x) and x > 0
            for x in (wall, step, rate)
        ),
        "invalid time",
    )
    require(
        wall >= 30
        and math.isclose(
            rate, (a["steps"] - a["reset"] + 1) * 0.02 * 86.4 / wall, rel_tol=0.001
        )
        and math.isclose(rate * step, rules.RATE, rel_tol=1e-5),
        "short trial or inconsistent rate",
    )
    return end


def key_010_count(first):
    """S3 A normal virial-only update at multiples of 10 outside multiples of 100."""

    def hits(n):
        return rules.COUNT // n - (first - 1) // n

    return hits(10) - hits(100)


def timing(rows):
    require(
        len(rows) == 6 and len({r["run_sha256"] for r in rows}) == 6,
        "six distinct runs required",
    )
    prev = -1
    for i, r in enumerate(rows):
        prev = check_config(r, i, prev)
    stock, cand = ([r["ns_day"] for r in rows[i::2]] for i in range(2))
    ratios = [c / s for s, c in zip(stock, cand)]
    require(
        all(
            math.isclose(
                rows[2 * i]["us_step"] / rows[2 * i + 1]["us_step"], v, rel_tol=2.1e-5
            )
            for i, v in enumerate(ratios)
        ),
        "rate/time mismatch",
    )
    return dict(
        arms={
            arm: {
                field: dict(
                    values=[r[field] for r in runs],
                    mean=mean(r[field] for r in runs),
                    median=median(r[field] for r in runs),
                )
                for field in ("ns_day", "us_step")
            }
            for arm, runs in (("stock", rows[::2]), ("candidate", rows[1::2]))
        },
        paired_ratios=ratios,
        paired_median=median(ratios),
        paired_min=min(ratios),
        paired_max=max(ratios),
        worst_cross=min(cand) / max(stock),
        ratio_of_medians=median(cand) / median(stock),
        meets_timing_target=median(ratios) >= 10.0,
    )


def decisions(pairs):
    for p in pairs:
        s = p["structure"]
        require(
            s["stock_nframes"] == s["candidate_nframes"] == 129 and s["system"] == "A",
            "wrong structure sample",
        )
        for section, group, n in RULES:
            require(
                len(p[section][group]) == n
                and set(p[section][group]) == set(pairs[0][section][group]),
                "missing metrics",
            )
    rows = rules.diagnostics(pairs)
    return {
        "thermal_passed": 72 - sum(len(r["thermal_failures"]) for r in rows),
        "structure_passed": 30 - sum(len(r["structure_failures"]) for r in rows),
        "pairs": rows,
    }


def verify(data):
    require(
        data["scope"] == SCOPE
        and data["proof"] == PROOF
        and data["sources"] == SOURCES
        and data["screen"] == PROBE,
        "unrecognized experiment",
    )
    runs = data["runs"]
    stats = timing(runs)
    require(
        PROBE["key_010"]["scheduled_steps"] == key_010_count(0)
        and PROBE["key_010"]["from_reset"] == key_010_count(rules.RESET),
        "unexpected schedule",
    )
    require(data["timing"] == stats, "wrong timing summary")
    dynamic = data["dynamic"]
    scores = {"paired": decisions(dynamic)}
    ref = data["static"]
    require(
        ref["shared_control"] is True
        and ref["independent_comparisons"] is False
        and ref["control_replicates"] == 1
        and ref["supplemental"] is True
        and ref["duration_ns"] == 64
        and ref["formal_rescored"] == 3
        and ref["prior"] == {k: SOURCES[k] for k in rules.ROOTS},
        "wrong supplemental scope",
    )
    require(
        all(ref[k] == v for k, v in {**rules.TERMS, **STATIC}.items()),
        "wrong control provenance",
    )
    c = ref["control"]
    require(
        c["kind"] == "thermo"
        and c["steps"] == rules.COUNT
        and c["resetstep"] == 0
        and c["run_sha256"] == CONTROL
        and c["label"] == "s3a-v72d-static-control",
        "wrong static reference",
    )
    require(
        ref["cpt"]["step"] == rules.COUNT and ref["cpt"]["time_ps"] == 64000,
        "wrong static checkpoint",
    )
    items = ref["comparisons"]
    require(len(items) == 6, "incomplete supplemental analysis")
    groups = {"stock": [], "candidate": []}
    for i, (item, r) in enumerate(zip(items, runs)):
        arm, rep = rules.ORDER[i]
        target = item["target"]
        require(
            item["supplemental"] is True
            and (item["arm"], item["rep"], item["leg"]) == (arm, rep, i + 1)
            and target["label"] == r["config"]["label"]
            and target["kind"] == "time"
            and target["steps"] == rules.COUNT
            and target["resetstep"] == rules.RESET
            and target["outer"] == c["outer"]
            and all(target[k] == r[k] for k in ("run_sha256", "command_sha256"))
            and target["hashes"]
            == {k: r[k + "_sha256"] for k in ("cpt", "edr", "xtc")},
            "unmatched control target",
        )
        pair = dynamic[rep - 1]
        for section, group, n in RULES:
            checks = item[section][group]
            source = items[0][section][group]
            measured = pair[section][group]
            require(
                len(checks) == n and checks.keys() == source.keys() == measured.keys(),
                "incomplete metrics",
            )
            require(
                all(
                    v["stock"] == source[k]["stock"]
                    and v["candidate"] == measured[k][arm]
                    for k, v in checks.items()
                ),
                "measurement changed between controls",
            )
        groups[arm].append(
            dict(
                rep=rep,
                thermo=item["thermo"],
                structure=item["structure"],
                checkpoint_ok=[ref["cpt"]["ok"], pair["checkpoint_ok"][i % 2]],
            )
        )
    for arm, group in groups.items():
        scores["static_vs_" + arm] = decisions(group)
    return dict(scope=SCOPE, timing=stats, diagnostics=scores, screen=PROBE)


def compact(folder):
    """Export only the prespecified summaries and file digests."""
    require(
        set(SOURCES) == set(RAW)
        and all(digest(folder / k) == h for k, h in SOURCES.items()),
        "modified source",
    )
    plan, report, phys, extra = (
        read(folder / k)
        for k in ("plan.json", "report.json", "physics.json", "supplement.json")
    )
    require(
        all(plan[k] == v for k, v in PROOF.items())
        and plan["order"] == [config(i) for i in range(6)],
        "different plan",
    )
    require(
        report["plan_sha256"] == SOURCES["plan.json"]
        and phys["timing_sha256"] == SOURCES["report.json"]
        and phys["series_sha256"] == SOURCES["series.json"]
        and len(report["runs"]) == len(phys["legs"]) == 6,
        "unbound results",
    )
    origin = datetime.fromisoformat(report["runs"][0]["started"])
    runs = []
    for i, (a, row, leg) in enumerate(zip(plan["order"], report["runs"], phys["legs"])):
        require(
            row == read(folder / f"leg{i + 1}.json")
            and row["run_sha256"] == leg["run_sha256"]
            and (row["arm"], row["rep"]) == rules.ORDER[i] == (leg["arm"], leg["rep"])
            and leg["leg"] == i + 1
            and row["mode"] == a["mode"]
            and row["stride"] == a["prune"],
            "altered leg",
        )
        require(
            row["log_steps"] == list(range(0, rules.COUNT + 1, 25000)), "log cadence"
        )
        r = {
            k: row[k]
            for k in (
                "clock_sha256",
                "command_sha256",
                "run_sha256",
                "energy_frames",
                "xtc_frames",
                "ns_day",
                "us_step",
                "seconds",
                *rules.TERMS,
            )
        }
        r.update({k + "_sha256": leg["hashes"][k] for k in ("edr", "cpt", "xtc")})
        r.update(
            config=a,
            kind=leg["kind"],
            library_sha256=plan["builds"][a["binary"]]["lib_sha256"],
            native=None,
            log_records=len(row["log_steps"]),
        )
        for old, new in (("started", "start_us"), ("finished", "finish_us")):
            r[new] = round(
                (datetime.fromisoformat(row[old]) - origin).total_seconds() * 1e6
            )
        if a["arm"] == "candidate":
            d = row["dispatch"]
            c = row["native"]["counters"]
            cfg = row["native"]["config"]
            require(
                int(cfg["nstlist"]) == 25
                and c.keys() == WORK.keys() | {"graphs", "replays"},
                "unexpected counters",
            )
            r["native"] = dict(
                early=d["tri_early"],
                hoisted=d["tri_hoisted"],
                inv_dt_checked=d["inv_dt_checked"],
                counters={k: c[k] for k in WORK},
                graphs=c["graphs"],
                replays=c["replays"],
                outer_nm=float(cfg["outer"]),
                inner_nm=float(cfg["inner"]),
            )
        else:
            require(
                not row["dispatch"] and not row["native"], "unexpected native marker"
            )
        runs.append(r)
    stats = timing(runs)
    require(
        all(v == report["statistics"][k] for k, v in stats.items()),
        "original timing disagreement",
    )
    dynamic = [
        dict(
            pair,
            checkpoint_ok=[leg["cpt"]["ok"] for leg in phys["legs"][2 * i : 2 * i + 2]],
        )
        for i, pair in enumerate(phys["pairs"])
    ]
    data = dict(
        scope=SCOPE,
        proof=PROOF,
        sources=SOURCES,
        screen=PROBE,
        runs=runs,
        timing=stats,
        dynamic=dynamic,
        static=extra,
    )
    verify(data)
    return data


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    cli.add_argument(
        "--from-raw",
        type=Path,
        help="Rebuild the compact receipt from the pinned local results",
    )
    args = cli.parse_args()
    if args.from_raw:
        blob = encode(compact(args.from_raw))
        require(hashlib.sha256(blob).hexdigest() == PORTABLE, "export digest mismatch")
        with args.receipt.open("xb") as f:
            f.write(blob)
    require(digest(args.receipt) == PORTABLE, "receipt digest mismatch")
    print(json.dumps(verify(read(args.receipt)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
