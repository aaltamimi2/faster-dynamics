#!/usr/bin/env python3
"""Read-only verification for the unpacked System C archive.

No MD runs. Read every formal input and output, recompute timing, step-zero
and thermodynamic comparisons, and optionally re-decode the XTC/CPT files.
Reproducing a failed comparison counts as a successful replay of its record.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import astra_c_cohort as cohort
import astra_c_evidence as evidence
import astra_c_paired as paired
import astra_c_profile as profile
import astra_c_public as public
import astra_c_rescore as rescore
import astra_c_scalar as scalar
from astra_replay import match
import verify_equiv as eq


def normalized(value):
    return json.loads(json.dumps(value, allow_nan=False))


def check_saved(filename, data):
    match(eq.read_json(public.OUT / filename), normalized(data), filename)


def compare_gate(left, right, mode, record, decoder=None):
    """Compare results without absolute paths, timestamps or device names."""
    actual = eq.compare(mode, left, right, decoder=decoder)
    need = eq.require
    need(actual["gate"] == mode and actual["system"] == "C" and
         actual["mdp_sha256"] == evidence.MDP and actual["ok"] == record["ok"],
         f"Verdict or inputs changed for {left.name} -> {right.name} {mode}")
    expected = {k:v for k,v in record.items() if k not in ("ok","receipt_sha256")}
    fresh = {k:v for k,v in actual[mode].items() if k != "ok"}
    if mode == "structure" and "summaries" not in expected:
        fresh.pop("summaries", None)
    match(expected, normalized(fresh), f"{left.name}/{right.name}/{mode}")
    if not actual["ok"]:
        print("Reproduced failure", left.name, right.name, mode, actual[mode]["failures"], flush=True)


def step_zero(base, tag, tpr):
    for arm, suffix in (("stock-probe",""), ("locked-default","-vs-tuned")):
        original = evidence.comparison(base/tag/f"step0{suffix}.json", "step0", arm, tag, tpr)
        compare_gate(base/arm, base/tag, "step0", original)
    # The stock arm in the timing sweep also has its own independent step-zero dump.
    stock, candidate = [eq.load_run(base/p/"step0", "step0") for p in ("pair-"+tag, tag)]
    eq.require(eq.initial(stock, candidate)["ok"], "Paired reference dual test failed")


def timing():
    stock = public.baseline()
    check_saved("stock.json", stock)
    for version in paired.STEPS:
        base = public.TREE / version / "C"
        inp = eq.prepared(base/"input")
        step_zero(base, paired.TAG, inp["tpr_sha256"])
        for name in ("locked-default", "locked-tuned"):
            runs, stats = eq.timing(base/name)
            arm = stock["all_releases"][version]["arms"][name[7:]]
            eq.require(len(runs) == len(arm["runs"]) == 3 and
                       stats["ns_day"] == [v["ns_day"] for v in arm["runs"]],
                       "Stock confirmation rate changed")
        report = paired.export(version)
        check_saved(f"{paired.TAG}-{version}-paired.json", report)
        result = eq.compare("timing", base/("pair-"+paired.TAG), base/paired.TAG)["timing"]
        eq.require(result["paired_ratio"] == report["paired_ratio"], "Timing ratio differs")
        for arm in ("stock","candidate"):
            eq.require(result[arm]["ns_day"] == [v["ns_day"] for v in report["arms"][arm]["runs"]],
                       "Trial-level rates differ")
        print(version, "12 timing trials checked, paired ratio", report["paired_ratio"], flush=True)
    fixture = eq.ROOT/"build/c-ref/main.cgl"
    check_saved(paired.TAG+"-step0-scalars.json", scalar.audit(fixture,paired.STEPS))
    for mode in ("step1","step5","step10","short","outputs"):
        base = evidence.BASE
        ref = evidence.comparison(base/paired.TAG/(mode+".json"), mode, "stock-probe", paired.TAG,
                                  evidence.input_state()["tpr_sha256"])
        compare_gate(base/"stock-probe", base/paired.TAG, mode, ref)
    print("Initial forces, scalars and short runs checked",flush=True)


def profiles():
    for version in paired.STEPS:
        arms = ("locked-default", paired.TAG) if version=="main" else ("locked-default",)
        for arm in arms:
            folder = public.TREE/version/"C"/arm/"nsys"
            eq.require((folder/"timeline.sqlite").is_file(),"Need original exported Nsight database")
            report = profile.summarize(folder,1000)
            match(eq.read_json(folder/"window1000.json"), normalized(report), "Nsight")
            print(version, arm, "recomputed 1000 GPU intervals",flush=True)


def check_scores(report, decoder):
    paths = {}
    for key, row in report["runs"].items():
        folder = evidence.BASE / row["label"]
        eq.require(folder.parent == evidence.BASE and folder.name == row["label"],"Unsafe run label")
        run = eq.load_run(folder/"thermo","thermo")
        eq.require(run.meta["sha256"] == row["sha256"] and
                   run.meta["tpr_sha256"] == report["tpr_sha256"] and
                   run.meta["mdp_sha256"] == report["mdp_sha256"] == evidence.MDP, "Changed run files")
        paths[key] = folder
        if key.startswith("candidate"):
            label, length = folder.name.rsplit("-",1)
            check_saved(folder.name+"-charged.json", rescore.verify(label, int(length), False))
    scores = report["comparisons"] if "comparisons" in report else report["scores"]
    eq.require(len(scores) == 7, "Expected seven comparisons")
    for name, pair in scores.items():
        left, right = (paths[k] for k in name.split("_to_"))
        compare_gate(left, right, "thermo", pair["thermo"])
        if decoder is not None:
            compare_gate(left, right, "structure", pair["structure"], decoder)
    print(len(paths), "runs,", len(scores), "thermodynamic pairs checked, trajectory decoding",
          decoder is not None, flush=True)


def ensembles(decoder, include_cohort):
    screen = evidence.ensemble(paired.TAG,"c03",1000000,True)
    check_saved(paired.TAG+"-1000000-twin.json", screen)
    check_scores(screen, decoder)
    if not include_cohort:
        return
    report = eq.read_json(public.OUT/(paired.TAG+"-50ns-through-3.json"))
    eq.require(report["completed"] and set(report["runs"]) == set(cohort.JOBS) and
               set(report["comparisons"]) == {a+"_to_"+b for a,b in cohort.PAIRS},
               "Different matched cohort")
    for name in cohort.JOBS:
        row = report["runs"][name]
        folder = cohort.location(name)
        run = cohort.verify_arm(name)
        stats = folder/"trajectory-stats.json"
        eq.require(row["label"] == folder.name and row["sha256"] == run["sha256"] and
                   eq.sha256(stats) == row["stats_sha256"] and
                   row["cluster_intervals"] == cohort.segment(eq.read_json(stats)),
                   "Different membership or recorded cluster history")
    for a, b in cohort.PAIRS:
        for mode in ("thermo","structure"):
            digest = report["comparisons"][a+"_to_"+b][mode]["receipt_sha256"]
            eq.require(eq.sha256(cohort.report_path(mode, a, b)) == digest, "Changed pair receipt")
    check_scores(report, decoder)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--through", choices=("timing","cohort"),default="cohort")
    p.add_argument("--decoder", type=Path, help="Optional stock gmx executable for re-decoding XTC/CPT")
    p.add_argument("--profiles", action="store_true", help="Also recompute the Nsight time windows")
    args=p.parse_args()
    decoder=args.decoder.resolve(strict=True) if args.decoder else None
    timing()
    if args.profiles:
        profiles()
    ensembles(decoder, args.through == "cohort")
    print("Raw receipt replay matched, including the stated failures. No MD launched.")


if __name__=="__main__":
    main()
