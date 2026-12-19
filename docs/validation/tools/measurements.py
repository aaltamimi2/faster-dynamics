"""Join the historical timing, profiling and scientific records without mixing controls."""

import csv
import json
from math import hypot, isclose
from statistics import median
from evidence import ROOT, check, save
from control_figure import inputs as bilayer

V70 = ROOT / "results/public_v70"
ION = ROOT / "results/astra_sysC/public"
LONG = ROOT / "results/public_val_s2_a_20261219"
TERM = "conserved_drift_per_bead_ns"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timed(system, version):
    if system == "C":
        rec = read(ION / f"c03p10j16-{version}-paired.json")
        arms = [rec["arms"][role] for role in ("stock", "candidate")]
        rates = [r["median_ns_day"] for r in arms]
        sets = [r["runs"] for r in arms]
    else:
        rec = read(V70 / f"timing_{system}_{version}.json")
        rates = [rec["stock"], rec["native"]]
        sets = rec["trials"]
    check(rec["version"] == version and rec["tpr_sha256"], "timing reference")
    gpu = "NVIDIA GeForce RTX 4070 Ti SUPER" if system == "C" else "GPU-REDACTED-RTX4070TIS"
    check(rec["gpu"] == gpu, "unexpected timing GPU")
    for expected, trials in zip(rates, sets, strict=True):
        check(
            len(trials) == 3 and median(t["ns_day"] for t in trials) == expected,
            "median of three timings",
        )
    q = rates[1] / rates[0]
    check(isclose(q, rec["paired_ratio"], rel_tol=1e-8), "ratio of medians")
    return rates[0] / 1000, rates[1] / 1000, q


def timings():
    result = []
    for s, name in zip("ABC", ("V70 P8", "V70 P10", "C03 P10")):
        a, b, q = timed(s, "v2026.4")
        result.append((s, name, "4070 Ti SUPER", a, b, q, "ratio of medians"))
    pairs, _ = bilayer()
    a, b, q = [median(p[i] for p in pairs) for i in range(3)]
    result.append(("A", "V72D-slim P9", "4080 SUPER", a, b, q, "median of paired ratios"))
    save(
        "paired-timing.csv",
        [
            dict(
                system=s,
                candidate=name,
                gpu=gpu,
                stock="v2026.4",
                arms_n=3,
                stock_us_day=a,
                candidate_us_day=b,
                ratio=q,
                estimator=method,
                stock_us_step=1728 / a,
                candidate_us_step=1728 / b,
            )
            for s, name, gpu, a, b, q, method in result
        ],
    )
    return result


def long_rates():
    """Single-run physics observations, including all split process segments."""
    report = read(LONG / "throughput.json")
    integrity = read(LONG / "integrity.json")["runs"]
    rows = []
    for system, patch in (("A", "p4"), ("A", "p8"), ("B", "p10")):
        stocks = "stock_tuned@v2026.4"
        key = "v713_" + patch
        rates = []
        for arm in (stocks, key):
            run = f"P1us-{system}-{arm}-s200101"
            r = report["runs"][run]
            meta = integrity[run]
            check(
                meta["ok_true"]
                and meta["gpu"]["name"].endswith("4070 Ti SUPER")
                and r["arm"] == arm
                and isclose(sum(r["segments_wall_s"]), r["wall_s"])
                and isclose(86400000 / r["wall_s"], r["ns_day_wall"]),
                "S2 full run",
            )
            rates.append(r["ns_day_wall"] / 1000)
        q = report["ratios"][f"{system}: {key} / {stocks}"]["ns_day_wall"]
        check(isclose(rates[1] / rates[0], q), "S2 rate ratio")
        rows.append(
            (system, "V71.3 " + patch.upper(), "4070 Ti SUPER", *rates, q, "one run per arm")
        )
    return rows


def micelles():
    """Keep original scopes, sign, units, estimators and limits. Missing fields stay empty."""
    rows = []

    def item(system, patch, release, duration, pair, term, estimate, a, b, ok, limit=None, ci=None):
        check(isinstance(ok, bool), "missing original decision")
        if ci:
            check((ci[0] > -limit and ci[1] < limit) == ok, "temperature interval")
        elif limit is not None:
            check((abs(b - a) <= limit) == ok, "drift or temperature threshold")
        rows.append(
            dict(
                system=system,
                patch=patch,
                stock=release,
                ns=duration,
                pair=pair,
                term=term,
                estimator=estimate,
                reference=a,
                candidate=b,
                signed_delta=b - a,
                limit=limit,
                ci90_lo=ci[0] if ci else None,
                ci90_hi=ci[1] if ci else None,
                pass_reported=ok,
            )
        )

    b = read(V70 / "paired_physics_B.json")
    check(
        len(b["original"]) == 3
        and len({r["tpr_sha256"] for r in b["original"]}) == 1
        and all(v["release"] == "main" for v in b["original"]),
        "B cohort",
    )
    for i in range(3):
        for term, tag in (("Temperature", "mean"), (TERM, "increment")):
            x = b["terms"][term]
            check(isclose(x["delta"][i], x["native"][i] - x["stock"][i]), "V70 B sign")
            item(
                "B",
                "V70",
                "main",
                20,
                i + 1,
                term,
                tag,
                x["stock"][i],
                x["native"][i],
                x["individual_ok"][i],
            )
    r = read(LONG / "score_long_B_PRELIMINARY_no_stock_static.json")
    z = r["comparisons"]["v713_p10"]
    check(
        len(z["gated"]) == 15
        and all(z["categories"][k] == "PASS" for k in z["gated"])
        and list(z["screened"].values()).count("INCONCLUSIVE") == 6,
        "B preliminary scope",
    )
    for key, term, tag in (("T", "Temperature", "mean"), ("ECON", TERM, "slope")):
        x = z["primary"][key]
        check(isclose(x["cand"] - x["ref"], x["d"]), "B signed change")
        if key == "ECON":
            check(isclose(max(3 * x["se"], 0.5 * abs(x["ref"])), x["limit"]), "B n=1 rule")
        item(
            "B",
            "V71.3 P10",
            "v2026.4 tuned",
            1000,
            1,
            term,
            tag,
            x["ref"],
            x["cand"],
            x["verdict"] == "PASS",
            x.get("limit", x.get("margin")),
            x.get("ci90"),
        )
    cohort = read(ION / "c03p10j16-50ns-through-3.json")
    check(cohort["arm_count"] == 8 and cohort["seed"] == 810456, "charged cohort")
    for code, role, pair in (
        ("tuned_to_candidate", "tuned", 1),
        ("tuned2_to_candidate2", "tuned", 2),
        ("tuned3_to_candidate3", "tuned", 3),
        ("outer_to_candidate", "static", 1),
        ("fixed_to_candidate", "dynamic", 1),
    ):
        match = cohort["comparisons"][code]
        r = match["thermo"]
        check(
            r["duration_ns"] == 50 and match["structure"]["ok"] and r["ok"] == (role != "dynamic"),
            "C cohort verdict",
        )
        for term, tag in (("Temperature", "mean"), (TERM, "increment")):
            x = r["means"][term]
            check(isclose(x["abs_delta"], abs(x["stock"] - x["candidate"])), "C delta")
            # Replay the increment/temperature rule in src/verify_equiv.py.
            scale = abs(r["conserved_drift_kj_mol_ns_bead"]["stock"])
            floor, cap = (
                (max(0.005, 0.1 * scale), max(0.1, 0.25 * scale)) if term == TERM else (0.15, 0.5)
            )
            three_se = 3 * hypot(x["stock_se"], x["candidate_se"])
            check(isclose(x["limit"], min(cap, max(floor, three_se))), "C comparison bound")
            item(
                "C",
                "C03",
                "main " + role,
                50,
                pair,
                term,
                tag,
                x["stock"],
                x["candidate"],
                x["ok"],
                x["limit"],
            )
        y = r["conserved_drift_kj_mol_ns_bead"]
        rows[-1].update(reference_fit=y["stock"], candidate_fit=y["candidate"])
    for row in rows:
        row.setdefault("reference_fit", None)
        row.setdefault("candidate_fit", None)
    save("micelle-criteria.csv", rows)
    return rows


# Exact names and exclusive membership. No GPU kernel is assigned to two groups.
GROUPS = {
    "Order and pack": "DeviceScanKernel DeviceScanInitKernel nbnxnKernelBucketSciSort "
    "nbnxmKernelBucketSciSort DeviceRadixSortOnesweepKernel "
    "DeviceRadixSortHistogramKernel DeviceRadixSortExclusiveSumKernel "
    "gather makeKeys putInBox remapKernel unpackU32ToXKernel packU32GhostKernel "
    "nbnxn_gpu_x_to_nbat_x_kernel nbnxm_gpu_x_to_nbat_x_kernel",
    "Outer search": "findFour uniformStrips",
    "Inner prune": "nbnxn_kernel_prune_cuda nbnxm_kernel_prune_cuda shortPruneKernel splitInner",
    "Nonbonded": "nbnxn_kernel_ElecRF_VdwLJ_F_cuda nbnxn_kernel_ElecRF_VdwLJ_VF_cuda "
    "nbnxm_kernel_ElecRF_VdwLJ_F_cuda nbnxm_kernel_ElecRF_VdwLJ_VF_cuda lj ljI16Kernel",
    "Bonded": "bondedKernel bonded_kernel_gpu",
    "Virtual sites": "constructVs3OutKernel spreadVs3OutKernel",
    "Update": "leapFrogKernel constrainedUpdateTriKernel fusedLeapFrogZeroFAndCoupleFloat4Kernel",
    "Reduction": "reduceKernel fusedReduceAndCoupleFloat4Kernel",
    "Box and COM": "scaleCoordinatesKernel postCoupleScaleAndStopCmFloat4Kernel",
    "RNG and epoch": "advanceEpochAndPrefetchRngKernel",
    "Output and setup": "snapshot collectStatus setupSpans dummy_kernel",
}


def neutral():
    lookup = {k: g for g, words in GROUPS.items() for k in words.split()}
    check(len(lookup) == sum(len(s.split()) for s in GROUPS.values()), "double kernel assignment")
    sums = {(s, arm): {} for s in "AB" for arm in ("Stock", "V70")}
    rows, seen = [], set()
    with (V70 / "profile_kernels.tsv").open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            s, name = r["system"], r["kernel"]
            arm = {"stock-port": "Stock", "a48paired": "V70", "native48": "V70"}[r["label"]]
            check(r["stock_version"] == {"A": "v2026.4", "B": "main"}[s], "neutral stock version")
            key = s, arm, name
            check(key not in seen and name in lookup, "missing or duplicated kernel")
            seen.add(key)
            g = lookup[name]
            cost = int(r["total_ns"]) / 2001 / 1000
            check(abs(cost - float(r["us_per_step"])) <= 0.00000051, "profile divisor")
            row = sums[s, arm]
            row[g] = row.get(g, 0) + cost
            rows.append(
                dict(
                    system=s,
                    stock=r["stock_version"],
                    arm=arm,
                    stage=g,
                    kernel=name,
                    calls=r["calls"],
                    total_ns=r["total_ns"],
                    evaluations=2001,
                    us_per_step=f"{cost:.9f}",
                )
            )
    check(len(rows) == 64, "neutral kernel inventory")
    for key, value in zip(sums, (20.687, 19.831, 63.731, 35.118), strict=True):
        check(abs(sum(sums[key].values()) - value) < 0.001, "neutral kernel coverage")
    save("neutral-kernels.csv", rows)
    return sums


def ionic():
    a = read(ION / "stock.json")["all_releases"]["main"]["profile"]
    b = read(ION / "c03p10j16-gates.json")
    plan = b["native"]["plan"]
    check(
        (plan["m"], plan["kvalid"], plan["splitj"], plan["rsplit"]) == ("1156", "1300", "16", "4"),
        "C03 specialization",
    )
    out = []
    for role, trace in zip(("Stock main", "C03"), (a, b["profile"])):
        groups = trace["groups"]
        first, count = (14000, 6) if role == "Stock main" else (1000, 8)
        check(trace["starts_at"] == first and len(groups) == count, "ionic trace coverage")
        check(
            trace["steps"] == 1000
            and isclose(
                sum(g["us_step"] for g in groups.values()), trace["kernel_sum_us"], abs_tol=2e-6
            )
            and isclose(trace["gpu_interval_us"], trace["kernel_busy_us"] + trace["no_kernel_us"])
            and isclose(trace["kernel_busy_us"], trace["kernel_sum_us"] - trace["overlapped_us"]),
            "ionic accounting",
        )
        for k, g in groups.items():
            out.append(
                dict(
                    arm=role,
                    kind="group",
                    step_start=trace["starts_at"],
                    intervals=1000,
                    component=k,
                    calls=g["calls"],
                    us_per_step=g["us_step"],
                )
            )
        for k in (
            "kernel_sum_us",
            "overlapped_us",
            "kernel_busy_us",
            "no_kernel_us",
            "gpu_interval_us",
        ):
            out.append(
                dict(
                    arm=role,
                    kind="trace",
                    step_start=trace["starts_at"],
                    intervals=1000,
                    component=k,
                    calls=None,
                    us_per_step=trace[k],
                )
            )
    save("ionic-profile.csv", out)
    return a, b["profile"]


if __name__ == "__main__":
    timings()
    micelles()
    neutral()
    ionic()
