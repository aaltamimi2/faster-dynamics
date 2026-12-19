"""Recompute same-board intervals and keep other observations out of the paired estimator."""

import csv
from dataclasses import dataclass
import json
from math import exp, isclose, isfinite, log, sqrt
from statistics import mean, median, stdev

from scipy.stats import t

from evidence import ROOT, GPU, ORDER, check, verify_manifest

RELEASE = ROOT / "release"
DEFAULT = RELEASE / "tables/table2_performance.csv"
SURVEY = ROOT / "results/public_4arch_stock_20261219"
PAIRS = "OFFICIAL_SAME_HOST_6BLK"
PARTIAL = "SAME_HOST_5BLK_DEFERRED6"


@dataclass(frozen=True)
class Comparison:
    stock: float
    patch: float
    ratio: float
    low: float | None
    high: float | None
    mode: str
    n: int
    stable: bool

    @property
    def matched(self):
        return self.mode in (PAIRS, PARTIAL)


def keyed(records):
    rows = {}
    for r in records:
        key = r["host"], r["system"]
        check(key not in rows, f"repeated measurement {key}")
        rows[key] = r
    return rows


def interval(group, n):
    """Pair by the original block IDs. Never pool medians or treatment arms."""
    same = ("tpr_hash", "gpu_uuid_hash", "dt_fs", "release")
    check(all(len({r[k] for r in group}) == 1 for k in same), "device or input mismatch")
    check(
        all(r["gpu_uuid_hash"] and r["tpr_hash"] and r["release"] == "2026.4" for r in group),
        "missing identity",
    )
    arms = {}
    for r in group:
        key = (r["arm"] == "S", int(r["block"]))
        check(key not in arms and r["provenance"] == "measured", "duplicate or estimated leg")
        rate = int(r["measured_steps"]) * float(r["dt_fs"]) * 0.0864 / float(r["measured_s"])
        check(
            r["arm"] in {"S", "P4" if r["system"] == "A" else "P10"}
            and int(r["reset_step"]) >= 5000
            and float(r["measured_s"]) >= 30
            and abs(rate - float(r["ns_per_day"])) < 0.001
            and rate > 0,
            "invalid speed leg",
        )
        if key[0]:
            check(
                r["stock_winner_verified"] == "yes" and r["path_actual"] == "stock_gpu",
                "unverified stock",
            )
        arms[key] = float(r["ns_per_day"])
    check(
        set(arms) == {(s, b) for s, count in [(True, n), (False, 6)] for b in range(1, count + 1)},
        "block IDs",
    )
    log_ratios = [log(arms[False, i] / arms[True, i]) for i in range(1, n + 1)]
    center = mean(log_ratios)
    radius = stdev(log_ratios) * float(t.ppf(0.975, n - 1)) / sqrt(n)
    return (exp(center), exp(center - radius), exp(center + radius)), median(
        arms[True, i] for i in range(1, n + 1)
    )


def read(path, rows):
    check(
        path is not None and path.name == DEFAULT.name and path.parent.name == "tables",
        "unreviewed comparison path",
    )
    folder = path.parent.parent
    verify_manifest(folder, "release")
    verify_manifest(SURVEY)
    with path.open() as stream:
        table = keyed(csv.DictReader(stream))
    with (folder / "figures/measured.csv").open() as stream:
        measured = keyed(csv.DictReader(stream))
    with (folder / "ledger.csv").open() as stream:
        legs = [r for r in csv.DictReader(stream) if r["state"] == "VALID" and r["track"] == "speed"]
    panel = json.loads((SURVEY / "stock_vs_patched_4arch_comparison.json").read_text())
    speed = keyed(panel["speed"])
    thermo = keyed(panel["thermo"])
    check(
        len(legs) == 161 and set(table) == set(measured) == set(rows) | {("R2", "A"), ("R2", "B")},
        "release coverage",
    )
    check(set(speed) == set(thermo) == {(h, s) for h in GPU for s in ORDER}, "comparison coverage")
    official = {k for k, r in table.items() if r["gate_status"] == "TIMING ONLY"}
    check(
        official
        == {k for k, r in measured.items() if r["decision"] == "TIMING ONLY"}
        == {("R1", s) for s in ORDER if s != "Y"} | {("K1", s) for s in ORDER if s != "M"},
        "official coverage",
    )
    out = {}
    for key, v in speed.items():
        h, s = key
        gate = thermo[key]
        n = v["n_S"]
        mode = v["mode"]
        stable = gate["stock_gate_passed"]
        check(
            stable == (not gate["stock_gate_failures"])
            and stable == (s == "W32768" or key == ("G1", "M"))
            and 10 <= gate["stock_t_end_ns"] <= 45,
            "stock stabilization",
        )
        for metric, field in (("rho", "drho_pct"), ("Potential", "dPot_pct")):
            delta = 100 * (gate["P_" + metric] - gate["S_" + metric]) / abs(gate["S_" + metric])
            check(abs(delta - gate[field]) < 0.0002, "thermo comparison")
        p = v["P_ns_day_median"]
        stock = v["S_ns_day_median"]
        q = v["gain"]
        lo, hi = v.get("low95"), v.get("high95")
        check(
            all(isfinite(x) and x > 0 for x in (p, stock, q)) and v["stock_winner"],
            "invalid throughput",
        )
        group = [r for r in legs if (r["host"], r["system"]) == key]
        if key in rows:
            check(
                v["n_P"] == 6 and abs(p - 1000 * float(rows[key]["median_us_day"])) < 0.006,
                "patched median",
            )
        else:
            check(
                s == "M" and h in {"G1", "K1"} and v["n_P"] == 0 and n == 1 and not group,
                "supplemental DMSO",
            )
        if key in official or key == ("R1", "Y"):
            check((n, mode) == ((6, PAIRS) if key in official else (5, PARTIAL)), "paired design")
            stats, den = interval(group, n)
            check(
                abs(stock - den) < 0.006
                and all(abs(a - b) < 0.000051 for a, b in zip(stats, (q, lo, hi))),
                "summary vs ladder",
            )
            check(all(r["tpr_hash"] == rows[key]["tpr_sha256"] for r in group), "wrong TPR")
            m = measured[key]
            if key in official:
                a = table[key]
                check(
                    m["completed"] == "12"
                    and m["science"] == a["science"] == "SCREEN"
                    and m["release"] == a["s_version"] == "2026.4"
                    and a["attempts_valid"] == "12 / 12"
                    and a["smax_ns_day"] == "MISSING"
                    and abs(float(a["s_ns_day"]) - stock) < 0.006
                    and abs(float(a["p_ns_day"]) - p) < 0.006,
                    "official timing labels",
                )
                bounds = tuple(float(m[k]) for k in ("gain", "low95", "high95"))
                check(
                    all(isclose(x, y, rel_tol=1e-8) for x, y in zip(stats, bounds)),
                    "paired 95% interval",
                )
                q, lo, hi = bounds
                check(a["paired_gain_95ci"] == f"{q:.3f}x [{lo:.3f}, {hi:.3f}]", "printed interval")
            else:
                check(
                    m["completed"] == "11" and m["decision"] == "INCOMPLETE" and not m["gain"],
                    "R1 Y incomplete",
                )
                q, lo, hi = stats
        else:
            check(lo is None and hi is None and abs(q - p / stock) < 0.00006, "descriptive gain")
            expect = (
                "EXTRA_100ns_ens"
                if h == "K1"
                else ("FALLBACK_HOST_100ns_ens" if key not in rows else "FALLBACK_HOST_6blk_speed")
            )
            check(
                mode == expect
                and n == (6 if key in rows else 1)
                and not any(r["arm"] == "S" for r in group),
                "unpaired design",
            )
            if key == ("H1", "A"):
                check("_ucpu_" in v["stock_winner"], "H1 CPU caveat")
        out[key] = Comparison(stock / 1000, p / 1000, q, lo, hi, mode, n, stable)
    return out
