"""Twenty completed surfactant runs and four earlier row overflows."""
import json
from editorial import (
    Canvas,
    check,
    records,
    signed,
    AXIS,
    BODY,
    SMALL,
    LABEL,
    MUTED,
    RUST,
    NAVY,
    MIST,
    GOLD,
    PEACH,
    SAGE,
    TERRA,
    INK,
)
from evidence import ROOT
from stock_screen import read
from statistics import median, geometric_mean


def inputs(path):
    report = json.loads((ROOT / "results/public_val_s5_20261219/summary.json").read_text())
    a, b = report["v713_archive"], report["v714_root"]
    check(
        len(a["runs"]) == 4
        and len(a["failures"]) == 4
        and len(b["runs"]) == 16
        and not b["failed_entries"]
        and len(b["landed_complete"]) == 16,
        "stress test inventory",
    )
    check(
        all(
            "row_overflow" in f["reasons"] and f["list_flags"] == [4] and f["fatal_block_tail_intact"]
            for f in a["failures"].values()
        ),
        "overflow status",
    )
    check(
        all("NVIDIA GeForce RTX 4090" in json.dumps(r) for r in a["runs"] + b["runs"]),
        "stress test device",
    )
    data = records("screen.csv")
    rows = {r["surf"]: r for r in data}
    check(
        len(data) == len(rows) == 20
        and sum(int(r["ns"]) for r in data) == 12350
        and sum(r["build"] == "V71.3" for r in data) == 4,
        "stress test coverage",
    )
    earlier = {s.split("_")[1] for s in a["failures"]}
    check(
        earlier == {s for s, r in rows.items() if r["prior_overflow"] != "none"}
        and sum(r["prior_overflow"] == "matched" for r in data) == 3
        and rows["SURF2138"]["prior_overflow"] == "smoke",
        "prior attempts",
    )
    check(data == sorted(data, key=lambda r: float(r["ols_per_bead"])), "expected drift order")
    return rows, read(path, rows)


def summary(c, controls):
    if c.mobile:
        c.head(15, 30, "a", "Four systems hit the row limit")
        c.text(15, 55, "RTX 4090  ·  12.35 µs in completed runs", BODY, MUTED)
        c.text(15, 87, "V71.3", AXIS)
        c.text(123, 87, "144 slots per row", BODY, MUTED)
        x = c.badge(15, 117, "4 finished", SAGE, "pass")
        c.badge(x + 10, 117, "4 RowOverflow aborts", PEACH, "fail")
        c.text(15, 157, "V71.4 O1", AXIS)
        c.text(123, 157, "192 slots per row", BODY, MUTED)
        c.badge(15, 187, "16/16 finished", SAGE, "pass")
        c.rule(15, 213, 345, 213)
        if controls:
            return
        c.head(15, 246, "b", "Drift in the 20 completed runs")
        c.text(15, 271, "Conserved slope in kJ/(mol · bead · ns)", BODY, MUTED)
    else:
        c.head(19, 31, "a", "Four systems hit the original neighbor limit")
        c.text(781, 31, "RTX 4090  ·  12.35 µs completed", AXIS, MUTED, "end")
        for i, (build, cap, count) in enumerate((("V71.3", 144, "4"), ("V71.4 O1", 192, "16/16"))):
            y = 68 + 33 * i
            c.text(19, y, build, LABEL)
            c.text(141, y, f"{cap} slots per row", AXIS, MUTED)
            c.badge(305, y - 1, count + " finished", SAGE, "pass")
            if not i:
                c.badge(464, y - 1, "4 RowOverflow aborts", PEACH, "fail")
            else:
                c.text(464, y, "Includes all four previous failures", BODY)
        c.rule(19, 125, 780, 125)
        if controls:
            return
        c.head(19, 155, "b", "Drift in the 20 completed runs")
        c.text(779, 155, "Conserved slope in kJ/(mol · bead · ns)", AXIS, MUTED, "end")


def explanation(c):
    if c.mobile:
        c.head(15, 246, "b", "Drift and logged throughput")
        c.text(15, 271, "cross-host RTX 4090 ratio (descriptive)", BODY)
        c.text(15, 293, "P / S uses different boards and durations.", BODY)
        c.text(15, 319, "P = full patched run, 350–750 ns", BODY, RUST)
        c.text(15, 340, "S = stock 2026.4, 9.8 ns after reset", BODY, NAVY)
        c.text(15, 366, "Rates in µs/day. Stock checks start at 2 ns.", BODY, MUTED)
        c.text(15, 387, "Conserved slope in kJ/(mol · bead · ns)", BODY, MUTED)
    else:
        c.head(19, 155, "b", "Drift and cross-host RTX 4090 ratio (descriptive)")
        c.text(781, 155, "Rates in µs/day", BODY, MUTED, "end")
        c.text(19, 181, "P = full patched run, 350–750 ns", BODY, RUST)
        c.text(340, 181, "S = GROMACS 2026.4, 9.8 ns timed on a separate board", BODY, NAVY)
        c.text(
            19,
            204,
            "Conserved slope in kJ/(mol · bead · ns). End gives the last frame of the stock check starting at 2 ns.",
            BODY,
            MUTED,
        )


def group(c, top, build, rows, pairs):
    m = c.mobile
    data = [(s, r) for s, r in rows.items() if r["build"] == build]
    first = build == "V71.3"
    name = ("V71.3" if first else "V71.4 O1") + " P10"
    x = 15 if m else 19
    c.rule(x, top - 23, c.w - x, top - 23)
    c.text(x, top, f"{name}  ·  n = {len(data)}", LABEL)
    if pairs:
        numbers = [pairs[s].ratio for s, _ in data]
        stats = f"Median {median(numbers):.2f}×  ·  Geometric mean {geometric_mean(numbers):.2f}×"
        if m:
            c.text(345, top, f"{min(numbers):.2f}–{max(numbers):.2f}×", AXIS, NAVY, "end")
            c.text(15, top + 22, stats, BODY, MUTED)
        else:
            c.text(781, top, f"{min(numbers):.2f}–{max(numbers):.2f}×  ·  " + stats, BODY, NAVY, "end")
    if m:
        lo, hi, edge = 115, 248, 345
        dy = 74 if pairs else 51
    else:
        lo, hi, edge = (195, 312, 396) if pairs else (225, 512, 618)
        dy = 29

    def mark(v):
        check(0.06 <= v <= 0.11, "drift outside axis")
        return lo + (hi - lo) * (v - 0.06) / 0.05

    header = top + (47 if m and pairs else 27)
    c.text(x, header, "System", SMALL, MUTED)
    c.text(edge, header, "Slope", SMALL, MUTED, "end")
    if not m:
        c.text(109, header, "Prior abort", SMALL, MUTED)
        headers = (
            [
                (452, "ns (P)"),
                (512, "P"),
                (568, "S"),
                (630, "P / S"),
                (699, "End (ns)"),
                (780, "Stock test"),
            ]
            if pairs
            else [(690, "ns"), (781, "µs/day")]
        )
        for end, label in headers:
            c.text(end, header, label, SMALL, MUTED, "end")
    for v in (0.06, 0.08, 0.10):
        c.text(mark(v), header, f"{v:.2f}", SMALL, MUTED, "middle")
    for i, (s, r) in enumerate(data):
        y = header + 25 + dy * i
        if i and (m or i % 4 == 0):
            c.rule(x, y - 16, c.w - x, y - 16)
        marker = {"none": "", "matched": "Matched", "smoke": "Smoke"}[r["prior_overflow"]]
        drift = float(r["ols_per_bead"])
        rate = float(r["log_ns_day"]) / 1000
        c.text(x, y + 5, s, BODY)
        c.rule(lo, y, hi, y)
        for v in (0.06, 0.08, 0.10):
            c.rule(mark(v), y - 4, mark(v), y + 4)
        xx = mark(drift)
        if first:
            c.rect(xx - 4.5, y - 4.5, 9, 9, MIST)
        else:
            c.dot(xx, y, 5, TERRA if marker else GOLD)
        c.text(edge, y + 5, signed(drift), BODY, RUST if marker else INK, "end")
        if not m and marker:
            c.text(111, y + 5, marker, SMALL, RUST)
        if not pairs:
            if m:
                label = f'{r["ns"]} ns  ·  {rate:.2f} µs/day'
                c.text(x, y + 26, label, SMALL, MUTED)
                if marker:
                    c.text(345, y + 26, marker, SMALL, RUST, "end")
            else:
                c.text(690, y + 5, r["ns"], BODY, align="end")
                c.text(781, y + 5, f"{rate:.2f}", BODY, align="end")
            continue
        p = pairs[s]
        if m:
            c.text(x, y + 26, f'{r["ns"]} ns  ·  P {rate:.2f}  /  S {p.stock:.2f}', BODY)
            c.text(345, y + 26, f"{p.ratio:.2f}×", LABEL, NAVY, "end")
            c.text(15, y + 48, f"Stock at {p.end} ns", SMALL, MUTED)
            if marker:
                c.text(345, y + 48, marker + " abort", SMALL, RUST, "end")
        else:
            c.text(452, y + 5, r["ns"], BODY, align="end")
            c.text(512, y + 5, f"{rate:.2f}", BODY, RUST, "end")
            c.text(568, y + 5, f"{p.stock:.2f}", BODY, NAVY, "end")
            c.text(630, y + 5, f"{p.ratio:.2f}×", AXIS, align="end")
            c.text(699, y + 5, p.end, BODY, MUTED, "end")
        if p.stable:
            c.badge(127 if m else 722, y + (47 if m else 4), "Met", SAGE, "pass")
        else:
            c.badge(127 if m else 722, y + (47 if m else 4), "Not met" if m else "Miss", PEACH, "fail")


def notes(c, y, pairs):
    x = 15 if c.mobile else 19
    c.rule(x, y - 30, c.w - x, y - 30)
    if pairs:
        c.head(
            x,
            y,
            "c",
            "Nine stock tests missed the limit"
            if c.mobile
            else "Nine stock controls missed the stabilization threshold at 20 ns",
        )
        if c.mobile:
            lines = [
                "11/20 met the stock rule. The other nine",
                "missed only bond or angle energy limits.",
                "All 846 decisions reproduced. The value",
                "audit returned BLOCK. See R-1, R-2, N-1.",
            ]
        else:
            lines = [
                "11/20 met the stock rule. Only bond or angle energy missed the half-window limits in the other nine.",
                "All 846 decisions reproduced. The value audit returned BLOCK. See R-1, R-2 and N-1 below.",
            ]
        for j, label in enumerate(lines):
            c.text(x, y + 26 + 22 * j, label, BODY, RUST if "BLOCK" in label else INK)
        y += len(lines) * 22 + 14
    if c.mobile:
        c.text(x, y + 18, "Matched means the production inputs", BODY, MUTED)
        c.text(x, y + 40, "agree. SURF2138 failed a smoke test.", BODY, MUTED)
        c.text(x, y + 66, "V71.4 O1  ·  step0_bitwise = false", BODY, MUTED)
    else:
        c.text(
            x,
            y + 17,
            "Matched means the production TPR and both MDPs agree. SURF2138 failed a smoke test.",
            BODY,
            MUTED,
        )
        c.text(
            x,
            y + 42,
            "V71.4 O1  ·  step0_bitwise = false. Completion alone cannot establish physical agreement.",
            BODY,
            MUTED,
        )


def draw(args, narrow, prepared=None):
    rows, pairs = prepared if prepared else inputs(args.screen_stock)
    if pairs:
        tops = (435, 828, 2107) if narrow else (249, 442, 987)
        height = 2292 if narrow else 1110
    else:
        tops = (317, 604, 1502) if narrow else (204, 398, 942)
        height = 1592 if narrow else 1005
    c = Canvas(
        args,
        height,
        "Surfactant stress test by build and signed drift",
        "The four earlier overflows include three matched production inputs and one smoke failure. "
        "The workload sets differ by build."
        + (
            " Stock rates are from a separate RTX 4090 board. Nine stock runs missed stabilization."
            if pairs
            else ""
        ),
        narrow,
    )
    summary(c, pairs)
    if pairs:
        explanation(c)
    for y, build in zip(tops, ("V71.3", "V71.4")):
        group(c, y, build, rows, pairs)
    notes(c, tops[2], pairs)
    c.export("screen")
