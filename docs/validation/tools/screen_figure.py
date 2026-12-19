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
from comparisons import read, published_screen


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
            "row_overflow" in f["reasons"]
            and f["list_flags"] == [4]
            and f["fatal_block_tail_intact"]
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
    return rows, published_screen(rows) if path is None else read(path, "screen", rows)


def summary(c):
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
        c.head(19, 155, "b", "Drift in the 20 completed runs")
        c.text(779, 155, "Conserved slope in kJ/(mol · bead · ns)", AXIS, MUTED, "end")


def draw(args, narrow, prepared=None):
    rows, pairs = prepared if prepared else inputs(args.screen_stock)
    c = Canvas(
        args,
        (1660 if pairs else 1456) if narrow else (911 if pairs else 887),
        "Surfactant stress test by conserved-energy drift",
        "Four V71.3 runs exceeded row capacity. All four systems later finished with "
        "V71.4 O1. The two builds have different workload sets.",
        narrow,
    )
    summary(c)
    x0, x1, y0, dy = (
        (119, 254, 317, 61 if pairs else 53) if narrow else (220, 360 if pairs else 449, 207, 28)
    )

    def point(v):
        check(0.06 <= v <= 0.11, "drift outside axis")
        return x0 + (x1 - x0) * (v - 0.06) / 0.05

    for v in (0.06, 0.08, 0.10):
        x = point(v)
        c.text(x, y0 - 16, f"{v:.2f}", SMALL, MUTED, "middle")
        if not narrow:
            c.rule(x, y0 - 9, x, y0 + 19 * dy + 9)
    c.text(15 if narrow else 19, y0 - 16, "System", SMALL, MUTED)
    c.text(345 if narrow else 447 if pairs else 551, y0 - 16, "Slope", SMALL, MUTED, "end")
    if not narrow:
        c.text(118, y0 - 16, "Build", SMALL, MUTED)
        c.text(482 if pairs else 611, y0 - 16, "ns", SMALL, MUTED, "end")
        c.text(548 if pairs else 683, y0 - 16, "Patch" if pairs else "µs/day", SMALL, MUTED, "end")
        c.text(717 if pairs else 778, y0 - 16, "Prior abort", SMALL, MUTED, "end")
        if pairs:
            c.text(618, y0 - 16, "Stock", SMALL, NAVY, "end")
            c.text(780, y0 - 16, "Ratio", SMALL, NAVY, "end")
    for i, (s, r) in enumerate(rows.items()):
        y = y0 + dy * i
        first = r["build"] == "V71.3"
        marker = {"none": "", "matched": "Matched", "smoke": "Smoke"}[r["prior_overflow"]]
        drift = float(r["ols_per_bead"])
        speed = float(r["log_ns_day"]) / 1000
        build = "V71.3" if first else "V71.4 O1"
        c.text(15 if narrow else 19, y + 5, s, BODY)
        if narrow:
            extra = "  ·  " + marker if marker else ""
            c.text(
                15,
                y + 26,
                f'{build}  ·  {r["ns"]} ns  ·  {speed:.2f} µs/day' + extra,
                SMALL,
                RUST if marker else MUTED,
            )
            if pairs:
                c.text(15, y + 44, f"Stock {pairs[s].stock:.2f} µs/day", SMALL, NAVY)
                c.text(345, y + 44, f"{pairs[s].ratio:.2f}×", SMALL, NAVY, "end")
        else:
            c.text(118, y + 5, build, BODY, NAVY if first else INK)
            c.text(482 if pairs else 611, y + 5, r["ns"], BODY, align="end")
            c.text(548 if pairs else 683, y + 5, f"{speed:.2f}", BODY, align="end")
            if marker:
                c.text(717 if pairs else 778, y + 5, marker, SMALL, RUST, "end")
            if pairs:
                c.text(618, y + 5, f"{pairs[s].stock:.2f}", BODY, NAVY, "end")
                c.text(780, y + 5, f"{pairs[s].ratio:.2f}×", BODY, NAVY, "end")
        c.rule(x0, y, x1, y)
        if narrow:
            for v in (0.06, 0.08, 0.10):
                c.rule(point(v), y - 4, point(v), y + 4)
        x = point(drift)
        if first:
            c.rect(x - 4.5, y - 4.5, 9, 9, MIST)
        else:
            c.dot(x, y, 5, TERRA if marker else GOLD)
        c.text(
            345 if narrow else 447 if pairs else 551,
            y + 5,
            signed(drift),
            BODY,
            RUST if marker else INK,
            "end",
        )
        if not narrow and i % 5 == 4 and i != 19:
            c.rule(19, y + 14, 781, y + 14)
    if narrow:
        y = y0 + dy * 20
        c.rule(15, y - 9, 345, y - 9)
        c.text(15, y + 15, "Matched means the production TPR and", BODY, MUTED)
        c.text(15, y + 36, "both MDPs agree. SURF2138 failed a", BODY, MUTED)
        c.text(15, y + 57, "smoke test. System sets differ by build.", BODY, MUTED)
        if pairs:
            c.text(15, y + 80, "Different hosts. Stock ran for 10 ns", BODY, NAVY)
            c.text(15, y + 101, "for timing. Patch rates cover full runs.", BODY, NAVY)
    else:
        c.rule(19, 763, 781, 763)
        c.text(
            19,
            790,
            "Matched means the production TPR and both MDPs agree with the earlier failed run.",
            BODY,
            MUTED,
        )
        c.text(
            19,
            814,
            "SURF2138 failed a smoke test. Its production input identity remains unverified.",
            BODY,
            MUTED,
        )
        c.text(
            19,
            849,
            "The builds ran different systems. Completion alone cannot establish physical agreement.",
            AXIS,
        )
        if pairs:
            c.text(
                19,
                882,
                "Rates in µs/day on different 4090 hosts. Stock covers the first 10 ns. Patch covers the full run.",
                BODY,
                NAVY,
            )
    c.export("screen")
