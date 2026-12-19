"""Four-host survey. All 108 original measurements, grouped into 18 host/workload cells."""
from editorial import (
    Canvas,
    records,
    check,
    AXIS,
    BODY,
    SMALL,
    LABEL,
    MUTED,
    INK,
    MIST,
    TERRA,
    RUST,
    NAVY,
)
from evidence import GPU, ORDER
from comparisons import read

WORKLOADS = {"A": "Bilayer", "B": "Neutral", "W32768": "Water", "M": "DMSO", "Y": "Branched"}


def inputs(path):
    items = records("rates.csv")
    rows = {(r["host"], r["system"]): r for r in items}
    check(
        len(items) == len(rows) == 18
        and set(rows) == {(h, s) for h in GPU for s in ORDER} - {("G1", "M"), ("K1", "M")},
        "four-host coverage",
    )
    for (h, s), r in rows.items():
        a, b, d = [float(r[k + "_us_day"]) for k in ("min", "median", "max")]
        check(
            0 < a <= b <= d <= 150
            and r["device"] == GPU[h]
            and int(r["n"]) == 6
            and r["arm"] == ("P4" if s == "A" else "P10"),
            "invalid rate cell",
        )
    return rows, read(path, "rates", rows)


def bar(c, x, y, w, r, best):
    """Actual linear extent plus min–max whisker. Small ranges can be subpixel."""
    lo, v, hi = (float(r[k + "_us_day"]) for k in ("min", "median", "max"))
    k = w / 150
    c.rect(x, y - 6, k * v, 12, TERRA if best else MIST)
    c.line(x + k * lo, y, x + k * hi, y, INK)
    c.line(x + k * lo, y - 3, x + k * lo, y + 3, INK)
    c.line(x + k * hi, y - 3, x + k * hi, y + 3, INK)


def axis(c, x, y, w):
    c.line(x, y, x + w, y)
    for tick in range(0, 151, 50):
        xx = x + tick * w / 150
        c.line(xx, y, xx, y - 4)
        c.text(xx, y - 9, tick, SMALL, MUTED, "middle")


def draw(args, narrow, prepared=None):
    rows, pairs = prepared if prepared else inputs(args.rates_stock)
    c = Canvas(
        args,
        1030 if narrow else 762,
        "Single-GPU V71.3 throughput varies by host and workload",
        "Median simulated microseconds per day from six timed intervals per cell. "
        "Both unscheduled DMSO cells are empty. Hardware and inputs vary.",
        narrow,
    )
    if narrow:
        c.head(15, 29, None, "Throughput varies by workload")
        c.text(15, 55, "V71.3  ·  108 timings on four hosts", AXIS, MUTED)
        c.text(15, 78, "Six trials per median. Values in µs/day.", BODY, MUTED)
        c.rect(15, 94, 20, 11, TERRA)
        c.text(44, 105, "Highest median in each group", BODY)
        x, w = (115, 101) if pairs else (122, 151)
        c.text(15, 139, "GPU", BODY, MUTED)
        axis(c, x, 145, w)
        c.text(277 if pairs else 345, 139, "Median", SMALL, MUTED, "end")
        if pairs:
            c.text(345, 139, "P / S", SMALL, NAVY, "end")
        top, spacing, step = 177, 151, 26
    else:
        c.head(
            19,
            31,
            "a" if pairs else None,
            "The fastest host depends on the workload" if not pairs else "V71.3 throughput",
        )
        if pairs:
            c.head(624, 31, "b", "Patch / stock")
        else:
            c.rect(543, 20, 23, 11, TERRA)
            c.text(576, 31, "Highest median per group", BODY)
        c.text(19, 58, "V71.3  ·  108 intervals  ·  Six per median  ·  Rates in µs/day", AXIS, MUTED)
        x, w = (230, 186) if pairs else (247, 299)
        c.text(19, 96, "Workload", BODY, MUTED)
        c.text(135, 96, "GPU", BODY, MUTED)
        axis(c, x, 103, w)
        c.text(488 if pairs else 623, 96, "Median", BODY, MUTED, "end")
        c.text(615 if pairs else 780, 96, "Min – max", BODY, MUTED, "end")
        if pairs:
            c.rule(630, 58, 630, 685)
            c.text(697, 96, "Stock", BODY, NAVY, "end")
            c.text(780, 96, "P / S", BODY, NAVY, "end")
        top, spacing, step = 127, 113, 24
    for i, s in enumerate(ORDER):
        y = top + spacing * i
        group = [float(r["median_us_day"]) for (h, ss), r in rows.items() if ss == s]
        code = s if s != "W32768" else "W"
        arm = next(r["arm"] for (h, ss), r in rows.items() if ss == s)
        if i:
            c.rule(
                15 if narrow else 19, y - (23 if narrow else 15), c.w - 18, y - (23 if narrow else 15)
            )
        if narrow:
            c.text(15, y, code + "  ·  " + WORKLOADS[s], LABEL)
            c.text(345, y, arm, BODY, MUTED, "end")
            y += 28
        else:
            c.text(19, y + 22, code + "  " + WORKLOADS[s], AXIS)
            c.text(19, y + 46, arm, BODY, MUTED)
        for j, (h, dev) in enumerate(GPU.items()):
            key = (h, s)
            yy = y + j * step
            c.text(15 if narrow else 135, yy + 5, dev, BODY)
            if key not in rows:
                c.text(x, yy + 5, "Unscheduled", BODY, MUTED)
                if pairs:
                    c.text(345 if narrow else 780, yy + 5, "—", BODY, MUTED, "end")
                continue
            r = rows[key]
            v = float(r["median_us_day"])
            best = v == max(group)
            bar(c, x, yy, w, r, best)
            xval = (277 if pairs else 345) if narrow else (488 if pairs else 623)
            c.text(xval, yy + 5, f"{v:.2f}", AXIS, RUST if best else INK, "end")
            if not narrow:
                a, b = (float(r[k + "_us_day"]) for k in ("min", "max"))
                c.text(615 if pairs else 780, yy + 5, f"{a:.2f} – {b:.2f}", BODY, MUTED, "end")
            if pairs:
                if not narrow:
                    c.text(697, yy + 5, f"{pairs[key].stock:.2f}", BODY, NAVY, "end")
                c.text(345 if narrow else 780, yy + 5, f"{pairs[key].ratio:.2f}×", BODY, NAVY, "end")
    if narrow:
        c.rule(15, 913, 345, 913)
        c.text(15, 940, "* Reported as H100 NVL. Plan lists SXM.", BODY, MUTED)
        c.text(15, 962, "Host configurations and inputs vary.", BODY, MUTED)
        c.text(
            15,
            990,
            "P / S uses separate stock controls." if pairs else "Whiskers span the minimum to maximum.",
            BODY,
            NAVY if pairs else MUTED,
        )
        c.text(
            15,
            1012,
            "See the audit for the comparison scope."
            if pairs
            else "The narrowest ranges overlap the marks.",
            BODY,
            MUTED,
        )
    else:
        c.rule(19, 685, 781, 685)
        c.text(
            19,
            711,
            "* H100 NVL in the execution report, SXM in the plan. Host configurations and inputs vary.",
            BODY,
            MUTED,
        )
        c.text(
            19,
            737,
            (
                "P / S uses separate stock controls. See the audit for comparison scope."
                if pairs
                else "Whiskers show the six-trial range. The narrowest ranges fit inside the bar outlines."
            ),
            BODY,
            MUTED,
        )
    c.export("throughput")
