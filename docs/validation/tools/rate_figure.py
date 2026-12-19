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
    PEACH,
    WHITE,
    EDGE,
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
    return rows, read(path, rows)


def bar(c, x, y, w, q, record, other):
    """Short upper bar for stock, lower bar for the patch. One scale in both designs."""
    k = w / 150
    c.rect(x, y - 10, q.stock * k, 7, WHITE if other else MIST, NAVY)
    v = float(record["median_us_day"]) if record else q.patch
    c.rect(x, y, k * v, 12 if record else 9, TERRA if record else PEACH)
    if record:
        lo, hi = (float(record[k + "_us_day"]) for k in ("min", "max"))
        c.line(x + k * lo, y + 6, x + k * hi, y + 6, INK)
        for z in (lo, hi):
            c.line(x + k * z, y + 3, x + k * z, y + 9, INK)


def position(m):
    return (117, 224) if m else (131, 333)


def host_note(key):
    if key == ("R1", "Y"):
        return "Same · 5"
    if key == ("K1", "M"):
        return "Same · extra"
    if key == ("G1", "M"):
        return "Other · extra"
    if key == ("H1", "A"):
        return "Other · CPU"
    return "Same · 6" if key[0] in ("K1", "R1") else "Other"


def draw(args, narrow, prepared=None):
    rows, pairs = prepared if prepared else inputs(args.rates_stock)
    m = narrow
    c = Canvas(
        args,
        1572 if m else 1026,
        "Four GPU models, two comparison designs",
        "Stock GROMACS 2026.4 and V71.3. Filled blue bars use the same machine. "
        "Outline bars use another board of the same model. Two DMSO trials are supplemental.",
        m,
    )
    x, e = (15, 345) if m else (19, 781)
    l, r = position(m)
    c.head(x, 30, None, "Four GPUs, two designs" if m else "How fast was each workload on each GPU?")
    if not m:
        c.text(e, 29, "Simulated µs/day", LABEL, MUTED, "end")
    c.rect(x, 48, 17, 9, MIST, NAVY)
    c.text(x + 25, 58, "Stock 2026.4" if m else "Stock 2026.4 on the same host", BODY, NAVY)
    off = 146 if m else 289
    c.rect(off, 48, 17, 9, WHITE, NAVY)
    c.text(off + 25, 58, "Other host" if m else "Stock on another host", BODY, NAVY)
    off = 250 if m else 520
    c.rect(off, 48, 17, 9, TERRA)
    c.text(off + 25, 58, "V71.3" if m else "V71.3 RF with trial range", BODY, RUST)
    axis = 121 if m else 101
    if m:
        c.text(x, 84, "Rates in µs/day  ·  Stock / patch", BODY, MUTED)
    c.line(l, axis, r, axis, EDGE)
    for v in range(0, 151, 50):
        u = l + (r - l) * v / 150
        c.line(u, axis, u, axis - 5)
        c.text(u, axis - 10, v, SMALL, MUTED, "middle")
    c.text(x, axis - 6, "GPU", BODY, MUTED)
    if m:
        c.text(e, axis - 6, "Rates", BODY, MUTED, "end")
    else:
        for u, txt, col in (
            (397, "Stock", NAVY),
            (465, "Patch", RUST),
            (542, "Ratio", INK),
            (670, "Patch range", MUTED),
            (781, "Stock host", MUTED),
        ):
            c.text(u, axis - 6, txt, BODY, col, "end")
    for j, s in enumerate(ORDER):
        top = (150 if m else 130) + j * (247 if m else 157)
        if j:
            c.rule(x, top - 20, e, top - 20)
        code = "W" if s == "W32768" else s
        c.text(x, top, code + "  ·  " + WORKLOADS[s], LABEL)
        c.text(e, top, "P4" if s == "A" else "P10", BODY, MUTED, "end")
        for i, (h, device) in enumerate(GPU.items()):
            key = h, s
            q = pairs[key]
            row = rows.get(key)
            other = h in ("G1", "H1")
            y = top + 28 + (51 if m else 29) * i
            c.text(x, y + 5, device, BODY)
            bar(c, l, y, r - l, q, row, other)
            p = float(row["median_us_day"]) if row else q.patch
            ratio = f"{q.ratio:.3f}×" if q.low is not None else f"{q.ratio:.2f}×"
            if m:
                c.text(e, y + 5, f"{q.stock:.2f} / {p:.2f}", BODY, INK, "end")
                c.text(x, y + 26, host_note(key), SMALL, NAVY if not other else MUTED)
                if row:
                    c.text(
                        l,
                        y + 26,
                        f'{float(row["min_us_day"]):.2f} – {float(row["max_us_day"]):.2f}',
                        SMALL,
                        MUTED,
                    )
                else:
                    c.text(l, y + 26, "Unscheduled", SMALL, MUTED)
                c.text(e, y + 26, ratio, AXIS, RUST if q.matched else MUTED, "end")
            else:
                c.text(397, y + 5, f"{q.stock:.2f}", BODY, NAVY, "end")
                c.text(465, y + 5, f"{p:.2f}", AXIS, RUST, "end")
                c.text(542, y + 5, ratio, AXIS, INK if q.matched else MUTED, "end")
                limits = (
                    f'{float(row["min_us_day"]):.2f} – {float(row["max_us_day"]):.2f}'
                    if row
                    else "Unscheduled"
                )
                c.text(670, y + 5, limits, BODY, MUTED, "end")
                c.text(e, y + 5, host_note(key), BODY, NAVY if not other else MUTED, "end")
    foot = 1365 if m else 893
    c.rule(x, foot, e, foot)
    notes = (
        (
            "Same · 6 means six paired blocks.",
            "Y on the 4090 has five. Other boards",
            "give descriptive ratios. Both extra",
            "DMSO rows compare one 100 ns patch",
            "run with 10 ns of stock.",
            "* H100 NVL ran in place of planned SXM.",
            "A uses CPU updates on a faster stock",
            "host. Its 3.68× ratio is a lower bound.",
        )
        if m
        else (
            "Same · 6 means six matched blocks. Y on the 4090 has five. Other hosts give descriptive ratios.",
            "Patch ranges span six trials. Unscheduled DMSO cells use extra 100 ns runs versus 10 ns stock.",
            "* The execution report identifies H100 NVL. The plan names SXM. The CPUs also differ.",
            "H100 bilayer stock used a faster CPU for updates. Treat 3.68× as a lower bound.",
        )
    )
    for j, t in enumerate(notes):
        c.text(
            x,
            foot + 26 + j * (23 if m else 27),
            t,
            BODY,
            RUST if j >= len(notes) - (2 if m else 1) else MUTED,
        )
    c.export("throughput")
