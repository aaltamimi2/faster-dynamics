"""Figure 5. The speed result and the outcomes of the unchanged 64 ns tests."""
import json
from statistics import mean, median

from evidence import ROOT
from editorial import (
    Canvas,
    records,
    signed,
    check,
    AXIS,
    BODY,
    SMALL,
    EDGE,
    MUTED,
    RUST,
    NAVY,
    MIST,
    GOLD,
    PEACH,
    SAGE,
    TERRA,
)


def inputs():
    receipt = ROOT / "results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json"
    d = json.loads(receipt.read_text(encoding="utf-8"))
    th = [r for p in d["dynamic"] for k in ("means", "std") for r in p["thermo"][k].values()]
    st = [r for p in d["dynamic"] for r in p["structure"]["checks"].values()]
    check(
        (sum(r["ok"] for r in st), len(st)) == (30, 30)
        and (sum(r["ok"] for r in th), len(th)) == (54, 72),
        "dynamic test inventory",
    )
    check(
        all(p["thermo"]["duration_ns"] == 64 for p in d["dynamic"])
        and d["static"]["control_replicates"] == 1,
        "64 ns and one shared control",
    )
    rows = records("bilayer-control.csv")
    stock, candidate, ref = rows[:6:2], rows[1:6:2], rows[6:]
    check(
        len(rows) == 7
        and ref[0]["arm"] == "Static stock"
        and ref[0]["pair"] == "shared"
        and ref[0]["ns_day"] == "",
        "diagnostic has no timed leg",
    )
    pairs = []
    for i, (s, p) in enumerate(zip(stock, candidate), 1):
        check(
            s["arm"] == "Dynamic stock"
            and p["arm"] == "V72D-slim"
            and p["pair"] == s["pair"] == str(i),
            "dynamic pair",
        )
        a, b = (float(r["ns_day"]) / 1000 for r in (s, p))
        dt = float(p["temperature_K"]) - float(s["temperature_K"])
        tt = float(p["temperature_limit_vs_dynamic"])
        de = float(p["mean_increment_per_bead"]) - float(s["mean_increment_per_bead"])
        te = float(p["increment_limit_vs_dynamic"])
        check(0 < a < b < 170 and dt > tt > 0 and de > te > 0, "timing scale or comparison changed")
        pairs.append((a, b, b / a, dt, tt, de, te))
    means = [
        tuple(mean(float(r[k]) for r in arm) for k in ("temperature_K", "mean_increment_per_bead"))
        for arm in (stock, candidate, ref)
    ]
    return pairs, means


def timing(c, pairs):
    ratio = median(p[2] for p in pairs)
    m = c.mobile
    c.head(
        15 if m else 20,
        31,
        "a",
        f"{ratio:.2f}× median paired speedup" + ("" if m else " on the 64 ns bilayer"),
    )
    if m:
        c.text(15, 56, "RTX 4080 SUPER  ·  64 ns per trial", BODY, MUTED)
        c.text(15, 78, "Diagnostic · Stock 2026.4 vs V72D-slim P9", BODY, MUTED)
    else:
        c.text(779, 31, "Diagnostic  ·  RTX 4080 SUPER", AXIS, MUTED, "end")
    x0, x1 = (54, 269) if m else (86, 468)

    def pos(rate):
        return x0 + (x1 - x0) * rate / 170

    header = 110 if m else 67
    c.text(15 if m else 20, header, "Pair", BODY, MUTED)
    c.text(x0, header, "Throughput (µs/day)", BODY)
    if not m:
        c.text(572, header, "Stock 2026.4", BODY, NAVY, "end")
        c.text(691, header, "V72D-slim P9", BODY, RUST, "end")
    c.text(c.w - 16, header, "Ratio", BODY, MUTED, "end")
    top = header + 23
    for i, (a, b, q, *_) in enumerate(pairs):
        y = top + (48 if m else 30) * i
        c.text(15 if m else 20, y + 5, i + 1, AXIS)
        c.line(pos(a), y, pos(b), y, EDGE)
        c.rect(pos(a) - 5, y - 5, 10, 10, MIST)
        c.dot(pos(b), y, 5.5, TERRA)
        c.text(
            pos(a) if m else 572,
            y + 23 if m else y + 5,
            f"{a:.2f}",
            BODY,
            NAVY,
            "middle" if m else "end",
        )
        c.text(
            pos(b) if m else 691,
            y + 23 if m else y + 5,
            f"{b:.2f}",
            BODY,
            RUST,
            "middle" if m else "end",
        )
        c.text(c.w - 16, y + 5, f"{q:.2f}×", AXIS, align="end")
    y = top + (137 if m else 79)
    c.line(x0, y, pos(170), y)
    for t in (0, 50, 100, 150):
        x = pos(t)
        c.line(x, y, x, y + 4)
        c.text(x, y + 21, t, SMALL, MUTED, "middle")
    if m:
        c.rect(16, 309, 10, 10, MIST)
        c.text(34, 319, "Dynamic stock", BODY, NAVY)
        c.dot(176, 314, 5.5, TERRA)
        c.text(189, 319, "V72D-slim P9", BODY, RUST)


def means_panel(c, means):
    m = c.mobile
    x, top = (15, 368) if m else (20, 241)
    c.rule(x, top - 30, c.w - x, top - 30)
    c.head(
        x,
        top,
        "b",
        "Drift changes sign by control" if m else "Only dynamically pruned stock has negative drift",
    )
    c.text(x, top + 24, "Mean increment in kJ/(mol · bead · ns)", BODY, MUTED)
    zero, scale = (239, 52) if m else (405, 102)
    for i, (temp, drift) in enumerate(means):
        y = top + (58 + i * 60 if m else 54 + i * 38)
        label = ("Dynamic stock", "V72D-slim P9", "Static stock")[i]
        color = (MIST, TERRA, GOLD)[i]
        end = zero + scale * drift
        if i == 2:
            c.rule(x, y - (29 if m else 19), c.w - x, y - (29 if m else 19))
        c.text(x, y + 5, label, AXIS)
        if m:
            c.text(x, y + 25, f"{temp:.4f} K", BODY, MUTED)
            c.text(343, y + 25, signed(drift), BODY, align="end")
        else:
            c.text(632, y + 5, signed(drift), AXIS, align="end")
            c.text(778, y + 5, f"{temp:.4f} K", AXIS, align="end")
        c.rect(min(zero, end), y - 7, abs(scale * drift), 14, color)
    c.line(zero, top + 38, zero, top + (194 if m else 143))
    c.text(zero, top + (214 if m else 162), "0", SMALL, MUTED, "middle")
    if m:
        c.text(15, top + 240, "One shared static run is diagnostic only.", BODY, MUTED)
    else:
        c.text(
            x,
            top + 184,
            "One shared static-list run is diagnostic. The timed comparison uses dynamic stock.",
            BODY,
            MUTED,
        )


def failures(c, pairs):
    m = c.mobile
    x, top = (15, 665) if m else (20, 483)
    c.rule(x, top - 30, c.w - x, top - 30)
    c.head(
        x,
        top,
        "c",
        "All three pairs fail both checks"
        if m
        else "Temperature and drift exceed the limits in all three pairs",
    )
    c.text(x, top + 25, "V72D-slim minus dynamic stock", BODY, MUTED)
    y = top + 57
    c.text(x, y, "Pair", BODY, MUTED)
    if m:
        c.text(142, y, "ΔT / limit (K)", BODY, align="end")
        c.text(265, y, "Δ drift / limit", BODY, align="end")
    else:
        for end, tag in ((171, "ΔT (K)"), (292, "Limit (K)"), (453, "Δ drift"), (579, "Limit")):
            c.text(end, y, tag, BODY, align="end")
        c.text(778, y, "Both checks", BODY, MUTED, "end")
    for i, (_, _, _, dt, tt, de, te) in enumerate(pairs):
        y = top + 87 + 32 * i
        c.text(x, y, i + 1, AXIS)
        if m:
            c.text(142, y, f"{signed(dt,3)} / {tt:.3f}", BODY, RUST, "end")
            c.text(265, y, f"{signed(de,3)} / {te:.3f}", BODY, RUST, "end")
        else:
            for end, num, color in (
                (171, signed(dt), RUST),
                (292, f"{tt:.6f}", MUTED),
                (453, signed(de), RUST),
                (579, f"{te:.6f}", MUTED),
            ):
                c.text(end, y, num, AXIS, color, "end")
        c.badge(280 if m else 718, y - 1, "FAIL", PEACH, "fail")
    if m:
        c.text(15, top + 182, "Δ drift uses the increment units above.", BODY, MUTED)
        c.badge(15, top + 216, "Structure 30/30 pass", SAGE, "pass")
        c.badge(15, top + 249, "Thermodynamics 18/72 fail", PEACH, "fail")
    else:
        c.text(20, top + 181, "Δ drift uses the mean increment rate.", BODY, MUTED)
        c.badge(345, top + 180, "Structure 30/30 pass", SAGE, "pass")
        c.badge(537, top + 180, "Thermodynamics 18/72 fail", PEACH, "fail")


def draw(args, narrow):
    pairs, means = inputs()
    c = Canvas(
        args,
        945 if narrow else 692,
        "Bilayer timings and failed thermodynamic checks",
        "Three 64 ns pairs share a starting input. A fourth, untimed stock trajectory "
        "uses a static list. The drift check uses mean increments.",
        narrow,
    )
    timing(c, pairs)
    means_panel(c, means)
    failures(c, pairs)
    c.export("controls")
