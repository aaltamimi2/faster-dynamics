"""Same-host speed and science readouts plus the separate historical micelle panel."""
from editorial import (
    Canvas,
    BODY,
    AXIS,
    LABEL,
    SMALL,
    MUTED,
    MIST,
    NAVY,
    SAGE,
    RUST,
    TERRA,
    PEACH,
    INK,
    signed,
    EDGE,
)
from measurements import micelles, TERM
from pilot_data import mixtures, physics
from rate_figure import inputs as rates_input

NAMES = {
    "A": "A  Bilayer",
    "B": "B  Neutral micelles",
    "W32768": "W  Water",
    "M": "M  DMSO",
    "Y": "Y  Branched",
}
MATCHED = (("R1", ("A", "B", "W32768", "M", "Y")), ("K1", ("A", "B", "W32768", "Y")))


def scale(m):
    return (17, 237) if m else (174, 416)


def forest(c, y, label, stock, patched, ratio, interval=None, outcome=None):
    """One ratio mark per row. Interval whiskers only appear for repeated timings."""
    m = c.mobile
    x0, x1 = scale(m)

    def coord(q):
        return x0 + (x1 - x0) * q / 12

    c.text(15 if m else 19, y, label, BODY)
    if m:
        c.text(345, y, f"{stock:.2f}  /  {patched:.2f}", BODY, MUTED, "end")
    else:
        c.text(485, y, f"{stock:.2f}", AXIS, NAVY, "end")
        c.text(553, y, f"{patched:.2f}", AXIS, RUST, "end")
    yy = y + 16 if m else y - 5
    c.rule(x0, yy, x1, yy)
    c.line(coord(1), yy - 4, coord(1), yy + 4, EDGE)
    if interval:
        lo, hi = interval
        c.line(coord(lo), yy, coord(hi), yy, INK, 1.5)
        for q in interval:
            c.line(coord(q), yy - 5, coord(q), yy + 5, INK)
        # A small central mark leaves the ends of short intervals visible.
        c.dot(coord(ratio), yy, 3.3, TERRA)
        if not m:
            c.text(780, y, f"{lo:.3f} – {hi:.3f}", BODY, MUTED, "end")
    else:
        c.rect(coord(ratio) - 4, yy - 4, 8, 8, MIST)
    xx = 345 if m else 634
    if outcome is not None:
        c.badge(
            146 if m else 657,
            y - 1,
            outcome,
            SAGE if outcome == "15/15" else PEACH,
            "pass" if outcome == "15/15" else "fail",
        )
    elif not m and interval is None:
        c.text(780, y, "Single pilot", BODY, MUTED, "end")
    digits = 3 if interval else 2
    c.text(xx, yy + 5, f"{ratio:.{digits}f}×", LABEL, INK, "end")


def rates(opts, m, prepared=None, binary=None):
    _, pairs = prepared if prepared is not None else rates_input(opts.rates_stock)
    binary = binary if binary is not None else mixtures()
    c = Canvas(
        opts,
        1209 if m else 786,
        "Throughput against stock GROMACS 2026.4 on the same host",
        "Eight complete RF comparisons, one five-pair estimate and two single-run binary pilots. "
        "Both 1 µs bilayer configurations failed. The neutral micelle result is preliminary.",
        m,
    )
    x, e = (15, 345) if m else (19, 781)
    c.head(x, 30, "a", "Against GROMACS 2026.4" if m else "Throughput against stock GROMACS 2026.4")
    if m:
        c.text(x, 54, "Same host  ·  V71.4 RF family", AXIS, MUTED)
        c.text(x, 77, "Stock / patch rates in µs/day", BODY)
        c.text(x, 100, "V71.3 timings  ·  95% intervals", BODY, MUTED)
    else:
        c.text(e, 29, "Same host  ·  Rates in µs/day", AXIS, MUTED, "end")
        c.text(
            x,
            57,
            "V71.4 RF family  ·  V71.3 timings  ·  Six blocks except for five on RTX 4090 Y",
            AXIS,
            MUTED,
        )
    axis = 133 if m else 96
    x0, x1 = scale(m)
    c.line(x0, axis, x1, axis)
    for t in (0, 1, 4, 8, 12):
        u = x0 + (x1 - x0) * t / 12
        c.line(u, axis, u, axis - 4)
        c.text(u, axis - 9, f"{t}×", SMALL, MUTED, "middle")
    if m:
        c.text(345, axis - 6, "Patch / stock", SMALL, INK, "end")
    else:
        for xx, word, col in [
            (485, "Stock", NAVY),
            (553, "Patch", RUST),
            (634, "Ratio", INK),
            (780, "95% interval", MUTED),
        ]:
            c.text(xx, axis - 4, word, BODY, col, "end")
        c.text(x, axis - 4, "Workload", BODY, MUTED)
    for idx, (host, systems) in enumerate(MATCHED):
        y = (163, 456)[idx] if m else (127, 300)[idx]
        if idx:
            c.rule(x, y - 24, e, y - 24)
        c.text(x, y, ("RTX 4090", "RTX 5090")[idx], LABEL)
        c.text(
            e,
            y,
            ("RF  ·  6 pairs, Y uses 5" if idx == 0 else "V71.3 RF  ·  6 pairs")
            if m
            else (
                "Y uses 5 pairs and is provisional" if idx == 0 else "All four estimates use 6 pairs"
            ),
            SMALL,
            MUTED,
            "end",
        )
        for j, s in enumerate(systems):
            q = pairs[host, s]
            forest(
                c, y + 29 + j * (51 if m else 26), NAMES[s], q.stock, q.patch, q.ratio, (q.low, q.high)
            )
    y = 698 if m else 455
    c.rule(x, y - 24, e, y - 24)
    c.text(x, y, "RTX 4080 SUPER", LABEL)
    c.text(
        e,
        y,
        "Binary mixtures" if m else "One 350 ns run per mixture against a short stock control",
        BODY,
        MUTED,
        "end",
    )
    for j, r in enumerate(binary):
        name = ("1345 / 1369  ·  RF", "DTAB / SDS  ·  C04-C")[j]
        forest(c, y + 30 + j * (52 if m else 29), name, r.stock, r.patch, r.ratio)
    if m:
        c.text(x, 834, "DTAB / SDS used sparse Ewald against", BODY, MUTED)
        c.text(x, 855, "tuned PME. Both are single pilots.", BODY, MUTED)
    else:
        c.text(
            x,
            544,
            "DTAB / SDS used the C04-C sparse-Ewald build against stock PME with tuning enabled.",
            BODY,
            MUTED,
        )
    y = 912 if m else 595
    c.rule(x, y - 28, e, y - 28)
    c.head(x, y, "b", "The bilayer failed at 1 µs" if m else "The bilayer failed both 1 µs checks")
    if m:
        c.text(x, y + 25, "RTX 4070 Ti SUPER  ·  One run per arm", BODY, MUTED)
    else:
        c.text(e, y, "RTX 4070 Ti SUPER  ·  Full-run rates", BODY, MUTED, "end")
    for j, (system, arm, _, s, p, q, _) in enumerate(physics()):
        name = ("A  Bilayer  ·  P4", "A  Bilayer  ·  P8", "B  Neutral  ·  P10")[j]
        forest(
            c,
            y + (55 if m else 36) + j * (55 if m else 31),
            name,
            s,
            p,
            q,
            outcome="FAIL" if system == "A" else "15/15",
        )
    if m:
        c.rule(x, 1121, e, 1121)
        lines = (
            "B passed 15 required checks, provisionally.",
            "C04-D failed drift and restart tests.",
            "Other hosts and earlier builds in AUDIT.md.",
        )
    else:
        c.rule(x, 713, e, 713)
        lines = (
            "B passed 15 checks provisionally. C04-D failed synthetic drift and restart tests.",
            "See AUDIT.md for fallback hosts, earlier builds and the limits of each comparison.",
        )
    for j, text in enumerate(lines):
        c.text(x, (1147 if m else 740) + 22 * j, text, BODY, RUST if j == len(lines) - 2 else MUTED)
    c.export("paired")


def tests(opts, m):
    rows = micelles()
    b, *ionic = [r for r in rows if r["term"] == TERM and r["patch"] != "V70"]
    c = Canvas(
        opts,
        953 if m else 623,
        "Where the micelles passed the drift test",
        "Signed NPT drift in kJ per mol, bead and ns. The neutral slope and three "
        "ionic increment differences fit their own limits. Changing the ionic stock "
        "control to fixed dynamic PME reverses that conclusion.",
        m,
    )
    x, end = (15, 345) if m else (20, 780)
    c.head(x, 31, "a", "Neutral micelles  ·  B")
    c.badge(end - 73, 29, "PASS", SAGE, "pass")
    c.text(
        x,
        59,
        (
            "V71.3 P10 vs tuned 2026.4  ·  1 µs"
            if m
            else "V71.3 P10 against tuned GROMACS 2026.4  ·  One 1 µs run per arm  ·  Preliminary"
        ),
        BODY,
        MUTED,
    )
    c.text(
        x,
        84,
        (
            "Signed drift in kJ/(mol · bead · ns)"
            if m
            else "Signed NPT drift in kJ/(mol · bead · ns)  ·  The green interval is the allowed difference."
        ),
        BODY,
        MUTED,
    )

    def section(y, name):
        for px, t in (
            [(x, name), (174, "Stock"), (253, "Patch"), (345, "Δ / limit")]
            if m
            else [
                (x, name),
                (196, "Stock"),
                (305, "Patch"),
                (428, "Difference"),
                (527, "± Limit"),
                (780, "Share of limit"),
            ]
        ):
            c.text(px, y, t, SMALL, MUTED, "start" if px == x else "end")

    def compare(r, y, name):
        a, p, d, lim = (r[k] for k in ("reference", "candidate", "signed_delta", "limit"))
        c.text(x, y, name, BODY)
        c.text(174 if m else 196, y, signed(a, 5 if m else 6), BODY, NAVY, "end")
        c.text(253 if m else 305, y, signed(p, 5 if m else 6), BODY, RUST, "end")
        if m:
            c.text(end, y, f"{d/lim:.0%}", AXIS, INK, "end")
            c.text(x, y + 23, "Δ " + signed(d, 6), SMALL, MUTED)
            c.text(139, y + 23, f"±{lim:.6f}", SMALL, MUTED)
            u, v, cy = 234, 343, y + 18
        else:
            c.text(428, y, signed(d, 6), BODY, INK, "end")
            c.text(527, y, f"{lim:.6f}", BODY, MUTED, "end")
            c.text(780, y, f"{d/lim:.0%}", BODY, INK, "end")
            u, v, cy = 551, 727, y - 5
        c.rect(u, cy - 6, v - u, 12, SAGE)
        c.line((u + v) / 2, cy - 9, (u + v) / 2, cy + 9)
        c.dot((u + v) / 2 + (v - u) * d / (2 * lim), cy, 4.3, RUST)

    section(117, "Slope")
    compare(b, 145, "Fit")
    if m:
        c.text(x, 199, "ΔT = −0.001 K. The 90% interval fits", BODY)
        c.text(x, 220, "inside ±0.05 K. All 15 required checks", BODY)
        c.text(x, 241, "passed. Six screens remain inconclusive.", BODY)
        c.text(x, 268, "Preliminary  ·  No static control", BODY, MUTED)
    else:
        c.text(
            x,
            178,
            "ΔT = −0.001 K. Its 90% interval [−0.00997, +0.00797] K fits inside ±0.05 K.",
            BODY,
        )
        c.text(
            x,
            202,
            "15 of 15 required checks passed. Six screens are inconclusive. No static control was available.",
            BODY,
            MUTED,
        )
    start = 321 if m else 250
    c.rule(x, start - 30, end, start - 30)
    c.head(x, start, "b", "Ionic micelles  ·  C")
    c.badge(end - 73, start - 2, "PASS", SAGE, "pass")
    c.text(
        x,
        start + 27,
        (
            "C03 vs tuned main  ·  3 × 50 ns"
            if m
            else "C03 against tuned stock main  ·  Three 50 ns pairs  ·  One shared starting state and seed"
        ),
        BODY,
        MUTED,
    )
    section(start + 59, "Increment")
    for i, r in enumerate(ionic[:3]):
        compare(r, start + 86 + (64 if m else 34) * i, "Pair " + str(i + 1))
    if m:
        c.text(x, 599, "All three temperature differences were", BODY)
        c.text(x, 620, "within ±0.15 K. The green bar spans", BODY)
        c.text(x, 641, "the allowed drift difference around zero.", BODY)
    else:
        c.text(
            x,
            442,
            "All three temperature differences were within ±0.15 K. Thermodynamics and structure passed.",
            BODY,
        )
    y = 693 if m else 492
    c.rule(x, y - 30, end, y - 30)
    c.head(
        x,
        y,
        "c",
        (
            "Change the ionic reference"
            if m
            else "Changing the stock list and grid changes the verdict for C03 pair 1"
        ),
    )
    c.text(
        x,
        y + 27,
        (
            "Same C03 trajectory  ·  Fixed 192³ mesh"
            if m
            else "Same trajectory as pair 1. Both stock controls below use the fixed 192³ mesh."
        ),
        BODY,
        MUTED,
    )
    for i, (r, policy) in enumerate(zip(ionic[3:], ("Static list", "Dynamic list"))):
        yy = y + 61 + i * (75 if m else 36)
        ok = r["pass_reported"]
        c.text(x, yy, policy, AXIS)
        c.text(141 if m else 172, yy, "Stock " + signed(r["reference"], 5), SMALL, NAVY)
        c.text(x if m else 338, yy + (23 if m else 0), "Δ " + signed(r["signed_delta"], 6), BODY)
        c.text(149 if m else 502, yy + (23 if m else 0), f'Limit {r["limit"]:.6f}', BODY, MUTED)
        c.badge(
            end - 73,
            yy - 2,
            "PASS" if ok else "FAIL",
            SAGE if ok else PEACH,
            "pass" if ok else "fail",
        )
    if m:
        c.text(x, 893, "The two stock policies also differ in list", BODY, MUTED)
        c.text(x, 914, "layout. This comparison changes more", BODY, MUTED)
        c.text(x, 935, "than one algorithmic setting.", BODY, MUTED)
    c.export("micelles")
