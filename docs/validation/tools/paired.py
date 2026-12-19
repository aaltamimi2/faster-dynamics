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
    GRAY,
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


def scale(mobile):
    """Horizontal domain in multiples of stock. The left edge is parity."""
    return (18, 291) if mobile else (193, 726)


def position(mobile, q):
    left, right = scale(mobile)
    return left + (right - left) * (q - 1) / 11


def axis(c, y):
    left, right = scale(c.mobile)
    c.line(left, y, right, y)
    for q in (1, 4, 8, 12):
        x = position(c.mobile, q)
        c.line(x, y, x, y - 5)
        c.text(x, y - 11, f"{q}×", BODY, INK if q == 1 else MUTED, "middle")
    c.text(left + 15, y - 11, "stock", SMALL, MUTED)


def forest(c, y, label, ratio, interval=None, outcome=None):
    """Use unrounded data for marks and limits, rounding once for the visible label."""
    m = c.mobile
    x = position(m, ratio)
    left, _ = scale(m)
    c.text(29 if m else 19, y - 14 if m else y + 5, label, BODY)
    if interval is not None:
        lo, hi = (position(m, q) for q in interval)
        c.rule(left, y, lo, y)
        c.line(lo, y, hi, y, EDGE, 1.5)
        for tip in (lo, hi):
            c.line(tip, y - 6, tip, y + 6, EDGE)
        c.dot(x, y, 4, TERRA)
        end = max(x + 4, hi)
    else:
        c.rule(left, y, x - 4.5, y)
        c.rect(x - 4.5, y - 4.5, 9, 9, MIST, NAVY)
        end = x + 4.5

    label_x = end + (9 if m else 13)
    c.text(label_x, y + 6, f"{ratio:.1f}×", LABEL, INK)
    if outcome:
        stop = c.badge(
            207 if m else 507,
            y + 4,
            outcome,
            SAGE if outcome == "15/15" else PEACH,
            "pass" if outcome == "15/15" else "fail",
        )
        if outcome == "15/15" and not m:
            c.text(stop + 10, y + 5, "Provisional", BODY, MUTED)


def grid(c, first, last):
    """One fine stock baseline per group. Discontinuities leave the GPU labels clear."""
    left, _ = scale(c.mobile)
    c.line(left, first - (24 if c.mobile else 10), left, last + (3 if c.mobile else 10), GRAY)


def key(c, x, y, repeated):
    if repeated:
        c.line(x - 12, y, x + 12, y, EDGE)
        for tip in (x - 12, x + 12):
            c.line(tip, y - 5, tip, y + 5, EDGE)
        c.dot(x, y, 4, TERRA)
    else:
        c.rect(x - 4.5, y - 4.5, 9, 9, MIST, NAVY)
    c.text(
        x + (21 if repeated else 14), y + 5, "Paired trials" if repeated else "Single run", SMALL, MUTED
    )


def rates(opts, m, prepared=None, binary=None):
    _, pairs = prepared if prepared is not None else rates_input(opts.rates_stock)
    binary = binary if binary is not None else mixtures()
    c = Canvas(
        opts,
        1078 if m else 810,
        "Throughput against stock GROMACS 2026.4 on the same GPU",
        "Whiskers show 95% intervals on repeated comparisons. Squares show single runs. "
        "Both bilayer settings failed the long test. The neutral micelle result is provisional.",
        m,
    )
    x, e = (15, 345) if m else (19, 781)
    c.head(x, 31, "a", "Speedup vs GROMACS 2026.4" if m else "Throughput against stock GROMACS 2026.4")
    c.text(
        x,
        58,
        "Same GPU  ·  V71.3 in the V71.4 RF line"
        if m
        else "Same GPU per comparison  ·  V71.3 timings for the V71.4 RF line",
        BODY,
        MUTED,
    )
    if not m:
        key(c, 566, 51, True)
        key(c, 694, 51, False)
    axis(c, 99 if m else 109)
    step = 47 if m else 34
    for idx, (host, systems) in enumerate(MATCHED):
        title = (130, 415)[idx] if m else (105, 325)[idx]
        if idx:
            c.rule(x, title - 27, e, title - 27)
        c.text(x, title, ("RTX 4090", "RTX 5090")[idx], LABEL)
        if m and idx == 0:
            key(c, 246, title - 5, True)
        start = title + (45 if m else 32)
        grid(c, start, start + (len(systems) - 1) * step)
        for j, s in enumerate(systems):
            q = pairs[host, s]
            name = NAMES[s] + ("  ·  5 pairs" if q.n == 5 else "")
            forest(c, start + j * step, name, q.ratio, (q.low, q.high))
    title = 652 if m else 510
    c.rule(x, title - 27, e, title - 27)
    c.text(x, title, "RTX 4080 SUPER", LABEL)
    if m:
        key(c, 252, title - 5, False)
    else:
        c.text(e, title, "Binary mixtures", BODY, MUTED, "end")
    start = title + (45 if m else 32)
    grid(c, start, start + step)
    for j, r in enumerate(binary):
        name = ("1345 / 1369  ·  RF", "DTAB / SDS  ·  C04-C")[j]
        forest(c, start + j * step, name, r.ratio)
    if m:
        c.text(x, 780, "Sparse Ewald ran against tuned PME.", BODY, MUTED)
        c.text(x, 802, "C04-D failed synthetic drift and restart tests.", BODY, RUST)
    else:
        c.text(
            x,
            615,
            "DTAB / SDS used sparse Ewald against tuned PME. C04-D failed synthetic drift and restart tests.",
            BODY,
            MUTED,
        )
    title = 857 if m else 668
    c.rule(x, title - 30, e, title - 30)
    c.head(x, title, "b", "Checks at 1 µs")
    c.text(e, title, "RTX 4070 Ti SUPER", BODY, MUTED, "end")
    start = title + (47 if m else 36)
    step = 51 if m else 35
    grid(c, start, start + step * 2)
    for j, (system, _, _, _, _, q, _) in enumerate(physics()):
        name = ("A  Bilayer  ·  P4", "A  Bilayer  ·  P8", "B  Neutral  ·  P10")[j]
        forest(c, start + j * step, name, q, outcome="FAIL" if system == "A" else "15/15")
    if m:
        c.text(x, 1047, "The neutral micelle result is provisional.", BODY, MUTED)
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
