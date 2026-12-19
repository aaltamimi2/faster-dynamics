"""Stock comparison and original scientific decision panels, both responsive."""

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
)
from measurements import timings, long_rates, micelles, TERM


def rates(opts, mobile):
    rows = timings() + long_rates()
    m = mobile
    c = Canvas(
        opts,
        1041 if m else 713,
        "Matched throughput by system",
        "Three timing trials in a and b. One physics run in c. "
        "The faster 4080 SUPER configuration failed temperature and drift.",
        m,
    )
    x, end = (15, 345) if m else (20, 780)
    c.head(
        x,
        31,
        None,
        "Simulated microseconds per day" if m else "How much simulated time fits in one day?",
    )
    if not m:
        c.text(end, 31, "20 fs steps  ·  Three trials in a and b", BODY, MUTED, "end")
    c.rect(x, 50, 20, 11, MIST)
    c.text(x + 29, 61, "Stock GROMACS 2026.4", BODY, NAVY)
    c.rect(x + 213, 50, 20, 11, TERRA)
    c.text(x + 242, 61, "Patched", BODY, RUST)
    if m:
        c.text(x, 87, "20 fs steps  ·  Three trials in a and b", BODY, MUTED)
    else:
        c.text(end, 61, "Throughput in µs/day", BODY, MUTED, "end")
    left, right = (16, 277) if m else (204, 556)
    k = (right - left) / 175
    baseline = 130 if m else 108
    for i in (0, 50, 100, 150):
        v = left + i * k
        c.line(v, baseline, v, baseline - 5)
        c.text(v, baseline - 10, str(i), SMALL, MUTED, "middle")
    c.line(left, baseline, right, baseline)
    if m:
        c.text(end, baseline - 10, "µs/day", SMALL, MUTED, "end")
    else:
        for pos, word, color in [(635, "Stock", NAVY), (712, "Patched", RUST), (780, "Ratio", INK)]:
            c.text(pos, baseline - 10, word, BODY, color, "end")
    for i, (s, patch, gpu, a, b, q, _) in enumerate(rows):
        name = s + "  ·  " + {"A": "Bilayer", "B": "Neutral micelles", "C": "Ionic micelles"}[s]
        y = (
            (186 if m else 161)
            + (94 if m else 61) * i
            + (37 if i == 3 else (113 if m else 83) if i >= 4 else 0)
        )
        if i in (0, 3, 4):
            if i:
                c.rule(x, y - 61, end, y - 61)
            c.head(x, y - 27, {0: "a", 3: "b", 4: "c"}[i], "RTX " + gpu)
            if i == 4 and m:
                c.text(end, y - 27, "1 µs runs", BODY, MUTED, "end")
            if not m:
                c.text(
                    end,
                    y - 27,
                    {
                        0: "Ratio of medians",
                        3: "Median of paired ratios",
                        4: "1 µs physics runs  ·  One full process per arm",
                    }[i],
                    BODY,
                    MUTED,
                    "end",
                )
        if m:
            c.text(x, y, name, AXIS)
            c.text(end, y, patch, BODY, RUST, "end")
            c.text(end, y + 24, f"{q:.2f}×", LABEL, INK, "end")
            yy = y + 15
        else:
            c.text(x, y + 6, name, LABEL)
            c.text(x, y + 28, patch, BODY, MUTED)
            c.text(end, y + 18, f"{q:.2f}×", LABEL, INK, "end")
            yy = y + 2
        for j, (rate, fill, txt) in enumerate(((a, MIST, NAVY), (b, TERRA, RUST))):
            line = yy + j * (22 if m else 17)
            tip = left + k * rate
            c.rect(left, line, k * rate, 13, fill)
            c.text(
                tip + 8 if m else 635 + 77 * j,
                line + 12 if m else y + 18,
                f"{rate:.2f}",
                BODY,
                txt,
                "start" if m else "end",
            )
        if not m and i in (0, 1, 4, 5):
            c.rule(x, y + 47, end, y + 47)
    if m:
        c.rule(x, 938, end, 938)
        c.text(x, 962, "a  Ratio of medians.  b  Median pair ratio.", BODY, MUTED)
        c.text(x, 985, "c  One run per arm. A shares one control.", BODY, MUTED)
        c.text(x, 1015, "V72D-slim failed temperature and drift.", BODY, RUST)
    else:
        c.rule(x, 650, end, 650)
        c.text(
            x,
            677,
            "V72D-slim failed the temperature and drift tests in all three pairs.",
            AXIS,
            RUST,
        )
        c.text(
            x,
            699,
            "In c the two bilayer runs share a tuned stock control. Both failed the long-run comparison.",
            BODY,
            MUTED,
        )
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
