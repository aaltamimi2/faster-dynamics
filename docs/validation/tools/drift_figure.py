"""Figure 4. Every saved energy difference per topology bead and the unconstrained fit."""
from statistics import mean

from editorial import (
    Canvas,
    records,
    signed,
    fmt,
    check,
    AXIS,
    BODY,
    SMALL,
    LABEL,
    MUTED,
    RUST,
    NAVY,
    SLATE,
    WHITE,
    INK,
)

# One fixed energy scale per trace. Refuse to truncate any sample.
LIMITS = {"A": ((0, 120), (-0.45, 0.25)), "B": ((0, 9), (-0.05, 0.08)), "C": ((0, 1.6), (-0.03, 0.06))}
NAMES = {"A": "Membrane", "B": "Neutral micelles", "C": "Ionic micelles"}


def draw_trace(c, left, right, top, r, series, idx):
    key = ("conserved", "total")[idx]
    color = (RUST, NAVY)[idx]
    system = r["system"]
    t = [float(s["ns"]) for s in series]
    n = int(r["beads"])
    energy = [float(s[key + "_kJ_mol"]) for s in series]
    delta = [(v - energy[0]) / n for v in energy]
    lo, hi = LIMITS[system][idx]
    check(
        t[0] == 0
        and t[-1] == float(r["ns"])
        and all(a < b for a, b in zip(t, t[1:]))
        and len(t) == int(r["edr_frames"]),
        "incomplete EDR window",
    )
    check(lo <= min(delta) <= max(delta) <= hi, "energy axis truncates data")
    tm, m = mean(t), mean(delta)
    slope = sum((a - tm) * (b - m) for a, b in zip(t, delta)) / sum((a - tm) ** 2 for a in t)
    check(abs(slope - float(r[key + "_ols_per_bead"])) < 5.1e-10, "slope mismatch")
    x0 = left + 44
    h = 113 if c.mobile else 127
    bottom = top + h

    def X(v):
        return x0 + (right - x0) * v / t[-1]

    def Y(v):
        return bottom - h * (v - lo) / (hi - lo)

    c.text(left, top - 24, ("Conserved", "Total energy")[idx], AXIS, color)
    c.text(right + 7, top - 24, signed(slope), LABEL, color, "end")
    ticks = (lo, 0, hi) if idx else (0, hi / 2, hi)
    for tick in ticks:
        y = Y(tick)
        if idx and tick == 0:
            c.rule(x0, y, right, y)
        c.line(x0 - 4, y, x0, y)
        c.text(x0 - 8, y + 4, f"{tick:g}".replace("-", "−"), SMALL, MUTED, "end")
    for tick in (0, t[-1] / 2, t[-1]):
        x = X(tick)
        c.line(x, bottom, x, bottom + 5)
        c.text(x, bottom + 21, f"{tick:g}", SMALL, MUTED, "middle")
    c.path(f"M{x0} {top} V{bottom} H{right}")
    path = "M" + " L".join(fmt(X(a)) + " " + fmt(Y(b)) for a, b in zip(t, delta))
    c.path(path, SLATE if idx else RUST, 1 if idx else 1.5)
    if idx:
        c.line(x0, Y(m - tm * slope), right, Y(m + (t[-1] - tm) * slope), INK, dash=True)
    c.dot(right, Y(delta[-1]), 2.8, WHITE, color, 1.5)


def draw(args, narrow):
    rows = records("drift.csv")
    samples = records("energy-samples.csv")
    check(
        [r["system"] for r in rows] == list(NAMES)
        and sum(int(r["edr_frames"]) for r in rows) == len(samples),
        "expected A/B/C samples",
    )
    c = Canvas(
        args,
        1478 if narrow else 574,
        "Conserved energy rises at different rates in the three NPT runs",
        "Raw change relative to the first frame in kJ/mol per bead. Signed least-squares "
        "slopes use the entire window. Dashed lines show the total-energy fits.",
        narrow,
    )
    if narrow:
        c.text(15, 25, "Energy change in kJ/mol per bead", AXIS)
        c.text(15, 47, "Each trace has its own scale. Time in ns.", BODY, MUTED)
        c.text(15, 69, "Slopes in kJ/(mol · bead · ns)", BODY, MUTED)
        c.line(15, 89, 44, 89, INK, dash=True)
        c.text(53, 94, "Total-energy fit", BODY)
        c.rule(15, 110, 345, 110)
    else:
        c.text(18, 27, "Energy change in kJ/mol per bead", LABEL)
        c.text(782, 27, "Each trace has its own vertical scale", AXIS, MUTED, "end")
        c.text(18, 51, "Signed slopes in kJ/(mol · bead · ns)", AXIS, MUTED)
        c.line(620, 45, 650, 45, INK, dash=True)
        c.text(659, 51, "Total-energy fit", AXIS)
        c.rule(18, 68, 782, 68)
    for j, r in enumerate(rows):
        code = r["system"]
        series = [s for s in samples if s["system"] == code]
        x, y = (16, 139 + 445 * j) if narrow else (18 + 261 * j, 99)
        right = 328 if narrow else x + 224
        if j:
            if narrow:
                c.rule(15, y - 30, 345, y - 30)
            else:
                c.rule(x - 15, 87, x - 15, 535)
        c.head(x, y, code.lower(), NAMES[code])
        c.text(x, y + 23, f'{r["build"]}  ·  {int(r["edr_frames"]):,} samples', BODY, MUTED)
        for idx in range(2):
            draw_trace(c, x, right, y + 75 + idx * (195 if narrow else 213), r, series, idx)
        if not narrow:
            c.text(x + 134, 554, "Time (ns)", BODY, MUTED, "middle")
    if narrow:
        c.text(15, 1454, "C ends at the last saved frame, 20 ns.", BODY, MUTED)
    c.export("drift")
