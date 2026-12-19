"""One order across the pilot charts. Early stock windows and late reference runs stay separate."""

from statistics import median

from editorial import (
    Canvas,
    EDGE,
    INK,
    MIST,
    NAVY,
    PEACH,
    RUST,
    SAGE,
    TERRA,
    GOLD,
    MUTED,
    SMALL,
    BODY,
    AXIS,
    LABEL,
    check,
    signed,
)
import pilot_data
import screen_figure
import stock_screen


def inputs(args, stress=None):
    path = args.screen_stock or stock_screen.DEFAULT
    return pilot_data.pure(stress or screen_figure.inputs(path), path), pilot_data.mixtures()


def groups(pure, binary):
    first = [v for v in pure if v.build == "V71.3"]
    second = [v for v in pure if v.build == "V71.4"]
    check(
        [len(first), len(second), len(binary)] == [4, 16, 2] and pure == first + second,
        "pilot build order",
    )
    return first, second, binary


def rate_panel(c, m, x, e, y, g, rows):
    title = ("V71.3 RF", "V71.4 O1 RF", "Both mixtures" if m else "Two mixtures on one RTX 4080 SUPER")[
        g
    ]
    c.head(x, y, "abc"[g], title)
    if g == 2:
        c.text(e, y, "Same host" if m else "Single trials", AXIS, NAVY, "end")
    else:
        c.text(e, y, f"Median {median(v.ratio for v in rows):.2f}×", AXIS, RUST, "end")
    l, r = (115, 266) if m else (196, 484)
    top = y + 30
    c.text(x, top, "System", BODY, MUTED)
    if m:
        c.text(e, top, "Ratio", BODY, MUTED, "end")
    else:
        for u, txt, col in (
            (164, "ns", MUTED),
            (568, "Stock", NAVY),
            (640, "Patch", RUST),
            (711, "Ratio", INK),
            (e, "Build" if g == 2 else "Prior", MUTED),
        ):
            c.text(u, top, txt, BODY, col, "end")
    for z in range(0, 101, 50 if m else 25):
        t = l + z * (r - l) / 100
        c.text(t, top, z, SMALL, MUTED, "middle")
        c.line(t, top + 5, t, top + 9, EDGE)
    c.line(l, top + 9, r, top + 9, EDGE)
    for j, v in enumerate(rows):
        iy = top + 33 + j * (49 if m else 27)
        c.text(x, iy, v.short, BODY)
        a, b = (l + val * (r - l) / 100 for val in (v.stock, v.patch))
        c.line(a, iy - 5, b, iy - 5)
        c.rect(a - 4, iy - 9, 8, 8, MIST, NAVY)
        c.dot(b, iy - 5, 4.5, TERRA)
        c.text(e if m else 711, iy, f"{v.ratio:.2f}×", AXIS, INK, "end")
        if m:
            c.text(x, iy + 20, f"{v.ns} ns", SMALL, MUTED)
            c.text(l, iy + 20, f"{v.stock:.2f} / {v.patch:.2f}", BODY, MUTED)
        else:
            c.text(164, iy, v.ns, BODY, MUTED, "end")
            c.text(568, iy, f"{v.stock:.2f}", BODY, NAVY, "end")
            c.text(640, iy, f"{v.patch:.2f}", BODY, RUST, "end")
        if v.prior_abort != "none":
            cy = iy + 20 if m else iy
            c.rect(e - 48, cy - 14, 48, 19, GOLD, rx=3)
            c.text(e - 24, cy, "Retry", SMALL, INK, "middle")
        elif g == 2:
            c.text(e, iy + 20 if m else iy, v.build, BODY, MUTED, "end")
    foot = iy + (40 if m else 20)
    c.rule(x, foot, e, foot)
    return foot + 28


def speed(args, m, prepared=None):
    pure, binary = prepared or inputs(args)
    x, e = (15, 345) if m else (19, 781)
    c = Canvas(
        args,
        1556 if m else 1016,
        "Surfactant pilot rates against GROMACS 2026.4",
        "Four pure systems ran on V71.3 and sixteen on V71.4 O1. Four prior overflows cleared. "
        "The binary pilots ran on the same RTX 4080 SUPER as stock.",
        m,
    )
    c.head(
        x,
        30,
        None,
        "Surfactant pilot rates" if m else "Throughput for 20 pure surfactants and two mixtures",
    )
    c.text(e, 30, "µs/day" if m else "Simulated µs/day", LABEL, MUTED, "end")
    c.rect(x, 48, 9, 9, MIST, NAVY)
    c.text(x + 16, 58, "Stock 2026.4", BODY, NAVY)
    t = 153 if m else 185
    c.dot(t, 52, 4.5, TERRA)
    c.text(t + 12, 58, "Patch", BODY, RUST)
    c.text(
        e,
        58,
        "Stock / patch" if m else "Rates cover unequal durations. Days refer to wall time.",
        BODY,
        MUTED,
        "end",
    )
    summary = f"{median(v.ratio for v in pure):.2f}×"
    c.text(
        x,
        86,
        "Pure runs · Separate RTX 4090 hosts"
        if m
        else f"Pure surfactants on separate RTX 4090 hosts · Cross-host median {summary} · Descriptive ratios",
        AXIS,
    )
    if m:
        c.text(x, 109, f"Cross-host median {summary} · Descriptive only", BODY, MUTED)
    y = 143 if m else 125
    for j, obs in enumerate(groups(pure, binary)):
        y = rate_panel(c, m, x, e, y, j, obs)
    for j, line in enumerate(
        (
            "Retry marks a prior overflow. Four systems",
            "completed at the new limit of 192 entries.",
            "The 4080 SUPER used stock PME tuning",
            "for DTAB / SDS. Its patch ran on C04-C.",
        )
        if m
        else (
            "Retry marks four former overflows. All finished with the new limit of 192 entries.",
            "Durations refer to the patch. Stock ran for 10–20 ns with PME tuning on DTAB / SDS.",
        )
    ):
        c.text(x, y + 23 * j, line, BODY, MUTED)
    c.export("solubilization-speed")


def outcome(row):
    return "Both" if len(row.failed) == 2 else next(iter(row.failed), "Met")


def flag(c, e, y, row):
    c.rect(e - 58, y - 15, 58, 21, PEACH if row.failed else SAGE, rx=3)
    c.text(e - 29, y + 1, outcome(row), SMALL, RUST if row.failed else INK, "middle")


def energy_header(c, m, x, e, y):
    c.text(x, y, "System", SMALL, MUTED)
    for j, (name, u, v) in enumerate([("End", 135, 139), ("ΔT (K)", 202, 197), ("ΔP (bar)", 269, 259)]):
        c.text(u if m else v, y, name, SMALL, MUTED, "end")
    c.text(e, y, "Split", SMALL, MUTED, "end")
    cols = (71, 140, 207, 274, 345) if m else (332, 483, 554, 626, 696)
    for j, (u, txt) in enumerate(zip(cols, ("Δρ", "ΔPot", "ΔLJ", "ΔBond", "ΔAngle"))):
        c.text(u, y + (22 if m else 0), txt + " %", SMALL, NAVY if j == 1 else MUTED, "end")
    if not m:
        for v in (-1, 0, 1):
            c.text(379 + 33 * v, y, ("−", "0", "+")[v + 1], SMALL, MUTED, "middle")
    h = y + (31 if m else 9)
    c.rule(x, h, e, h)
    return h + 23, cols


def energy_panel(c, m, x, e, y, g, rows):
    title = ("Pure · V71.3", "Pure · V71.4 O1", "Two mixtures")[g]
    count = sum(not v.failed for v in rows)
    c.head(x, y, "abc"[g], title)
    c.text(
        e,
        y,
        f"{count}/{len(rows)} met split" if m else f"{count} of {len(rows)} stock controls stabilized",
        BODY,
        MUTED,
        "end",
    )
    iy = 0
    for j, v in enumerate(rows):
        if j == 0 or (m and j % 4 == 0):
            iy, cols = energy_header(c, m, x, e, y + 29 if not j else iy + 8)
        c.text(x, iy, v.short, BODY)
        c.text(135 if m else 139, iy, v.end, BODY, MUTED, "end")
        c.text(202 if m else 197, iy, signed(v.dt, 2), BODY, INK, "end")
        c.text(269 if m else 259, iy, signed(v.dp, 2), BODY, INK, "end")
        flag(c, e, iy, v)
        if not m:
            c.rule(346, iy - 5, 412, iy - 5)
            c.line(379, iy - 11, 379, iy + 1, EDGE)
            c.dot(379 + v.pot * 33 / 0.05, iy - 5, 3.5, TERRA if v.pot > 0 else MIST)
        for i, (u, val) in enumerate(zip(cols, (v.rho, v.pot, v.lj, v.bond, v.angle))):
            digits = 4 if i < 3 else 3
            c.text(
                u,
                iy + (22 if m else 0),
                signed(val, digits),
                SMALL if m else BODY,
                NAVY if i == 1 else INK,
                "end",
            )
        if m and j % 4 != 3 and j + 1 < len(rows):
            c.rule(x, iy + 32, e, iy + 32)
        if not m and j % 4 == 3 and j + 1 < len(rows):
            c.rule(x, iy + 9, e, iy + 9)
        iy += 55 if m else 28
    return iy + 10


def energies(args, m, prepared=None):
    pure, binary = prepared or inputs(args)
    x, e = (15, 345) if m else (19, 781)
    c = Canvas(
        args,
        1918 if m else 1010,
        "Patch minus stock in the matched early window",
        "Deltas from 2 ns to the stock endpoint. The last column reports the within-stock split test. "
        "Bond and angle terms account for all failed checks.",
        m,
    )
    c.head(
        x,
        30,
        None,
        "Early differences from stock" if m else "How closely did the early means match stock GROMACS?",
    )
    c.text(
        x,
        58,
        "Patch minus stock · 2 ns to End (ns)"
        if m
        else "Patch minus stock from 2 ns to End (ns) · Percentages use the magnitude of the stock mean.",
        BODY,
        MUTED,
    )
    if m:
        c.text(x, 82, "Percent of the absolute stock mean.", BODY, MUTED)
    c.text(
        x,
        108 if m else 83,
        "Stock split met in 11/20 pure and 0/2 mixed."
        if m
        else "11/20 pure and 0/2 mixed systems met the stock split. Dots show ΔPot from −0.05% to +0.05%.",
        AXIS,
    )
    y = 144 if m else 120
    for j, obs in enumerate(groups(pure, binary)):
        y = energy_panel(c, m, x, e, y, j, obs)
    c.rule(x, y - 17, e, y - 17)
    delta = signed(binary[1].coulomb, 1)
    for j, line in enumerate(
        (
            f"DTAB / SDS · Total Coulomb {delta} kJ/mol",
            "Both means Bond and Angle exceeded",
            "0.25% between stock halves. Angle",
            "includes G96Angle. Δ compares runs.",
        )
        if m
        else (
            f"DTAB / SDS · Total Coulomb difference {delta} kJ/mol including reciprocal space.",
            "Split lists stock terms above 0.25% between halves. Both means Bond and Angle. Angle includes G96Angle.",
        )
    ):
        c.text(x, y + 8 + 23 * j, line, BODY, NAVY if j == 0 else MUTED)
    c.export("solubilization-energies")


def pure_structure(c, m, x, e, rows):
    c.head(
        x,
        30,
        "a",
        "Box length in 20 pure systems"
        if m
        else "The pure systems reproduced prior box lengths within 0.0153%",
    )
    if m:
        c.text(x, 57, "Box in nm · Within 0.0153% of prior runs", BODY)
        c.text(x, 80, "Drift in kJ/mol per bead per ns", BODY, MUTED)
    else:
        c.text(
            x, 57, "Box length in nm · Conserved-energy drift in kJ/mol per bead per ns", BODY, MUTED
        )
    l, r = (34, 188) if m else (347, 550)
    iy = 98 if m else 77
    for j, v in enumerate(rows):
        if j == 0 or (m and j % 5 == 0):
            h = iy + 16
            c.text(x, h, "System", BODY, MUTED)
            for label, u, col in (
                ("ns", 145 if m else 150, MUTED),
                ("Prior", 205 if m else 234, NAVY),
                ("Patch", 271 if m else 316, RUST),
                ("Drift", e, MUTED),
            ):
                c.text(u, h, label, BODY, col, "end")
            a = h + 26 if m else h
            c.text(274 if m else 631, a, "Δ box %", SMALL, MUTED, "end")
            for num in (-0.01, 0, 0.01, 0.02):
                t = l + (num + 0.01) / 0.03 * (r - l)
                c.text(t, a, "0" if not num else signed(num, 2), SMALL, MUTED, "middle")
                c.line(t, a + 5, t, a + 8, EDGE)
            iy = a + 30
        c.text(x, iy, v.short, BODY)
        c.text(145 if m else 150, iy, v.ns, BODY, MUTED, "end")
        c.text(205 if m else 234, iy, f"{v.prior:.4f}", BODY, NAVY, "end")
        c.text(271 if m else 316, iy, f"{v.box:.4f}", BODY, RUST, "end")
        c.text(e, iy, f"{v.drift:.3f}", BODY, INK, "end")
        u = iy + 17 if m else iy - 5
        c.rule(l, u, r, u)
        c.line(l + (r - l) / 3, u - 5, l + (r - l) / 3, u + 5)
        c.dot(l + (v.rel_box + 0.01) / 0.03 * (r - l), u, 4, TERRA if v.rel_box > 0 else MIST)
        c.text(274 if m else 631, u + 5, signed(v.rel_box, 4), BODY, INK, "end")
        # Drift bars start at zero. The signed box differences have their own axis.
        if not m:
            c.rect(656, u - 4, v.drift * 65 / 0.12, 8, MIST, NAVY)
        if (m and j % 5 == 4) or (not m and j % 4 == 3):
            c.rule(x, u + 14, e, u + 14)
        iy += 49 if m else 26
    return iy + 22


def aggregates(c, m, x, e, y, rows):
    c.head(
        x,
        y,
        "b",
        "Aggregation in the mixtures" if m else "The neutral aggregates were still growing at 350 ns",
    )
    c.text(
        x,
        y + 27,
        "Mean aggregate size · 250 to 350 ns"
        if m
        else "Mean aggregate size from 250 to 350 ns · Each half contains 13 observations.",
        AXIS,
    )
    l, r = (16, 335) if m else (198, 548)
    a = y + 57
    for j in range(0, 181, 60):
        t = l + j * (r - l) / 180
        c.text(t, a, j, SMALL, MUTED, "start" if j == 0 else "middle")
        c.line(t, a + 5, t, a + 9)
    c.line(l, a + 9, r, a + 9)
    if not m:
        c.text(x, a, "System", BODY, MUTED)
        c.text(681, a, "Patch", BODY, RUST, "end")
        c.text(e, a, "Prior", BODY, NAVY, "end")
    for k, v in enumerate(rows):
        n = v.structure["N_agg_mean"]
        first, last, av, old = (n[z] for z in ("first13", "last13", "mean", "external_reference"))
        top = a + (36 if m else 41) + (107 if m else 65) * k
        c.text(x, top, v.short, BODY)
        centers = top + 29 if m else top - 5
        for j, val in enumerate((old, av)):
            c.rect(
                l,
                centers - 11 + j * 13,
                val * (r - l) / 180,
                9,
                MIST if j == 0 else TERRA,
                NAVY if j == 0 else EDGE,
            )
        if m:
            c.text(e - 104, top, f"Prior {old:.2f}", BODY, NAVY, "end")
            c.text(e, top, f"Patch {av:.2f}", BODY, RUST, "end")
        else:
            c.text(681, top, f"{av:.2f}", AXIS, RUST, "end")
            c.text(e, top, f"{old:.2f}", AXIS, NAVY, "end")
        change = f"First half {first:.2f}   →   Second half {last:.2f}"
        c.text(x if m else l, centers + (40 if m else 35), change, BODY, MUTED)
    ty = centers + (67 if m else 59)
    c.rule(x, ty, e, ty)
    for k, v in enumerate(rows):
        base = x if m else 19 + k * 396
        right = e if m else base + 363
        oy = ty + 27 + (133 * k if m else 0)
        c.text(base, oy, v.short, AXIS)
        c.text(right - 96, oy, "Patch", BODY, RUST, "end")
        c.text(right, oy, "Prior", BODY, NAVY, "end")
        for j, (key, label, places) in enumerate(
            (
                ("L_eq_final_nm", "Box length (nm)", 3),
                ("Rg_nm", "Radius of gyration (nm)", 3),
                ("f_monomer", "Monomer fraction", 4),
            )
        ):
            h = oy + 27 * (j + 1)
            c.text(base, h, label, BODY, MUTED)
            c.text(right - 96, h, f'{v.structure[key]["mean"]:.{places}f}', BODY, RUST, "end")
            c.text(right, h, f'{v.structure[key]["external_reference"]:.{places}f}', BODY, NAVY, "end")
        if m and k == 0:
            c.rule(x, h + 17, e, h + 17)
    return h


def structure(args, m, prepared=None):
    pure, binary = prepared or inputs(args)
    x, e = (15, 345) if m else (19, 781)
    c = Canvas(
        args,
        2014 if m else 1056,
        "Surfactant structures compared with prior reference runs",
        "The pure systems closely matched the prior box lengths. Neutral aggregate size was "
        "still increasing. The ionic pilot retained three clusters.",
        m,
    )
    start = pure_structure(c, m, x, e, pure)
    last = aggregates(c, m, x, e, start, binary)
    c.rule(x, last + 19, e, last + 19)
    if not m:
        c.text(
            x,
            last + 45,
            "Drift bars span 0–0.12. The 20 pure systems still need aggregate-size comparisons.",
            BODY,
            MUTED,
        )
    else:
        c.text(x, last + 44, "Pure systems still need comparisons of", BODY, MUTED)
        c.text(x, last + 67, "aggregate sizes with the reference runs.", BODY, MUTED)
    c.export("solubilization-structure")
