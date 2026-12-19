"""Schematic explanations of the specialized lists and the ion-only Ewald calculation."""

from math import sin, pi
from editorial import (
    Canvas,
    AXIS,
    SMALL,
    BODY,
    EDGE,
    RULE,
    MUTED,
    TERRA,
    PEACH,
    MIST,
    NAVY,
    GOLD,
    SAGE,
    RUST,
    WHITE,
    SLATE,
    STONE,
    STRAW,
)


def grid(opts, mobile, title, desc, panels, name):
    c = Canvas(opts, 977 if mobile else 540, title, desc, mobile)
    start = 15 if mobile else 20
    c.head(start, 30, None, title)
    if not mobile:
        c.rule(400, 49, 400, 521)
        c.text(780, 30, "Schematic  ·  Distances and counts are illustrative", SMALL, MUTED, "end")
    for i, (heading, draw, line1, line2) in enumerate(panels):
        x = start if mobile else (36 if i % 2 == 0 else 432)
        y = 64 + (230 * i if mobile else 245 * (i // 2))
        if i and (mobile or i == 2):
            c.rule(start, y - 28, 345 if mobile else 780, y - 28)
        c.head(x, y, "abcd"[i], heading)
        draw(c, x, y + 71)
        c.text(x, y + 150, line1, BODY)
        c.text(x, y + 172, line2, BODY)
    c.export(name)


def bead(c, x, y, sign):
    c.dot(x, y, 8 if sign else 4, {0: STONE, 1: TERRA, -1: MIST}[sign])
    if sign:
        c.line(x - 4, y, x + 4, y, EDGE, 1.5)
        if sign > 0:
            c.line(x, y - 4, x, y + 4, EDGE, 1.5)


def charge_map(c, x, y):
    pattern = {(1, 1): 1, (3, 0): -1, (5, 2): 1, (2, 3): -1}
    for j in range(4):
        for i in range(7):
            bead(c, x + 11 + i * 20, y - 33 + j * 22, pattern.get((i, j), 0))
    c.arrow(x + 148, y, x + 187, y)
    for i, v in enumerate(pattern.values()):
        bead(c, x + 213 + 28 * i, y, v)
    c.text(x + 255, y - 26, "1,156 / 90,483", AXIS, NAVY, "middle")
    c.text(x + 255, y + 32, "1.28% charged", BODY, RUST, "middle")


def pme(c, x, y):
    x0, y0 = x + 11, y - 44
    for j in range(9):
        a = j * 11
        c.line(x0 + a, y0, x0 + a, y0 + 88, SLATE, 0.75)
        c.line(x0, y0 + a, x0 + 88, y0 + a, SLATE, 0.75)
    for i, j, sign in ((21, 32, 1), (40, 63, -1), (67, 21, -1), (64, 55, 1)):
        bead(c, x0 + i, y0 + j, sign)
    c.arrow(x + 110, y, x + 141, y)
    for j, (word, shade) in enumerate(
        [("Spread", MIST), ("FFT and solve", SAGE), ("Gather forces", MIST)]
    ):
        cy = y + (j - 1) * 34
        c.rect(x + 151, cy - 13, 164, 26, shade)
        c.text(x + 233, cy + 5, word, BODY, NAVY, "middle")


def direct(c, x, y):
    cx = x + 65
    c.dot(cx, y, 48, PEACH)
    for i, j, sign in ((-28, -19, -1), (30, -17, 1), (-10, 34, -1), (27, 19, -1)):
        c.line(cx, y, cx + i, y + j)
        bead(c, cx + i, y + j, sign)
    bead(c, cx, y, 1)
    bead(c, cx + 54, y + 27, -1)
    c.text(x + 151, y - 27, "Charged pairs", AXIS, RUST)
    c.text(x + 151, y, "9.899 nm real cutoff", BODY)
    c.text(x + 151, y + 27, "16 partitions", BODY, MUTED)


def waves(c, x, y):
    for j in range(3):
        cy = y - 32 + j * 32
        c.line(x + 1, cy, x + 132, cy, RULE)
        pts = [(x + 2 + i, cy - 12 * sin(2 * pi * (j + 1) * i / 128)) for i in range(0, 129, 2)]
        c.path("M" + " L".join(f"{a} {b:.2f}" for a, b in pts), (SLATE, RUST, EDGE)[j], 1.5)
    c.text(x + 151, y - 27, "1,300 modes", AXIS, NAVY)
    c.text(x + 151, y, "Sum charge phases", BODY)
    c.text(x + 151, y + 27, "4 partitions", BODY, MUTED)


def sparse(opts, m):
    grid(
        opts,
        m,
        "Two routes to ionic forces",
        "A tiny charged subset. Stock interpolates on a mesh. C03 combines two explicit sums.",
        [
            (
                "Select charged sites",
                charge_map,
                "289 surfactants supply 578 positive sites.",
                "578 chloride ions balance the box.",
            ),
            (
                "Stock PME",
                pme,
                "A tuned 128³ mesh has 2,097,152 nodes.",
                "It covers the cell, including neutral water.",
            ),
            (
                "C03 in real space",
                direct,
                "Evaluate screened Coulomb interactions",
                "between nearby charged sites only.",
            ),
            (
                "C03 in reciprocal space",
                waves,
                "Use the periodic modes to recover the",
                "long-range part. Add both contributions.",
            ),
        ],
        "sparse",
    )


def morton(c, x, y):
    shades = [MIST, SAGE, GOLD, PEACH]

    def pos(i):
        return (
            x + 20 + 22 * ((i & 1) + 2 * ((i >> 2) & 1)),
            y - 33 + 22 * (((i >> 1) & 1) + 2 * ((i >> 3) & 1)),
        )

    for i in range(16):
        a, b = pos(i)
        c.rect(a - 11, b - 11, 22, 22, shades[i // 4])
    c.path("M" + " L".join("%d %d" % pos(i) for i in range(16)), EDGE, 1.5)
    for i in (0, 15):
        c.dot(*pos(i), 4, WHITE)
    c.arrow(x + 110, y, x + 139, y)
    for i in range(16):
        c.rect(x + 150 + 10 * i, y - 10, 10, 20, shades[i // 4])
    c.text(x + 230, y - 24, "Morton order", AXIS, NAVY, "middle")
    c.text(x + 230, y + 35, "Nearby addresses", BODY, MUTED, "middle")


def lists(c, x, y):
    for r, color in [(54, MIST), (42, SAGE), (30, STRAW)]:
        c.dot(x + 62, y, r, color)
    for i, j in [(17, -7), (-21, 3), (11, 35), (-36, -29), (-8, -37), (43, 22)]:
        c.dot(x + 62 + i, y + j, 4, WHITE)
    c.dot(x + 62, y, 5, TERRA)
    for j, (color, label) in enumerate(
        ((MIST, "Outer search"), (SAGE, "Inner prune"), (STRAW, "1.1 nm cutoff"))
    ):
        cy = y - 32 + 32 * j
        c.rect(x + 145, cy - 8, 17, 16, color)
        c.text(x + 174, cy + 5, label, AXIS)


def virtual(c, x, y):
    for i in range(2):
        cx = x + 66 + 169 * i
        pts = [(cx - 44, y + 31), (cx + 44, y + 31), (cx, y - 38)]
        c.path("M" + " L".join("%d %d" % p for p in pts) + " Z", EDGE, 1.5, STRAW)
        for u, v in pts:
            c.dot(u, v, 7, GOLD)
            if i == 0:
                c.arrow(
                    cx + (u - cx) * 0.25,
                    y + 3 + (v - y) * 0.25,
                    cx + (u - cx) * 0.74,
                    y + 3 + (v - y) * 0.7,
                )
        c.dot(cx, y + 3, 6, MIST)
    c.arrow(x + 123, y, x + 174, y)
    c.text(x + 66, y + 59, "Spread forces", SMALL, NAVY, "middle")
    c.text(x + 235, y + 59, "Rebuild site", SMALL, NAVY, "middle")


def epoch(c, x, y):
    c.text(x, y - 31, "Stock host", BODY, NAVY)
    c.text(x, y + 36, "GPU replay", BODY, RUST)
    for i in range(5):
        px = x + 101 + i * 45
        c.rect(px, y - 23, 36, 18, MIST)
        c.arrow(px + 18, y - 43, px + 18, y - 26)
        c.rect(px, y + 18, 36, 18, PEACH)
    c.line(x + 119, y + 10, x + 299, y + 10, RUST)
    for i in range(5):
        c.line(x + 119 + i * 45, y + 10, x + 119 + i * 45, y + 18, RUST)
    c.arrow(x + 68, y + 10, x + 119, y + 10, RUST)


def layout(opts, m):
    grid(
        opts,
        m,
        "Inside the neutral step",
        "Two-dimensional sketches of sorting, pruning, virtual-site geometry and graph replay.",
        [
            (
                "Put neighbors together",
                morton,
                "Interleave the cell index bits. Store short",
                "offsets on the large packed path.",
            ),
            (
                "Search less often",
                lists,
                "The outer list gives the inner list room",
                "to grow. Only cutoff pairs exert LJ force.",
            ),
            (
                "Constrain cholesterol in A",
                virtual,
                "Spread virtual-site forces, advance and",
                "constrain the triangle, then rebuild the site.",
            ),
            (
                "Replay a whole block",
                epoch,
                "One graph submission schedules many",
                "steps between successive outer searches.",
            ),
        ],
        "layout",
    )
