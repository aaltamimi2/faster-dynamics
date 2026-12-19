"""Measured periodic cells at full-solvent endpoints and fixed XTC timepoints."""
from itertools import product
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull

from editorial import Canvas, arguments, SCALE, AXIS, BODY, LABEL, EDGE, MUTED, MIST, WHITE, GOLD
from evidence import save, check
from frames import frames, gro
from systems import (
    bead_colors,
    camera,
    paint_beads,
    color_key,
    KEY,
    load_systems,
    TITLES,
    CL,
    TAIL,
    HEAD,
    WATER,
)

ANGLES = [(21, -11), (26, -18), (28, -17)]


def origin(s, res, xyz, box):
    # A single translation per system. Place faces in the widest gap in
    # projected endpoint surfactant coordinates. All particles are retained.
    if s == "A":
        return np.zeros(3)
    solute = xyz[res == "SUR"] % box
    p = []
    for j, L in enumerate(box):
        a = np.sort(solute[:, j])
        gaps = np.diff(np.r_[a, a[0] + L])
        p.append((a[gaps.argmax()] + gaps.max() / 2) % L / L)
    return np.array(p)


DIGESTS = [
    "a8a94e9a63e9d95fef1b2d1ee73fbaac816765ec67c46a0c7f5aaea0f50ed303",
    "25bcfbf3e13ac00ab917e1a1c254e634565b4e91c8d45098eb6367ad777d089d",
    "46a5f0be8756e0256860bb8d4411d4b3f0350f0fb461544ebea0f8ad530da4a8",
]


def stipple(back, positions, pixels, zoom, small_box):
    """Each water center contributes to the opaque stipple behind the solute."""
    dots = ImageDraw.Draw(back)
    radius = (0.060 if small_box else 0.041) * zoom
    centers = positions[:, :2] * zoom + pixels / 2
    check(((centers >= radius) & (centers <= pixels - radius)).all(), "clipped water position")
    for x, y in centers:
        dots.ellipse(
            (round(x - radius), round(y - radius), round(x + radius), round(y + radius)), fill=MIST
        )


def dashed_edge(back, a, b):
    """The far edges are behind the bead layer, and can be occluded by it."""
    d = ImageDraw.Draw(back)
    v = b - a
    length = np.linalg.norm(v)
    for start in np.arange(0, length, 7):
        p = a + v * (start / length)
        q = a + v * min(1, (start + 4) / length)
        d.line(tuple(np.r_[p, q] * (2 * SCALE)), fill=EDGE, width=3 * SCALE)


def cell(c, x, y, side, s, xyz, box, col, res, frac, angles, show_water):
    """Orthographic one-cell view, with a single fractional translation of all sites."""
    check(
        len(col) == len(res) >= len(xyz) and tuple(box.shape) == (3,) and (box > 0).all(),
        "unit cell shape",
    )
    corners = np.array(list(product([0, 1], repeat=3)))
    wire = camera((corners - 0.5) * box, *angles)
    span = max(np.ptp(wire[:, :2], axis=0)) * 1.096
    view = wire[:, :2] * (side / span) + side / 2
    far = np.argmin(wire[:, 2])
    edges = [
        (j, i) for i, p in enumerate(corners) for j, q in enumerate(corners[:i]) if sum(p != q) == 1
    ]
    check(len(edges) == 12 and sum(far in e for e in edges) == 3, "orthorhombic edges")
    proj = camera(((xyz - frac * box) % box) - box / 2, *angles)
    sites = res[: len(proj)]
    active = sites != "W"
    colors = col[: len(proj)][active]
    check(
        len(colors) == sum(res != "W") and (not show_water or len(proj) == len(res)),
        "incomplete cell selection",
    )
    pixels = side * SCALE
    backdrop = Image.new("RGB", (2 * pixels, 2 * pixels), c.bg)
    hull = view[ConvexHull(view).vertices] * (2 * SCALE)
    ImageDraw.Draw(backdrop).polygon(list(map(tuple, hull)), fill=WHITE)
    if show_water:
        stipple(backdrop, proj[~active], 2 * pixels, 2 * pixels / span, s == "A")
    for edge in edges:
        if far in edge:
            dashed_edge(backdrop, view[edge[0]], view[edge[1]])
    radii = np.where(colors == CL, 0.160, 0.241)
    plate = paint_beads(backdrop, proj[active], colors, radii, span, pixels)
    c.image(x, y, side, plate)
    for i, j in edges:
        if far not in (i, j):
            a, b = view[[i, j]] + [x, y]
            c.line(*a, *b)


def dimensions(box):
    if box[0] == box[1] == box[2]:
        return f"{box[0]:.3f} nm cube"
    return " × ".join(f"{v:.3f}" for v in box) + " nm"


def view_inputs(sets):
    rows = []
    views = {}
    for j, (s, (_, res, _, xyz, box, _)) in enumerate(sets.items()):
        frac = origin(s, res, xyz, box)
        angles = ANGLES[j]
        views[s] = (frac, angles)
        rows.append(
            dict(
                system=s,
                **{f"origin_{d}_fraction": f"{v:.8f}" for d, v in zip("xyz", frac)},
                azimuth_deg=angles[0],
                elevation_deg=angles[1],
            )
        )
    save("views.csv", rows)
    return views


def packings(folder):
    fixtures = {}
    for j, s in enumerate(("W32768", "M", "Y")):
        path = Path(folder) / s / "seed_317101/init.gro"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[j], "packing digest")
        res, names, xyz, box = gro(path)
        check(np.count_nonzero(res == "W") == [32768, 30720, 47104][j], "fixture water count")
        fixtures[s] = (None, res, names, xyz, box, bead_colors(s, res, names))
    return fixtures


def overview(args, narrow, sets, views, fixtures=False):
    title = "Initial cells before equilibration" if fixtures else "Final saved periodic cells"
    keys = (
        [(WATER, "Water"), (GOLD, "DMSO"), (TAIL, "Y8 tails"), (HEAD, "Y8 polar sites")]
        if fixtures
        else [(WATER, "Water"), *KEY, (CL, "Chloride")]
    )
    c = Canvas(
        args,
        (1431 if fixtures else 1456) if narrow else (476 if fixtures else 482),
        title,
        "Orthographic projections of all sites, including solvent. The projected "
        "outlines use the measured box lengths. Each cell has its own display scale.",
        narrow,
    )
    if narrow:
        c.text(15, 28, title, LABEL)
        c.text(
            15,
            51,
            "Seed 317101  ·  Separate scales" if fixtures else "Solvent included  ·  Separate scales",
            BODY,
            MUTED,
        )
        c.rule(15, 69, 345, 69)
    else:
        c.text(19, 29, title, LABEL)
        c.text(
            781,
            29,
            "Seed 317101  ·  Separate scales"
            if fixtures
            else "Every site included  ·  Cells scaled separately",
            BODY,
            MUTED,
            "end",
        )
        c.rule(18, 46, 782, 46)
    for j, (s, (row, res, names, xyz, box, col)) in enumerate(sets.items()):
        x, y, side = (30, 101 + 428 * j, 300) if narrow else (15 + 260 * j, 79, 250)
        if j and narrow:
            c.rule(15, y - 31, 345, y - 31)
        if fixtures:
            letter = ("w", "m", "y")[j]
            name = ("Martini water", "DMSO in water", "Branched amphiphile")[j]
            frac, angles = np.zeros(3), (22, -15)
            first = f"{len(xyz):,} beads  ·  Initial cell"
            detail = ("32,768 W", "1,024 DMSO", "256 Y8")[j]
        else:
            letter = s.lower()
            name = TITLES[j]
            frac, angles = views[s]
            first = f'{len(xyz):,} beads  ·  {row["ns"]} ns'
            detail = ("288 lipids", "217 SURF1268", "289 SURF762 + 578 chloride")[j]
        c.head(x, y, letter, name)
        c.text(x, y + 24, detail, BODY, MUTED)
        cell(c, x, y + 35, side, s, xyz, box, col, res, frac, angles, True)
        c.text(x + side / 2, y + side + 56, first, AXIS, align="middle")
        c.text(x + side / 2, y + side + 79, dimensions(box), BODY, MUTED, "middle")
    y = 1354 if narrow else 427
    c.rule(18, y, c.w - 18, y)
    bottom = color_key(c, y + 30, keys)
    check(10 <= c.h - bottom <= 70, "molecular key margin")
    c.export("fixtures" if fixtures else "systems")


def timepoints(args, narrow, sets, views):
    c = Canvas(
        args,
        1948 if narrow else 1122,
        "First, midpoint and last saved cells at fixed viewing angles",
        "All nonwater positions are projected. Cell lengths follow each saved frame. "
        "Within each system the camera angles and fractional origin stay fixed.",
        narrow,
    )
    if narrow:
        c.text(15, 26, "Water hidden in all nine snapshots", LABEL)
        c.text(15, 51, "Fixed view within each system", BODY, MUTED)
        c.rule(15, 69, 345, 69)
    else:
        c.text(18, 29, "Water hidden in all nine snapshots", LABEL)
        c.text(781, 29, "Camera and fractional origin fixed within each row", BODY, MUTED, "end")
        c.rule(18, 48, 782, 48)
    for j, (s, (r, res, _, xyz, box, col)) in enumerate(sets.items()):
        top = 101 + j * 602 if narrow else 80 + j * 344
        if j:
            c.rule(15, top - 30, c.w - 15, top - 30)
        frac, angles = views[s]
        t = int(r["ns"])
        displayed = int((res != "W").sum())
        c.head(16 if narrow else 19, top, s.lower(), TITLES[j])
        if narrow:
            c.text(344, top, r["build"], BODY, MUTED, "end")
            c.text(16, top + 24, f"{displayed:,} of {len(xyz):,} beads shown", BODY, MUTED)
        else:
            c.text(
                780,
                top,
                f'{r["build"]}  ·  {displayed:,} of {len(xyz):,} beads shown',
                BODY,
                MUTED,
                "end",
            )
        times = [0, t / 2, t]
        data = frames(s, times)
        check(list(data) == times, "expected first, midpoint and last frame")
        for k, (time, (points, lengths)) in enumerate(data.items()):
            x, y, side = (12, top + 35 + 176 * k, 168) if narrow else (19 + 260 * k, top + 11, 241)
            cell(c, x, y, side, s, points, lengths, col, res, frac, angles, False)
            if narrow:
                c.text(195, y + 60, ("First", "Midpoint", "Last")[k] + " frame", BODY, MUTED)
                c.text(195, y + 84, f"{time:g} ns", LABEL)
                if s == "A":
                    check(lengths[0] == lengths[1], "expected square membrane")
                    c.text(195, y + 108, f"x = y = {lengths[0]:.3f} nm", BODY, MUTED)
                    c.text(195, y + 129, f"z = {lengths[2]:.3f} nm", BODY, MUTED)
                else:
                    c.text(195, y + 108, dimensions(lengths), BODY, MUTED)
            else:
                c.text(x + side / 2, y + side + 17, f"{time:g} ns", LABEL, align="middle")
                c.text(x + side / 2, y + side + 40, dimensions(lengths), BODY, MUTED, "middle")
    y = 1881 if narrow else 1071
    c.rule(18, y, c.w - 18, y)
    if narrow:
        c.text(15, y + 26, "Projections can overlap. Use trajectories", BODY, MUTED)
        c.text(15, y + 47, "to check for contact or fusion.", BODY, MUTED)
    else:
        c.text(
            18,
            y + 29,
            "Projections can overlap. Use trajectory contacts to distinguish proximity from fusion.",
            BODY,
            MUTED,
        )
    c.export("timepoints")


def panels(args, narrow=False, sets=None):
    if sets is None:
        sets = load_systems()
    views = view_inputs(sets)
    overview(args, narrow, sets, views)
    if args.fixtures:
        overview(args, narrow, packings(args.fixtures), {}, True)
    timepoints(args, narrow, sets, views)


if __name__ == "__main__":
    panels(arguments(__doc__, fixtures=True))
