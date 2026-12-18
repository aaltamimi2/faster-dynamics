#!/usr/bin/env python3
"""Render the GitHub figures from the public timing files with NumPy and Pillow.

Run python3 src/astra_readme_figures.py docs/figures. For matching typography
install DejaVu Sans, Liberation Sans and Source Code Pro. The molecular drawings
are deterministic schematics, with no coordinate or trajectory dependency.
"""

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageFont, ImageDraw, ImageColor

ROOT = Path(__file__).resolve().parents[1]
RF = ROOT / "results/public_v70"
C03 = ROOT / "results/astra_sysC/public"
Q = 3
W = 960
INK = "#0B1931"
NAVY = "#0a182c"
SLATE = "#41536a"
JADE = "#007763"
BLUE = "#1656B4"
MINT = "#68edd0"
ICE = "#82c8ff"
GOLD = "#ffbb72"
PAPER = "#F6F9FC"
GRID = "#c5d2e0"
FONTS = {
    "label": "Source Code Pro:style=Semibold",
    "bold": "Liberation Sans:style=Bold",
    "reg": "Liberation Sans:style=Regular",
    "num": "DejaVu Sans:style=Bold",
}


def results():
    rows = []
    for name in ["timing_A_v2026.4", "timing_B_main"]:
        x = json.loads((RF / (name + ".json")).read_bytes())
        rows.append((x["stock"], x["native"], max(x["locked"].values())))
    c = json.loads((C03 / "c03p10j16-main-paired.json").read_bytes())
    rows.append(
        (
            *[c["arms"][name]["median_ns_day"] for name in ["stock", "candidate"]],
            c["locked_ns_day"],
        )
    )
    return rows


@lru_cache(None)
def face(font, size):
    name = FONTS[font]
    fontpath = subprocess.check_output(["fc-match", "-f", "%{file}", name], text=True)
    return ImageFont.truetype(fontpath, round(Q * size))


class Art:
    def __init__(self, height, bg=PAPER, width=W):
        self.im = Image.new("RGB", (width * Q, height * Q), bg)
        self.pen = ImageDraw.Draw(self.im)

    def text(self, x, y, msg, size, fill=INK, font="reg", align="l", width=None):
        pos = (round(x * Q), round(y * Q))
        typ = face(font, size)
        b = self.pen.textbbox(pos, msg, font=typ, anchor=align + "m")
        if (
            min(b) < 0
            or b[2] > self.im.width
            or b[3] > self.im.height
            or (width and b[2] - b[0] > width * Q)
        ):
            raise ValueError((msg, b, (b[2] - b[0]) / Q, width))
        self.pen.text(pos, msg, font=typ, fill=fill, anchor=align + "m")

    def line(self, points, fill, width=1):
        self.pen.line(
            [(round(x * Q), round(y * Q)) for x, y in points],
            fill=fill,
            width=round(width * Q),
            joint="curve",
        )

    def rect(self, x, y, w, h, fill, r=0, stroke=None, lw=1):
        self.pen.rounded_rectangle(
            (round(x * Q), round(y * Q), round((x + w) * Q), round((y + h) * Q)),
            round(Q * r),
            fill,
            stroke,
            round(lw * Q),
        )

    def dot(self, x, y, r, c, stroke=None, width=1):
        self.pen.ellipse(
            ((x - r) * Q, (y - r) * Q, (x + r) * Q, (y + r) * Q),
            c,
            stroke,
            round(width * Q),
        )

    def save(self, out, name):
        image = self.im
        if name == "workloads-narrow":
            image = image.resize(
                tuple(x * 2 // Q for x in image.size), Image.Resampling.LANCZOS
            )
        image.save(out / (name + ".png"), optimize=True)


def membrane():
    """Illustrate ordering in two leaflets, with water hidden."""
    rng = np.random.default_rng(3)
    for side in (-1, 1):
        for z in range(-3, 4):
            for i in range(-6, 7):
                x = i * 1.0 + 0.25 * (z % 2)
                height = (
                    3.9 + rng.uniform(-0.20, 0.20) + 0.22 * math.cos(x * 0.6 + z * 0.22)
                )
                start = np.array([x, height * side, z * 1.0])
                yield start, 0.59, ("#46EACA" if rng.random() > 0.4 else "#33BDCF")
                for sign in (-1, 1):
                    tilt = rng.normal(0, 0.048)
                    for k in range(1, 6):
                        xyz = (
                            start
                            + np.array(
                                [
                                    0.26 * sign + (0.06 + tilt) * k * side,
                                    -0.71 * side * k,
                                    0.28 * sign,
                                ]
                            )
                            + rng.normal(0, 0.032, 3)
                        )
                        yield xyz, 0.392, ("#97BFD7" if k > 1 else "#50AEC3")


def micelle(charged):
    """Show the hydrophilic shell and hydrophobic core in a cutaway."""
    rng = np.random.default_rng(4 if charged else 7)
    n = 53 if charged else 97
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n
        t = math.pi * (3 - 5**0.5) * i
        v = np.array(
            [(1 - z * z) ** 0.5 * math.cos(t), (1 - z * z) ** 0.5 * math.sin(t), z]
        )
        if not charged and v[2] > 0.12 and v[0] > 0.05 and v[1] > -0.38:
            continue
        u = np.cross([0, 1, 0], v)
        u /= np.linalg.norm(u)
        w = np.cross(v, u)
        r = 4.4 + rng.normal(0, 0.13)
        if charged:
            for side in (-1, 1):
                offset = side * (0.46 * u - 0.13 * w)
                yield v * r + offset, 0.56, "#ffad4f"
                for j in range(1, 5):
                    yield v * (r - 0.8 * j) + offset * (1 - j / 6), 0.49, "#83a2c9"
            yield v * (r - 0.19), 0.4, "#f4dbb0"
        else:
            yield v * r, 0.65, "#6ecbff"
            for j in range(1, 6):
                yield (
                    v * (r - 0.72 * j) + u * 0.22 * math.sin(t + j * 0.6),
                    0.56,
                    ("#4b97e3" if j < 3 else "#c9ddf8"),
                )
    if charged:
        for i in range(17):
            phi = i * 2 * math.pi / 17 + 0.08 * rng.normal()
            pos = np.array(
                [
                    math.cos(phi) * (6.5 + rng.uniform(-0.8, 0.8)),
                    math.sin(phi) * (5.65 + rng.uniform(-0.28, 0.28)),
                    rng.uniform(-1, 1),
                ]
            )
            yield pos, 0.33, "#71d9fc"


def balls(art, source, cx, cy, scale, yaw=0, pitch=0):
    """Orthographic sphere projection with a depth buffer and local occlusion."""
    verts, rad, hues = zip(*source)
    c, s = math.cos(yaw), math.sin(yaw)
    a, b = math.cos(pitch), math.sin(pitch)
    pts = (
        np.array(verts)
        @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        @ np.array([[1, 0, 0], [0, -a, b], [0, b, a]])
    )
    colors = np.array([ImageColor.getrgb(h) for h in hues], np.float32)
    size = np.array(rad) * scale * Q
    pts *= scale * Q
    pts[:, :2] += [cx * Q, cy * Q]
    left, top = np.floor((pts[:, :2] - size[:, None]).min(0)).astype(int) - 2
    right, bottom = np.ceil((pts[:, :2] + size[:, None]).max(0)).astype(int) + 3
    if min(left, top) < 0 or right > art.im.width or bottom > art.im.height:
        raise ValueError("drawing exceeds canvas")
    zbuf = np.full((bottom - top, right - left), -1e5, np.float32)
    which = np.full(zbuf.shape, -1, np.int32)
    pts[:, :2] -= [left, top]
    for k, ((x, y, z), r) in enumerate(zip(pts, size)):
        x0, x1 = int(x - r), int(x + r) + 1
        y0, y1 = int(y - r), int(y + r) + 1
        dy, dx = np.ogrid[y0:y1, x0:x1]
        rr = r * r - (dx - x) ** 2 - (dy - y) ** 2
        surf = z + np.sqrt(np.maximum(0, rr))
        block = zbuf[y0:y1, x0:x1]
        take = (rr >= 0) & (surf > block)
        block[take] = surf[take]
        which[y0:y1, x0:x1][take] = k
    y, x = np.nonzero(which >= 0)
    ix = which[y, x]
    z = zbuf[y, x]
    p = np.column_stack((x, y, z)).astype(np.float32)
    normal = ((p - pts[ix]) / size[ix, None]).astype(np.float32)

    def incidence(v):
        return np.clip(
            normal @ (np.array(v, dtype=np.float32) / np.linalg.norm(v)), 0, 1
        )

    light = incidence([-0.48, -0.8, 0.58])
    edge = incidence([0.58, -0.32, -0.55])
    gloss = incidence([-0.48, -0.8, 1.68]) ** 38
    ambient = np.zeros(len(z), np.float32)
    # Screen-space directional samples approximate contact shadows.
    height, width = zbuf.shape
    span = np.mean(size)
    for i in range(27):
        r = span * (0.18 + 1.85 * (i + 0.5) / 27)
        dx, dy = round(r * math.cos(i * 2.4)), round(r * math.sin(i * 2.4))
        dz = zbuf[(y + dy).clip(0, height - 1), (x + dx).clip(0, width - 1)] - z
        d2 = dx * dx + dy * dy + dz * dz
        mu = (normal[:, 0] * dx + normal[:, 1] * dy + normal[:, 2] * dz) / np.sqrt(d2)
        ambient += np.maximum(mu - 0.08, 0) / (1 + d2 / (span * 3) ** 2)
    shade = (0.45 + 0.55 * light) * np.clip(1 - ambient * 0.077, 0.39, 1)
    rgb = colors[ix] * shade[:, None] + (gloss * 116 + edge * 68)[:, None]
    rgb += np.maximum(0, 1 - normal[:, 2])[:, None] ** 3 * np.array([8, 16, 26])
    box = np.array(art.im.crop((left, top, right, bottom)))
    box[y, x] = np.clip(rgb, 0, 255).astype(np.uint8)
    art.im.paste(Image.fromarray(box), (left, top))


def cover(out):
    art = Art(341, NAVY)
    for x in (320, 640):
        art.line([(x, 24), (x, 317)], "#30425b")
    balls(art, membrane(), 160, 152, 14.9, 0.44, 0.216)
    balls(art, micelle(False), 480, 152, 15.8)
    balls(art, micelle(True), 800, 152, 13.8)
    details = [
        ("A", "Membrane", "5,259 beads", "V70  /  Reaction field", MINT),
        ("B", "Neutral micelles", "67,566 beads", "V70  /  Reaction field", ICE),
        ("C", "Ionic micelles", "90,483 beads", "C03  /  Sparse Ewald", GOLD),
    ]
    for i, ((key, title, count, method, color), row) in enumerate(
        zip(details, results())
    ):
        x = 160 + 320 * i
        art.text(x, 28, key + "   /   " + title, 20, "#f3f8ff", "bold", "m", 285)
        art.text(x, 52, count, 15, "#afc2db", "label", "m")
        art.text(x, 269, f"{row[1] / row[2]:.3f}×", 42, color, "num", "m")
        art.text(x, 311, method, 18, "#eef5ff", "bold", "m")
    art.save(out, "workloads")
    mobile = Art(432, NAVY, 400)
    balls(mobile, membrane(), 88, 72, 10.1, 0.44, 0.216)
    balls(mobile, micelle(False), 88, 216, 11.3)
    balls(mobile, micelle(True), 88, 360, 10.2)
    for i, ((key, title, count, method, color), row) in enumerate(
        zip(details, results())
    ):
        x, y = 180, 144 * i
        if i:
            mobile.line([(19, y), (381, y)], "#30425b")
        mobile.text(x, y + 26, key + "  /  " + title, 18, "#f3f8ff", "bold", width=210)
        mobile.text(x, y + 49, count, 15, "#afc2db", "label")
        mobile.text(x, y + 83, f"{row[1] / row[2]:.3f}×", 31, color, "num")
        mobile.text(x, y + 117, method, 16, "#eef5ff", "bold")
    mobile.save(out, "workloads-narrow")


def arrow(art, path, color=SLATE, width=2, tip=6.7):
    end = np.array(path[-1], float)
    v = end - path[-2]
    d = v / np.linalg.norm(v)
    tail = end - (tip + 0.3) * d
    n = np.array([-d[1], d[0]]) * tip * 0.62
    art.line(path[:-1] + [end - 0.6 * tip * d], color, width)
    art.pen.polygon(
        [tuple(np.rint(p * Q).astype(int)) for p in (end, tail + n, tail - n)], color
    )


def engine(out):
    a = Art(412, "#ffffff")
    t = a.text
    field = "#eaf2f9"
    a.rect(0, 0, 960, 83, "#f7f9fc")
    a.rect(0, 83, 960, 190, field)
    a.line([(0, 83), (960, 83)], GRID)
    t(24, 40, "CPU", 17, SLATE, "label")
    t(113, 28, "Read the TPR", 20, INK, "bold")
    t(113, 55, "Verify zero charge in both states", 17, SLATE)
    t(547, 28, "Replay samples and write snapshots", 20, INK, "bold")
    t(547, 55, "GROMACS writes EDR, log, XTC and CPT files", 17, SLATE)
    t(24, 163, "GPU", 17, BLUE, "label")
    arrow(a, [(184, 69), (184, 125)], BLUE)
    arrow(a, [(793, 125), (793, 69)], BLUE)
    a.rect(100, 125, 166, 80, "#d4e6fc", 8, "#9cc2ee")
    t(183, 151, "Sort beads", 19, INK, "bold", "m")
    t(183, 178, "Build outer list", 17, SLATE, "reg", "m")

    def node(x, y, w, msg):
        a.rect(x, y, w, 47, "#fff", 7, "#a6beda")
        t(x + w * 0.5, y + 22, msg, 18, INK, "bold", "m", w - 18)

    node(325, 105, 150, "Prune if due")
    node(506, 105, 139, "LJ forces")
    node(325, 178, 320, "Bonded forces")
    arrow(a, [(266, 165), (295, 165), (295, 128.5), (325, 128.5)], BLUE)
    arrow(a, [(295, 165), (295, 201.5), (325, 201.5)], BLUE)
    arrow(a, [(475, 128.5), (506, 128.5)], BLUE)
    a.line([(645, 128.5), (671, 128.5), (671, 201.5), (645, 201.5)], BLUE, 2)
    arrow(a, [(671, 165), (703, 165)], BLUE)
    for x in (295, 671):
        a.dot(x, 165, 4, BLUE)
    a.rect(703, 125, 215, 80, "#d4e6fc", 8, "#9cc2ee")
    t(810, 151, "Leapfrog update", 19, INK, "bold", "m")
    t(810, 178, "Thermostat, barostat", 17, SLATE, "reg", "m")
    arrow(a, [(810, 205), (810, 249), (282, 249), (282, 165)], BLUE)
    a.rect(349, 233, 398, 32, field)
    t(
        548,
        248,
        "Reuse positions, velocities and box on the GPU",
        17,
        BLUE,
        "bold",
        "m",
        394,
    )
    t(25, 301, "One CUDA graph per eligible search interval", 20, INK, "bold")
    a.rect(623, 294, 7, 16, JADE, 1)
    a.rect(632, 294, 7, 16, BLUE, 1)
    t(647, 301, "Refresh inner list", 16, SLATE)
    a.rect(794, 298, 10, 10, "#c0ccdd", 1)
    t(813, 301, "Reuse list", 16, SLATE)
    for idx, (n, stride, c) in enumerate(((25, 8, JADE), (50, 10, BLUE))):
        y = 342 + 39 * idx
        t(26, y, "AB"[idx], 17, c, "num")
        t(55, y, f"{n} steps", 17, INK, "bold")
        for k in range(n):
            refresh = (k % stride) == 0
            h = 21 if refresh else 11
            a.rect(148 + 12 * k, y - h / 2, 9, h, c if refresh else "#c0ccdd", 1)
        t(788, y, f"Every {stride} steps", 17, c, "bold")
    a.save(out, "rf-step")


def reciprocal(out):
    """Illustrate the mesh and plot every setup vector in the C03 half-space."""
    a = Art(286, NAVY)
    t = a.text
    a.line([(480, 24), (480, 263)], "#334862")
    t(29, 34, "Stock", 18, ICE, "label")
    t(111, 34, "Particle mesh Ewald", 21, "#f5faff", "bold")
    t(508, 34, "C03", 18, GOLD, "label")
    t(569, 34, "Direct reciprocal sum", 21, "#f5faff", "bold")

    def project(x, y, z):
        return (132 + 81 * x - 55 * z, 149 + 28 * x + 41 * z + 87 * y)

    for side in (-0.5, 0.5):
        for t0 in np.linspace(-0.5, 0.5, 12):
            c = "#25496e" if side == 0.5 else "#477fae"
            for perm in ((0, 1, 2), (1, 0, 2), (0, 2, 1)):

                def edge(t1, t2):
                    return project(*(np.array([t1, t2, side])[list(perm)]))

                a.line([edge(-0.5, t0), edge(0.5, t0)], c, 0.65)
                a.line([edge(t0, -0.5), edge(t0, 0.5)], c, 0.65)
        for x in (-0.5, 0.5):
            for i in range(3):
                pts = [project(*np.roll([side, x, p], i)) for p in (-0.5, 0.5)]
                a.line(pts, "#80c9ff", 1.1)
    for x, y, z in (
        (-0.3, 0.27, -0.5),
        (-0.5, 0.1, -0.3),
        (0.5, -0.25, -0.1),
        (0.1, -0.5, -0.25),
        (-0.1, -0.5, 0.21),
        (0.3, 0.04, 0.5),
    ):
        a.dot(*project(x, y, z), 3.2, "#caf0ff")
    # Sphere radius is the setup product of the wave-number limit and box side.
    # notes/opus_sysC_ewald_design.md §5.1 and FINAL_REPORT_SYSC.md §2
    limit = 0.388981238547 * 21.99803
    n = np.array(
        [
            (x, y, z)
            for x in range(9)
            for y in range(-8, 9)
            for z in range(-8, 9)
            if (x, y, z) > (0, 0, 0) and x * x + y * y + z * z <= limit * limit
        ]
    )
    if len(n) != 1300:
        raise ValueError("C03 half-space count")
    c, s = math.cos(0.62), math.sin(0.62)
    u, v = math.cos(0.29), math.sin(0.29)
    q = n @ np.array([[c, s * v, -s * u], [0, u, v], [s, -c * v, c * u]])
    for x, y, z in q[np.argsort(q[:, 2])]:
        f = (z + 9) / 18
        col = tuple(
            int(a0 + (b0 - a0) * f) for a0, b0 in zip((106, 65, 51), (255, 215, 147))
        )
        a.dot(581 + 10.2 * x, 148 + 10.2 * y, 0.85 + 0.94 * f, col)
    for x, count, description, c, first, second in [
        (233, "128³", "tuned grid", ICE, "192³ in the input", "FFT on a regular mesh"),
        (714, "1,300", "wavevectors", GOLD, "1,156 charged beads", "Compensated sums"),
    ]:
        t(x, 104, count, 31, c, "num")
        t(x, 140, description, 19, "#f9fcff", "bold")
        t(x, 181, first, 17, "#c7d6e7")
        t(x, 207, second, 17, "#c7d6e7")
    t(28, 258, "Grid drawn at reduced density", 15, "#9fb5d2", "label")
    t(509, 258, "All retained half-space vectors", 15, "#9fb5d2", "label")
    a.save(out, "reciprocal-space")
    mobile = Art(572, NAVY, 480)
    for idx in [0, 1]:
        x0 = idx * 480 * Q
        section = a.im.crop((x0 + Q * 2, 0, x0 + 478 * Q, 286 * Q))
        mobile.im.paste(section, (Q * 2, idx * 286 * Q))
    mobile.line([(24, 286), (456, 286)], "#334862")
    mobile.save(out, "reciprocal-space-narrow")


def profiles(out):
    a = Art(262, "#ffffff")
    t = a.text
    with (RF / "profile_kernels.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    # Independent axes for the timed trials, all launches and the LJ/RF subset.
    data = []
    for i, (slow, fast, _) in enumerate(results()[:2]):
        for j, rate in enumerate([slow, fast]):
            sample = [
                r
                for r in rows
                if r["system"] == "AB"[i] and (r["label"] == "stock-port") == (j == 0)
            ]

            def us(terms):
                return sum(int(r["total_ns"]) for r in terms) / 2001e3

            forces = [
                r
                for r in sample
                if "ElecRF_VdwLJ" in r["kernel"] or r["kernel"] in {"lj", "ljI16Kernel"}
            ]
            if sum(int(r["calls"]) for r in forces) != 2001:
                raise ValueError("missing kernel")
            # Both RF inputs use dt = 0.020 ps. Convert ns/day to us/step.
            data.append([0.020e-3 * 86400 * 1e6 / rate, us(sample), us(forces)])
    a.rect(0, 0, 960, 262, PAPER)
    a.rect(0, 0, 368, 262, "#ecf2fc")
    t(121, 21, "TIMED TRIALS", 15, BLUE, "label")
    t(398, 21, "SEPARATE GPU PROFILE", 15, SLATE, "label")
    a.line([(596, 22), (921, 22)], GRID, 1)
    t(24, 53, "µs/step", 16, SLATE, "label")
    for i in range(2):
        y = 108 + 78 * i
        t(25, y - 1, "AB"[i], 20, [JADE, BLUE][i], "num")
        t(54, y - 17, "Stock", 17, SLATE, "bold")
        t(54, y + 14, "V70", 17, [JADE, BLUE][i], "bold")
    columns = [
        ("Elapsed time", 160),
        ("Sum of kernel times", 70),
        ("Nonbonded forces", 40),
    ]
    for j, (label, m) in enumerate(columns):
        x = 121 + 277 * j
        t(x, 52, label, 19, INK, "bold")
        for k in [0, 0.5, 1]:
            xx = x + 160 * k
            a.line([(xx, 77), (xx, 221)], GRID, 0.8)
            t(xx, 239, f"{k * m:g}", 15, SLATE, "label", "m")
        for r, row in enumerate(data):
            y = 91 + 78 * (r // 2) + 31 * (r % 2)
            c = ["#62758b", JADE, "#62758b", BLUE][r]
            a.rect(x, y - 7.5, 160 * row[j] / m, 15, c, 1.5)
            t(x + 231, y, f"{row[j]:.2f}", 17, INK, "label", "r")
    a.save(out, "rf-times")
    narrow_profile(out, data, columns)


def narrow_engine(out):
    a = Art(566, "#eaf2f9", 400)
    t = a.text

    def block(x, y, w, h, label, outline, body):
        a.rect(x, y, w, h, body, 7, outline)
        t(x + w / 2, y + h / 2 - 1, label, 17, INK, "bold", "m", w - 8)

    a.rect(0, 0, 400, 70, PAPER)
    a.rect(0, 334, 400, 232, "#fff")
    t(20, 33, "CPU", 16, SLATE, "label")
    t(101, 21, "Read the TPR", 18, INK, "bold")
    t(101, 45, "Verify both charge states", 16, SLATE)
    t(20, 109, "GPU", 16, BLUE, "label")
    arrow(a, [(200, 58), (200, 87)], BLUE)
    block(81, 87, 238, 43, "Sort and build outer list", GRID, "#d4e6fc")
    a.line([(200, 130), (200, 148)], BLUE, 2)
    for x in (113, 286):
        arrow(a, [(200, 148), (x, 148), (x, 166)], BLUE)
    block(29, 166, 168, 40, "Prune if due", GRID, "#fff")
    arrow(a, [(113, 206), (113, 216)], BLUE)
    block(29, 216, 168, 40, "LJ forces", GRID, "#fff")
    block(216, 166, 140, 90, "Bonded forces", GRID, "#fff")
    a.line([(113, 256), (113, 271), (286, 271), (286, 256)], BLUE, 2)
    arrow(a, [(200, 271), (200, 283)], BLUE)
    block(44, 283, 312, 40, "Leapfrog, thermostat, barostat", GRID, "#d4e6fc")
    arrow(a, [(356, 303), (377, 303), (377, 140), (200, 140)], BLUE)
    t(20, 376, "CPU", 16, SLATE, "label")
    arrow(a, [(200, 323), (200, 348)], BLUE)
    t(89, 361, "GROMACS writes output", 18, INK, "bold")
    t(89, 386, "EDR, log, XTC and CPT", 16, SLATE)
    a.line([(18, 414), (382, 414)], GRID)
    t(19, 437, "Inner-list refreshes in one CUDA graph", 17, INK, "bold")
    for idx, (n, p, c) in enumerate(((25, 8, JADE), (50, 10, BLUE))):
        y = 468 + 51 * idx
        t(19, y, f"{'AB'[idx]}   /   {n} steps", 16, c, "bold")
        t(380, y, f"Every {p} steps", 16, c, "bold", "r")
        for k in range(n):
            h = 15 if k % p == 0 else 8
            a.rect(
                19 + 7.25 * k, y + 20 - h / 2, 5.6, h, c if k % p == 0 else GRID, 0.7
            )
    a.save(out, "rf-step-narrow")


def narrow_profile(out, data, columns):
    a = Art(504, PAPER, 400)
    t = a.text
    a.rect(0, 0, 400, 166, "#ecf2fc")
    for j, (label, m) in enumerate(columns):
        top = j * 166
        t(20, top + 22, label, 18, INK, "bold")
        t(380, top + 22, "µs/step", 15, SLATE, "label", "r")
        for offset in [0, 110, 220]:
            a.line([(95 + offset, top + 41), (95 + offset, top + 150)], GRID, 0.8)
        for r, row in enumerate(data):
            y = top + 53 + r * 25 + (r // 2) * 9
            c = ["#62758b", JADE, "#62758b", BLUE][r]
            if not r % 2:
                t(19, y + 12, "AB"[r // 2], 16, [JADE, BLUE][r // 2], "num")
            t(44, y, "V70" if r % 2 else "Stock", 15, c, "bold")
            a.rect(95, y - 6, 220 * row[j] / m, 12, c, 1)
            t(381, y, f"{row[j]:.2f}", 16, INK, "label", "r")
    a.save(out, "rf-times-narrow")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        type=Path,
        help="Output directory for four figures in wide and narrow layouts",
    )
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    cover(out)
    engine(out)
    narrow_engine(out)
    profiles(out)
    reciprocal(out)


if __name__ == "__main__":
    main()
