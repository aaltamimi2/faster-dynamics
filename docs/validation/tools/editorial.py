"""Small SVG primitives shared by the CPU-only validation figures.

Coordinates are CSS pixels on an 800 or 360 unit artboard. Bars start at
zero and use square corners. All generated marks and plates are opaque.
"""
import argparse
import base64
import csv
import html
import io
import math
import subprocess
from functools import lru_cache
from pathlib import Path

import cairosvg
from PIL import Image, ImageFont

from evidence import DATA, FIG, check

# Conjectures editorial tokens. Pick a real tint rather than mixing inks with alpha.
WHITE, PAPER, SURFACE = "#FFFFFF", "#FAF9F5", "#F0EEE6"
STONE, RULE, FAINT, GRAY = "#DEDCD1", "#D1CFC5", "#B0AEA5", "#87867F"
MUTED, EDGE, INK = "#5E5D59", "#4D4C48", "#1F1E1D"
TERRA, PEACH, RUST = "#E08057", "#FADFCE", "#7B3C20"
SLATE, MIST, NAVY = "#557795", "#CBD9E5", "#37556E"
GOLD, STRAW, SAGE = "#F0D174", "#F8F0C9", "#D5E3C2"
PALETTE = (
    WHITE,
    PAPER,
    SURFACE,
    STONE,
    RULE,
    FAINT,
    GRAY,
    MUTED,
    EDGE,
    INK,
    TERRA,
    PEACH,
    RUST,
    SLATE,
    MIST,
    NAVY,
    GOLD,
    STRAW,
    SAGE,
)
DPI = 300
SCALE = 3
FONT = "Liberation Sans"
SMALL, BODY, AXIS, LABEL, HEAD, LETTER = 14, 15, 16, 17, 19, 21


def arguments(description, *, fixtures=False, charts=False, verify=False):
    p = argparse.ArgumentParser(description=description)
    if fixtures:
        p.add_argument("fixtures", nargs="?", type=Path, help="Seed-317101 fixture root")
    p.add_argument("--mode", choices=["editorial", "print"], default="editorial")
    p.add_argument("--out", type=Path, help="Override figures/ or figures/print/")
    p.add_argument(
        "--masters", action="store_true", help="Also write PDF and plate-embedded molecular SVG files"
    )
    if charts:
        from comparisons import DEFAULT as STOCK_TABLE

        p.add_argument(
            "--rates-stock",
            type=Path,
            default=STOCK_TABLE,
            help="Reviewed tables/table2_performance.csv within its release bundle",
        )
        from stock_screen import DEFAULT as S5_STOCK

        screen = p.add_mutually_exclusive_group()
        screen.add_argument(
            "--screen-stock",
            type=Path,
            default=S5_STOCK,
            help="Reviewed paired_20.tsv with sibling manifest",
        )
        screen.add_argument(
            "--no-screen-stock",
            dest="screen_stock",
            action="store_const",
            const=None,
            help="Render absolute stress rates only",
        )
    if verify:
        p.add_argument(
            "--check",
            action="store_true",
            help="Rebuild in temporary storage and check every existing PNG pixel without replacing files",
        )
    a = p.parse_args()
    if a.out is None:
        a.out = FIG if a.mode == "editorial" else FIG / "print"
    return a


def records(name):
    with (DATA / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def signed(number, digits=6):
    return f"{float(number):+.{digits}f}".replace("-", "−")


def fmt(x):
    check(math.isfinite(x), "nonfinite artwork")
    return f"{x:.4f}".rstrip("0").rstrip(".")


@lru_cache(maxsize=2)
def typeface(bold=False):
    family = FONT + (":style=Bold" if bold else ":style=Regular")
    file = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    font = ImageFont.truetype(file, 100)
    check(
        font.getname()[0] == FONT and ("Bold" in font.getname()[1]) == bold,
        "Install Liberation Sans regular and bold with fontconfig",
    )
    return font


def width(content, size=BODY, bold=False):
    return typeface(bold).getlength(str(content)) * size / 100


def stroke(color, sw, dash):
    if color is None:
        return 'stroke="none"'
    check(color in PALETTE and sw in (0.75, 1, 1.5), "unexpected line style")
    return f'stroke="{color}" stroke-width="{1.5 if dash else sw}"' + (
        ' stroke-dasharray="4 3"' if dash else ""
    )


class Canvas:
    def __init__(self, args, height, title, desc, narrow=False):
        self.w, self.h = (360 if narrow else 800), height
        self.mobile = narrow
        self.args = args
        self.bg = WHITE if args.mode == "print" else PAPER
        self.nodes = [f"<title>{html.escape(title)}</title>", f"<desc>{html.escape(desc)}</desc>"]
        self.boxes = []
        self.lines = []
        self.has_plate = False
        self.rect(0, 0, self.w, height, self.bg, edge=None)

    def text(self, x, y, label, size=BODY, color=INK, align="start", *, bold=False):
        s = str(label)
        check(color in PALETTE and size in (14, 15, 16, 17, 19, 21), s)
        check(
            (bold and size == LETTER and len(s) == 1 and s in "abcdefghijklmnopqrstuvwxyz")
            or (not bold and size != LETTER),
            "only panel letters use bold",
        )
        w = width(s, size, bold)
        x0 = x - {"start": 0, "middle": 0.5, "end": 1}[align] * w
        b = typeface(bold).getbbox(s, anchor="ls")
        y0, y1 = y + b[1] * size / 100, y + b[3] * size / 100
        check(
            x0 >= 7 and x0 + w <= self.w - 7 and y0 >= 5 and y1 <= self.h - 5,
            f"Outside artboard at ({x0:.1f}, {y:.1f}) {s} ({w:.1f} px)",
        )
        for left, top, right, bottom, other in self.boxes:
            check(
                x0 + w + 1 < left or x0 > right + 1 or y1 + 1 < top or y0 > bottom + 1,
                f"Label collision {s!r} ({x0:.1f}, {y:.1f}) with {other!r} ({left:.1f}–{right:.1f})",
            )
        self.boxes.append((x0, y0, x0 + w, y1, s))
        self.nodes.append(
            f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{align}" '
            f'fill="{color}">{html.escape(s,quote=False)}</text>'
        )

    def head(self, x, y, letter, claim):
        if letter:
            self.text(x, y, letter, LETTER, bold=True)
        self.text(x + (23 if letter else 0), y, claim, HEAD)

    def rect(self, x, y, w, h, fill, edge=EDGE, rx=0, sw=1, dash=False):
        check(w > 0 and h > 0 and fill in PALETTE, "invalid rectangle")
        self.nodes.append(
            f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" '
            f'rx="{fmt(rx)}" fill="{fill}" {stroke(edge,sw,dash)}/>'
        )

    def dot(self, x, y, r, fill, edge=EDGE, sw=1):
        check(fill in PALETTE and r > 0, "invalid dot")
        self.nodes.append(
            f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" '
            f'fill="{fill}" {stroke(edge,sw,False)}/>'
        )

    def path(self, d, color=EDGE, sw=1, fill="none", dash=False):
        check(fill in (*PALETTE, "none"), "invalid path fill")
        self.nodes.append(
            f'<path d="{d}" fill="{fill}" stroke-linejoin="round" ' f"{stroke(color,sw,dash)}/>"
        )

    def line(self, x1, y1, x2, y2, color=EDGE, sw=1, dash=False):
        if x1 == x2 or y1 == y2:
            self.lines.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        self.path(f"M{fmt(x1)} {fmt(y1)} L{fmt(x2)} {fmt(y2)}", color, sw, dash=dash)

    def rule(self, x1, y1, x2, y2):
        self.line(x1, y1, x2, y2, RULE, 0.75)

    def arrow(self, x, y, X, Y, color=EDGE):
        length = math.hypot(X - x, Y - y)
        check(length >= 8, "arrow segment too short")
        a, b = (X - x) / length, (Y - y) / length
        i, j = X - 7 * a, Y - 7 * b
        self.line(x, y, i, j, color)
        self.path(
            f"M{fmt(X)} {fmt(Y)} L{fmt(i-3.6*b)} {fmt(j+3.6*a)} " f"L{fmt(i+3.6*b)} {fmt(j-3.6*a)} Z",
            None,
            fill=color,
        )

    def badge(self, x, y, word, fill, icon=None):
        """An outlined status tag. Pass/fail glyphs are paths, not font glyphs."""
        w = math.ceil(width(word, SMALL)) + (32 if icon else 16)
        self.rect(x, y - 15, w, 22, fill, rx=3)
        if icon:
            check(icon in ("pass", "fail"), "badge status")
            if icon == "pass":
                self.path(f"M{x+6} {y-4} l3 4 l7 -9", EDGE, 1.5)
            else:
                self.path(f"M{x+7} {y-8} l8 8 m0 -8 l-8 8", RUST, 1.5)
        self.text(x + (23 if icon else 8), y + 1, word, SMALL)
        return x + w

    def image(self, x, y, size, plate):
        check(plate.mode == "RGB" and plate.width == plate.height, "opaque square plate required")
        buf = io.BytesIO()
        plate.save(buf, format="PNG")
        raw = base64.b64encode(buf.getvalue()).decode("ascii")
        self.nodes.append(
            f'<image x="{fmt(x)}" y="{fmt(y)}" width="{fmt(size)}" height="{fmt(size)}" '
            f'xlink:href="data:image/png;base64,{raw}"/>'
        )
        self.has_plate = True

    def export(self, name):
        for left, top, right, bottom, s in self.boxes:
            for x0, y0, x1, y1 in self.lines:
                check(
                    left >= x1 + 1 or top >= y1 + 1 or right <= x0 - 1 or bottom <= y0 - 1,
                    f"{name} rule {x0:.1f},{y0:.1f}–{x1:.1f},{y1:.1f} intersects {s!r}",
                )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" '
            f'font-family="{FONT}, Arial, sans-serif" role="img">\n'
            + "\n".join(self.nodes)
            + "\n</svg>\n"
        ).encode()
        stem = name + ("-narrow" if self.mobile else "")
        self.args.out.mkdir(parents=True, exist_ok=True)
        path = self.args.out / stem
        png = cairosvg.svg2png(bytestring=svg, scale=SCALE)
        with Image.open(io.BytesIO(png)) as im:
            check(im.size == (SCALE * self.w, SCALE * self.h), "render scale")
            im.convert("RGB").save(path.with_suffix(".png"), dpi=(DPI, DPI), compress_level=8)
        if not self.has_plate or self.args.masters:
            path.with_suffix(".svg").write_bytes(svg)
        if self.args.masters:
            cairosvg.svg2pdf(bytestring=svg, write_to=str(path.with_suffix(".pdf")))
        print(stem, self.args.mode, f"{self.w}x{self.h}", len(self.boxes), "labels")
