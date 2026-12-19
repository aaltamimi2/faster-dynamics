"""Orthographic molecular detail and common flat-tone z-buffer. CPU only."""
import numpy as np
from PIL import Image, ImageColor
from scipy.spatial import cKDTree

from editorial import (
    Canvas,
    arguments,
    records,
    width,
    SCALE,
    AXIS,
    BODY,
    INK,
    EDGE,
    WHITE,
    SURFACE,
    STONE,
    MUTED,
    FAINT,
    MIST,
    SLATE,
    NAVY,
    GOLD,
    STRAW,
    TERRA,
    RUST,
    PEACH,
    SAGE,
)
from evidence import sample, check, save
from frames import gro

# The third tone is the material color. The others denote discrete facets.
TAIL, HEAD, TIP, CHARGE, CL, WATER = STONE, SLATE, SAGE, TERRA, NAVY, MIST
TONES = {
    TAIL: (MUTED, FAINT, STONE, SURFACE),
    HEAD: (EDGE, NAVY, SLATE, MIST),
    TIP: (MUTED, FAINT, SAGE, WHITE),
    CHARGE: (RUST, RUST, TERRA, PEACH),
    CL: (EDGE, INK, NAVY, SLATE),
    GOLD: (RUST, TERRA, GOLD, STRAW),
}
TITLES = ("Skin lipid bilayer", "Neutral micelles", "Ionic micelles")


def unwrap(s, xyz, box):
    """Return intact surfactants in the largest tail-contact component."""
    count, k = (217, 11) if s == "B" else (289, 15)
    group = xyz[: count * k].reshape(count, k, 3)
    group = group - box * np.rint((group - group[:, :1]) / box)
    tails = [0, 1, 2, 3] if s == "B" else [0, 1, 2, 3, 10, 11, 12, 13]
    points = group[:, tails].reshape(-1, 3)
    pairs = sorted(cKDTree(points % box, boxsize=box).query_pairs(0.60))
    adj = [{} for _ in group]
    for i, j in pairs:
        a, b = i // len(tails), j // len(tails)
        if a == b:
            continue
        delta = np.rint((points[i] - points[j]) / box).astype(int)
        adj[a][b] = delta
        adj[b][a] = -delta
    seen, components = {}, []
    for start in range(count):
        if start in seen:
            continue
        seen[start] = np.zeros(3, dtype=int)
        queue = [start]
        for a in queue:
            for b, delta in adj[a].items():
                image = seen[a] + delta
                if b not in seen:
                    seen[b] = image
                    queue.append(b)
                check(np.array_equal(seen[b], image), "percolating component")
        components.append(sorted(queue))
    ids = max(components, key=len)
    mol = np.array([group[i] + box * seen[i] for i in ids]).reshape(-1, 3)
    return mol, ids, k


def bead_colors(s, res, names):
    c = np.full(len(res), TAIL, dtype="<U7")
    c[res == "W"] = WATER
    if s == "A":
        c[np.isin(names, ["COH", "OH1", "AM2", "COOH"])] = HEAD
        c[res == "CHOL"] = GOLD
    elif s == "B":
        c[np.char.startswith(names, "E")] = HEAD
        c[names == "P11"] = TIP
    elif s == "C":
        c[np.isin(names, ["R07", "R08", "R15", "C06", "C09"])] = HEAD
        c[np.char.startswith(names, "Q")] = CHARGE
        c[names == "CL"] = CL
    else:
        c[res == "DMS"] = GOLD
        c[np.char.startswith(names, "P")] = HEAD
    return c


def camera(xyz, az, el):
    a, b = np.deg2rad([az, el])
    x, y, z = xyz.T
    v = -np.sin(a) * x + np.cos(a) * y
    return np.array(
        [np.cos(a) * x + np.sin(a) * y, np.sin(b) * v - np.cos(b) * z, -np.cos(b) * v - np.sin(b) * z]
    ).T


def load_systems():
    """Join by system and reject any missing endpoint or topology site."""
    sets = {}
    for row in records("drift.csv"):
        s = row["system"]
        res, names, xyz, box = gro(sample(s, ".gro"))
        colors = bead_colors(s, res, names)
        check(
            int(row["beads"]) == len(colors)
            and int(row["ns"]) == (20 if s == "C" else 100)
            and np.all(np.isfinite(xyz))
            and np.all(box > 0),
            "invalid endpoint",
        )
        check(np.count_nonzero(colors == WATER) == dict(A=2475, B=65179, C=85570)[s], "water coverage")
        check(
            np.count_nonzero(colors == CL)
            == np.count_nonzero(colors == CHARGE)
            == (578 if s == "C" else 0),
            "ionic stoichiometry",
        )
        sets[s] = (row, res, names, xyz, box, colors)
    check(list(sets) == list("ABC"), "expected three endpoint views")
    return sets


def paint_beads(backdrop, xyz, palette, radii, span, pixels):
    """Orthographic spheres with exact front-depth testing and flat color facets.

    At each covered sample use the front z of the bead, with illumination from
    the upper left. All facets use solid tokens. Only supersampling mixes RGB.
    """
    size = backdrop.width
    check(backdrop.height == size == 2 * pixels and backdrop.mode == "RGB", "supersampled RGB plate")
    out = np.array(backdrop)
    check(len(xyz) == len(palette) == len(radii) and np.isfinite(xyz).all(), "bead coverage")
    zoom = size / span
    centers = xyz * zoom
    centers[:, :2] += size / 2
    radii = radii * zoom
    check(
        np.all(np.abs(centers[:, :2] - size / 2) + radii[:, None] < size / 2),
        "projected bead clipped by the plate",
    )
    depth = np.full((size, size), -np.inf, dtype=np.float32)
    lut = {
        k: np.array([ImageColor.getrgb(v) for v in tones], dtype=np.uint8) for k, tones in TONES.items()
    }
    for (x, y, z), r, c in zip(centers, radii, palette):
        y0, y1 = int(y - r), min(size, int(y + r) + 1)
        x0, x1 = int(x - r), min(size, int(x + r) + 1)
        tile = np.s_[y0:y1, x0:x1]
        a = (np.arange(x0, x1, dtype=np.float32) + 0.5 - x) / r
        b = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - y) / r
        d2 = a * a + b * b
        front = np.sqrt(np.maximum(1 - d2, 0))
        h = z + r * front
        show = (d2 < 1) & (h > depth[tile])
        if not show.any():
            continue
        normal = -0.44 * a - 0.53 * b + 0.725 * front
        edge = min(0.20, 2.3 / r)
        tone = np.where(
            d2 > (1 - edge) ** 2, 0, np.where(normal < 0.09, 1, np.where(normal > 0.88, 3, 2))
        )
        out[tile][show] = lut[c][tone[show]]
        depth[tile][show] = h[show]
    return Image.fromarray(out).resize((pixels, pixels), Image.Resampling.BOX)


def key(c, x, y, color, description):
    """An in-line bead with its textual assignment."""
    if color == WATER:
        for a, b in ((-4, 3), (3, 4), (0, -3)):
            c.dot(x + 7 + a, y - 5 + b, 2.7, MIST, NAVY, 0.75)
    else:
        c.dot(x + 7, y - 5, 6.6, color)
        if color in (CHARGE, CL):
            c.line(x + 3.5, y - 5, x + 10.5, y - 5, WHITE if color == CL else INK)
            if color == CHARGE:
                c.line(x + 7, y - 8.5, x + 7, y - 1.5, INK)
    c.text(x + 23, y, description, BODY)


def color_key(c, y, entries):
    """Wrap a compact textual key. Return the bottom of its final line."""
    rows = [[]]
    used = 0
    for color, label in entries:
        w = 23 + width(label)
        if used + w > c.w - 32:
            rows.append([])
            used = 0
        rows[-1].append((color, label, w))
        used += w + 17
    for items in rows:
        gap = (c.w - 40 - sum(q[2] for q in items)) / max(1, len(items) - 1)
        x = 20 if len(items) > 1 else (c.w - items[0][2]) / 2
        for color, label, w in items:
            key(c, x, y, color, label)
            x += w + gap
        y += 25
    return y - 22


KEY = [
    (TAIL, "Tails"),
    (HEAD, "Polar / linker"),
    (GOLD, "Cholesterol"),
    (TIP, "P11"),
    (CHARGE, "Positive sites"),
]


def gallery(args, narrow=False, sets=None):
    """Draw the unchanged endpoint subsets. This view intentionally omits solvent and ions."""
    if sets is None:
        sets = load_systems()
    c = Canvas(
        args,
        1410 if narrow else 458,
        "Molecular detail at the final saved frame",
        "All membrane lipids and the largest 0.60 nm tail-contact components in "
        "the surfactant cases. Solvent and chloride omitted. All scale bars are 1 nm.",
        narrow,
    )
    if narrow:
        c.text(15, 27, "Endpoint detail without water or chloride", AXIS)
        c.text(15, 51, "B and C use 0.60 nm tail contacts.", BODY, MUTED)
        c.rule(15, 69, 345, 69)
    else:
        c.text(18, 29, "Final frames without water or chloride", AXIS)
        c.text(781, 29, "Largest 0.60 nm tail-contact groups in B and C", BODY, MUTED, "end")
        c.rule(18, 46, 782, 46)
    ids_table = []
    for j, (s, (row, res, names, xyz, box, pal)) in enumerate(sets.items()):
        t = int(row["ns"])
        if s == "A":
            mask = res != "W"
            pos = camera(xyz[mask] % box - box / 2, 17, 11)
            col = pal[mask]
            r = np.full(len(col), 0.238)
            span = 10.0
            text = "All 288 lipids"
            check(len(pos) == 2784, "lipid atoms")
        else:
            mol, ids, k = unwrap(s, xyz, box)
            check(len(ids) == (146 if s == "B" else 31), "endpoint component")
            for i in ids:
                ids_table.append(dict(system=s, ns=t, contact_nm="0.60", molecule_1based=i + 1))
            col = np.tile(pal[:k], len(ids))
            pos = camera(mol - mol.mean(0), 25, 18)
            pos -= (pos.max(0) + pos.min(0)) / 2
            span = np.ceil((np.ptp(pos[:, :2], axis=0).max() + 0.48) * 1.18 * 10) / 10
            r = np.where(col == TAIL, 0.246, np.where(col == CHARGE, 0.267, 0.197))
            text = f"{len(ids)} surfactants"
        x, y, side = (27, 101 + 421 * j, 306) if narrow else (18 + 259 * j, 80, 246)
        if narrow and j:
            c.rule(15, y - 32, 345, y - 32)
        c.head(x, y, s.lower(), ("All membrane lipids", "Neutral aggregate", "Ionic aggregate")[j])
        c.text(x, y + 25, f"{text}  ·  {t} ns", BODY, MUTED)
        size = side * SCALE
        plate = paint_beads(Image.new("RGB", (2 * size, 2 * size), c.bg), pos, col, r, span, size)
        c.image(x, y + 38, side, plate)
        base = y + side + 53
        end = x + side / span
        c.line(x, base, end, base, EDGE, 1.5)
        for a in (x, end):
            c.line(a, base - 4, a, base + 4)
        c.text(end + 8, base + 5, "1 nm", BODY, MUTED)
        c.text(x + side, base + 5, f"{len(col):,} sites", BODY, MUTED, "end")
    save("closeup-selection.csv", ids_table)
    y = 1337 if narrow else 407
    c.rule(18, y, c.w - 18, y)
    color_key(c, y + 27, KEY)
    c.export("closeups")


if __name__ == "__main__":
    gallery(arguments(__doc__))
