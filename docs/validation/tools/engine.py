"""Figure 2. The neutral dependency graph and the separate solver decisions."""
import math

from editorial import (
    Canvas,
    arguments,
    BODY,
    AXIS,
    LABEL,
    SMALL,
    SURFACE,
    WHITE,
    MIST,
    NAVY,
    SAGE,
    EDGE,
    RUST,
    PEACH,
    TERRA,
    MUTED,
    STONE,
    GOLD,
    STRAW,
    SLATE,
)


def document(c, x, y, out=False):
    c.path(f"M{x-10} {y-14} h13 l7 7 v21 h-20 Z", fill=MIST)
    c.path(f"M{x+3} {y-14} v7 h7")
    if out:
        c.path(f"M{x-7} {y+6} l3 -5 l4 3 l3 -6 l4 4", NAVY, 1.5)
    else:
        c.path(f"M{x-6} {y-2} h12 m-12 5 h12 m-12 5 h7", NAVY)


def neighbors(c, x, y):
    c.path(f"M{x-19} {y} a19 19 0 1 0 38 0 a19 19 0 1 0 -38 0", EDGE, dash=True)
    for i, j in [(-7, -9), (-10, 8), (12, 6), (9, -9)]:
        c.line(x, y, x + i, y + j)
        c.dot(x + i, y + j, 3.5, SAGE)
    c.dot(x, y, 5, TERRA)


def force(c, x, y, bonded):
    if bonded:
        c.path(f"M{x-13} {y+4} l13 -9 l13 9", EDGE, 1.5)
        for i, j in [(-13, 4), (0, -5), (13, 4)]:
            c.dot(x + i, y + j, 4, GOLD)
    else:
        c.dot(x - 8, y, 5, WHITE)
        c.dot(x + 8, y, 5, WHITE)
        c.arrow(x - 13, y, x - 22, y)
        c.arrow(x + 13, y, x + 22, y)


def move(c, x, y):
    c.dot(x - 15, y + 5, 6, WHITE)
    c.arrow(x - 9, y + 3, x + 8, y - 3)
    c.dot(x + 15, y - 5, 6, TERRA)


def ring(c, x, y):
    for i in range(8):
        a = i * math.pi / 4
        c.rect(
            x + 13 * math.cos(a) - 3.5,
            y + 13 * math.sin(a) - 3.5,
            7,
            7,
            GOLD if i == 6 else MIST if i < 6 else STONE,
        )


def pair(c, x, y, w, bonded):
    c.rect(x, y, w, 36, STRAW, rx=5)
    force(c, x + 28, y + 18, bonded)
    c.text(x + 55, y + 24, "Bonded" if bonded else "LJ pairs", AXIS)


def flow_wide(c):
    c.head(20, 30, "a", "CUDA graphs replay the neutral step on the GPU")
    document(c, 45, 70)
    c.text(69, 68, "Host checks the input", LABEL, NAVY)
    c.text(69, 88, "Topology, box and schedule", BODY, MUTED)
    document(c, 592, 70, True)
    c.text(614, 68, "Host writes files", LABEL, NAVY)
    c.text(614, 88, "At scheduled output", BODY, MUTED)
    c.rect(20, 109, 760, 168, SURFACE, rx=8)
    c.text(300, 129, "GPU-resident work", SMALL, MUTED, "middle")
    c.arrow(102, 94, 102, 139)
    c.arrow(687, 139, 687, 95)
    c.line(406, 142, 406, 70)
    c.arrow(406, 70, 577, 70)
    c.text(491, 62, "Trajectory frames", BODY, NAVY, "middle")
    c.rect(34, 142, 136, 86, WHITE, rx=5)
    neighbors(c, 102, 167)
    c.text(102, 204, "Build and prune", AXIS, align="middle")
    c.text(102, 221, "neighbor lists", BODY, MUTED, "middle")
    c.path("M170 185 H184 M184 160 V210")
    c.dot(184, 185, 2.3, EDGE)
    for i in range(2):
        c.arrow(184, 160 + 50 * i, 197, 160 + 50 * i)
        pair(c, 200, 142 + 50 * i, 132, bool(i))
    c.path("M332 160 H349 V210 H332")
    c.dot(349, 185, 2.3, EDGE)
    c.arrow(349, 185, 365, 185)
    c.rect(368, 142, 189, 86, PEACH, rx=5)
    move(c, 463, 163)
    c.text(463, 191, "Leap-frog update", LABEL, align="middle")
    c.text(463, 213, "Constraints and coupling", BODY, align="middle")
    c.arrow(557, 185, 604, 185)
    c.rect(607, 142, 159, 86, WHITE, rx=5)
    ring(c, 687, 165)
    c.text(687, 202, "Energy records", AXIS, align="middle")
    c.text(687, 220, "FP64 ring buffer", BODY, MUTED, "middle")
    c.path("M463 228 V254 H439 M125 254 H102 V246")
    c.arrow(102, 246, 102, 231)
    c.text(282, 259, "Positions and velocities feed the next step", BODY, RUST, "middle")
    c.text(
        20, 303, "Outer list rebuilds every 25 steps on A and 50 on B. Pruning runs more often.", AXIS
    )
    c.rule(20, 324, 780, 324)
    c.rule(390, 342, 390, 509)


def flow_mobile(c):
    c.head(15, 29, "a", "CUDA graphs replay neutral steps")
    document(c, 34, 71)
    c.text(56, 67, "Host checks the input", LABEL, NAVY)
    c.text(56, 87, "Topology, box and schedule", BODY, MUTED)
    c.rect(15, 108, 330, 365, SURFACE, rx=8)
    c.text(284, 128, "GPU", SMALL, MUTED, "middle")
    c.arrow(130, 94, 130, 132)
    c.rect(33, 135, 238, 57, WHITE, rx=5)
    neighbors(c, 61, 163)
    c.text(91, 159, "Build and prune", LABEL)
    c.text(91, 179, "neighbor lists", BODY, MUTED)
    c.path("M152 192 V208 H91 M152 208 H230")
    for i in range(2):
        x = 91 + 139 * i
        c.arrow(x, 208, x, 223)
        pair(c, x - 65, 226, 130, bool(i))
    c.path("M91 262 V277 H230 V262")
    c.arrow(152, 277, 152, 291)
    c.rect(33, 294, 238, 60, PEACH, rx=5)
    move(c, 61, 323)
    c.text(92, 318, "Leap-frog update", LABEL)
    c.text(92, 339, "Constraints and coupling", BODY)
    c.path("M271 324 H318 V163 H288")
    c.arrow(288, 163, 274, 163)
    c.text(54, 379, "Frames", SMALL, NAVY)
    c.path("M44 354 V387 H24 V480 H34")
    c.arrow(34, 480, 34, 495)
    c.text(166, 379, "Reuse state next step", BODY, RUST)
    c.arrow(152, 354, 152, 391)
    c.rect(33, 394, 238, 59, WHITE, rx=5)
    ring(c, 61, 423)
    c.text(91, 420, "Energy records", LABEL)
    c.text(91, 440, "FP64 ring buffer", BODY, MUTED)
    c.arrow(152, 453, 152, 489)
    document(c, 34, 512, True)
    c.text(56, 506, "Host writes scheduled output", LABEL, NAVY)
    c.text(16, 550, "Outer lists refresh every 25 steps on A", AXIS)
    c.text(16, 571, "and 50 on B. Pruning runs more often.", AXIS)
    c.rule(15, 592, 345, 592)


def mesh(c, x, y):
    c.rect(x, y - 18, 36, 36, WHITE)
    for i in (9, 18, 27):
        c.line(x + i, y - 18, x + i, y + 18, SLATE, 0.75)
        c.line(x, y - 18 + i, x + 36, y - 18 + i, SLATE, 0.75)
    ions(c, x, y)


def ions(c, x, y):
    for i, j, sign in ((9, 6, "+"), (25, -8, "−")):
        c.dot(x + i, y + j, 7, TERRA if sign == "+" else MIST)
        c.path(f"M{x+i-3.5} {y+j} h7", EDGE)
        if sign == "+":
            c.path(f"M{x+i} {y+j-3.5} v7", EDGE)


def charges(c, x, y):
    for i in range(5):
        a = x + i * 29
        c.dot(a, y, 11, WHITE)
        c.text(a, y + 5, "0", AXIS, MUTED, "middle")


def routes(c):
    x, y = (15, 623) if c.mobile else (20, 357)
    c.head(x, y, "b", "A and B have no charged beads")
    charges(c, x + 12, y + 42)
    c.arrow(x + 149, y + 42, x + 177, y + 42)
    c.badge(x + 184, y + 46, "RF terms vanish", SAGE)
    c.text(x, y + 92, "Every bead has zero charge in both", AXIS)
    c.text(x, y + 114, "topology states. Lennard-Jones and", AXIS)
    c.text(x, y + 136, "bonded interactions remain active.", AXIS)
    if c.mobile:
        c.rule(15, 786, 345, 786)
    x, y = (15, 817) if c.mobile else (413, 357)
    c.head(x, y, "c", "C has 1,156 charged beads")
    mesh(c, x + 2, y + 42)
    c.text(x + 47, y + 47, "Stock PME", BODY, NAVY)
    ions(c, x + 165, y + 42)
    c.text(x + 205, y + 47, "Sparse Ewald", BODY, RUST)
    c.text(x, y + 89, "Sparse Ewald replaces the grid with", AXIS)
    c.text(x, y + 111, "explicit sums over charged sites.", AXIS)
    stop = c.badge(x, y + 140, "C04-D", PEACH)
    c.text(stop + 10, y + 141, "Drift and restart tests failed", BODY, RUST)


def draw(args, narrow):
    c = Canvas(
        args,
        986 if narrow else 535,
        "Step replay and solver eligibility",
        "Host checks and output surround a recurring GPU dependency graph. A and B "
        "have zero bead charges. C uses a different electrostatic solver.",
        narrow,
    )
    (flow_mobile if narrow else flow_wide)(c)
    routes(c)
    c.export("engine")


if __name__ == "__main__":
    options = arguments(__doc__)
    for narrow in (False, True):
        draw(options, narrow)
