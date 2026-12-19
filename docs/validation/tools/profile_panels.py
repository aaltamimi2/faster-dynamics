"""Measured kernels in dependency order. Wall clocks are given their own axes."""

from editorial import (
    Canvas,
    AXIS,
    BODY,
    SMALL,
    MIST,
    MUTED,
    TERRA,
    RUST,
    NAVY,
    EDGE,
)
from evidence import ROOT, check
from measurements import neutral, GROUPS, timed, ionic


def cost(x):
    return "—" if x is None else "<0.001" if x < 0.001 else f"{x:.3f}"


def elapsed(c, x, y, w, s, ref, patch, cap):
    a, b, _ = timed(s, ref)
    values = [1728 / a, 1728 / b]
    for i, (label, fill, ink, v) in enumerate(
        zip(("Stock", patch), (MIST, TERRA), (NAVY, RUST), values)
    ):
        r = y + 28 * i
        c.text(x, r + 5, label, BODY, ink)
        c.rect(x + 58, r - 7, (w - 128) * v / cap, 14, fill)
        c.text(x + w, r + 5, f"{v:.3f}", AXIS, ink, "end")


def neutral_panel(c, x, y, s, profile):
    # Common GPU-kernel axis across both systems, separate clocks from the top rows.
    width = 330 if c.mobile else 363
    right = x + width
    label = "Bilayer" if s == "A" else "Neutral micelles"
    version = "v2026.4" if s == "A" else "main"
    c.head(x, y, s.lower(), label)
    c.text(right, y, "Stock " + version.removeprefix("v"), BODY, NAVY, "end")
    c.text(x, y + 31, "Elapsed time  ·  µs/step", AXIS)
    elapsed(c, x, y + 57, width, s, version, "V70", 160)
    c.rule(x, y + 109, right, y + 109)
    c.text(x, y + 136, "GPU kernels  ·  µs/step", AXIS)
    c.text(right, y + 136, "2,001 evaluations", SMALL, MUTED, "end")
    c.text(x, y + 165, "Operation", SMALL, MUTED)
    col1 = right - 69
    c.text(col1, y + 165, "Stock", BODY, NAVY, "end")
    c.text(right, y + 165, "V70", BODY, RUST, "end")
    start, span = x + 126, width - 256
    for tick in (0, 20, 40):
        c.text(start + span * tick / 40, y + 165, tick, SMALL, MUTED, "middle")
    for i, stage in enumerate(GROUPS):
        r = y + 190 + 29 * i
        c.text(x, r + 5, stage, SMALL if c.mobile else BODY)
        for j, (arm, fill, ink, col) in enumerate(
            zip(("Stock", "V70"), (MIST, TERRA), (NAVY, RUST), (col1, right))
        ):
            v = profile[s, arm].get(stage)
            c.text(col, r + 5, cost(v), SMALL, ink, "end")
            if v is not None:
                c.rect(
                    start,
                    r - 9 + 10 * j,
                    span * v / 40,
                    8,
                    fill,
                    edge=EDGE if v > 0.25 else None,
                    sw=0.75,
                )
        if i in (2, 4, 8):
            c.rule(x, r + 14, right, r + 14)
    c.rule(x, y + 497, right, y + 497)
    c.text(x, y + 520, "Kernel sum", AXIS)
    for col, arm, ink in ((col1, "Stock", NAVY), (right, "V70", RUST)):
        c.text(col, y + 520, cost(sum(profile[s, arm].values())), BODY, ink, "end")


def stepcost(opts, m):
    prof = neutral()
    c = Canvas(
        opts,
        1626 if m else 959,
        "The neutral MD step, from stock to V70",
        "Matched elapsed time and all GPU kernels. Early stock CPU accounting is a "
        "separate clock. A uses 2026.4 and B uses development main on a 4070 Ti SUPER.",
        m,
    )
    x = 15 if m else 20
    end = c.w - x
    c.head(
        x,
        30,
        None,
        "Stock and V70 on the same GPU" if m else "Stock and V70 on one RTX 4070 Ti SUPER",
    )
    c.text(
        x,
        56,
        (
            "RTX 4070 Ti SUPER  ·  20 fs timestep"
            if m
            else "20 fs timestep  ·  Separate timing and profiling runs  ·  Smaller values are faster"
        ),
        BODY,
        MUTED,
    )
    neutral_panel(c, x, 94, "A", prof)
    neutral_panel(c, x if m else 417, 679 if m else 94, "B", prof)
    if m:
        c.rule(x, 645, end, 645)
    else:
        c.rule(399, 77, 399, 620)
    y = 1231 if m else 642
    c.rule(x, y, end, y)
    c.head(x, y + 33, "c", "Where stock spent CPU time")
    if not m:
        c.text(end, y + 33, "Earlier locked runs  ·  µs/step", BODY, MUTED, "end")
    # Rounded, published wallcycle values. Reject stale manual transcriptions.
    src = (ROOT / "docs/RF_CHANGES_EXPLAINED.md").read_text(encoding="utf-8")
    blocks = (
        (
            "A  ·  Bilayer",
            (
                ("Launch, wait, copies, rest", 46.72),
                ("LINCS", 26.35),
                ("Outer search", 9.04),
                ("Leap-frog and scaling", 6.84),
                ("Construct virtual sites", 6.66),
                ("Spread forces", 6.42),
            ),
        ),
        (
            "B  ·  Neutral micelles",
            (
                ("Wait for state copy", 64.53),
                ("Wait for pair forces", 21.36),
                ("GPU launches", 21.19),
                ("Outer search", 20.57),
                ("Coordinate and force buffers", 9.31),
                ("Kinetic energy and coupling", 7.89),
            ),
        ),
    )
    for i, (name, records) in enumerate(blocks):
        left = x + (0 if not i or m else 397)
        yy = y + (60 if not m else 62 + i * 144)
        w = 330 if m else 363
        c.text(left, yy, name, BODY, NAVY)
        for j, (title, v) in enumerate(records):
            check(f"{v:.2f}" in src, "stock wallcycle transcription")
            r = yy + 22 + j * (19 if m else 22)
            c.text(left, r, title, SMALL)
            c.rect(left + 199, r - 9, (w - 253) * v / 65, 9, MIST)
            c.text(left + w, r, f"{v:.2f}", SMALL, NAVY, "end")
    if m:
        c.text(x, 1581, "Earlier stock runs in c. CPU waits overlap", BODY, MUTED)
        c.text(x, 1603, "GPU work. A dash means no separate kernel.", BODY, MUTED)
    else:
        c.rule(x, 861, end, 861)
        c.text(
            x,
            888,
            "A dash means no separate kernel. Fused work appears once under the kernel that executes it.",
            BODY,
        )
        c.text(
            x,
            911,
            "Panel c shows the six largest reported CPU categories per system. Waits include GPU work.",
            BODY,
        )
        c.text(
            x,
            934,
            "Kernel durations overlap. Only the elapsed rows measure total step time.",
            BODY,
            RUST,
        )
    c.export("stepcost")


def charged(opts, m):
    a, b = ionic()
    c = Canvas(
        opts,
        1013 if m else 724,
        "The ionic step, from the PME grid to sparse Ewald",
        "All Nsight groups on stock main and C03. Accounting for simultaneous work "
        "converts the kernel sum to busy time. Elapsed rates use separate runs.",
        m,
    )
    x = 15 if m else 20
    end = c.w - x
    c.head(
        x, 31, "a", "An ionic step on the GPU" if m else "The ionic step on one RTX 4070 Ti SUPER"
    )
    c.text(
        x,
        57,
        (
            "Stock main vs C03  ·  µs/step"
            if m
            else "Stock main against C03  ·  µs/step  ·  Lower is faster  ·  Three timing trials per arm"
        ),
        BODY,
        MUTED,
    )
    elapsed(c, x, 85, end - x, "C", "main", "C03", 450)
    c.rule(x, 141, end, 141)
    c.head(x, 173, "b", "What each solver computes" if m else "Every measured GPU kernel group")
    if not m:
        c.text(end, 173, "1,000 profiled intervals per run", BODY, MUTED, "end")
    order = (
        ("Pack coordinates", None, "pack"),
        ("Search and prune", None, "search_prune"),
        ("Particle pairs", "PP", None),
        ("Lennard-Jones", None, "LJ"),
        ("Bonded", None, "bonded"),
        ("Spread and gather", "PME_spread_gather", None),
        ("Fourier transforms", "FFT", None),
        ("Mesh solve", "PME_solve", None),
        ("Sparse real space", None, "sparse"),
        ("Reciprocal sum", None, "reciprocal"),
        ("Coupling", "coupling", "coupling"),
        ("Other", "other", "other"),
    )
    u, v = (145, 201) if m else (220, 566)
    left = 265 if m else 665
    for col, word, color in ((x, "Kernel group", MUTED), (left, "Stock", NAVY), (end, "C03", RUST)):
        c.text(col, 204, word, BODY, color, "start" if col == x else "end")
    for tick in ((0, 170) if m else (0, 50, 100, 150)):
        c.text(u + (v - u) * tick / 170, 204, tick, SMALL, MUTED, "middle")
    for i, (name, s, p) in enumerate(order):
        y = 232 + (32 if m else 24) * i
        c.text(x, y, name, SMALL if m else BODY)
        for j, (source, k, fill, ink, col) in enumerate(
            zip((a, b), (s, p), (MIST, TERRA), (NAVY, RUST), (left, end))
        ):
            val = source["groups"][k]["us_step"] if k else None
            if val:
                c.rect(u, y - 12 + 9 * j, (v - u) * val / 170, 7, fill, sw=0.75)
            c.text(col, y, cost(val), BODY, ink, "end")
        if i in (4, 7, 9):
            c.rule(x, y + (15 if m else 11), end, y + (15 if m else 11))
    yy = 616 if m else 511
    c.rule(x, yy, end, yy)
    c.head(x, yy + 32, "c", "Why the times do not add up")
    for i, (name, key) in enumerate(
        (
            ("Sum of kernels", "kernel_sum_us"),
            ("Subtract overlap", "overlapped_us"),
            ("GPU kernels active", "kernel_busy_us"),
            ("Add gaps", "no_kernel_us"),
            ("Profiled step", "gpu_interval_us"),
        )
    ):
        y = yy + 64 + (29 if m else 23) * i
        c.text(x, y, name, BODY)
        for trace, col, ink in ((a, left, NAVY), (b, end, RUST)):
            c.text(col, y, cost(trace[key]), BODY, ink, "end")
        if not m and i in (0, 2, 4):
            for j, (source, fill) in enumerate(zip((a, b), (MIST, TERRA))):
                c.rect(u, y - 13 + 10 * j, (v - u) * source[key] / 450, 8, fill, sw=0.75)
    if m:
        for i, txt in enumerate(
            (
                "1,000 intervals per trace. The stock pair",
                "kernel includes real-space Coulomb.",
                "Sparse real space includes charge setup.",
                "A dash means no separate group.",
                "Several operations overlap in time.",
                "Panel a uses independent timing runs.",
            )
        ):
            c.text(x, 845 + 24 * i, txt, BODY, MUTED)
    else:
        c.text(
            x,
            696,
            "Stock pair forces include Coulomb. Sparse real space includes setup. A dash means no separate group.",
            SMALL,
            MUTED,
        )
    c.export("charged")
