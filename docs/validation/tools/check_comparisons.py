"""Match rendered labels and geometry to the original row identities, in display order."""

from collections import Counter
from statistics import median

from editorial import MIST, SAGE, PEACH, TERRA, WHITE, fmt, signed
from evidence import GPU, ORDER, check
from pilot_data import physics


def labels(root):
    return [(n.text, float(n.get("x")), float(n.get("y"))) for n in root.findall("{*}text")]


def row(values, y, wanted, what, height=0):
    visible = Counter(t for t, _, h in values if y <= h <= y + height)
    missing = Counter(wanted) - visible
    check(not missing, f"{what} missing or misassigned {list(missing)}")


def close(a, b):
    return abs(float(a) - b) < 0.0001


def segment(paths, x, y, z, w, what):
    check(f"M{fmt(x)} {fmt(y)} L{fmt(z)} {fmt(w)}" in paths, what)


def throughput(root, m, data):
    records, pairs = data
    values = labels(root)
    paths = {n.get("d") for n in root.findall("{*}path")}
    fields = {t: u for t, u, _ in values if t in ("0", "50", "100", "150")}
    left = fields["0"]
    scale = (fields["150"] - left) / 150
    check(
        scale > 0 and all(close(fields[str(i)], left + i * scale) for i in (50, 100)),
        "throughput ticks",
    )
    bars = [
        r
        for r in root.findall("{*}rect")
        if r.get("x") == fmt(left) and r.get("height") in {"7", "9", "12"}
    ]
    check(
        len(bars) == 40 and len(records) == 18 and len(pairs) == 20, "expected 20 stock and patch bars"
    )
    check(any("3.68×" in t and "lower bound" in t for t, _, _ in values), "H100 CPU qualification")
    for j, (h, s) in enumerate((h, s) for s in ORDER for h in GPU):
        key = h, s
        obs = records.get(key)
        pair = pairs[key]
        a, b = bars[2 * j : 2 * j + 2]
        y = float(b.get("y"))
        patch = float(obs["median_us_day"]) if obs else pair.patch
        same = h in ("K1", "R1")
        check(
            a.get("height") == "7"
            and close(a.get("y"), y - 10)
            and a.get("fill") == (MIST if same else WHITE)
            and b.get("fill") == (TERRA if obs else PEACH)
            and b.get("height") == ("12" if obs else "9")
            and close(a.get("width"), pair.stock * scale)
            and close(b.get("width"), patch * scale),
            f"{key} bar scale or cell assignment",
        )
        if obs:
            low, high = [float(obs[k + "_us_day"]) for k in ("min", "max")]
            limits = f"{low:.2f} – {high:.2f}"
            segment(paths, left + low * scale, y + 6, left + high * scale, y + 6, f"{key} whisker")
        else:
            limits = "Unscheduled"
        host = "Same" if same else "Other"
        if key == ("H1", "A"):
            host += " · CPU"
        elif not obs:
            host += " · extra"
        elif same:
            host += f" · {pair.n}"
        rates = [f"{pair.stock:.2f} / {patch:.2f}"] if m else [f"{pair.stock:.2f}", f"{patch:.2f}"]
        ratio = f"{pair.ratio:.{3 if pair.matched else 2}f}×"
        row(values, y + 5, [GPU[h], *rates, host, limits, ratio], str(key), 21 if m else 0)


def paired(root, m, pairs, binary):
    values = labels(root)
    paths = {n.get("d") for n in root.findall("{*}path")}
    text = "\n".join(t for t, _, _ in values)
    check(
        not any(k in text for k in ("V70", "C03", "V72D"))
        and all(
            k in text
            for k in (
                "V71.4",
                "V71.3",
                "C04-C",
                "C04-D",
                "AUDIT.md",
                "4090",
                "5090",
                "4080 SUPER",
                "4070 Ti SUPER",
            )
        ),
        "headline scope",
    )
    ticks = {t: u for t, u, _ in values if t in {"0×", "1×", "4×", "8×", "12×"}}

    def coord(v):
        return ticks["0×"] + v * (ticks["12×"] - ticks["0×"]) / 12

    check(all(close(ticks[str(i) + "×"], coord(i)) for i in (1, 4, 8)), "paired scale")
    dots = root.findall("{*}circle")
    marks = [r for r in root.findall("{*}rect") if r.get("width") == r.get("height") == "8"]
    check(len(dots) == 9 and len(marks) == 5, "headline mark count")

    def check_row(y, a, b, q, rep, name, extras):
        nums = [f"{a:.2f}  /  {b:.2f}"] if m else [f"{a:.2f}", f"{b:.2f}"]
        row(
            values,
            y - 16 if m else y + 5,
            [name, *nums, *extras, f"{q:.{3 if rep else 2}f}×"],
            "paired rate",
            21 if m else 0,
        )
        segment(paths, coord(1), y - 4, coord(1), y + 4, "paired parity tick")

    names = dict(
        zip(ORDER, ("A  Bilayer", "B  Neutral micelles", "W  Water", "M  DMSO", "Y  Branched"))
    )
    keys = [(h, s) for h in ("R1", "K1") for s in ORDER if pairs[h, s].matched]
    check(len(keys) == 9, "repeated timings")
    for dot, key in zip(dots, keys):
        p = pairs[key]
        y = float(dot.get("cy"))
        check(
            close(dot.get("cx"), coord(p.ratio)) and dot.get("fill") == TERRA, "paired ratio position"
        )
        segment(paths, coord(p.low), y, coord(p.high), y, "paired 95% interval")
        check_row(
            y,
            p.stock,
            p.patch,
            p.ratio,
            True,
            names[key[1]],
            [] if m else [f"{p.low:.3f} – {p.high:.3f}"],
        )
    singles = [(r.stock, r.patch, r.ratio) for r in binary] + [r[3:6] for r in physics()]
    captions = [
        "1345 / 1369  ·  RF",
        "DTAB / SDS  ·  C04-C",
        "A  Bilayer  ·  P4",
        "A  Bilayer  ·  P8",
        "B  Neutral  ·  P10",
    ]
    for i, ((s, p, q), box) in enumerate(zip(singles, marks)):
        check(
            close(box.get("x"), coord(q) - 4) and box.get("fill") == MIST, "paired single-run position"
        )
        score = [] if i < 2 else ["15/15" if i == 4 else "FAIL"]
        check_row(float(box.get("y")) + 4, s, p, q, False, captions[i], score)


def pilots(xml, m, pure, binary):
    speed, energy, structure = (xml["solubilization-" + k] for k in ("speed", "energies", "structure"))
    series = pure + binary
    sv, ev, tv = map(labels, (speed, energy, structure))

    def positions(values):
        codes = {o.short for o in series}
        ordered = [(t, y) for t, x, y in values if t in codes]
        check([t for t, y in ordered[:22]] == [o.short for o in series], "pilot order")
        return [y for t, y in ordered[:22]]

    rates, terms, shapes = map(positions, (sv, ev, tv))
    stext = "\n".join(t for t, u, y in sv)
    check(
        sum(t == "Retry" for t, _, _ in sv) == 4
        and all(f"{median(o.ratio for o in g):.2f}×" in stext for g in (pure, pure[:4], pure[4:])),
        "pilot medians or retries",
    )
    check(any(signed(binary[1].coulomb, 1) + " kJ/mol" in t for t, u, y in ev), "Coulomb sum")
    stock = [r for r in speed.findall("{*}rect") if r.get("height") == "8"]
    patch = [n for n in speed.findall("{*}circle") if float(n.get("cy")) > 100]
    flags = [r for r in energy.findall("{*}rect") if r.get("height") == "21"]
    pot = energy.findall("{*}circle")
    dots = structure.findall("{*}circle")
    check(
        len(stock) == len(patch) == len(flags) == 22
        and len(dots) == 20
        and len(pot) == (0 if m else 22),
        "pilot marks",
    )
    left, right = (115, 266) if m else (196, 484)
    xscale = (right - left) / 100
    for j, v in enumerate(series):
        code = v.short
        ry = rates[j]
        printed = [f"{v.stock:.2f} / {v.patch:.2f}"] if m else [f"{v.stock:.2f}", f"{v.patch:.2f}"]
        expected = [f"{v.ns} ns" if m else str(v.ns), *printed, f"{v.ratio:.2f}×"]
        if v.prior_abort != "none":
            expected.append("Retry")
        if v.structure:
            expected.append(v.build)
        row(sv, ry, expected, code + " timing", 20 if m else 0)
        check(
            close(stock[j].get("x"), left + v.stock * xscale - 4)
            and close(stock[j].get("y"), ry - 9)
            and close(patch[j].get("cx"), left + v.patch * xscale)
            and close(patch[j].get("cy"), ry - 5),
            code + " speed marks",
        )
        flag = "Both" if len(v.failed) == 2 else next(iter(v.failed), "Met")
        vals = [signed(a, 4) for a in (v.rho, v.pot, v.lj)] + [signed(a, 3) for a in (v.bond, v.angle)]
        row(
            ev,
            terms[j],
            [str(v.end), signed(v.dt, 2), signed(v.dp, 2), flag, *vals],
            code + " terms",
            22 if m else 1,
        )
        check(
            flags[j].get("fill") == (PEACH if v.failed else SAGE)
            and close(flags[j].get("y"), terms[j] - 15),
            code + " flag",
        )
        if not m:
            check(
                close(pot[j].get("cx"), 379 + 660 * v.pot) and close(pot[j].get("cy"), terms[j] - 5),
                code + " potential",
            )
        if not v.structure:
            y = shapes[j]
            ax, bx = (34, 188) if m else (347, 550)
            row(
                tv,
                y,
                [str(v.ns), f"{v.prior:.4f}", f"{v.box:.4f}", signed(v.rel_box, 4), f"{v.drift:.3f}"],
                code + " structure",
                22 if m else 0,
            )
            check(
                close(dots[j].get("cx"), ax + (v.rel_box + 0.01) * (bx - ax) / 0.03)
                and close(dots[j].get("cy"), y + (17 if m else -5)),
                code + " box mark",
            )
    compare = [r for r in structure.findall("{*}rect") if r.get("height") == "9"]
    check(len(compare) == 4, "binary bars")
    for i, v in enumerate(binary):
        sizes = v.structure["N_agg_mean"]
        y = shapes[20 + i]
        half = f'First half {sizes["first13"]:.2f}   →   Second half {sizes["last13"]:.2f}'
        want = [half]
        for r, key, word in zip(
            compare[2 * i : 2 * i + 2], ("external_reference", "mean"), ("Prior", "Patch")
        ):
            want.append((word + " " if m else "") + f"{sizes[key]:.2f}")
            check(
                close(r.get("width"), sizes[key] * (319 if m else 350) / 180), "binary aggregation bar"
            )
        row(tv, y, want, v.short + " aggregate", 69 if m else 30)
        suffix = [(t, u, h) for t, u, h in tv if h > shapes[-1] + 75 and (m or (u < 400) == (i == 0))]
        start = next(h for t, u, h in suffix if t == v.short)
        for k, (name, digits) in enumerate((("L_eq_final_nm", 3), ("Rg_nm", 3), ("f_monomer", 4)), 1):
            row(
                suffix,
                start + k * 27,
                [f"{v.structure[name][key]:.{digits}f}" for key in ("mean", "external_reference")],
                v.short + " " + name,
            )
