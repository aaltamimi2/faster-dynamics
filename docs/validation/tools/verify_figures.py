"""Read the rendered artwork back, cross-check its labels and enforce figure styles."""

from collections import Counter
from statistics import geometric_mean, mean, median
import check_comparisons as plots
import pilot_data
import measurements
import xml.etree.ElementTree as ET

from PIL import Image, ImageColor

from editorial import GOLD, MIST, TERRA, PALETTE, PAPER, WHITE, SCALE, DPI, signed, records, arguments
from evidence import check
from rate_figure import inputs as rates
from screen_figure import inputs as stress

CHARTS = (
    "engine",
    "throughput",
    "drift",
    "controls",
    "screen",
    "paired",
    "solubilization-speed",
    "solubilization-energies",
    "solubilization-structure",
    "micelles",
    "stepcost",
    "charged",
    "layout",
    "sparse",
)
PLATES = {"systems": 3, "fixtures": 3, "timepoints": 9, "closeups": 3}
NS = "{http://www.w3.org/2000/svg}"


def art(path, mode, width, plates, masters):
    """Audit the actual files, including fully embedded, network-free SVGs."""
    bg = PAPER if mode == "editorial" else WHITE
    with Image.open(path.with_suffix(".png")) as img:
        img.load()
        check(img.mode == "RGB" and img.width == width * SCALE and img.height % SCALE == 0, path)
        check(all(abs(v - DPI) < 0.1 for v in img.info["dpi"]), "PNG density")
        check(
            all(
                img.getpixel((x, y)) == ImageColor.getrgb(bg)
                for x in (0, img.width - 1)
                for y in (0, img.height - 1)
            ),
            "PNG background",
        )
        height = img.height // SCALE
    if masters:
        pdf = path.with_suffix(".pdf").read_bytes()
        check(pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF"), path)
    if plates and not masters:
        return None
    root = ET.parse(path.with_suffix(".svg")).getroot()
    check(root.get("viewBox") == f"0 0 {width} {height}" and root[2].get("fill") == bg, path)
    check(len(root.findall(NS + "image")) == plates, "unexpected image layer count")
    for node in root.iter():
        tag = node.tag.removeprefix(NS)
        check(tag in ("svg", "title", "desc", "text", "path", "rect", "circle", "image"), tag)
        for k, v in node.attrib.items():
            check(
                "opacity" not in k and k not in ("style", "filter") and "url(" not in v,
                "forbidden effect",
            )
            if k in ("stroke", "fill"):
                check(v == "none" or v in PALETTE, v)
            if k == "stroke-width":
                check(float(v) in (0.75, 1, 1.5), v)
            if k == "stroke-dasharray":
                check(v == "4 3" and node.get("stroke-width") == "1.5", v)
            if k.endswith("href"):
                check(tag == "image" and v.startswith("data:image/png;base64,"), "remote image")
        if tag == "text":
            regular = node.get("font-weight") == "400" and int(node.get("font-size")) in (
                14,
                15,
                16,
                17,
                19,
            )
            letter = (
                node.get("font-weight") == "700"
                and node.get("font-size") == "21"
                and len(node.text) == 1
                and node.text.islower()
            )
            check(regular or letter, node.text)
    return root


def expect(root, items):
    actual = Counter(n.text for n in root.findall(NS + "text"))
    missing = Counter(items) - actual
    check(not missing, f"labels missing or changed: {list(missing)}")


def screen_checks(xml, narrow, screen_data):
    rows, pairs = screen_data
    nodes = xml["screen"].findall(NS + "text")
    expect(
        xml["screen"],
        [
            "4 RowOverflow aborts",
            "16/16 finished",
            *rows.keys(),
            *(signed(r["ols_per_bead"]) for r in rows.values()),
        ],
    )
    order = [n.text for n in nodes if n.text in rows]
    check(
        order == sorted(rows, key=lambda s: (rows[s]["build"], float(rows[s]["ols_per_bead"]))),
        "build groups and drift order",
    )
    # Validate each panel's slope axis independently of the renderer. A square
    # denotes V71.3 and a circle V71.4. Text also identifies each old failure.
    plot = xml["screen"]
    markers = {}
    for shape in plot.findall(NS + "rect"):
        if shape.get("height") == "9" and shape.get("width") == "9":
            markers[float(shape.get("y")) + 4.5] = (
                "V71.3",
                float(shape.get("x")) + 4.5,
                shape.get("fill"),
            )
    for shape in plot.findall(NS + "circle"):
        if shape.get("r") == "5":
            markers[float(shape.get("cy"))] = ("V71.4", float(shape.get("cx")), shape.get("fill"))
    check(len(markers) == 20, "stress marker count")
    for build in ("V71.3", "V71.4"):
        group = [s for s in order if rows[s]["build"] == build]
        name = "V71.3" if build == "V71.3" else "V71.4 O1"
        expect(plot, [f"{name} P10  ·  n = {len(group)}"])
        if pairs:
            ratios = [pairs[s].ratio for s in group]
            limits = f"{min(ratios):.2f}–{max(ratios):.2f}×"
            stats = f"Median {median(ratios):.2f}×  ·  Geometric mean {geometric_mean(ratios):.2f}×"
            expect(plot, [limits, stats] if narrow else [limits + "  ·  " + stats])
    for s in order:
        r = rows[s]
        y = next(float(n.get("y")) for n in nodes if n.text == s)
        values = [
            n.text
            for n in nodes
            if 0 <= float(n.get("y")) - y <= (44 if narrow and pairs else 21 if narrow else 0)
        ]
        duration = r["ns"]
        rate = float(r["log_ns_day"]) / 1000
        label = {"matched": "Matched", "smoke": "Smoke", "none": ""}[r["prior_overflow"]]
        wanted = [signed(r["ols_per_bead"])]
        if label:
            wanted.append(label + (" abort" if narrow and pairs else ""))
        ticks = {
            n.text: float(n.get("x"))
            for n in nodes
            if n.text in ("0.06", "0.08", "0.10") and float(n.get("y")) < y
        }
        check(
            len(ticks) == 3
            and ticks["0.10"] > ticks["0.06"]
            and abs(ticks["0.06"] + ticks["0.10"] - 2 * ticks["0.08"]) < 0.0002,
            "stress ticks",
        )
        x = ticks["0.06"] + (float(r["ols_per_bead"]) - 0.06) * (ticks["0.10"] - ticks["0.06"]) / 0.04
        b, cx, color = markers[y - 5]
        check(
            b == r["build"]
            and abs(x - cx) < 0.0003
            and color == (MIST if b == "V71.3" else TERRA if label else GOLD),
            f"{s} stress marker",
        )
        if pairs:
            p = pairs[s]
            wanted.append(f"{p.ratio:.2f}×")
            if narrow:
                wanted.extend(
                    [
                        f"{duration} ns  ·  P {rate:.2f}  /  S {p.stock:.2f}",
                        f"Stock at {p.end} ns",
                        "Met" if p.stable else "Not met",
                    ]
                )
            else:
                wanted.extend(
                    [
                        duration,
                        f"{rate:.2f}",
                        f"{p.stock:.2f}",
                        str(p.end),
                        "Met" if p.stable else "Miss",
                    ]
                )
        elif narrow:
            wanted.append(f"{duration} ns  ·  {rate:.2f} µs/day")
        else:
            wanted.extend([duration, f"{rate:.2f}"])
        check(set(wanted) <= set(values), f"{s} mismatched stress result")
    if pairs:
        check(
            any("cross-host RTX 4090 ratio (descriptive)" in n.text for n in nodes)
            and any("BLOCK" in n.text for n in nodes)
            and any("step0_bitwise = false" in n.text for n in nodes),
            "stress caveats",
        )


def label_checks(xml, narrow, rate_data, screen_data):
    plots.throughput(xml["throughput"], narrow, rate_data)
    drift = xml["drift"]
    expect(
        drift,
        [
            signed(r[f"{kind}_ols_per_bead"])
            for r in records("drift.csv")
            for kind in ("total", "conserved")
        ],
    )
    counts = sorted(
        1 + p.get("d").count(" L") for p in drift.findall(NS + "path") if p.get("d").count(" L") > 2
    )
    check(
        counts == sorted([int(r["edr_frames"]) for r in records("drift.csv")] * 2),
        "each saved sample must reach the SVG",
    )
    expect(xml["controls"], ["FAIL"] * 3 + ["Structure 30/30 pass", "Thermodynamics 18/72 fail"])
    control = records("bilayer-control.csv")
    for arm in (control[0:6:2], control[1:6:2], control[6:]):
        expect(
            xml["controls"],
            [
                f'{mean(float(r["temperature_K"]) for r in arm):.4f} K',
                signed(mean(float(r["mean_increment_per_bead"]) for r in arm)),
            ],
        )
    expect(xml["controls"], [f'{float(r["ns_day"])/1000:.2f}' for r in control[:6]])
    ratios = []
    for s, p in zip(control[0:6:2], control[1:6:2]):
        ratios.append(float(p["ns_day"]) / float(s["ns_day"]))
        tests = [
            (float(p[k]) - float(s[k]), float(p[f"{field}_limit_vs_dynamic"]))
            for k, field in (
                ("temperature_K", "temperature"),
                ("mean_increment_per_bead", "increment"),
            )
        ]
        values = [f'{float(p["ns_day"])/float(s["ns_day"]):.2f}×']
        for delta, limit in tests:
            values += (
                [f"{signed(delta,3)} / {limit:.3f}"] if narrow else [signed(delta), f"{limit:.6f}"]
            )
        expect(xml["controls"], values)
    check(
        any(
            n.text.startswith(f"{median(ratios):.2f}× median")
            for n in xml["controls"].findall(NS + "text")
        ),
        "incorrect paired median",
    )
    check(any("Diagnostic" in t.text for t in xml["controls"].findall(NS + "text")), "diagnostic label")
    screen_checks(xml, narrow, screen_data)
    expect(
        xml["engine"],
        ["RF terms vanish", "Stock PME", "Sparse Ewald", "C04-D", "Drift and restart tests failed"],
    )
    expect(xml["layout"], ["Morton order", "1.1 nm cutoff", "GPU replay"])
    expect(xml["sparse"], ["1,156 / 90,483", "1,300 modes", "16 partitions", "4 partitions"])
    binary = pilot_data.mixtures()
    plots.paired(xml["paired"], narrow, rate_data[1], binary)
    plots.pilots(xml, narrow, pilot_data.pure(screen_data), binary)
    drift_checks = [
        r for r in measurements.micelles() if r["term"] == measurements.TERM and r["limit"] is not None
    ]
    expect(xml["micelles"], ["PASS"] * 3 + ["FAIL"])
    for i, r in enumerate(drift_checks):
        prefix = "Limit " if i > 3 else ("±" if narrow else "")
        sign = "Δ " if narrow or i > 3 else ""
        expect(xml["micelles"], [prefix + f'{r["limit"]:.6f}', sign + signed(r["signed_delta"])])
    profiles = measurements.neutral()
    expect(
        xml["stepcost"],
        [f"{sum(r.values()):.3f}" for r in profiles.values()]
        + [f"{q:.3f}" for r in profiles.values() for q in r.values() if q >= 0.001],
    )
    for rec in measurements.ionic():
        expect(
            xml["charged"],
            [f'{r["us_step"]:.3f}' for r in rec["groups"].values()]
            + [
                f"{rec[k]:.3f}"
                for k in (
                    "kernel_sum_us",
                    "overlapped_us",
                    "kernel_busy_us",
                    "no_kernel_us",
                    "gpu_interval_us",
                )
            ],
        )
    for system, release in (("A", "v2026.4"), ("B", "main"), ("C", "main")):
        rates_ab = measurements.timed(system, release)[:2]
        expect(xml["charged" if system == "C" else "stepcost"], [f"{1728/r:.3f}" for r in rates_ab])
    if xml["systems"] is not None:
        expect(
            xml["systems"],
            [f'{int(r["beads"]):,} beads  ·  {r["ns"]} ns' for r in records("drift.csv")],
        )
        expect(xml["timepoints"], ["0 ns"] * 3 + ["50 ns", "100 ns"] * 2 + ["10 ns", "20 ns"])
        expect(
            xml["closeups"],
            ["1 nm"] * 3 + ["146 surfactants  ·  100 ns", "31 surfactants  ·  20 ns"],
        )
        expect(
            xml["fixtures"],
            ["32,768 beads  ·  Initial cell"] * 2 + ["49,152 beads  ·  Initial cell"],
        )


def verify(args):
    rate_data, screen_data = rates(args.rates_stock), stress(args.screen_stock)
    for narrow in (False, True):
        suffix = "-narrow" if narrow else ""
        xml = {
            name: art(
                args.out / (name + suffix),
                args.mode,
                360 if narrow else 800,
                PLATES.get(name, 0),
                args.masters,
            )
            for name in (*CHARTS, *PLATES)
        }
        label_checks(xml, narrow, rate_data, screen_data)
    print(f"Verified {2*(len(CHARTS)+len(PLATES))} PNGs, labels, palette, rates and trace counts.")


if __name__ == "__main__":
    verify(arguments(__doc__, charts=True))
