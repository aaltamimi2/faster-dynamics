"""Read the rendered artwork back, cross-check its labels and enforce figure styles."""

from collections import Counter
from statistics import mean, median
import measurements
import xml.etree.ElementTree as ET

from PIL import Image, ImageColor

from editorial import PALETTE, PAPER, WHITE, SCALE, DPI, signed, records, arguments
from evidence import check, GPU, ORDER
from rate_figure import inputs as rates
from screen_figure import inputs as stress

CHARTS = (
    "engine",
    "throughput",
    "drift",
    "controls",
    "screen",
    "paired",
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


def label_checks(xml, narrow, rate_data, screen_data):
    rows, pairs = rate_data
    chart = xml["throughput"]
    expect(chart, ["Unscheduled"] * 2 + [f'{float(r["median_us_day"]):.2f}' for r in rows.values()])
    if not narrow:
        expect(
            chart,
            [f'{float(r["min_us_day"]):.2f} – {float(r["max_us_day"]):.2f}' for r in rows.values()],
        )
    if pairs:
        expect(chart, [f"{p.ratio:.2f}×" for p in pairs.values()])
    bars = [r for r in chart.findall(NS + "rect") if r.get("height") == "12"]
    # Join every plotted bar back to its cell in display order.
    lengths = [float(r.get("width")) for r in bars]
    displayed = [rows[h, s] for s in ORDER for h in GPU if (h, s) in rows]
    medians = [float(r["median_us_day"]) for r in displayed]
    fields = {
        n.text: float(n.get("x"))
        for n in chart.findall(NS + "text")
        if n.text in ("0", "50", "100", "150")
    }
    scale = (fields["150"] - fields["0"]) / 150
    check(
        scale > 0
        and all(abs(fields[str(i)] - fields["0"] - i * scale) < 0.0001 for i in (50, 100)),
        "throughput tick positions",
    )
    check(
        len(lengths) == len(medians) == 18 and len({r.get("x") for r in bars}) == 1,
        "common throughput baseline",
    )
    check(
        float(bars[0].get("x")) == fields["0"]
        and all(abs(a - b * scale) < 0.0001 for a, b in zip(lengths, medians)),
        "bar scale or cell assignment",
    )
    for bar, cell in zip(bars, displayed):
        y = float(bar.get("y")) + 11
        at_y = [n.text for n in chart.findall(NS + "text") if float(n.get("y")) == y]
        check(
            cell["device"] in at_y and f'{float(cell["median_us_day"]):.2f}' in at_y,
            "misassigned GPU timing",
        )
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
    rows, pairs = screen_data
    if narrow:
        summary = [n.text for n in xml["screen"].findall(NS + "text") if "µs/day" in n.text]
        for r in rows.values():
            label = f'{r["ns"]} ns  ·  {float(r["log_ns_day"])/1000:.2f} µs/day'
            check(any(label in t for t in summary), "stress duration or rate")
    else:
        expect(
            xml["screen"],
            [r["ns"] for r in rows.values()]
            + [f'{float(r["log_ns_day"])/1000:.2f}' for r in rows.values()],
        )
    expect(
        xml["screen"],
        [
            "4 RowOverflow aborts",
            "16/16 finished",
            *rows.keys(),
            *(signed(r["ols_per_bead"]) for r in rows.values()),
        ],
    )
    if pairs:
        expect(xml["screen"], [f"{p.ratio:.2f}×" for p in pairs.values()])
        expect(
            xml["screen"],
            [f"Stock {p.stock:.2f} µs/day" if narrow else f"{p.stock:.2f}" for p in pairs.values()],
        )
    expect(
        xml["engine"],
        ["RF terms vanish", "Stock PME", "Sparse Ewald", "6.58× timed", "Mesh force test failed"],
    )
    expect(xml["layout"], ["Morton order", "1.1 nm cutoff", "GPU replay"])
    expect(xml["sparse"], ["1,156 / 90,483", "1,300 modes", "16 partitions", "4 partitions"])
    matched = measurements.timings() + measurements.long_rates()
    expected = [rate for row in matched for rate in row[3:5]]
    expect(
        xml["paired"],
        [f"{rate:.2f}" for rate in expected]
        + [f"{row[5]:.2f}×" for row in matched]
        + ["Stock GROMACS 2026.4"],
    )
    bars = [r for r in xml["paired"].findall(NS + "rect") if r.get("height") == "13"]
    left, span = (16, 261) if narrow else (204, 352)
    check(
        len(bars) == len(expected) == 14
        and all(
            float(r.get("x")) == left and abs(float(r.get("width")) - rate * span / 175) < 0.0001
            for r, rate in zip(bars, expected)
        ),
        "paired rate or assignment",
    )
    drift_checks = [
        r
        for r in measurements.micelles()
        if r["term"] == measurements.TERM and r["limit"] is not None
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
