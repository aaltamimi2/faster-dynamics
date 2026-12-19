"""No-network figure regression tests. Images and negative examples stay in a scratch directory."""

import pilot_data
import stock_screen
import shutil
import re
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import charts
import comparisons
import editorial
import evidence
import rate_figure
import screen_figure
import verify_figures as audit


class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.opts = Namespace(
            mode="editorial",
            out=cls.folder,
            rates_stock=comparisons.DEFAULT,
            screen_stock=stock_screen.DEFAULT,
            masters=False,
        )
        for mobile in (False, True):
            charts.charts(cls.opts, mobile)

    def test_charts_and_labels(self):
        for mobile in (False, True):
            xml = dict.fromkeys(audit.PLATES)
            for stem in audit.CHARTS:
                file = self.folder / (stem + ("-narrow" if mobile else ""))
                xml[stem] = audit.art(file, "editorial", 360 if mobile else 800, 0, False)
            audit.label_checks(
                xml,
                mobile,
                rate_figure.inputs(comparisons.DEFAULT),
                screen_figure.inputs(stock_screen.DEFAULT),
            )

    def test_theme(self):
        self.assertEqual(len(set(editorial.PALETTE)), 19)
        self.assertTrue(all(re.fullmatch(r"#[0-9A-F]{6}", v) for v in editorial.PALETTE))
        for mode, expected in (("print", editorial.WHITE), ("editorial", editorial.PAPER)):
            opts = Namespace(mode=mode, out=self.folder, masters=True)
            c = editorial.Canvas(opts, 60, "Test", "Theme check")
            c.head(18, 27, "a", "Solvent included")
            c.export("theme")
            xml = audit.art(self.folder / "theme", mode, 800, 0, True)
            self.assertEqual(xml[2].get("fill"), expected)

    def test_clip_and_overlap(self):
        c = editorial.Canvas(self.opts, 70, "Test", "Clip check")
        c.text(18, 25, "Positions")
        for x, y in ((791, 37), (19, 27), (100, 75)):
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                c.text(x, y, "Velocity")
        c.rule(14, 21, 300, 21)
        with self.assertRaisesRegex(ValueError, "intersects"):
            c.export("intersect")

    def test_altered_table_survives(self):
        with patch.object(evidence, "DATA", self.folder):
            path = self.folder / "test.csv"
            evidence.save(path.name, [{"field": "unchanged"}])
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "differs from evidence"):
                evidence.save(path.name, [{"field": "replacement"}])
            self.assertEqual(path.read_bytes(), before)

    def test_stress_source_contract(self):
        rows, data = screen_figure.inputs(stock_screen.DEFAULT)
        self.assertEqual(len(rows), 20)
        self.assertEqual(sum(p.stable for p in data.values()), 11)
        self.assertEqual(sum(p.end == 20 for p in data.values()), 12)
        self.assertEqual(sum(p.stable for key, p in data.items() if rows[key]["build"] == "V71.3"), 1)
        self.assertIsNone(stock_screen.read(None, rows))
        altered = {k: v.copy() for k, v in rows.items()}
        altered["SURF1363"]["log_ns_day"] = "NaN"
        with self.assertRaisesRegex(ValueError, "throughput"):
            stock_screen.read(stock_screen.DEFAULT, altered)

    def test_tampered_stress_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "stock"
            shutil.copytree(stock_screen.DEFAULT.parent, target)
            f = target / "paired_20.tsv"
            f.write_bytes(f.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                screen_figure.inputs(f)
            index = target / "SHA256SUMS.txt"
            index.write_text("")
            with self.assertRaisesRegex(ValueError, "manifest"):
                screen_figure.inputs(f)

    def test_tpr_and_host_guard(self):
        import json

        rows, _ = screen_figure.inputs(stock_screen.DEFAULT)
        src = stock_screen.packet(stock_screen.DEFAULT)
        for change in ("tpr", "board"):
            altered = json.loads(src["summary.json"])
            rec = altered["systems"][0]
            if change == "tpr":
                rec["tpr_identical_to_patched"] = False
            else:
                rec["gpu"]["same_board"] = True
            with patch.object(
                stock_screen, "packet", return_value=dict(src, **{"summary.json": json.dumps(altered)})
            ):
                with self.assertRaises(ValueError):
                    stock_screen.read(stock_screen.DEFAULT, rows)

    def test_no_stress_comparison(self):
        opts = Namespace(
            mode="editorial", out=self.folder / "absolute", screen_stock=None, masters=False
        )
        for mobile in (False, True):
            screen_figure.draw(opts, mobile)
            img = opts.out / ("screen-narrow.svg" if mobile else "screen.svg")
            self.assertNotIn("P / S", img.read_text())

    def test_stress_marker_and_prior_failure(self):
        for mobile in (False, True):
            xml = dict.fromkeys(audit.PLATES)
            for stem in audit.CHARTS:
                filename = stem + ("-narrow" if mobile else "") + ".svg"
                xml[stem] = ET.parse(self.folder / filename).getroot()
            plot = xml["screen"]
            source = screen_figure.inputs(stock_screen.DEFAULT)
            pt = next(t for t in plot.findall(audit.NS + "circle") if t.get("r") == "5")
            old = pt.get("cx")
            pt.set("cx", str(float(old) + 3))
            with self.assertRaisesRegex(ValueError, "stress marker"):
                audit.label_checks(xml, mobile, rate_figure.inputs(comparisons.DEFAULT), source)
            pt.set("cx", old)
            smoke = next(n for n in plot.findall(audit.NS + "text") if n.text.startswith("Smoke"))
            smoke.text = smoke.text.replace("Smoke", "Matched")
            with self.assertRaisesRegex(ValueError, "SURF2138"):
                audit.label_checks(xml, mobile, rate_figure.inputs(comparisons.DEFAULT), source)

    def test_all_public_manifests(self):
        counts = evidence.verify_inputs()
        self.assertEqual((len(counts), sum(counts.values())), (10, 69))
        self.assertEqual(counts["results/public_samples_abc"], 12)

    def test_only_reviewed_stock_table(self):
        for p in (None, self.folder / "rates.csv"):
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                rate_figure.inputs(p)
        rows, controls = rate_figure.inputs(comparisons.DEFAULT)
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(controls), 20)
        self.assertEqual(sum(p.mode == comparisons.PAIRS for p in controls.values()), 8)
        self.assertEqual(controls["R1", "Y"].n, 5)
        self.assertIsNone(controls["K1", "M"].low)
        self.assertEqual(sum(p.stable for p in controls.values()), 5)

    def test_unreviewed_or_altered_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "release"
            shutil.copytree(comparisons.RELEASE, target)
            source = target / "tables" / comparisons.DEFAULT.name
            source.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "altered file"):
                rate_figure.inputs(source)
            (target / "SHA256SUMS.txt").write_text("")
            with self.assertRaisesRegex(ValueError, "unreviewed"):
                rate_figure.inputs(source)

    def test_identity_blocks_and_rates(self):
        import csv

        with (comparisons.RELEASE / "ledger.csv").open() as f:
            group = [
                r
                for r in csv.DictReader(f)
                if (r["host"], r["system"], r["track"], r["state"])
                == ("R1", "W32768", "speed", "VALID")
            ]
        self.assertEqual(len(group), 12)
        self.assertAlmostEqual(comparisons.interval(group, 6)[0][0], 8.207, places=3)
        for field, wrong in (
            ("tpr_hash", "wrong"),
            ("gpu_uuid_hash", "unknown"),
            ("dt_fs", "0"),
            ("measured_s", "nan"),
            ("block", "7"),
            ("reset_step", "4999"),
        ):
            bad = [{**group[0], field: wrong}, *group[1:]]
            with self.subTest(field=field), self.assertRaises(ValueError):
                comparisons.interval(bad, 6)
        with self.assertRaises(ValueError):
            comparisons.interval(group + [group[0]], 6)

    def test_pilot_semantics(self):
        runs = pilot_data.pure(screen_figure.inputs(stock_screen.DEFAULT))
        neutral, ionic = pilot_data.mixtures()
        self.assertEqual(
            (len(runs), sum(r.ns for r in runs), sum(r.end for r in runs)), (20, 12350, 335)
        )
        self.assertEqual(
            {v.name for v in runs if v.prior_abort != "none"},
            {"SURF1307", "SURF1363", "SURF1553", "SURF2138"},
        )
        self.assertEqual(max(runs, key=lambda r: abs(r.pot)).name, "SURF1208")
        self.assertGreater(max(o.pot for o in runs), 0.0411)
        self.assertLess(max(o.pot for o in runs), 0.0412)
        self.assertEqual((neutral.build, ionic.build), ("V71.3", "C04-C"))
        self.assertEqual([r.failed for r in (neutral, ionic)], [{"Angle", "Bond"}] * 2)
        self.assertAlmostEqual(ionic.coulomb, -18.3, places=1)
        self.assertLess(
            neutral.structure["N_agg_mean"]["last13"],
            neutral.structure["N_agg_mean"]["external_reference"],
        )
        for args in ((-5, -4, 1, -20), (-5, -4, 0.5, 10), (-5, float("inf"), 1, 20)):
            with self.assertRaises(ValueError):
                pilot_data.differences({"Potential": args})

    def read_charts(self, suffix=""):
        xml = {s: ET.parse(self.folder / (s + suffix + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        return xml

    def test_headline_rejects_old_build_or_swapped_rate(self):
        for m in (False, True):
            data = rate_figure.inputs(comparisons.DEFAULT)
            source = screen_figure.inputs(stock_screen.DEFAULT)
            for where, replacement, error in (
                ("V71.4", "V70", "headline scope"),
                ("9.9×", "8.3×", "paired rate"),
                ("3.6×", "3.7×", "paired rate"),
                ("FAIL", "wrong", "paired rate"),
            ):
                xml = self.read_charts("-narrow" if m else "")
                item = next(n for n in xml["paired"].findall(audit.NS + "text") if where in n.text)
                item.text = item.text.replace(where, replacement)
                with self.subTest(where=where), self.assertRaisesRegex(ValueError, error):
                    audit.label_checks(xml, m, data, source)
            xml = self.read_charts("-narrow" if m else "")
            points = xml["paired"].findall(audit.NS + "circle")
            a, b = points[1:3]  # Skip the legend.
            a.set("cx", b.get("cx"))
            with self.assertRaisesRegex(ValueError, "paired ratio position"):
                audit.label_checks(xml, m, data, source)

    def test_paired_sparse_labels(self):
        expected = "9.9× 8.3× 8.2× 10.1× 8.3× 9.3× 11.2× 9.4× 11.4× 6.9× 9.2× 3.5× 3.6× 5.1×"
        for m in (False, True):
            root = self.read_charts("-narrow" if m else "")["paired"]
            words = [t.text for t in root.findall(audit.NS + "text")]
            self.assertEqual(
                [w for w in words if "×" in w], ["1×", "4×", "8×", "12×", *expected.split()]
            )
            self.assertEqual([w for w in words if w in ("FAIL", "15/15")], ["FAIL", "FAIL", "15/15"])
            self.assertIn("Y  Branched  ·  5 pairs", words)

    def test_paired_rejects_extra_columns_and_missing_whisker(self):
        pairs = rate_figure.inputs(comparisons.DEFAULT)[1]
        binary = pilot_data.mixtures()
        for m in (False, True):
            root = self.read_charts("-narrow" if m else "")["paired"]
            extra = ET.SubElement(root, audit.NS + "text", x="10", y="50")
            for word in ("Stock", "Patch", "95% interval", "8.930 – 10.875", "9.95", "9.855×", "0×"):
                extra.text = word
                with self.subTest(m=m, word=word), self.assertRaisesRegex(
                    ValueError, "paired rate|paired ticks"
                ):
                    audit.plots.paired(root, m, pairs, binary)
            root.remove(extra)
            whisker = next(p for p in root.findall(audit.NS + "path") if p.get("stroke-width") == "1.5")
            root.remove(whisker)
            with self.assertRaisesRegex(ValueError, "paired 95% interval"):
                audit.plots.paired(root, m, pairs, binary)

    def test_stock_host_and_range(self):
        data = rate_figure.inputs(comparisons.DEFAULT)
        xml = self.read_charts()
        bar = next(n for n in xml["throughput"].findall(audit.NS + "rect") if n.get("height") == "7")
        self.assertEqual(bar.get("fill"), editorial.WHITE)
        bar.set("fill", editorial.MIST)
        with self.assertRaisesRegex(ValueError, "cell assignment"):
            audit.plots.throughput(xml["throughput"], False, data)
        xml = self.read_charts()
        sample = next(n for n in xml["throughput"].findall(audit.NS + "text") if " – " in n.text)
        sample.text = "Unscheduled"
        with self.assertRaisesRegex(ValueError, "misassigned"):
            audit.plots.throughput(xml["throughput"], False, data)
        for elem in xml["throughput"].findall(audit.NS + "path"):
            elem.set("d", "")
        with self.assertRaisesRegex(ValueError, "whisker"):
            audit.plots.throughput(xml["throughput"], False, data)

    def test_pilot_label_guard(self):
        pure = pilot_data.pure(screen_figure.inputs(stock_screen.DEFAULT))
        binary = pilot_data.mixtures()
        for m in (False, True):
            for key, needle in (
                ("speed", "Retry"),
                ("speed", "C04-C"),
                ("energies", "Bond"),
                ("energies", "+0.0411"),
                ("energies", "−18.3"),
                ("structure", "135.05"),
                ("structure", "84.35"),
                ("structure", "0.0586"),
            ):
                xml = self.read_charts("-narrow" if m else "")
                label = next(
                    n
                    for n in xml["solubilization-" + key].findall(audit.NS + "text")
                    if needle in n.text and "Δ" not in n.text
                )
                label.text = label.text.replace(needle, "changed")
                with self.subTest(key=key, needle=needle), self.assertRaises(ValueError):
                    audit.plots.pilots(xml, m, pure, binary)

    def test_no_false_medians_or_swapped_bars(self):
        xml = {s: ET.parse(self.folder / (s + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        art = xml["throughput"]
        bars = [e for e in art.findall(audit.NS + "rect") if e.get("height") == "12"]
        a, b = bars[:2]
        a.attrib["width"], b.attrib["width"] = b.attrib["width"], a.attrib["width"]
        with self.assertRaisesRegex(ValueError, "cell assignment"):
            audit.label_checks(
                xml,
                False,
                rate_figure.inputs(comparisons.DEFAULT),
                screen_figure.inputs(stock_screen.DEFAULT),
            )

    def test_missing_edr_point(self):
        xml = {s: ET.parse(self.folder / (s + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        trace = max(xml["drift"].findall(audit.NS + "path"), key=lambda e: len(e.get("d")))
        trace.attrib["d"] = trace.get("d").rsplit(" L", 1)[0]
        with self.assertRaisesRegex(ValueError, "sample"):
            audit.label_checks(
                xml,
                False,
                rate_figure.inputs(comparisons.DEFAULT),
                screen_figure.inputs(stock_screen.DEFAULT),
            )

    def test_wrong_surfactant_build(self):
        rows, pairs = screen_figure.inputs(stock_screen.DEFAULT)
        self.assertEqual(len(pairs), 20)
        rows["SURF1363"]["build"] = "V71.3"
        with self.assertRaisesRegex(ValueError, "build, site count"):
            stock_screen.read(stock_screen.DEFAULT, rows)

    def test_all_picture_pairs(self):
        stems = set()
        for doc in ("README", "ENGINE", "DRIFT", "SYSTEMS", "AUDIT", "SOLUBILIZATION"):
            text = (evidence.HERE / (doc + ".md")).read_text(encoding="utf-8")
            for block in re.findall(r"<picture>.*?</picture>", text, re.S):
                stem = re.search(r'src="figures/([a-z-]+)\.png"', block).group(1)
                self.assertIn(f'media="(max-width: 660px)" srcset="figures/{stem}-narrow.png"', block)
                self.assertGreater(len(re.search(r'alt="([^"]+)"', block).group(1)), 30)
                stems.add(stem)
        self.assertEqual(stems, set(audit.CHARTS) | set(audit.PLATES))


if __name__ == "__main__":
    unittest.main()
