"""No-network figure regression tests. Images and negative examples stay in a scratch directory."""

import hashlib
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
            mode="editorial", out=cls.folder, rates_stock=None, screen_stock=None, masters=False
        )
        for mobile in (False, True):
            charts.charts(cls.opts, mobile)

    def test_charts_and_labels(self):
        for mobile in (False, True):
            xml = dict.fromkeys(audit.PLATES)
            for stem in audit.CHARTS:
                file = self.folder / (stem + ("-narrow" if mobile else ""))
                xml[stem] = audit.art(file, "editorial", 360 if mobile else 800, 0, False)
            audit.label_checks(xml, mobile, rate_figure.inputs(None), screen_figure.inputs(None))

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

    def test_external_stock_requires_review(self):
        for kind in ("rates", "screen"):
            self.assertIsNone(comparisons.read(None, kind, {}))
            with self.assertRaisesRegex(ValueError, "no reviewed"):
                comparisons.read(evidence.DATA / (kind + ".csv"), kind, {})

    def test_nonfinite_or_incomplete_stock(self):
        path = self.folder / "negative.csv"
        data = b"key,stock,ratio\nomitted,NaN,NaN\n"
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        with patch.dict(
            comparisons.REVIEWED,
            {
                ("screen", digest): lambda *args: {
                    "omitted": comparisons.Comparison(float("nan"), float("nan"))
                }
            },
        ):
            for rows in ({"omitted": None}, {"other": None}):
                with self.assertRaises(ValueError):
                    comparisons.read(path, "screen", rows)

    def test_no_false_medians_or_swapped_bars(self):
        xml = {s: ET.parse(self.folder / (s + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        art = xml["throughput"]
        bars = [e for e in art.findall(audit.NS + "rect") if e.get("height") == "12"]
        a, b = bars[:2]
        a.attrib["width"], b.attrib["width"] = b.attrib["width"], a.attrib["width"]
        with self.assertRaisesRegex(ValueError, "cell assignment"):
            audit.label_checks(xml, False, rate_figure.inputs(None), screen_figure.inputs(None))

    def test_missing_edr_point(self):
        xml = {s: ET.parse(self.folder / (s + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        trace = max(xml["drift"].findall(audit.NS + "path"), key=lambda e: len(e.get("d")))
        trace.attrib["d"] = trace.get("d").rsplit(" L", 1)[0]
        with self.assertRaisesRegex(ValueError, "sample"):
            audit.label_checks(xml, False, rate_figure.inputs(None), screen_figure.inputs(None))

    def test_paired_chart_rejects_swapped_controls(self):
        xml = {s: ET.parse(self.folder / (s + ".svg")).getroot() for s in audit.CHARTS}
        xml.update(dict.fromkeys(audit.PLATES))
        bars = [e for e in xml["paired"].findall(audit.NS + "rect") if e.get("height") == "13"]
        a, b = bars[:2]
        a.attrib["width"], b.attrib["width"] = b.attrib["width"], a.attrib["width"]
        with self.assertRaisesRegex(ValueError, "paired rate"):
            audit.label_checks(xml, False, rate_figure.inputs(None), screen_figure.inputs(None))

    def test_wrong_surfactant_build(self):
        rows, pairs = screen_figure.inputs(None)
        self.assertEqual(len(pairs), 20)
        rows["SURF1363"]["build"] = "V71.3"
        with self.assertRaisesRegex(ValueError, "build or size"):
            comparisons.published_screen(rows)

    def test_all_picture_pairs(self):
        stems = set()
        for doc in ("README", "ENGINE", "DRIFT", "SYSTEMS", "AUDIT"):
            text = (evidence.HERE / (doc + ".md")).read_text(encoding="utf-8")
            for block in re.findall(r"<picture>.*?</picture>", text, re.S):
                stem = re.search(r'src="figures/([a-z]+)\.png"', block).group(1)
                self.assertIn(
                    f'media="(max-width: 660px)" srcset="figures/{stem}-narrow.png"', block
                )
                self.assertGreater(len(re.search(r'alt="([^"]+)"', block).group(1)), 30)
                stems.add(stem)
        self.assertEqual(stems, set(audit.CHARTS) | set(audit.PLATES))


if __name__ == "__main__":
    unittest.main()
