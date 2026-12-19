"""Recheck the slim timing rule on both sides of its threshold and detect changed diagnostics."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import astra_v72d_slim_receipt as r  # noqa: E402

SAVED = SRC.parent / "results/astra_s2/public/v72d_slim_a_20261218/v72d-slim-p9.json"


def rows(ratios):
    out = []
    for i, (arm, rep) in enumerate(r.rules.ORDER):
        cand = arm == "candidate"
        wall = 390 / (ratios[rep - 1] if cand else 1)
        ns = (r.rules.COUNT - r.rules.RESET + 1) * 0.02 * 86.4 / wall
        clock = 500000000 * i
        hashes = {
            name + "_sha256": f"{i + 1:064x}"
            for name in ("run", "command", "clock", "edr", "xtc", "cpt")
        }
        out.append(
            dict(
                config=r.config(i),
                kind="time",
                seconds=wall,
                ns_day=ns,
                us_step=r.rules.RATE / ns,
                start_us=clock,
                finish_us=clock + round(1e6 * wall),
                energy_frames=641,
                xtc_frames=129,
                log_records=129,
                **r.rules.TERMS,
                **hashes,
                library_sha256=r.LIB[arm],
                native=dict(
                    **r.ABI,
                    counters=dict(r.WORK),
                    graphs=8,
                    replays=127872,
                    outer_nm=1.411,
                    inner_nm=1.245,
                )
                if cand
                else None,
            )
        )
    return out


def alter(data, keys, value):
    result = deepcopy(data)
    current = result
    for k in keys[:-1]:
        current = current[k]
    current[keys[-1]] = value
    return result


class Replay(unittest.TestCase):
    def test_threshold(self):
        for speeds, flag in [([9, 10.01, 10.2], True), ([9, 9.99999, 12], False)]:
            summary = r.timing(rows(speeds))
            self.assertAlmostEqual(summary["paired_median"], speeds[1])
            self.assertIs(summary["meets_timing_target"], flag)
            self.assertEqual(len(summary["arms"]["stock"]["us_step"]["values"]), 3)

    def test_short_measurement_and_order(self):
        with self.assertRaises(ValueError):
            r.timing(rows([14, 10.1, 11]))
        valid = rows([9, 10.1, 11])
        for edit, value in [
            ((3, "start_us"), 1),
            ((4, "run_sha256"), valid[0]["run_sha256"]),
            ((3, "config", "mode"), "tri-early-hoist"),
            ((0, "config", "prune"), 9),
            ((1, "config", "reset"), 0),
            ((2, "library_sha256"), r.LIB["candidate"]),
            ((5, "mdp_sha256"), "0" * 64),
            ((0, "tpr_sha256"), "0" * 64),
            ((0, "native"), {}),
            ((0, "ns_day"), float("nan")),
            ((5, "seconds"), 35),
            ((2, "xtc_frames"), 128),
            ((1, "energy_frames"), 640),
            ((0, "log_records"), 128),
            ((5, "native", "inv_dt_checked"), 1),
            ((3, "native", "hoisted"), 1),
            ((1, "native", "early"), 3200000),
            ((1, "native", "counters", "prunes"), 384000),
            ((5, "native", "replays"), 0),
            ((5, "native", "outer_nm"), 1.412),
        ]:
            with self.subTest(path=edit), self.assertRaises(ValueError):
                r.timing(alter(valid, edit, value))

    def test_repeat_keys(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "fixture.json"
            f.write_text('{"rep":1,"rep":2}')
            with self.assertRaises(ValueError):
                r.read(f)

    @unittest.skipUnless(SAVED.is_file(), "public replay fixture absent")
    def test_measured(self):
        self.assertEqual(r.digest(SAVED), r.PORTABLE)
        source = r.read(SAVED)
        self.assertEqual(SAVED.read_bytes(), r.encode(source))
        scores = r.verify(source)
        self.assertEqual(
            set(scores["diagnostics"]),
            {"paired", "static_vs_stock", "static_vs_candidate"},
        )
        for changed, value in [
            (("dynamic", 0, "thermo", "failures"), ["silent"]),
            (("screen", "compiler_resource_pass"), True),
            (("scope",), "equivalence"),
            (("static", "independent_comparisons"), True),
            (("static", "control_replicates"), 3),
            (("static", "control", "run_sha256"), "0" * 64),
            (
                ("static", "comparisons", 0, "thermo", "means", "Temperature", "stock"),
                0,
            ),
            (("static", "comparisons", 2, "target", "run_sha256"), "0" * 64),
            (
                (
                    "static",
                    "comparisons",
                    5,
                    "structure",
                    "checks",
                    "APL_nm2",
                    "candidate",
                ),
                -1,
            ),
            (("timing", "paired_median"), 0),
        ]:
            with self.subTest(path=changed), self.assertRaises(ValueError):
                r.verify(alter(source, changed, value))
