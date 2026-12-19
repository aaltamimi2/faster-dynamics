"""Synthetic timing windows and tamper tests. No benchmark or GPU required."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_s3_a_receipt as r  # noqa: E402


def rows(speeds):
    result = []
    for i, (arm, n) in enumerate(r.ORDER):
        stock = arm == "stock"
        wall = 400 if stock else 400 / speeds[n - 1]
        rate = (r.COUNT - r.RESET + 1) * 0.02 * 86.4 / wall
        item = dict(
            arm=arm,
            rep=n,
            steps=r.COUNT,
            reset=r.RESET,
            kind="time",
            mode="stock" if stock else "tri-early",
            stride=0 if stock else 9,
            ntomp=6 if stock else 8,
            seconds=wall,
            ns_day=rate,
            us_step=r.RATE / rate,
            energy_frames=641,
            xtc_frames=129,
            log_records=129,
            library_sha256=r.LIB[arm],
            start_us=i * 500000000,
            finish_us=i * 500000000 + round(1e6 * wall),
            **r.TERMS,
        )
        item.update(
            {
                k + "_sha256": hashlib.sha256((k + str(i)).encode()).hexdigest()
                for k in ("run", "command", "clock", "xtc", "edr", "cpt")
            }
        )
        if not stock:
            item.update(
                counters=r.COUNTS.copy(),
                early=r.COUNT + 1,
                deferred_triangles=0,
                energy_triangles=0,
                inner_nm=1.245,
                outer_nm=1.411,
                graphs=4,
                replays=10,
            )
        result.append(item)
    return result


class Receipt(unittest.TestCase):
    def test_ratio_is_unrounded(self):
        self.assertTrue(r.summary(rows([9, 10.01, 11]))["meets_timing_target"])
        self.assertFalse(r.summary(rows([9, 9.99999999, 12]))["meets_timing_target"])
        self.assertLess(r.summary(rows([9, 10.5, 11]))["worst_cross"], 10.0)

    def test_per_pair_definition(self):
        records = rows([9, 10.1, 11])
        for i, w in enumerate([0.85, 0.99, 0.95]):
            for row in records[2 * i : 2 * i + 2]:
                row["seconds"] *= w
                row["ns_day"] /= w
                row["us_step"] *= w
        out = r.summary(records)
        self.assertAlmostEqual(out["paired_median"], 10.1)
        self.assertNotAlmostEqual(out["paired_median"], out["ratio_of_medians"])

    def test_guarded(self):
        original = rows([10, 10.5, 11])
        for name, bad in (
            ("reset", 0),
            ("seconds", float("nan")),
            ("us_step", 3),
            ("ns_day", -4),
            ("start_us", 0),
            ("mdp_sha256", "dummy"),
            ("tpr_sha256", "dummy"),
            ("stride", 8),
            ("kind", "thermo"),
            ("graphs", 0),
            ("xtc_frames", 128),
            ("energy_frames", 642),
            ("run_sha256", original[0]["run_sha256"]),
            ("early", r.COUNT),
            ("ntomp", 6),
        ):
            with self.subTest(name=name):
                copy = deepcopy(original)
                copy[1][name] = bad
                with self.assertRaises(ValueError):
                    r.summary(copy)
        for bad in (original[:-1], original[::-1], rows([10, 14, 11])):
            with self.assertRaises(ValueError):
                r.summary(bad)

    def test_retains_failures(self):
        t = dict(
            duration_ns=64,
            production_length=True,
            blocks=640,
            samples_per_run=32000,
            ok=False,
            failures=["Test"],
            means={"Test": dict(stock=2.0, candidate=3.0, limit=0.1, ok=False)},
            std={
                "Temperature": dict(
                    stock=2.0, candidate=2.1, relative_limit=0.1, ok=True
                )
            },
        )
        s = dict(
            ok=False,
            failures=["candidate_checkpoint"],
            checks={
                "xtc_chol_vs3out_err_nm": dict(
                    stock=0.0, candidate=0.001, limit=0.0035, ok=True
                )
            },
        )
        pairs = [
            dict(
                rep=i,
                thermo=deepcopy(t),
                structure=deepcopy(s),
                checkpoint_ok=[True, False],
            )
            for i in [1, 2, 3]
        ]
        out = r.diagnostics(pairs)
        self.assertEqual(out[0]["thermal_failures"], ["Test"])
        self.assertEqual(out[1]["structure_failures"], ["candidate_checkpoint"])
        pairs[1]["thermo"]["failures"] = []
        with self.assertRaises(ValueError):
            r.diagnostics(pairs)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "receipt"
            for blob in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}'):
                p.write_text(blob)
                with self.assertRaises(ValueError):
                    r.read(p)


if __name__ == "__main__":
    unittest.main()
