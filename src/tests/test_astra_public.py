"""Portable RF checks. No GPU, compiled libraries or private results required."""
import contextlib
import copy
import io
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, skipUnless

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_public_check as public


class PublicTests(TestCase):
    def test_unambiguous_json(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            f = Path(folder)/"trial.json"
            for invalid in ('{"x": 1,"x": 2}', '{"x": 1e400}', '{"x": NaN}', '{"x": Infinity}'):
                f.write_text(invalid)
                with self.assertRaises(ValueError):
                    public.load(f)

    def test_timing_trials(self):
        count = 2000000
        duration = 100.
        elapsed = 105.
        trial = dict(ns_day=(count-5000+1)*public.NS_DAY/duration, measured_s=duration,
                     process_s=elapsed, complete_ns_day=count*public.NS_DAY/elapsed, edr=401)
        def check(trials):
            return public.check_rates(trials,count,5000,dict(edr=401),rf=True)
        self.assertEqual(check([trial]*3)[0],trial["ns_day"])
        with self.assertRaises(ValueError):
            check([trial]*2)
        for field in trial:
            with self.subTest(field=field),self.assertRaises(ValueError):
                check([trial,trial,{**trial,field:trial[field]*1.01}])

    @skipUnless((public.RF/"verdict.json").exists(), "No RF public records on this host")
    def test_public_files(self):
        with contextlib.redirect_stdout(io.StringIO()) as result:
            public.verify_rf()
        self.assertIn("threshold met on both systems True", result.getvalue())
        self.assertIn("ensemble comparisons passed False", result.getvalue())
        p=public.load(public.RF/"timing_A_main.json")
        for field in ("nsteps","mdp_sha256","stock","native","locked_ratio",
                      "complete_process_ratio","paired_ratio","worst_cross_ratio"):
            bad=copy.deepcopy(p)
            bad[field]=0
            with self.subTest(field=field),self.assertRaises(ValueError):
                public.rf_trials(bad,"A","main")
