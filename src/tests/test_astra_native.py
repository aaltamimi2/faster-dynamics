"""Exercise the native method and schedule receipts without a GPU."""
import copy
from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_apply_native as patcher
import verify_equiv as eq


def log(system="B", nsteps=1001, stride=4, method="graph"):
    sp = eq.SYSTEMS[system]
    radius, table = eq.NATIVE_RADII[system]
    ns = sp.nstlist
    calc = 100 if system == "A" else 1000
    # Independent schedule enumeration. Native validator uses a closed form.
    steps = range(nsteps + 1)
    searches = sum(s % ns == 0 for s in steps)
    prunes = sum((s % ns) % stride == 0 for s in steps)
    samples = sum(s % calc == 0 or s == nsteps for s in steps)
    frames = sum(s % sp.xtc_stride == 0 for s in steps)
    replays = max(0, searches - 2) if method == "graph" else 0
    return (f"GMX5X_NATIVE active mode={method} n={sp.atoms} ci=4 cells=2 full=0 mask=atom geometry=1x1 "
            f"nstlist={ns} prune={stride} outer={radius} inner={table[stride]} rho=10.2 "
            f"p_loss=0.499932 q_all_zero=1\n"
            f"GMX5X_NATIVE complete steps={nsteps + 1} epochs={searches} graphs={min(3, replays)} "
            f"replays={replays} searches={searches} prunes={prunes} samples={samples} frames={frames}\n")


class NativeValidation(TestCase):
    def test_split_pressure_budget(self):
        sample = log(stride=10).replace("outer=1.841 inner=1.316", "outer=1.891 inner=1.216")
        sample = sample.replace("p_loss=0.499932", "p_loss=0.246458098")
        header = "GMX5X_NATIVE budget fraction=0.5 tolerance=0.5 inner_loss=0.245500267 lifetime=9\n"
        full = header + sample
        self.assertEqual(eq.native_metrics(full, "B", 1001)["config"]["lifetime"], "9")
        pred = "GMX5X_NATIVE predictor fraction=0.25 shift_cap=0.057 dt=0.02\n"
        trial = pred + full.replace("full=0", "full=1")
        self.assertEqual(eq.native_metrics(trial, "B", 1001)["config"]["predictor"]["fraction"], "0.25")
        for wrong in (pred+trial, pred+full, trial.replace("0.057", "0.059"), trial.replace("dt=0.02", "dt=0.04"),
                      trial.replace("fraction=0.25", "fraction=0.9")):
            with self.assertRaises(eq.Invalid):
                eq.native_metrics(wrong, "B", 1001)
        for wrong in (sample, header+full, full.replace("lifetime=9", "lifetime=8"),
                      full.replace("1.216", "1.215"), full.replace("0.245500267", "0.254"),
                      full.replace("0.246458098", "0.20"), full.replace("0.245500267", "0.0001"),
                      full.replace("tolerance=0.5", "tolerance=1")):
            with self.assertRaises(eq.Invalid):
                eq.native_metrics(wrong, "B", 1001)

    def test_short_runs_graphs_and_outputs(self):
        for key in ("A", "B"):
            for n in (0, 1, 5, 10, 11, 24, 25, 49, 50, 51, 100, 999, 1000, 1001, 25000, 50000):
                for stride in eq.NATIVE_RADII[key][1]:
                    for mode in ("graph", "direct"):
                        m = eq.native_metrics(log(key, n, stride, mode), key, n)
                        self.assertEqual(m["counters"]["steps"], n + 1)

    def test_no_silent_drift(self):
        original = log()
        for good, bad in [("67566", "67565"), ("nstlist=50", "nstlist=25"), ("q_all_zero=1", "q_all_zero=0"),
                          ("geometry=1x1", "geometry=4x1"), ("1.841", "1.840"),
                          ("inner=1.17", "inner=1.169"), ("p_loss=0.499932", "p_loss=nan"),
                          ("p_loss=0.499932", "p_loss=0.5"), ("steps=1002", "steps=1001"),
                          ("prunes=261", "prunes=260"), ("searches=21", "searches=22"),
                          ("samples=3", "samples=2"), ("frames=1", "frames=0"),
                          ("graphs=3 replays=19", "graphs=0 replays=0"), ("mode=graph", "mode=direct"),
                          ("prune=4", "prune=4 prune=4")]:
            self.assertIn(good, original)
            with self.subTest(bad=bad), self.assertRaises(eq.Invalid):
                eq.native_metrics(original.replace(good, bad), "B", 1001)
        for wrong in (original + original, original.splitlines()[0], ""):
            with self.assertRaises(eq.Invalid):
                eq.native_metrics(wrong, "B", 1001)

    def test_execution_must_match_request(self):
        meta = {"flags": {"native": dict(mode="graph", ci=4, cells=2, prune=4, full=0)},
                "env": {"GMX5X_NATIVE": "graph", "GMX5X_CI": "4", "GMX5X_CELLS": "2",
                        "GMX5X_PRUNE": "4", "GMX5X_FULL": "0"}}
        m = {"native": eq.native_metrics(log(), "B", 1001)}
        eq.check_native_selection(meta, m)
        eq.check_native_selection({"flags": {}, "env": {}}, {})
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection(meta, {})
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection({"flags": {}, "env": {}}, m)
        for k in meta["env"]:
            wrong = copy.deepcopy(meta)
            wrong["env"][k] = "different"
            with self.assertRaises(eq.Invalid):
                eq.check_native_selection(wrong, m)

    def test_source_anchors_fail_closed(self):
        md = '#include "shellfc.h"\n    while (!bLastStep)\n'
        patched = patcher.modify("mdrun/md.cpp", md, "")
        self.assertIn("astra_native.hpp", patched)
        self.assertIn("astra_md_entry.inc", patched)
        self.assertEqual(patched.count("while (!bLastStep)"), 1)
        for bad in ("", md + md):
            with self.assertRaises(RuntimeError):
                patcher.modify("mdrun/md.cpp", bad, "")
