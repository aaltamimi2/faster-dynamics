"""Check static-control pairing and failure reporting with synthetic samples."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_s3_a_static_receipt as check  # noqa: E402


def fixture():
    def metrics(n, limit):
        return {
            str(i): dict(stock=1.0, candidate=1.0, ok=True, **{limit: 0.1})
            for i in range(n)
        }

    t = dict(
        duration_ns=64,
        production_length=True,
        blocks=640,
        samples_per_run=32000,
        means=metrics(20, "limit"),
        std=metrics(4, "relative_limit"),
        ok=True,
        failures=[],
    )
    s = dict(checks=metrics(10, "limit"), ok=True, failures=[])
    ref = dict(
        label="s3a-v72d-static-control",
        steps=check.paired.COUNT,
        kind="thermo",
        resetstep=0,
        run_sha256=check.CONTROL,
        outer=[["25", "1.411"]],
    )
    cpt = dict(
        step=ref["steps"],
        time_ps=64000,
        system="A",
        natoms=5259,
        ok=True,
        checks={str(i): True for i in range(4)},
    )
    prior = dict(
        runs=[],
        diagnostic_pairs=[
            dict(thermo=deepcopy(t), structure=deepcopy(s), checkpoint_ok=[True, True])
            for _ in range(3)
        ],
    )
    extra = dict(
        **check.PINS,
        formal_rescored=3,
        prior=check.paired.SOURCES,
        supplemental=True,
        duration_ns=64,
        control=ref,
        cpt=cpt,
        comparisons=[],
    )
    for j, (arm, rep) in enumerate(check.paired.ORDER):
        run = {
            k + "_sha256": f"{k}-{j}" for k in ("run", "command", "edr", "xtc", "cpt")
        }
        prior["runs"].append(run)
        tar = dict(
            kind="time",
            steps=check.paired.COUNT,
            resetstep=check.paired.RESET,
            label=f"s3a-v72d-p9-tri-early-{arm}",
            outer=ref["outer"],
            run_sha256=run["run_sha256"],
            command_sha256=run["command_sha256"],
            hashes={k: run[k + "_sha256"] for k in ("edr", "xtc", "cpt")},
        )
        extra["comparisons"].append(
            dict(
                arm=arm,
                rep=rep,
                leg=j + 1,
                supplemental=True,
                target=tar,
                thermo=deepcopy(t),
                structure=deepcopy(s),
            )
        )
    return prior, extra


class Supplemental(unittest.TestCase):
    def setUp(self):
        self.prior, self.extra = fixture()
        self.rows = self.extra["comparisons"]
        # The separate primary suite checks measured timing. Keep the real
        # diagnostic evaluator and mock only the already completed timing proof.
        stub = patch.object(
            check.paired, "verify", return_value={"diagnostic_only": "original"}
        )
        stub.start()
        self.addCleanup(stub.stop)

    def run_check(self):
        return check.verify(self.prior, self.extra)

    def test_missing_leg(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.run_check()

    def test_crossed_artifact(self):
        self.rows[1]["target"]["hashes"]["xtc"] = self.rows[0]["target"]["hashes"][
            "xtc"
        ]
        with self.assertRaises(ValueError):
            self.run_check()

    def test_shared_reference(self):
        self.rows[3]["structure"]["checks"]["1"]["stock"] = 1.001
        with self.assertRaises(ValueError):
            self.run_check()

    def test_measured_observable(self):
        self.rows[1]["thermo"]["std"]["1"]["candidate"] = 1.001
        with self.assertRaises(ValueError):
            self.run_check()

    def test_original_window(self):
        self.extra["control"]["resetstep"] = 5000
        with self.assertRaises(ValueError):
            self.run_check()

    def test_retained_failure(self):
        self.prior["diagnostic_pairs"][2]["thermo"]["means"]["1"]["candidate"] = 1.2
        t = self.rows[-1]["thermo"]
        t["means"]["1"].update(candidate=1.2, ok=False)
        t.update(failures=["1"], ok=False)
        res = self.run_check()
        self.assertEqual(res["original_paired"], "original")
        self.assertEqual(res["static_vs_stock"]["thermal_passed"], 72)
        self.assertEqual(res["static_vs_candidate"]["thermal_passed"], 71)
        self.assertEqual(res["static_vs_candidate"]["structure_passed"], 30)
        t.update(failures=[], ok=True)
        with self.assertRaises(ValueError):
            self.run_check()
