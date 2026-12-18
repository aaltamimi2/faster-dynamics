"""Unit tests for archive replay. Never launch a numerical integration here."""
import contextlib
import io
from pathlib import Path
import sys
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_c_replay as replay


class ReplayTests(TestCase):
    def test_failed_measurement_can_reproduce(self):
        recorded = dict(ok=False, failures=["Density"], receipt_sha256="private",
                        density_change=.06)
        result = dict(system="C", gate="thermo", mdp_sha256=replay.evidence.MDP, ok=False,
                      thermo=dict(failures=["Density"], density_change=.06))
        with mock.patch.object(replay.eq, "compare", return_value=result), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            replay.compare_gate(Path("stock"),Path("candidate"),"thermo",recorded)
            self.assertIn("Reproduced failure",out.getvalue())
            with self.assertRaises(replay.eq.Invalid):
                replay.compare_gate(Path("stock"),Path("candidate"),"thermo",dict(recorded,ok=True))
            with self.assertRaises(replay.eq.Invalid):
                replay.compare_gate(Path("stock"),Path("candidate"),"thermo",dict(recorded,density_change=.01))

    def test_stored_inputs_cannot_change(self):
        result = dict(system="C", gate="step0", ok=True, step0={}, mdp_sha256="0"*64)
        with mock.patch.object(replay.eq,"compare",return_value=result), self.assertRaises(replay.eq.Invalid):
            replay.compare_gate(Path("stock"), Path("candidate"), "step0", dict(ok=True))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            replay.normalized(dict(mean=float("nan")))
