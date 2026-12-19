"""The private C04-D diagnostic checker must reject corrupt evidence offline."""
from pathlib import Path
import io
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_c04d_checks as checks


def xvg():
    labels = ["Lamb-System", *(f"term-{i}" for i in range(38))]
    text = "".join(f'@ s{i} legend "{k}"\n' for i, k in enumerate(labels))
    return (
        text + "".join(str(s * 0.02) + " 1" * 39 + "\n" for s in checks.FRAMES)
    ).encode()


class EnergyRows(unittest.TestCase):
    def test_known_schedule(self):
        values = checks.energies(xvg())
        self.assertEqual(list(values), checks.FRAMES)
        self.assertEqual(values[25000]["Lamb-System"], 1.0)

    def test_bad_inputs(self):
        raw = xvg()
        for invalid in (
            raw.replace(b"s0 ", b"s3 ", 1),
            raw.replace(b" 1 ", b" inf ", 1),
            raw.replace(b"500.0 ", b"500.1111 "),
            raw.replace(b" 1 ", b" ", 1),
            raw.replace(b"Lamb-System", b"missing"),
            raw + raw.splitlines()[-1],
        ):
            with self.subTest(invalid=invalid[-44:]), self.assertRaises(ValueError):
                checks.energies(invalid)

    def test_anchor_sensitivity_and_original_decision(self):
        refs = [checks.energies(xvg()) for _ in range(3)]
        trial = checks.energies(xvg())
        refs[1][25000]["term-0"] = 2.0
        refs[2][25000]["term-0"] = 3.0
        trial[25000]["term-0"] = 4.0
        trial[50000]["term-1"] = 2.0
        metrics = {
            str(step): {
                k: dict(
                    first=1.0, actual=x, delta=x - 1.0, repeat_range=0.0, ok=x == 1.0
                )
                for k, x in row.items()
            }
            for step, row in trial.items()
        }
        metrics["25000"]["term-0"]["repeat_range"] = 2.0
        record = dict(
            metrics=metrics,
            total=156,
            frames=checks.FRAMES,
            ok=False,
            failed=[[25000, "term-0"], [50000, "term-1"]],
        )
        self.assertEqual(checks.anchors(refs, trial, record), [2, 1, 1, 1, 2])
        record["ok"] = True
        with self.assertRaises(ValueError):
            checks.anchors(refs, trial, record)


class Records(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.path = self.root / checks.META
        self.path.write_bytes(b"opaque test bytes")
        self.digest = checks.digest(self.path.read_bytes())

    def test_wrong_bytes_fail_before_parsing(self):
        with patch.object(checks.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "Digest"):
                list(checks.volume(self.path, "0" * 64))
            run.assert_not_called()

    def test_missing_or_linked_volume(self):
        for path in (self.root / "not-present", self.root / "alias"):
            if path.name == "alias":
                path.symlink_to(self.path)
            with self.assertRaisesRegex(ValueError, "Missing or invalid volume"):
                list(checks.volume(path, self.digest))

    def test_only_expected_members_are_read(self):
        data = io.BytesIO()
        with tarfile.open(mode="w", fileobj=data) as archive:
            for name in ("ignore", checks.PACKED, "q/receipts/a", "q/sums.txt"):
                t = tarfile.TarInfo(name)
                t.size = 1
                archive.addfile(t, io.BytesIO(b"x"))
        with patch.object(
            checks.subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 0, data.getvalue()),
        ):
            self.assertEqual(
                dict(checks.volume(self.path, self.digest)),
                {checks.PACKED: b"x", "q/receipts/a": b"x", "q/sums.txt": b"x"},
            )

    def test_forbidden_member(self):
        for name in ("/rooted", "x/../parent", checks.PACKED):
            data = io.BytesIO()
            with tarfile.open(mode="w", fileobj=data) as archive:
                archive.addfile(tarfile.TarInfo(checks.PACKED))
                archive.addfile(tarfile.TarInfo(name))
            with patch.object(
                checks.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, data.getvalue()),
            ):
                with self.assertRaisesRegex(ValueError, "Invalid archive member"):
                    list(checks.volume(self.path, self.digest))

    def test_missing_proof_rejected(self):
        with self.assertRaisesRegex(ValueError, "post-run proof"):
            checks.verify({}, b"")


if __name__ == "__main__":
    unittest.main()
