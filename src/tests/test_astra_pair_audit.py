"""Safety checks for the independent contact audit."""
from pathlib import Path
import sys
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_pair_audit as audit
import verify_equiv as eq


def row(age, count, contacts=110, missed=0):
    return f"GMX5X_AUDIT {age} {count} {contacts} {missed} 0 -0.04 0.5 0.707 0.1" + 20*" 8"


class ContactAudit(TestCase):
    def test_counts_and_reset(self):
        # A 3-step period truncates at the 50-step outer rebuild.
        rows = [row(0, 18), row(1, 17), row(2, 16, missed=2)]
        data = audit.parse_rows(rows, 50, 3, 100)
        self.assertEqual(data[2]["missing"], 2)
        self.assertAlmostEqual(data[2]["ppm"], 2e6/110)
        self.assertAlmostEqual(data[0]["force_rms"], (0.5/1800)**0.5)

    def test_missing_corrupt_or_asymmetric(self):
        a = row(0, 1)
        b = row(1, 1)
        for bad in ([a], [b, a], [a, b, b], [row(0, 1, missed=2), b], [a, row(1, 1, 109)],
                    [a, row(1, 1, missed=1)], [a, b.replace("0.707", "NaN")], [a, b[:-2]]):
            with self.assertRaises(eq.Invalid):
                audit.parse_rows(bad, 1, 2, 20)

    def test_audit_flag_is_untimed(self):
        meta = dict(env={"GMX5X_LIST_AUDIT": "1"}, flags={"audit_list": True}, kind="time")
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection(meta, {})
