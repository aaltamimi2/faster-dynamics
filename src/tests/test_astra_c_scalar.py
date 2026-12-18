"""Independent scalar checks. Production files remain read-only."""
from pathlib import Path
import sys
from unittest import TestCase, skipUnless
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_c_scalar as scalar


class ScalarTests(TestCase):
    def test_kinetic_tensor(self):
        velocity=np.array([[1., 2., 3.], [2., 0., -1.]])
        mass=np.array([4., 2.])
        expected=np.array([[6.,4.,4.], [4.,8.,12.], [4.,12.,19.]])
        np.testing.assert_array_equal(scalar.kinetic(velocity,mass),expected)
        np.testing.assert_array_equal(scalar.kinetic(velocity[::-1],mass[::-1]),expected)

    def test_finite_gate(self):
        self.assertTrue(scalar.check(.125, 0, .125)["ok"])
        self.assertFalse(scalar.check(.125, 0, .124)["ok"])
        for changed in (np.nan,np.inf,-np.inf):
            for args in ((changed,0,.1),(0,changed,.1),(0,0,changed)):
                with self.assertRaises(scalar.eq.Invalid):
                    scalar.check(*args)
        self.assertEqual(scalar.tolerance("Pres-ZX",-3),.05+3*5e-5)
        self.assertEqual(scalar.tolerance("Kinetic En.",-1),1e-5)
        self.assertEqual(scalar.tolerance("Temperature",300),.003)
        self.assertEqual(scalar.tolerance("Box-X",20),1e-6)

    @skipUnless((scalar.evidence.BASE/scalar.paired.TAG/"step0/forces.f32").is_file(),
                "Requires private step-zero data")
    def test_independent_pressure(self):
        verified=scalar.audit(None,["main"])
        record=verified["versions"]["main"]
        self.assertTrue(verified["ok"])
        self.assertLess(record["charged_peak"]["value"],.002)
        self.assertGreater(record["charged_peak"]["value"],0)
        self.assertEqual(len(record["checks"]),26)
        self.assertAlmostEqual(record["checks"]["Pressure"]["reference"],3.99091,places=5)
        self.assertAlmostEqual(record["checks"]["Temperature"]["reference"],298.94608,places=5)
        ref=scalar.oracle.read_reference(scalar.SP,scalar.eq.require,scalar.eq.sha256)
        v,box,m,_=scalar.checked_initial(None)
        wrong,_=scalar.scalars(ref,v*1.01,box,m)
        for term in ("Pressure","Kinetic En.","Temperature"):
            result=scalar.check(record["checks"][term]["value"],wrong[term],
                                scalar.tolerance(term,wrong[term]))
            self.assertFalse(result["ok"])
