"""RF smoke preflight failures do not need a CUDA device or a GROMACS installation."""
from pathlib import Path
import sys
import tempfile
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_rf_smoke as rf
import verify_equiv as eq


class RfPreflight(TestCase):
    def test_recipe_matches_each_archived_tpr(self):
        self.assertEqual(rf.SCHEDULE,(0,1,5,10,100,101,25000))
        recipe=eq.ROOT / "notes/astra_v70_build.md"
        self.assertEqual(set(rf.TPR),{"A","B"})
        for digest in rf.TPR.values():
            self.assertRegex(digest,r"^[0-9a-f]{64}$")
            if recipe.is_file():
                self.assertIn(digest,recipe.read_text())

    def test_mutation_and_cross_system_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            opaque=folder/"fixture.dat"
            opaque.write_bytes(b"check_input is only the first digest gate")
            digest=eq.sha256(opaque)
            for key,other in (("A","B"),("B","A")):
                sp=eq.SYSTEMS[key]
                mdp=eq.BENCH/sp.directory/sp.mdp
                self.assertEqual(eq.sha256(mdp), sp.mdp_sha256)
                rf.check_input(key,mdp,opaque,digest)
                bad=folder/"changed.mdp"
                bad.write_bytes(mdp.read_bytes()+b"\n")
                for args in [(other,mdp,opaque,digest), (key,bad,opaque,digest),
                             (key,mdp,opaque,""), (key,mdp,opaque,rf.TPR[key])]:
                    with self.subTest(system=key), self.assertRaises(eq.Invalid):
                        rf.check_input(*args)
                opaque.write_bytes(opaque.read_bytes()+b"x")
                with self.assertRaises(eq.Invalid):
                    rf.check_input(key,mdp,opaque,digest)
                digest=eq.sha256(opaque)
