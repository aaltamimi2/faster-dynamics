"""Same-state endpoint evaluator. No simulation or decoder required."""
from pathlib import Path
import sys
from unittest import TestCase,skipUnless
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_endpoint as endpoint
import astra_c_public_check as report

FILE=report.PUBLIC/f"{report.TAG}-listed-endpoints.json"


class LayoutTests(TestCase):
    def setUp(self):
        self.cpt=dict(x=np.arange(6).reshape(2,3),v=np.arange(-3,3).reshape(2,3),box=22*np.eye(3))
        self.offset=9*4+4*4+9248*88
        self.raw=bytearray([117])*(self.offset+24+64+128)

    def test_only_state_edited(self):
        original=self.raw[:]
        with patch.object(endpoint,"N",2):
            endpoint.replace_state(self.cpt,self.raw)
        self.assertEqual(self.raw[:self.offset],original[:self.offset])
        self.assertEqual(self.raw[-128:],original[-128:])
        np.testing.assert_array_equal(np.frombuffer(self.raw,"<f8",3,self.offset),[22]*3)
        for index,k in enumerate(("x","v")):
            block=self.offset+24+32*index
            arr=np.frombuffer(self.raw,"<f4",8,block).reshape(2,4)
            np.testing.assert_array_equal(arr[:,:3],self.cpt[k])
            for byte in (block+12,block+28):
                self.assertEqual(self.raw[byte:byte+4],original[byte:byte+4])

    def test_bad_geometry(self):
        with patch.object(endpoint,"N",2):
            for box in (np.eye(2),np.ones((3,3)),np.diag([np.nan,22,22])):
                with self.assertRaises(endpoint.eq.Invalid):
                    endpoint.replace_state({**self.cpt,"box":box},self.raw[:])
            with self.assertRaises(endpoint.eq.Invalid):
                endpoint.replace_state({**self.cpt,"x":np.array([[1.2,1,1],[1,1,1]])},self.raw[:])


@skipUnless(FILE.is_file(),"Requires the complete public endpoint summary")
class Receipts(TestCase):
    def test_all_endpoint_bindings_and_deltas(self):
        doc=report.load(FILE)
        self.assertEqual(doc["patch_sha256"],report.PATCH)
        self.assertEqual(set(doc["windows"]),{"20","50"})
        root=report.ROOT/"src"
        kick=report.load(report.PUBLIC/f"{report.TAG}-step1-lambda.json")
        arms=report.load(report.PUBLIC/f"{report.TAG}-main-paired.json")["arms"]
        for ns,suffix,count in ((20,"1000000-twin",5),(50,"50ns-through-3",8)):
            ref=report.load(report.PUBLIC/f"{report.TAG}-{suffix}.json")
            cases=doc["windows"][str(ns)]
            self.assertEqual(set(cases),set(ref["runs"]))
            self.assertEqual(len(cases),count)
            for name,row in cases.items():
                trial=ref["runs"][name]
                b=row["binding"]
                self.assertEqual(b["label"],trial["label"])
                self.assertEqual(b["steps"],ns*50000)
                self.assertEqual(b["cpt_sha256"],trial["sha256"]["md.cpt"])
                self.assertEqual(b["xvg_sha256"],trial["sha256"]["energy.xvg"])
                build=arms["candidate" if name.startswith("candidate") else "stock"]["build"]
                self.assertEqual(b["lib_sha256"],build["lib_sha256"])
                self.assertEqual(b["inputs"],dict(
                    analysis_sha256=report.digest(root/"astra_c_endpoint.py"),
                    source_sha256=report.digest(root/"astra_virial_ref.cpp"),
                    tpr_sha256=ref["tpr_sha256"],mdp_sha256=report.MDP,
                    fixture_sha256=endpoint.scalar.CGL5,decoder_sha256=kick["gmx_sha256"],
                    evaluator_sha256=kick["reference_executable_sha256"]))
                self.assertEqual(set(row["modes"]),set(endpoint.VIEWS))
                self.assertEqual(set(b["edr"]),set(endpoint.TERMS))
                for a in row["modes"].values():
                    self.assertGreater(a["pairs"],0)
                    self.assertLess(a["net_force_norm"],1.e-6)
                    self.assertEqual({k:v-a["values"][k] for k,v in b["edr"].items()},a["edr_minus_reference"])
