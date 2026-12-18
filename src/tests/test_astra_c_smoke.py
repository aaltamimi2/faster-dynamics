"""Tests of the standalone System C smoke reference and the fixed diagnostic commands."""
from pathlib import Path
import sys
import tempfile
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_compact_ref as ref
import astra_c_oracle as oracle
import astra_c_smoke as smoke
import verify_equiv as eq


class SmokeTests(TestCase):
    def test_compact_layout(self):
        for version, digest in ref.TPR.items():
            with self.subTest(version=version):
                d = ref.read(digest)
                self.assertEqual(d["force"].shape, (1156,3))
                self.assertEqual(np.sum(np.isfinite(d["lj"][:,0])),1162)
                self.assertTrue(np.isfinite(d["lj"][d["ids"]]).all())
                self.assertEqual(len(d["edges"]),3)
        with self.assertRaises(eq.Invalid):
            ref.read("0"*64)

    def test_tampering(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as scratch:
            target=Path(scratch)/"modified.json"
            target.write_bytes(ref.FILE.read_bytes()+b" ")
            with patch.object(ref,"FILE",target), self.assertRaises(eq.Invalid):
                ref.read(ref.TPR["main"])
            mdp=eq.BENCH/ref.SP.directory/ref.SP.mdp
            with self.assertRaises(eq.Invalid):
                smoke.verify_inputs(mdp,target,eq.sha256(target))
            with self.assertRaises(eq.Invalid):
                smoke.verify_inputs(target,target,ref.TPR["main"])

    def test_command(self):
        a=smoke.command("gmx","input",False,25000)
        b=smoke.command("gmx","input",True,25000)
        self.assertEqual([i for i,(x,y) in enumerate(zip(a,b)) if x!=y],
                         [a.index("-update")+1,a.index("-pme")+1])
        for cmd in (a,b):
            self.assertEqual(cmd[-1],"-notunepme")
            self.assertEqual(cmd[7],"25000")
            self.assertTrue(set(cmd).isdisjoint(["-resetstep","-noconfout","-nstlist","-cpi"]))
        self.assertEqual(smoke.ENV["GMX5X_EWALD_SPLITJ"],"16")
        with self.assertRaises(eq.Invalid):
            smoke.command("gmx","input",True,1)

    @skipUnless((oracle.REF/"dual_reference.json").is_file(), "Requires private oracle")
    def test_full_and_compact(self):
        full = oracle.read_reference(ref.SP,eq.require,eq.sha256)
        compact = ref.read(ref.TPR["main"])
        self.assertEqual(ref.encode(full),ref.FILE.read_bytes())
        base = eq.ROOT/"results/astra_sysC/main/C"
        runs = [base/label/"step0" for label in ("stock-probe","c03p10j16")]
        inputs = [eq.read_json(r/"run.json") for r in runs]
        for r,d in zip(runs,inputs):
            for name in ("forces.f32","energy.xvg"):
                self.assertEqual(eq.sha256(r/name),d["sha256"][name])
            self.assertEqual(smoke.command(d["build"]["gmx"],d["command"][3],bool(d["flags"].get("native")),0),
                             d["command"][:-2])
        forces=[np.fromfile(r/"forces.f32","<f4").astype(float).reshape(-1,3) for r in runs]
        energy=[eq.series(r/"energy.xvg",ref.SP,0) for r in runs]
        a,b=[oracle.evaluate(data,*forces,*energy) for data in (full,compact)]
        for edge in a["cutoff_edges"]:
            edge["edge"] = {k:edge["edge"][k] for k in ("i","j","d2_minus_rc2")}
        self.assertEqual(a,b)
        self.assertTrue(a["ok"])
        actual=eq.read_json(runs[1].parent/"step0.json")["step0"]["continuum"]
        self.assertEqual(a["checks"].keys(),actual["checks"].keys())
        for k,entry in actual["checks"].items():
            self.assertAlmostEqual(a["checks"][k]["value"],entry["value"],places=13)
            self.assertEqual(a["checks"][k]["ok"],entry["ok"])
