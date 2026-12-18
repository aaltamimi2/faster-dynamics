"""System C input, dual reference and charged-path accounting regression tests."""
from pathlib import Path
import sys
import tempfile
from unittest import TestCase
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_oracle as oracle
import astra_c_sweep
import verify_equiv as eq
from test_astra_native import log


class SparseNative(TestCase):
    def test_sparse_plan(self):
        line=("GMX5X_PLAN m=1156 nexcl=0 alpha=0.339982823579 rc=9.89911336899 mmax=0.388981238547 "
              "kvalid=1300 k=1309 cols=117 nzmax=8 margin=0.03 splitj=4 rsplit=4\n")
        self.assertEqual(eq.ewald_plan(line)["kvalid"], "1300")
        for wrong in ("", line*2, line.replace("k=1309","k=1308"), line.replace("m=1156","m=0"),
                      line.replace("0.33","0.32"), line.replace("0.38","nan"), line.replace("9.89","9.99"),
                      line.replace("margin=0.03","margin=0.02"), line.replace("splitj=4","splitj=0"),
                      line.replace("cols=", "m=1156 cols=")):
            with self.subTest(wrong=wrong),self.assertRaises(eq.Invalid):
                eq.ewald_plan(wrong)

    def test_engine_receipts(self):
        cfg=log("C",stride=10).replace("full=0","full=1").replace(
            "p_loss=0.499932 q_all_zero=1","p_loss=0.497482419 q_all_zero=0")
        budget="GMX5X_NATIVE budget fraction=1 tolerance=0.5 inner_loss=0.00242004986 lifetime=9\n"
        head=("GMX5X_EWALD active M=1156 excl=0 sumQ2=1156 epsfac=9.2623634338378906 "
              "beta=2.8394665718078613 rc=1.1000000238418579 shift=9.0909061327693053e-06\n")
        valid=budget+cfg+head
        self.assertEqual(eq.native_metrics(valid,"C",1001)["config"]["ewald"]["M"],"1156")
        for old,new in [("M=1156","M=1155"),("excl=0","excl=1"),("sumQ2=1156","sumQ2=0"),
                        ("epsfac=9.","epsfac=1."),("rc=1.","rc=2."),("shift=9.","shift=0."),
                        ("q_all_zero=0","q_all_zero=1"),("lifetime=9","lifetime=10"),
                        ("p_loss=0.497482419","p_loss=0.492"), ("full=1","full=0"),
                        (head,""),(head,head*2),(budget,"")]:
            with self.subTest(old=old),self.assertRaises(eq.Invalid):
                eq.native_metrics(valid.replace(old,new),"C",1001)
        with self.assertRaises(eq.Invalid):
            eq.native_metrics(log()+head,"B",1001)
        restart="GMX5X_RESTART step=25000 ekin=1 append=0\n"+valid.replace("frames=1","frames=0")
        self.assertEqual(eq.native_metrics(restart,"C",1001,start_step=25000)["counters"]["frames"],0)
        for wrong in (valid, restart.replace("ekin=1","ekin=0"), restart.replace("append=0","append=1"),
                      restart.replace("frames=0","frames=1"),restart.replace("step=25000","step=25001")):
            with self.assertRaises(eq.Invalid):
                eq.native_metrics(wrong,"C",1001,start_step=25000)
        with self.assertRaises(eq.Invalid):
            eq.native_metrics(restart,"C",1001)

    def test_grid(self):
        matrix=list(astra_c_sweep.grid())
        self.assertEqual(len(matrix),27)
        self.assertEqual(len(dict(matrix)),len(matrix))
        self.assertEqual(len(set(tuple(flags) for _,flags in matrix)),len(matrix))
        self.assertEqual(len([k for k,f in matrix if "--no-tunepme" in f]),13)
        self.assertEqual(len([k for k,f in matrix if "--tunepme" in f]),13)

    def test_input_and_energy(self):
        sp=eq.SYSTEMS["C"]
        self.assertEqual(eq.snapshot("C")["mdp_sha256"],sp.mdp_sha256)
        case=oracle.RESULTS/"astra_sysC/main/C"
        inp=eq.read_json(case/"input/input.json")
        eq.check_parameters("C",inp["resolved"])
        for k in ("fourier-nz","ld-seed","ewald-rtol","pme-order","epsilon-surface","rcoulomb"):
            with self.subTest(k=k),self.assertRaises(eq.Invalid):
                eq.check_parameters("C",{**inp["resolved"], k:"1"})
        file=case/"stock-probe/step0/energy.xvg"
        terms=eq.series(file,sp,0)
        with tempfile.TemporaryDirectory(dir=eq.ROOT/"results") as temp:
            tmp=Path(temp)/"energy.xvg"
            for key in (oracle.SR,oracle.REC):
                tmp.write_text(file.read_text().replace(f"{terms[key][0]:.12f}","0.000000000000"))
                with self.assertRaises(eq.Invalid):
                    eq.series(tmp,sp,0)

    def test_oracle_failure_modes(self):
        sp=eq.SYSTEMS["C"]
        o=oracle.read_reference(sp,eq.require,eq.sha256)
        case=oracle.RESULTS/"astra_sysC/main/C/stock-probe/step0"
        stock=np.fromfile(case/"forces.f32","<f4").astype(float).reshape(-1,3)
        energy=eq.series(case/"energy.xvg",sp,0)
        # Synthetic positive control and single-defect negative controls.
        # No MD outputs are created by this test.
        exact=stock.copy()
        exact[o["ids"]]=o["lj"][o["ids"]]+o["force"]
        scalar={**energy, **{k:[v] for k,v in o["terms"].items()},
                **{k:[v] for k,v in zip(oracle.VIR,o["vir"].ravel())}}
        def test(f=exact,e=scalar):
            return oracle.evaluate(o,stock,f,energy,e)
        self.assertTrue(test()["ok"])
        self.assertFalse(test(stock,energy)["ok"])
        self.assertFalse(test(e={**scalar,oracle.REC:[0.]})["ok"])
        self.assertFalse(test(e={**scalar,"Vir-XX":[1.]})["ok"])
        for i in (0,o["ids"][0],int(o["edges"][1]["i"])):
            bad=exact.copy()
            bad[i,0]+=.5
            self.assertFalse(test(f=bad)["ok"])
