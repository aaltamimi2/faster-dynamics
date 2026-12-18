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
    def test_charge_partition_dispatch(self):
        import astra_c_gate as gate
        with self.assertRaises(eq.Invalid):
            gate.command("stock-check","main","step0",stock="gg00t8",splitj=8)
        with self.assertRaises(eq.Invalid):
            gate.command("c03","main","step0",splitj=3)
        cmd=gate.command("c03","main","step0",splitj=8)
        self.assertEqual(cmd[cmd.index("--splitj")+1],"8")
        cfg=dict(mode="graph",cells=2,full=1,prune=10,ci=4,splitj=8)
        env={"GMX5X_"+k:str(cfg[x]) for k,x in
             [("NATIVE","mode"),("CI","ci"),("CELLS","cells"),("FULL","full"),("PRUNE","prune")]}
        env["GMX5X_EWALD_SPLITJ"]="8"
        meta=dict(system="C",flags=dict(native=cfg),env=env)
        plan=dict(splitj="8",rsplit="4")
        metrics=dict(native=dict(config=dict(mode="graph",ci="4",cells="2",full="1",prune="10",plan=plan)))
        eq.check_native_selection(meta,metrics)
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection(dict(meta,system="B"),metrics)
        plan["splitj"]="4"
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection(meta,metrics)
        env.pop("GMX5X_EWALD_SPLITJ")
        with self.assertRaises(eq.Invalid):
            eq.check_native_selection(meta,metrics)
        cfg.pop("splitj")
        eq.check_native_selection(meta,metrics)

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
        # On restart the density and the two pressure terms must agree
        # with an independent estimate from the original full-precision cpt.
        resumed=restart.replace("rho=10.2","rho=8.76586246").replace(
            "0.497482419","0.497425139").replace("0.00242004986","0.00241977139")
        reference=dict(n=90483, step=25000, stride=10, fraction=1., tolerance=.5, rho=8.7658624649,
                       outer=1.849, p_loss=.497425139, inner=1.28, inner_loss=.00241977139, box=[22.00174]*3)
        eq.native_metrics(resumed,"C",1001,start_step=25000,restart_budget=reference)
        for name,wrong in [("n",90482),("step",25001),("stride",8),("rho",8.765),
                           ("p_loss",.497482419),("inner_loss",.004),("inner",1.278),("tolerance",.51)]:
            with self.subTest(changed=name),self.assertRaises(eq.Invalid):
                eq.native_metrics(resumed,"C",1001,start_step=25000,restart_budget={**reference,name:wrong})
        with self.assertRaises(eq.Invalid):
            eq.native_metrics(valid,"C",1001,restart_budget=reference)

    def test_static_layout(self):
        for layout in ("8x8","8x4"):
            self.assertTrue(eq.static_list_log("Using a "+layout+" pair-list setup:\n"))
        for line in ("Using a dual 8x4 pair-list setup updated with dynamic, rolling pruning:",
                     "Using a 8x4 pair-list setup:\nrolling pruning", "Using a 4x4 pair-list setup:"):
            self.assertFalse(eq.static_list_log(line))

    def test_grid(self):
        matrix=list(astra_c_sweep.grid())
        self.assertEqual(len(matrix),27)
        self.assertEqual(len(dict(matrix)),len(matrix))
        self.assertEqual(len(set(tuple(flags) for _,flags in matrix)),len(matrix))
        self.assertEqual(len([k for k,f in matrix if "--no-tunepme" in f]),13)
        self.assertEqual(len([k for k,f in matrix if "--tunepme" in f]),13)

    def test_input_and_energy(self):
        sp=eq.SYSTEMS["C"]
        if not (eq.BENCH/sp.directory/sp.gro).exists():
            self.skipTest("Requires private System C inputs and stock energy series")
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
        if not (oracle.REF/"dual_reference.json").exists():
            self.skipTest("Requires private full oracle and stock forces")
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
        # One charged component over its limit can pass the RMS and L2 gates.
        bad=exact.copy()
        bad[o["ids"][0],0]+=.011
        localized=test(f=bad)
        self.assertFalse(localized["ok"])
        self.assertEqual(localized["failures"],["charged_electrostatic_max_component"])
        self.assertTrue(oracle.charged_peak_check({"max_component":.01})["ok"])
        for value in (np.nextafter(.01, 1.),-1.,np.inf,np.nan):
            self.assertFalse(oracle.charged_peak_check({"max_component":value})["ok"])


class ProfileWindow(TestCase):
    def test_zero_double_count(self):
        from astra_c_profile import union
        self.assertEqual(union([(0,10),(1,9),(3,6),(10,15),(9,18),(21,24)]),21)
        self.assertEqual(union([]),0)
        self.assertEqual(union([(12,14),(5,13),(5,13)]),9)

    def test_kernel_categories(self):
        from astra_c_profile import category
        for name,kind in [("void gmx::nbnxm_kernel_ElecEwTwinCut_VdwLJ_F","PP"),
                          ("void pme_gather_kernel","PME_spread_gather"),("void regular_fft","FFT"),
                          ("void gmx5x::ewald::recipForceKernel","reciprocal"),
                          ("gmx5x::ewald::ewaldRealSpaceKernel","sparse"),
                          ("gmx5x::ljI16Kernel","LJ"),("fusedLeapFrogZeroFAndCouple","coupling")]:
            self.assertEqual(category(name),kind)


class GatherSelection(TestCase):
    def test_compare_ulp(self):
        from astra_c_select import differences
        x=np.array([1.,0.,-2.],dtype=np.float32)
        self.assertTrue(differences(x,x.copy())["bitwise"])
        y=x.copy()
        y[1]=-0.
        self.assertFalse(differences(x,y)["bitwise"])
        self.assertEqual(differences(x,y)["nonzero"],0)
        y[0]=np.nextafter(y[0],np.float32(2.))
        self.assertEqual(differences(x,y)["nonzero"],1)
        with self.assertRaises(eq.Invalid):
            differences(x,x.astype(float))
        y[1]=np.nan
        with self.assertRaises(eq.Invalid):
            differences(x,y)

    def test_balanced_screen(self):
        from astra_c_select import SCHEDULE, tag
        for group in list(SCHEDULE)+list(zip(*SCHEDULE)):
            self.assertEqual(sorted(group),[4,8,16])
        self.assertEqual(len(set(tag(j) for j in SCHEDULE[0])),3)


class EndpointEvidence(TestCase):
    def test_invalid_ensemble_path(self):
        import astra_c_rescore
        with self.assertRaises(eq.Invalid):
            astra_c_rescore.verify("../c02p10",1000000,False)

    def test_analytic_and_frame_bounds(self):
        import astra_c_rescore
        if not (astra_c_rescore.evidence.BASE/"input/input.json").exists():
            self.skipTest("Requires private run records and checkpoint rescores")
        for k in ("c01p10","c02p10"):
            data=astra_c_rescore.verify(k,1000000,False)
            check=data["frames"][-1]
            self.assertEqual(check["step"],1000000)
            self.assertLess(abs(check["d_total_vs_model"]),data["tol_model"])
            self.assertLess(abs(check["d_total_vs_exact_shifted"]),data["tol_model"])


class Phase4Cohort(TestCase):
    def test_frozen_invocation(self):
        import astra_c_paired as proof
        trial = dict(build={"gmx":"gmx"}, device={"uuid":"GPU-test"},
                     env=dict(proof.PARAMS,CUDA_VISIBLE_DEVICES="GPU-test",GMX_MAXBACKUP="0"),
                     command=["gmx","mdrun","-s","in.tpr","-deffnm","md","-nsteps","1000000",
                              *proof.MDRUN,"-resetstep","20000"])
        proof.confirm_command(trial,True,1000000)
        for change in [
            {"env":dict(trial["env"],GMX5X_EWALD_SPLITJ="4")},
            {"env":dict(trial["env"],GMX_DISABLE_DYNAMICPRUNING="1")},
            {"command":[*trial["command"],"-nstlist","100"]},
            {"command":[*trial["command"][:-1],"19999"]}
        ]:
            with self.subTest(change=change),self.assertRaises(eq.Invalid):
                proof.confirm_command(dict(trial,**change),True,1000000)

    def test_consecutive_intervals(self):
        import astra_c_cohort as c
        self.assertEqual(len({c.location(k) for k in c.JOBS}),8)
        self.assertEqual(c.stem("tuned2"),"locked-default-r2")
        self.assertEqual(c.stem("candidate3"),"c03p10j16-r3")
        with self.assertRaises(eq.Invalid):
            c.location("candidate4")
        with self.assertRaises(eq.Invalid):
            c.report_path("structure","tuned2","candidate3")
        d=dict(steps=list(range(0,60000,10000)),nframes=6,series=dict(N_clusters=[14,14,13,14,14,14]))
        self.assertEqual(c.segment(d),[
            dict(clusters=14,frames=2,first_step=0,last_step=10000),
            dict(clusters=13,frames=1,first_step=20000,last_step=20000),
            dict(clusters=14,frames=3,first_step=30000,last_step=50000)])
        with self.assertRaises(eq.Invalid):
            c.segment(dict(d,nframes=7))
        with self.assertRaises(eq.Invalid):
            c.segment(dict(d,series=dict(N_clusters=[14,14,0,14,14,14])))

    def test_existing_cohort(self):
        import astra_c_cohort as c
        from unittest.mock import patch
        with patch.object(c,"N",1000000):
            if not (c.location("candidate")/"trajectory-stats.json").exists():
                self.skipTest("Requires retained 20 ns cohort")
            for key in c.JOBS[:4]:
                row=c.verify_arm(key)
                self.assertEqual(row["metrics"]["energy_frames"],41)
                self.assertEqual(row["metrics"]["xtc_frames"],101)
            for lr in c.PAIRS[:5]:
                for mode in ("structure","thermo"):
                    self.assertTrue(c.report_path(mode,*lr).is_file())
            data=eq.read_json(c.location("candidate")/"trajectory-stats.json")
            self.assertEqual([(e["clusters"],e["frames"]) for e in c.segment(data)],[(14,11),(13,90)])
