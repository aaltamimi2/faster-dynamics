"""Offline regression tests. No external inputs, MD software or compute reservations."""
from collections import Counter
import csv
from decimal import Decimal as D
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = ROOT / "validation" / "inputs"
sys.path[:0] = [str(HERE), str(INPUTS), str(ROOT / "analysis")]
from check_box import inspect_box
import plan
from build_wat_tip3p import build_wat_start
from thresholds import primary_endpoints_for_system

A1 = ROOT / "results/public_samples_abc/system_A_sc_membrane_cg/system_A_100ns.gro"


def mdp(path):
    pairs = (line.partition(";")[0].strip() for line in path.read_text().splitlines())
    return dict(tuple(t.strip() for t in line.split("=",1)) for line in pairs if line)


class TestPlanning(unittest.TestCase):
    def setUp(self):
        self.rows = plan.make()

    def test_snapshot_and_cost_stages(self):
        self.assertEqual((HERE / "matrix.csv").read_text(), plan.encode(self.rows))
        self.assertEqual(Counter(r["status"] for r in self.rows), {"HOLD":171,"UNSUPPORTED":30})
        early = [r for r in self.rows if r["module"] in ("prep-screen","smoke","core")]
        self.assertEqual((len(early),sum(r["duration_ns"] for r in early)), (30,492))
        self.assertEqual(sum(r["duration_ns"] for r in early if r["start"]=="D01"),172)
        self.assertEqual(sum(r["duration_ns"] for r in self.rows if r["system"]=="A2"
                             and r["module"] in ("prep-confirm","confirm")),1920)
        for r in self.rows:
            self.assertEqual(D(str(r["duration_ns"]))*1000000,r["steps"]*r["dt_fs"])
            self.assertEqual(r["steps"]%r["edr_stride_steps"],0)

    def test_support(self):
        for r in self.rows:
            if r["arm"]=="D9":
                self.assertEqual(r["system"],"A1")
            if r["engine"].startswith("V"):
                self.assertEqual((r["ensemble"],r["dt_fs"]),("NPT",20))
                self.assertNotEqual(r["system"],"WAT")
            if r["ensemble"]=="NVE":
                self.assertEqual((r["ld_seed"],r["tau_p_ps"]),("",""))
            if r["module"]=="future":
                self.assertEqual((r["arm"],r["status"]),("X","UNSUPPORTED"))
            if r["system"]=="WAT":
                self.assertEqual(r["engine"],"stock_water")

    def test_paired_starts(self):
        for s in plan.SIZES:
            for phase,n,mod in (("D",3,"core"),("C",6,"confirm")):
                seeds = set()
                for i in range(1,n+1):
                    rows = [r for r in self.rows if r["system"]==s and r["module"]==mod
                            and r["start"]==f"{phase}{i:02d}"]
                    self.assertCountEqual([r["arm"] for r in rows],["S","L","P4"])
                    self.assertEqual(len({r["ld_seed"] for r in rows}),1)
                    seeds.add(rows[0]["ld_seed"])
                self.assertEqual(len(seeds),n)
        prep = [r for r in self.rows if r["arm"]=="PREP"]
        self.assertEqual(len({r["gen_seed"] for r in prep}),18)
        for y in (r for r in self.rows if r["module"]=="rotate"):
            x = next(r for r in self.rows if r["module"]=="core" and r["system"]=="A2"
                     and r["arm"]==y["arm"] and r["start"]==y["start"])
            self.assertEqual(y["ld_seed"],x["ld_seed"])

    def test_calculation(self):
        row = next(r for r in self.rows if r["module"]=="core")
        with TemporaryDirectory() as d:
            path = Path(d) / "prices.csv"
            header = "cost_key,ns_day,extra_s,node_usd_h\n"
            values = row["cost_key"] + ",480,1800,2\n"
            path.write_text(header+values)
            # 20 ns at 480 ns/day = 1 h. Add 1/2 h, $2 fixed and 25% reserve.
            self.assertEqual(plan.project([row],path,D(2),D(".25")), D("6.25"))
            for bad in ("", values+values, values.replace("480","0"),values.replace("480","NaN")):
                path.write_text(header+bad)
                with self.assertRaises(ValueError):
                    plan.project([row],path,D(0),D(".25"))

    def test_pilot_filter(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "pilot.csv"
            out = subprocess.check_output([sys.executable,"-B",str(HERE/"plan.py"),
                     "--modules","prep-screen","smoke","core","--start","D01",
                     "--rate-template",str(path)],text=True)
            self.assertIn("core 6 legs 120 ns",out)
            with path.open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),8)

    def test_membrane_endpoints(self):
        expected = set(("temp_total temp_group_0 temp_group_1 density volume u_per_bead "
                        "k_per_bead lj_sr_per_bead pressure_hydro conserved_drift "
                        "pressure_aniso apl d_hh s_cg improper_mean apl_sd box_lz").split())
        self.assertEqual({v.key for v in primary_endpoints_for_system("A")},expected)
        for label,template in (("A1","cg_prod_A.mdp"),("W32768","cg_prod_B.mdp")):
            cfg = mdp(INPUTS/"mdp"/template)
            for r in self.rows:
                if r["system"]==label and r["engine"] in ("V71.3","V72D-slim"):
                    self.assertEqual(r["edr_stride_steps"],int(cfg["nstenergy"]))
                    self.assertEqual(r["dt_fs"],1000*D(cfg["dt"]))

    def test_tip3p_settings(self):
        with TemporaryDirectory() as d:
            for seed in plan.BASE[:3]:
                dest = Path(d) / str(seed)
                info = build_wat_start(seed,dest)
                self.assertEqual(info["natoms"],30000)
                self.assertEqual(info["n_molecules"],10000)
                rows = [r for r in self.rows if r["system"]=="WAT" and r["seed_base"]==seed]
                self.assertEqual(len(rows),4)
                for r in rows:
                    template = {"NVT":"heat","NPT":"npt","NVE":f'nve_{r["dt_fs"]}fs'}[r["ensemble"]]
                    cfg = mdp(dest/"mdp"/(template+".mdp"))
                    self.assertEqual(D(cfg["dt"])*1000,r["dt_fs"])
                    self.assertEqual(int(cfg["nsteps"]),r["steps"])
                    self.assertEqual(int(cfg["nstenergy"]),r["edr_stride_steps"])
                    for field,key in (("gen_seed","gen-seed"),("ld_seed","ld-seed"),
                                      ("tau_p_ps","tau-p")):
                        if r[field]!="":
                            self.assertEqual(D(cfg[key]),D(r[field]))
                    if r["ensemble"]=="NVE":
                        self.assertEqual([cfg[k].lower() for k in ("pcoupl","tcoupl","comm-mode")],
                                         ["no","no","none"])


class TestIntake(unittest.TestCase):
    def test_public_a1(self):
        a = inspect_box(A1,"A1",1.411)
        self.assertFalse(a["flags"])
        self.assertEqual(a["sites"],5259)
        self.assertTrue(a["has_all_velocities"])
        self.assertEqual(a["example_grid_for_one_cell_per_radius"],[5,5,8])
        self.assertEqual(inspect_box(A1,"A2")["result"],"REVIEW")

    def test_copy_detection_and_size_limit(self):
        # A disposable synthetic duplicate is only a negative test for the intake checker.
        lines = A1.read_text().splitlines()
        atoms = lines[2:-1]
        box = [float(v) for v in lines[-1].split()]
        second = [a[:20]+f"{float(a[20:28])+box[0]:8.3f}"+a[28:] for a in atoms]
        box[0] *= 2
        with TemporaryDirectory() as d:
            path = Path(d) / "synthetic.gro"
            path.write_text("\n".join(["COPY DETECTION TEST","10518",*atoms,*second,
                                       " ".join(map(str,box))])+"\n")
            a = inspect_box(path,"A2",1.411)
            self.assertEqual(a["flags"],["Near-exact duplicated coordinates along x"])
            self.assertGreater(a["half_x_same_site_fraction_within_0.005nm"],0.999)
            self.assertFalse(a["slim_particle_limit_obeyed"])
            self.assertFalse(a["example_eight_bit_key_possible"])
            self.assertEqual(a["example_grid_for_one_cell_per_radius"],[10,5,8])
            self.assertAlmostEqual(a["projected_area_nm2"]/288,
                                   inspect_box(A1,"A1")["projected_area_nm2"]/144)
            path.write_text("short\n2\n0 0 0\n")
            with self.assertRaises(ValueError):
                inspect_box(path,"A2")


if __name__=="__main__":
    unittest.main()
