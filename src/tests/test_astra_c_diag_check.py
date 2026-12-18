"""Mutations of public supplemental data. Uses only the Python standard library."""
import contextlib
import io
from pathlib import Path
import sys
from unittest import TestCase, skipUnless

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import astra_c_diag_check as check

PUBLIC=check.PUBLIC
KICK=PUBLIC/f"{check.TAG}-step1-lambda.json"
TABLE=PUBLIC/f"{check.TAG}-energy-distributions.json"


@skipUnless(KICK.is_file(), "Requires published reconstruction")
class ReconstructionTest(TestCase):
    def setUp(self):
        self.stock=check.read("main-paired")["arms"]["stock"]["build"]
        self.gates=check.read("gates")
        self.data=check.read("step1-lambda")

    def verify(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check.check_kick(self.data,self.gates,self.stock)

    def test_captured_result(self):
        self.verify()

    def test_wrong_integral(self):
        self.data["arms"][check.TAG]["records"]["5"]["state"]["thermostat"]+=.1
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_kinetic_delta(self):
        self.data["arms"][check.TAG]["estimates"]["from_integral"]["delta_pre"]+=1
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_checkpoint(self):
        self.data["arms"][check.TAG]["records"]["5"]["cpt_sha256"]="e"*64
        with self.assertRaises(ValueError):
            self.verify()


@skipUnless(TABLE.is_file(), "Requires complete published ensemble")
class DistributionTest(TestCase):
    def setUp(self):
        self.stock=check.read("main-paired")["arms"]["stock"]["build"]
        self.c=check.read("energy-distributions")["campaigns"]["50"]
        self.special=self.c["runs"]["candidate3"]

    def verify(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check.check_campaign(self.c,check.read("50ns-through-3"),self.stock,50)

    def test_complete(self):
        with contextlib.redirect_stdout(io.StringIO()):
            check.main()

    def test_absent_tensor(self):
        del self.special["fields"]["Pres-ZX"]
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_edr(self):
        self.special["sha256"]["md.edr"]="4"*64
        with self.assertRaises(ValueError):
            self.verify()

    def test_impossible_transport(self):
        key="tuned3_to_candidate3"
        self.c["comparisons"][key]["Density"]["W1"]=-.4
        with self.assertRaises(ValueError):
            self.verify()

    def test_missing_failed_trial(self):
        del self.c["runs"]["fixed"]
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_slope(self):
        self.special["drift"]["Coupling residual"]["ols"]+=.01
        with self.assertRaises(ValueError):
            self.verify()


class WorkTests(TestCase):
    def test_pre_update(self):
        trial=dict(label="test",sha256={"md.cpt":"c","energy.xvg":"e"})
        n=90483
        d=dict(n=n,step=1000000,label="test",cpt_sha256="c",xvg_sha256="e",pressure=[1,2,3],
               box=[22]*3,virial=[1.,2.,3.],thermostat=2.,barostat=5.,last_work=-.75,
               mu=1.0625,last_coupling_edr=6.5,initial_coupling_edr=1.5,residual=.25,
               thermostat_rate=2/(n*20),barostat_rate=5/(n*20),coupling_edr_rate=5/(n*20))
        check.work_balance(d,20,trial)
        for k in ("last_work","step","thermostat_rate","residual","mu"):
            with self.assertRaises(ValueError):
                check.work_balance({**d,k:d[k]+.01},20,trial)


@skipUnless((PUBLIC/f"{check.TAG}-smoke.json").is_file(), "Requires final System C reports")
class CloseoutTests(TestCase):
    def setUp(self):
        self.gates = check.read("gates")
        self.proof = check.read("main-paired")

    def test_smoke_preserves_dual_result(self):
        for field in ("mesh", "library", "frames", "box"):
            row = check.read("smoke")
            if field == "mesh":
                row["step0"]["raw_mesh_all_force"]["within_original_limits"] = True
            elif field == "library":
                row["builds"][1]["lib_sha256"] = "0"*64
            elif field == "frames":
                row["outputs"]["xtc_frames"] -= 1
            else:
                row["outputs"]["c03_checkpoint"]["box_nm"][2] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.check_smoke(row, self.proof)

    def test_operational_evidence(self):
        for field in ("changed_copy", "wrong_source", "off_schedule", "tpr", "flag", "missing_failure"):
            row = check.read("operational")
            cases = row["cases"]
            if field == "changed_copy":
                cases["append"]["modified_scratch_copies"].remove("md.edr")
            elif field == "wrong_source":
                cases["off_boundary"]["source_cpt_sha256"] = cases["append"]["source_cpt_sha256"]
            elif field == "off_schedule":
                cases["maxh"]["final"]["at_energy_boundary"] = True
            elif field == "tpr":
                cases["box_guard"]["tpr_sha256"] = row["tpr_sha256"]
            elif field == "flag":
                cases["box_guard"]["unsafe"]["force"] = 0
            else:
                del cases["two_ranks_gpu_update"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.check_operations(row, self.proof, self.gates)

    def test_listing_rejects_changed_endpoint(self):
        stock = self.proof["arms"]["stock"]["build"]
        campaigns = {"20":check.read("1000000-twin"), "50":check.read("50ns-through-3")}
        for field in ("residual", "checkpoint", "mode", "source", "missing_control"):
            row = check.read("listed-endpoints")
            fixed = row["windows"]["20"]["fixed"]
            if field == "residual":
                fixed["modes"]["float_images"]["edr_minus_reference"]["Bond"] += .01
            elif field == "checkpoint":
                fixed["binding"]["cpt_sha256"] = row["windows"]["20"]["tuned"]["binding"]["cpt_sha256"]
            elif field == "mode":
                del fixed["modes"]["double"]
            elif field == "source":
                fixed["binding"]["inputs"]["source_sha256"] = "f"*64
            else:
                del row["windows"]["20"]["outer"]
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.check_endpoints(row, stock, campaigns)
