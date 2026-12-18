"""Run the System C report verifier against the checkout and altered copies."""
import contextlib
import copy
import io
from pathlib import Path
import sys
from unittest import TestCase, mock, skipUnless

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astra_c_public_check as audit

GATES = audit.PUBLIC / f"{audit.TAG}-gates.json"
TIMING = audit.PUBLIC / f"{audit.TAG}-main-paired.json"
COHORT = audit.PUBLIC / f"{audit.TAG}-50ns-through-3.json"


@skipUnless(GATES.is_file() and (audit.ROOT / "patches").is_dir(), "Public checkout required")
class PublicC03(TestCase):
    def test_development(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            audit.development()
        self.assertIn("tuned_to_candidate structure failed", out.getvalue())
        self.assertIn("fixed_to_candidate thermo failed", out.getvalue())

    def test_mesh_and_continuum_are_distinct(self):
        fixed = audit.load(GATES)["step0"]["fixed"]
        self.assertFalse(audit.check_initial(fixed))
        for field in ("mesh", "peak", "virial", "incomplete", "looser"):
            record = copy.deepcopy(fixed)
            fp = record["continuum"]
            with self.subTest(field=field):
                if field == "mesh":
                    record["raw_mesh_all_force"]["within_original_limits"] = True
                elif field == "peak":
                    fp["charged_candidate_minus_oracle"]["max_component"] = .01001
                elif field == "virial":
                    fp["virial"]["candidate_minus_oracle"][2][0] += 100.
                elif field == "incomplete":
                    del fp["checks"]["Vir-ZY_oracle"]
                else:
                    fp["checks"]["Coul_tot_oracle"]["limit"] += .1
                with self.assertRaises(ValueError):
                    audit.check_initial(record)

    def test_overlapping_kernels_count_once(self):
        profile = audit.load(GATES)["profile"]
        audit.check_profile(profile, True)
        self.assertGreater(profile["overlapped_us"], 0)
        profile["overlapped_us"] = 0
        with self.assertRaises(ValueError):
            audit.check_profile(profile, True)

    def test_missing_comparisons_and_failures(self):
        scores = audit.load(audit.PUBLIC / f"{audit.TAG}-1000000-twin.json")["scores"]
        for field in ("missing", "thermo", "structure", "checkpoint", "cadence"):
            data = copy.deepcopy(scores)
            pair = data["fixed_to_candidate"]
            with self.subTest(field=field):
                if field == "missing":
                    del data["fixed_to_outer"]
                elif field == "checkpoint":
                    pair["structure"]["checkpoints"][0]["ok"] = False
                elif field == "cadence":
                    pair["thermo"]["samples_per_run"] -= 1
                else:
                    pair[field].update(ok=True, failures=[])
                with self.assertRaises(ValueError):
                    audit.check_pairs(data, 20)

    @skipUnless(TIMING.is_file(), "Waiting for the completed timing reports")
    def test_timing(self):
        stock = audit.stock_results()
        with contextlib.redirect_stdout(io.StringIO()):
            for version in audit.VERSIONS:
                audit.paired(stock, version)
            audit.check_scalars(stock)
        scalar = audit.load(audit.PUBLIC / f"{audit.TAG}-step0-scalars.json")
        scalar["initial"]["kinetic_tensor"][0][1] += 10
        real_load = audit.load
        def read(path):
            return scalar if path.name.endswith("-scalars.json") else real_load(path)
        with mock.patch.object(audit, "load", side_effect=read), self.assertRaises(ValueError):
            audit.check_scalars(stock)
        for field in ("ratio", "graph", "environment", "input"):
            data = audit.load(TIMING)
            arm = data["arms"]["candidate"]
            with self.subTest(field=field):
                if field == "ratio":
                    data["locked_ratio"] *= 1.01
                elif field == "graph":
                    arm["runs"][1]["graph"]["replays"] = 0
                elif field == "environment":
                    arm["native_environment"]["GMX5X_PRUNE"] = "12"
                else:
                    data["tpr_sha256"] = "0" * 64
                with mock.patch.object(audit, "load", return_value=data), self.assertRaises(ValueError):
                    audit.paired(stock, "main")

    @skipUnless(COHORT.is_file(), "Waiting for the completed ensemble reports")
    def test_cohort(self):
        stock = audit.stock_results()
        with contextlib.redirect_stdout(io.StringIO()):
            audit.cohort(stock)
        real_load = audit.load
        for key, reason in (("interval", "Invalid cluster intervals"),
                            ("checkpoint", "Unbound energy record")):
            data = real_load(COHORT)
            run = data["runs"]["candidate2"]
            if key == "interval":
                run["cluster_intervals"][0]["last_step"] += 10000
            else:
                run["sha256"]["md.cpt"] = "0" * 64

            # Preserve all three independent charged-energy receipts.
            def read(path):
                return data if path == COHORT else real_load(path)

            with self.subTest(key=key), mock.patch.object(audit, "load", side_effect=read), \
                    self.assertRaisesRegex(ValueError, reason):
                audit.cohort(stock)
