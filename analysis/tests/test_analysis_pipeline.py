#!/usr/bin/env python3
"""Unit tests (pass + intentional failure) for analysis/ pipeline, scorers, and figure-kit wrapper."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = TESTS_DIR.parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ingest import audit_receipt_stale_labels, ingest_runs  # noqa: E402
from make_figures import plot_g4_margin_forest, run_figure_kit_add_results  # noqa: E402
from nova_common import STABLE_RELEASE, load_matrix, write_json  # noqa: E402
from score_g2 import (  # noqa: E402
    parse_pforce_stderr,
    score_c03_charged_fp64,
    score_energies,
    score_forces,
    score_kinetic_and_controls,
    score_option_a_step0,
    score_option_a_trajectory,
    score_pressure,
    score_virial,
)
from score_g4 import (  # noqa: E402
    compute_micelle_clusters,
    compute_rdf_pbc,
    ess_geyer_ips,
    score_paired_endpoint,
    score_system_g4,
    score_wat_npt_nve,
)
from score_speed import score_h4a_strong_scaling, score_h4b_replicas, score_speed_cells  # noqa: E402
from thresholds import G4_ENDPOINT_MAP, T_CRIT_95_DF5, primary_endpoints_for_system  # noqa: E402


def _make_valid_receipt(unit: dict, *, measured_s: float, process_s: float, attempt: int = 1, tpr_hash: str | None = None, gpu_hash: str | None = None, config_hash: str | None = None, science: str = "PASS") -> dict:
    is_s = unit["arm"] == "S"
    msteps = 2_500_000
    dt_fs = 20.0
    ns_day = (msteps * dt_fs * 0.0864 / measured_s) if measured_s > 0 else 0.0
    return {
        "schema": "nova.receipt.1",
        "id": unit["id"],
        "attempt": attempt,
        "system": unit["system"],
        "fixture_id": unit["system"],
        "host": unit["host"],
        "track": unit["track"],
        "arm": unit["arm"],
        "block": unit["block"],
        "within_block": unit["within_block"],
        "by_day": unit["by_day"],
        "release": STABLE_RELEASE,
        "gpu_uuid_hash": gpu_hash or ("1" * 64),
        "build_hash": ("2" * 64) if is_s else ("3" * 64),
        "libgromacs_hash": ("4" * 64) if is_s else ("5" * 64),
        "config_sha256": config_hash or (("a" * 64) if is_s else ("b" * 64)),
        "mdp_hash": "6" * 64,
        "tpr_hash": tpr_hash or ("7" * 64),
        "start_hash": "8" * 64,
        "seed": unit.get("seed"),
        "argv": ["/bin/gmx", "mdrun"],
        "env_diff": {} if is_s else {"GMX5X_NATIVE": "graph"},
        "path_actual": "stock_gpu" if is_s else "native_graph",
        "reset_step": 5000,
        "measured_steps": msteps,
        "dt_fs": dt_fs,
        "measured_s": measured_s,
        "process_s": process_s,
        "ns_per_day_log": ns_day,
        "ns_per_day_recomputed": ns_day,
        "gpu_J": measured_s * 300.0,
        "peak_MiB": 4200.0,
        "edr_records": 101,
        "xtc_frames": 251,
        "result": "VALID",
        "reason": "ok",
        "stock_winner_verified": "yes" if is_s else "",
        "science": science,
        "provenance": "measured",
        "parsed_log": {"gpu_selected": True},
        "artifacts": {"log": "md.log"},
    }


class TestStaleLabelRejections(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix = load_matrix()
        cls.unit_p = next(r for r in cls.matrix["schedule"] if r["id"] == "speed.R1.A.01.01.P4.1g")
        cls.unit_s = next(r for r in cls.matrix["schedule"] if r["id"] == "speed.R1.A.01.02.S.1g")

    def test_clean_receipts_pass(self) -> None:
        self.assertEqual(audit_receipt_stale_labels(_make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0), self.unit_p), [])
        self.assertEqual(audit_receipt_stale_labels(_make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0), self.unit_s), [])

    def test_all_section24_stale_label_rejections(self) -> None:
        # 1. Fallback-as-native (and zero-replay graph)
        r = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0)
        r["path_actual"] = "stock_gpu"
        self.assertTrue(any("fallback_as_native" in e for e in audit_receipt_stale_labels(r, self.unit_p)))
        r["path_actual"] = "native_graph_zero_replays"
        self.assertTrue(any("fallback_as_native" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 2. Mismatched release
        r = _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0)
        r["release"] = "2025.6"
        self.assertTrue(any("mismatched_release" in e for e in audit_receipt_stale_labels(r, self.unit_s)))

        # 3. Unlogged GPU placement
        r = _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0)
        r["gpu_uuid_hash"] = "short"
        self.assertTrue(any("unlogged_or_unhashed_gpu_uuid" in e for e in audit_receipt_stale_labels(r, self.unit_s)))
        r = _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0)
        r["parsed_log"]["gpu_selected"] = False
        self.assertTrue(any("unlogged_gpu_placement" in e for e in audit_receipt_stale_labels(r, self.unit_s)))

        # 4. Slower / unverified denominator
        r = _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0)
        r["stock_winner_verified"] = "no"
        self.assertTrue(any("slower_or_unverified_denominator" in e for e in audit_receipt_stale_labels(r, self.unit_s)))
        r = _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0)
        r["smax_pilot_ns_per_day"] = r["ns_per_day_recomputed"] * 1.15
        self.assertTrue(any("slower_denominator_than_smax" in e for e in audit_receipt_stale_labels(r, self.unit_s)))

        # 5. Unverified TPR
        r = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0)
        r["tpr_hash"] = "not-a-sha"
        self.assertTrue(any("unverified_tpr_hash" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 6. Unsupported as zero
        r = _make_valid_receipt(self.unit_p, measured_s=0.0, process_s=0.0)
        r["result"] = "UNSUPPORTED"
        self.assertTrue(any("unsupported_as_zero" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 6b. External number missing provenance
        nv_unit = dict(self.unit_s, system="NV-D")
        r = _make_valid_receipt(nv_unit, measured_s=225.0, process_s=228.0)
        self.assertTrue(any("external_missing_provenance" in e for e in audit_receipt_stale_labels(r, nv_unit)))

        # 7. Projected as measured
        r = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0)
        r["provenance"] = "projected"
        self.assertTrue(any("projected_as_measured" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 8. Failed row promoted to QUALIFIED
        r = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0, science="FAIL")
        r["decision"] = "QUALIFIED"
        self.assertTrue(any("promoted_to_qualified" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 9. Rate cross-check mismatch > 0.5%
        r = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0)
        r["ns_per_day_log"] *= 1.05
        self.assertTrue(any("rate_crosscheck_mismatch" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

        # 10. Short duration < 30 s
        r = _make_valid_receipt(self.unit_p, measured_s=20.0, process_s=22.0)
        self.assertTrue(any("invalid_duration" in e for e in audit_receipt_stale_labels(r, self.unit_p)))

    def test_paired_tpr_mismatch_and_attempt_retention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runs = Path(td) / "runs"
            # Attempt 1 failed, attempt 2 valid (both must remain in ledger!)
            r_fail = _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0, attempt=1)
            r_fail["result"] = "FAIL"
            write_json(runs / self.unit_p["id"] / "1" / "receipt.json", r_fail)
            write_json(runs / self.unit_p["id"] / "2" / "receipt.json", _make_valid_receipt(self.unit_p, measured_s=45.0, process_s=47.0, attempt=2, tpr_hash="7" * 64))
            # Partner S has mismatched TPR hash -> both demoted to INVALID
            write_json(runs / self.unit_s["id"] / "1" / "receipt.json", _make_valid_receipt(self.unit_s, measured_s=225.0, process_s=228.0, attempt=1, tpr_hash="9" * 64))
            ing = ingest_runs(runs, matrix=self.matrix)
            self.assertEqual(ing["ledger_row_count"], 511)  # 510 + 1 extra attempt
            p_rows = [r for r in ing["ledger"] if r["id"] == self.unit_p["id"]]
            self.assertEqual([r["attempt"] for r in p_rows], [1, 2])
            self.assertEqual(p_rows[1]["state"], "INVALID")
            self.assertIn("paired_tpr_mismatch", p_rows[1]["stale_label_errors"])


class TestG2Scorer(unittest.TestCase):
    def test_forces_energies_virial_pressure_pass_and_fail(self) -> None:
        rng = np.random.default_rng(1)
        f_ref = rng.normal(0.0, 200.0, size=(50, 3))
        f_ok = f_ref + 1e-6
        self.assertTrue(score_forces(f_ref, f_ok)["pass"])
        f_bad = f_ref.copy()
        f_bad[0, 1] += 5.0
        fb = score_forces(f_ref, f_bad)
        self.assertFalse(fb["pass"])
        self.assertEqual(fb["checks"]["component"]["worst_atom_0based"], 0)
        self.assertEqual(fb["checks"]["component"]["worst_axis"], "y")

        # pforce parser
        txt = "\n".join(f"step 0: atom {i} x = (0,0,0) f = ({f_ref[i,0]:.6f}, {f_ref[i,1]:.6f}, {f_ref[i,2]:.6f})" for i in range(5))
        parsed = parse_pforce_stderr(txt, 5)
        self.assertTrue(np.allclose(parsed, f_ref[:5], atol=1e-5))
        with self.assertRaises(ValueError):
            parse_pforce_stderr(txt, 6)

        e_ref = {"LJ-SR": -100000.0, "Coulomb-SR": 0.0, "Potential": -90000.0}
        self.assertTrue(score_energies(e_ref, {"LJ-SR": -100000.5, "Coulomb-SR": 0.0, "Potential": -90000.1})["pass"])
        self.assertFalse(score_energies(e_ref, {"LJ-SR": -100000.0, "Coulomb-SR": 1e-3, "Potential": -90000.0})["pass"])

        v_ref = np.diag([5000.0, 5000.0, 5000.0])
        self.assertTrue(score_virial(v_ref, v_ref + 1e-3)["pass"])
        v_asym = v_ref.copy()
        v_asym[0, 1] = 10.0
        self.assertFalse(score_virial(v_ref, v_asym)["pass"])

        self.assertTrue(score_pressure({"Pressure": 1.0, "Surf*SurfTen": 10.0}, {"Pressure": 1.02, "Surf*SurfTen": 10.5})["pass"])
        self.assertFalse(score_pressure({"Pressure": 1.0}, {"Pressure": 2.0})["pass"])
        self.assertTrue(score_kinetic_and_controls({"Temperature": 300.0, "Box-X": 10.0}, {"Temperature": 300.001, "Box-X": 10.0 + 1e-7})["pass"])
        self.assertFalse(score_kinetic_and_controls({"Box-X": 10.0}, {"Box-X": 10.001})["pass"])

    def test_option_a_and_c03(self) -> None:
        dbl = {"Potential": -1000.0, "Vir-XX": 100.0, "Vir-YY": 100.0, "Vir-ZZ": 100.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0}
        s1 = {k: v + 0.1 for k, v in dbl.items()}
        s2 = {k: v - 0.1 for k, v in dbl.items()}
        c_ok = {k: v + 0.2 for k, v in dbl.items()}
        c_bad = {k: v + 0.5 for k, v in dbl.items()}
        self.assertTrue(score_option_a_step0(double_ref=dbl, stock_simd=s1, stock_nosimd=s2, candidate=c_ok, energy_keys=("Potential",), virial_pressure_keys=("Vir-XX",))["pass"])
        self.assertFalse(score_option_a_step0(double_ref=dbl, stock_simd=s1, stock_nosimd=s2, candidate=c_bad, energy_keys=("Potential",), virial_pressure_keys=("Vir-XX",))["pass"])

        # Step 100 descriptive does not fail trajectory verdict
        traj = score_option_a_trajectory({
            1: {"cand_vir_rms": 0.2, "stock_worst_vir_rms": 0.1, "cand_pos_rms": 1e-4, "stock_worst_pos_rms": 1e-4},
            100: {"cand_vir_rms": 99.0, "stock_worst_vir_rms": 0.1, "cand_pos_rms": 9.0, "stock_worst_pos_rms": 1e-4},
        })
        self.assertTrue(traj["pass"])

        fo = np.array([[100.0, -50.0, 25.0], [-100.0, 50.0, -25.0]])
        fm = fo + 0.5
        fc_ok = fo + 1e-4
        self.assertTrue(score_c03_charged_fp64(f_oracle=fo, f_mesh=fm, f_c03=fc_ok, e_oracle={"total": -1000.0}, e_mesh={"total": -995.0}, e_c03={"total": -1000.001})["pass"])
        self.assertFalse(score_c03_charged_fp64(f_oracle=fo, f_mesh=fm, f_c03=fo + 0.1, e_oracle={"total": -1000.0}, e_mesh={"total": -995.0}, e_c03={"total": -1000.0})["pass"])


class TestG4Scorer(unittest.TestCase):
    def test_ess_and_tost_outcomes(self) -> None:
        rng = np.random.default_rng(7)
        iid = rng.normal(0.0, 1.0, size=500)
        self.assertGreater(ess_geyer_ips(iid)["ess"], 200.0)
        # Constant degenerate trace -> ess 0
        self.assertEqual(ess_geyer_ips(np.ones(100))["ess"], 0.0)

        ep_t = G4_ENDPOINT_MAP["temp_total"]
        # PASS: tiny realistic variation well inside +/- 0.10 K
        s = [300.0, 300.02, 299.98, 300.01, 299.99, 300.00]
        p_pass = [x + d for x, d in zip(s, [0.005, -0.004, 0.002, -0.003, 0.001, -0.002])]
        self.assertEqual(score_paired_endpoint(ep_t, s, p_pass, min_trace_ess=80.0)["verdict"], "PASS")
        # FAIL: CI wholly outside +/- 0.10 K
        p_fail = [x + 0.30 + d for x, d in zip(s, [0.01, -0.01, 0.005, -0.005, 0.0, 0.002])]
        self.assertEqual(score_paired_endpoint(ep_t, s, p_fail, min_trace_ess=80.0)["verdict"], "FAIL")
        # INCONCLUSIVE: low ESS
        self.assertEqual(score_paired_endpoint(ep_t, s, p_pass, min_trace_ess=5.0)["verdict"], "INCONCLUSIVE")
        # INCONCLUSIVE: nonstationary
        self.assertEqual(score_paired_endpoint(ep_t, s, p_pass, min_trace_ess=80.0, stationary_ok=False)["verdict"], "INCONCLUSIVE")
        # INCONCLUSIVE: n < 6
        self.assertEqual(score_paired_endpoint(ep_t, s[:3], p_pass[:3], min_trace_ess=80.0)["verdict"], "INCONCLUSIVE")
        # INCONCLUSIVE: degenerate zero SD
        self.assertEqual(score_paired_endpoint(ep_t, s, s, min_trace_ess=80.0)["verdict"], "INCONCLUSIVE")

    def test_system_intersection_and_l_cannot_rescue(self) -> None:
        ep_data = {}
        for ep in primary_endpoints_for_system("W32768"):
            if ep.kind == "ratio":
                s = [1000.0, 1000.5, 999.5, 1000.2, 999.8, 1000.1]
                p = [x * (1.0 + d) for x, d in zip(s, [1e-4, -1e-4, 5e-5, -5e-5, 2e-5, -2e-5])]
            else:
                s = [0.0, 0.001, -0.001, 0.0005, -0.0005, 0.0002]
                p = [x + d for x, d in zip(s, [1e-4, -1e-4, 5e-5, -5e-5, 2e-5, -2e-5])]
            ep_data[ep.key] = {"s_means": s, "p_means": p, "min_trace_ess": 100.0, "stationary_ok": True}
        ok = score_system_g4("W32768", ep_data)
        self.assertEqual(ok["verdict"], "PASS")
        # Fail temp_total even if L diagnostic looks "PASS"
        ep_data["temp_total"]["p_means"] = [x + 0.5 for x in ep_data["temp_total"]["s_means"]]
        bad = score_system_g4("W32768", ep_data, l_diagnostics={"temp_total": {"P_minus_L": 0.001, "verdict": "PASS"}})
        self.assertEqual(bad["verdict"], "FAIL")

    def test_wat_nve_and_rdf_clusters(self) -> None:
        t_ps = np.linspace(0.0, 1000.0, 101)
        e = -1e5 + 1.0 * (t_ps / 1000.0)  # +1.0 kJ/mol/ns
        w = score_wat_npt_nve(npt_densities_kg_m3=[986.0, 986.5, 985.8], nve_traces=[{"seed": 317101, "dt_fs": 2, "t_ps": t_ps.tolist(), "e_total_kj_mol": e.tolist()}])
        self.assertAlmostEqual(w["nve"][0]["slope_kj_mol_per_ns"], 1.0, places=6)

        pts = np.array([[0.05, 1.0, 1.0], [9.95, 1.0, 1.0], [5.0, 5.0, 5.0]])
        cl = compute_micelle_clusters(pts, np.array([1, 2, 3]), box_l=10.0, cutoff_nm=0.60)
        self.assertEqual(cl["n_clusters"], 2)  # 1 and 2 connected across PBC!
        self.assertEqual(cl["largest"], 2)

        rng = np.random.default_rng(12)
        u_pts = rng.uniform(0.0, 10.0, size=(300, 3))
        rdf = compute_rdf_pbc(u_pts, box_l=10.0, r_max=2.0, dr=0.1)
        self.assertAlmostEqual(float(np.mean(rdf["g_r"][5:])), 1.0, delta=0.2)


class TestSpeedAndFigureKitEndToEnd(unittest.TestCase):
    def test_end_to_end_reproduce_empty_and_one_complete_cell(self) -> None:
        matrix = load_matrix()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Empty runs/ reproduce_all.sh
            rel_empty = root / "rel_empty"
            proc = subprocess.run(
                ["bash", str(ANALYSIS_DIR / "reproduce_all.sh"), str(root / "no_runs"), str(rel_empty)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue((rel_empty / "SHA256SUMS.txt").is_file())
            self.assertTrue((rel_empty / "figures" / "measured.csv").is_file())
            self.assertFalse((rel_empty / "figures" / "measured.pdf").exists())

            # 2. One complete synthetic cell (R1, B) matching manual geometric mean & 95% CI
            runs = root / "runs"
            ratios = [5.1, 5.3, 5.0, 5.2, 5.4, 5.15]
            for u in matrix["schedule"]:
                if u["track"] == "speed" and u["host"] == "R1" and u["system"] == "B":
                    r_val = ratios[u["block"] - 1]
                    ms = 40.0 * r_val if u["arm"] == "S" else 40.0
                    rec = _make_valid_receipt(u, measured_s=ms, process_s=ms + 2.0, science="PASS")
                    write_json(runs / u["id"] / "1" / "receipt.json", rec)

            verdicts_file = root / "verdicts.json"
            verdicts_file.write_text('{"R1:B": "PASS"}\n')
            rel = root / "rel_full"
            proc2 = subprocess.run(
                ["bash", str(ANALYSIS_DIR / "reproduce_all.sh"), str(runs), str(rel), str(verdicts_file)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr + proc2.stdout)
            self.assertTrue((rel / "figures" / "measured.pdf").is_file())
            self.assertTrue((rel / "figures" / "measured.svg").is_file())

            with open(rel / "figures" / "measured.csv", newline="", encoding="utf-8") as fh:
                mrows = list(csv.DictReader(fh))
            self.assertEqual(len(mrows), 20)
            r1b = next(r for r in mrows if r["host"] == "R1" and r["system"] == "B")
            z = [math.log(x) for x in ratios]
            exp_gain = math.exp(st.mean(z))
            exp_hw = T_CRIT_95_DF5 * st.stdev(z) / math.sqrt(6)
            self.assertEqual(r1b["decision"], "QUALIFIED")
            self.assertAlmostEqual(float(r1b["gain"]), exp_gain, places=6)
            self.assertAlmostEqual(float(r1b["low95"]), math.exp(st.mean(z) - exp_hw), places=6)
            self.assertAlmostEqual(float(r1b["high95"]), math.exp(st.mean(z) + exp_hw), places=6)

            # Check score_speed agrees with figure-kit/add_results.py
            ss = json.loads((rel / "speed_summary.json").read_text())
            sr1b = next(c for c in ss["cells"] if c["host"] == "R1" and c["system"] == "B")
            self.assertAlmostEqual(sr1b["gain"], float(r1b["gain"]), places=6)
            self.assertAlmostEqual(sr1b["low95"], float(r1b["low95"]), places=6)
            self.assertEqual(sr1b["decision"], "QUALIFIED")

            # Also verify TIMING ONLY when science != PASS (even if gain > 5x) and Smax ratio
            with open(rel / "ledger.csv", newline="", encoding="utf-8") as lfh:
                lrows = list(csv.DictReader(lfh))
            cells_scr = score_speed_cells(lrows, matrix=matrix, science_verdicts={("R1", "B"): "SCREEN"}, smax_rates={("R1", "B"): {"ns_per_day": 10000.0, "status": "pilot-only"}})
            c_scr = next(c for c in cells_scr if c["host"] == "R1" and c["system"] == "B")
            self.assertEqual(c_scr["decision"], "TIMING ONLY")
            self.assertFalse(c_scr["meets_5x"])
            self.assertTrue(c_scr["meets_5x_timing_only"])
            self.assertIsNotNone(c_scr["P_over_Smax"])
            self.assertIsNone(c_scr["ESS_per_day"])

            # Verify wrapper directly also works
            direct = run_figure_kit_add_results(rel / "speed-input.csv", root / "fig_direct")
            self.assertEqual(direct["complete_cells"], 1)

            # Companion G4 forest plot
            g4p = root / "g4.json"
            g4p.write_text(json.dumps({"systems": {"W32768": {"primary_endpoints": {"temp_total": {"kind": "diff", "effect": 0.01, "ci90": [-0.02, 0.04], "margin": [-0.1, 0.1], "verdict": "PASS"}}}}}))
            fp = plot_g4_margin_forest(g4p, root / "fig_direct")
            self.assertEqual(fp["status"], "RENDERED")
            self.assertIn("fig2_g4_margins.pdf", fp["files"])

    def test_h4a_oom_alt_ref_and_h4b_incomplete(self) -> None:
        h4a = score_h4a_strong_scaling([
            {"system": "PEP", "active_gpus": 1, "state": "OOM", "ns_per_day": None},
            {"system": "PEP", "active_gpus": 2, "state": "VALID", "ns_per_day": 10.0},
            {"system": "PEP", "active_gpus": 4, "state": "VALID", "ns_per_day": 18.0},
        ])
        by_g = {r["active_gpus"]: r for r in h4a}
        self.assertEqual(by_g[1]["state"], "OOM")
        self.assertTrue(by_g[4]["ref_is_alt"])
        self.assertEqual(by_g[4]["ref_gpu_count"], 2)
        self.assertAlmostEqual(by_g[4]["efficiency"], 0.9, places=6)

        h4b = score_h4b_replicas([
            {"id": "b1", "system": "B", "arm": "P10", "active_gpus": 1, "block": 1, "jobs": [{"ok": True, "completed_ns": 10.0, "t_start_s": 0.0, "t_end_s": 86.4}]},
            {"id": "b2", "system": "B", "arm": "P10", "active_gpus": 2, "block": 1, "jobs": [
                {"ok": True, "completed_ns": 10.0, "t_start_s": 0.0, "t_end_s": 86.4},
                {"ok": True, "completed_ns": 10.0, "t_start_s": 0.0, "t_end_s": 86.4},
            ]},
            {"id": "b3", "system": "B", "arm": "P10", "active_gpus": 2, "block": 2, "jobs": [
                {"ok": True, "completed_ns": 10.0, "t_start_s": 0.0, "t_end_s": 86.4},
                {"ok": False, "completed_ns": 0.0, "t_start_s": 0.0, "t_end_s": 10.0},
            ]},
        ])
        self.assertAlmostEqual(h4b[0]["Qg_ns_per_day"], 10000.0, places=3)
        self.assertAlmostEqual(h4b[1]["efficiency"], 1.0, places=5)
        self.assertEqual(h4b[2]["state"], "INCOMPLETE")

    def test_short_stock_rate_normalized_and_config_drift_rejection(self) -> None:
        matrix = load_matrix()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            ratios = [9.1, 9.2, 9.0, 9.3, 9.15, 9.25]
            for u in matrix["schedule"]:
                if u["track"] == "speed" and u["host"] == "K1" and u["system"] == "A":
                    r_val = ratios[u["block"] - 1]
                    if u["arm"] == "S":
                        msteps = 490000 if u["block"] == 1 else 235000
                        rstep = 10000 if u["block"] == 1 else 5000
                        cfg = ("a" * 64) if u["block"] == 1 else ("b" * 64)
                        argv = [
                            "/opt/gmx_s/bin/gmx", "mdrun", "-s", "/tmp/a.tpr", "-deffnm", "md",
                            "-ntmpi", "1", "-ntomp", "8", "-pin", "on",
                            "-nsteps", str(msteps + rstep), "-resetstep", str(rstep),
                            "-nb", "gpu", "-bonded", "gpu", "-update", "cpu",
                        ]
                        rate_s = 5000.0  # steps/s
                        ms = msteps / rate_s
                    else:
                        msteps = 2200000
                        rstep = 25000
                        cfg = "c" * 64
                        argv = [
                            "/opt/gmx_p/bin/gmx", "mdrun", "-s", "/tmp/a.tpr", "-deffnm", "md",
                            "-ntmpi", "1", "-ntomp", "8", "-pin", "on",
                            "-nsteps", str(msteps + rstep), "-resetstep", str(rstep),
                        ]
                        rate_p = 5000.0 * r_val
                        ms = msteps / rate_p
                    rec = _make_valid_receipt(u, measured_s=ms, process_s=ms + 1.0, config_hash=cfg)
                    rec["measured_steps"] = msteps
                    rec["reset_step"] = rstep
                    rec["ns_per_day_log"] = msteps * 20.0 * 0.0864 / ms
                    rec["ns_per_day_recomputed"] = rec["ns_per_day_log"]
                    rec["argv"] = argv
                    rec["env_diff"] = {}
                    rec["stock_winner_label"] = "S_ntomp8_gpu" if u["arm"] == "S" else ""
                    write_json(runs / u["id"] / "1" / "receipt.json", rec)

            rel = root / "rel"
            proc = subprocess.run(
                ["bash", str(ANALYSIS_DIR / "reproduce_all.sh"), str(runs), str(rel)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            ss = json.loads((rel / "speed_summary.json").read_text())
            k1a = next(c for c in ss["cells"] if c["host"] == "K1" and c["system"] == "A")
            z = [math.log(x) for x in ratios]
            self.assertEqual(k1a["decision"], "TIMING ONLY")
            self.assertEqual(k1a["step_matching"], "rate_normalized_short_stock")
            self.assertAlmostEqual(k1a["gain"], math.exp(st.mean(z)), places=5)
            with open(rel / "figures" / "measured.csv", newline="", encoding="utf-8") as fh:
                mk1a = next(r for r in csv.DictReader(fh) if r["host"] == "K1" and r["system"] == "A")
            self.assertAlmostEqual(float(mk1a["gain"]), k1a["gain"], places=5)

            # Now mutate Block 1 S to actually change -ntomp 8 -> 16: MUST be rejected as INVALID!
            b1_s = next(runs.glob("speed.K1.A.01.*.S.1g/1/receipt.json"))
            rec_bad = json.loads(b1_s.read_text())
            rec_bad["argv"][rec_bad["argv"].index("8")] = "16"
            write_json(b1_s, rec_bad)
            rel_bad = root / "rel_bad"
            from ingest import ingest_runs
            ing = ingest_runs(runs, matrix=matrix)
            scored_bad = score_speed_cells(ing["ledger"], matrix=matrix, receipt_base_dir=root)
            k1a_bad = next(c for c in scored_bad if c["host"] == "K1" and c["system"] == "A")
            self.assertEqual(k1a_bad["decision"], "INVALID")
            self.assertIn("config_or_block_pairing_invalid", k1a_bad["errors"])
            self.assertFalse(rel_bad.exists())


if __name__ == "__main__":
    unittest.main()
