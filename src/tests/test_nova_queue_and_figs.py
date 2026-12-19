#!/usr/bin/env python3
"""Unit tests (pass + intentional failure) for run_host_queue.py and §23 Figures 3–5."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent
REPO_ROOT = SRC_DIR.parent
BUILDS_DIR = REPO_ROOT / "validation" / "builds"
ANALYSIS_DIR = REPO_ROOT / "analysis"
for p in (str(SRC_DIR), str(BUILDS_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ingest import ingest_runs  # noqa: E402
from make_figures import (  # noqa: E402
    compute_pareto_frontier_2d_min,
    contiguous_valid_segments,
    plot_fig3_mechanism,
    plot_fig4_tradeoffs,
    plot_fig5_scaling,
    plot_g4_margin_forest,
)
from nova_common import load_matrix, scan_text_for_privacy, write_json  # noqa: E402
from run_host_queue import (  # noqa: E402
    NvmlBackgroundSampler,
    classify_outcome,
    inspect_unit_attempts,
    load_queue_units,
    run_host_queue,
)


def _make_exec(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestHostQueue(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix = load_matrix()

    def setUp(self) -> None:
        self._prev_mock = os.environ.get("NOVA_ALLOW_LOCAL_MOCK")
        os.environ["NOVA_ALLOW_LOCAL_MOCK"] = "1"

    def tearDown(self) -> None:
        if self._prev_mock is None:
            os.environ.pop("NOVA_ALLOW_LOCAL_MOCK", None)
        else:
            os.environ["NOVA_ALLOW_LOCAL_MOCK"] = self._prev_mock

    def test_no_vastai_calls_and_pilot_subset_dry_run(self) -> None:
        src = (BUILDS_DIR / "run_host_queue.py").read_text(encoding="utf-8")
        for tok in ("['vastai'", '["vastai"', "vastai create", "vastai destroy", "vastai search", "vastai show"):
            self.assertNotIn(tok, src)

        pilot = load_queue_units(self.matrix, pilot_subset=True)
        self.assertEqual(len(pilot), 12)
        self.assertTrue(all(u["host"] == "R1" and u["system"] == "B" and u["track"] == "speed" for u in pilot))
        r1 = load_queue_units(self.matrix, host="R1")
        self.assertEqual(len(r1), 126)

        with tempfile.TemporaryDirectory() as td:
            rep = run_host_queue(units=pilot, runs_dir=Path(td) / "runs", cfg={}, summary_out=Path(td) / "sum.json", pilot_subset=True, dry_run=True)
            self.assertEqual(rep["mode"], "dry-run")
            self.assertEqual(rep["total_units"], 12)
            self.assertIn("g0", rep["pilot_gate_pointers"])

            # WSL / unapproved-host refusal when NOVA_ALLOW_LOCAL_MOCK unset (and dry_run=False)
            if "microsoft" in Path("/proc/version").read_text(errors="replace").lower():
                os.environ.pop("NOVA_ALLOW_LOCAL_MOCK", None)
                with self.assertRaises(PermissionError):
                    run_host_queue(units=pilot[:1], runs_dir=Path(td) / "r2", cfg={}, summary_out=Path(td) / "s2.json", execute_on_approved_host=True, dry_run=False)

    def test_retry_policy_resume_no_overwrite_and_guards(self) -> None:
        pilot = load_queue_units(self.matrix, pilot_subset=True)[:5]
        # Assign distinct behaviors via a shared state counter file
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs = root / "runs"
            state_file = root / "state.json"
            state_file.write_text("{}\n")
            tpr = root / "B.tpr"; tpr.write_bytes(b"MOCK_TPR_B")

            # Pre-seed unit 0 attempt_001 with VALID and sentinel marker to verify resume + zero overwrite
            u0 = pilot[0]
            pre_dir = runs / u0["id"] / "attempt_001"
            pre_dir.mkdir(parents=True)
            (pre_dir / "marker.txt").write_text("DO_NOT_OVERWRITE")
            write_json(pre_dir / "receipt.json", {"id": u0["id"], "attempt": 1, "result": "VALID"})

            mock_gmx = _make_exec(
                root / "mock_gmx.py",
                f"""
import json, os, pathlib, sys
sf = pathlib.Path({str(state_file)!r})
st = json.loads(sf.read_text())
uid = pathlib.Path.cwd().parent.name
n = st.get(uid, 0) + 1
st[uid] = n
sf.write_text(json.dumps(st))

mode_map = {{
    {pilot[1]["id"]!r}: "infra_once",     # fail infra on 1, succeed on 2
    {pilot[2]["id"]!r}: "infra_always",   # fail infra on 1 & 2, stop (never 3!)
    {pilot[3]["id"]!r}: "oom",            # OOM -> 0 retries!
    {pilot[4]["id"]!r}: "fail",           # physics FAIL -> 0 retries!
}}
mode = mode_map.get(uid, "ok")
nat = os.environ.get("GMX5X_NATIVE")
if mode == "infra_once" and n == 1:
    sys.stderr.write("NOVA_INFRA_FAULT: cudaErrorLaunchTimeout\\n")
    sys.exit(1)
if mode == "infra_always":
    sys.stderr.write("NVRM: Xid 79 fallen off bus\\n")
    sys.exit(1)
if mode == "oom":
    sys.stderr.write("cudaErrorMemoryAllocation: out of memory\\n")
    sys.exit(1)
if mode == "fail":
    sys.stderr.write("Fatal error: Too many LINCS warnings\\n")
    sys.exit(1)
msteps = 2500000
wall = 40.0
ns_day = msteps * 20.0 * 0.0864 / wall
lines = ["GROMACS version: 2026.4", "1 GPU selected for this run."]
if nat:
    lines.append("GMX5X_NATIVE active mode=graph n=67566 ci=4 cells=2 full=1 mask=atom geometry=1x1 nstlist=50 prune=10 outer=1.3 inner=1.2 rho=9 p_loss=0.1 q_all_zero=1 pad=67568")
    lines.append("GMX5X_NATIVE complete steps=2505000 epochs=100 graphs=1 replays=100 searches=5000 prunes=25000 samples=100 frames=250")
lines += [f"Time: 320.000 {{wall:.3f}} 800.0", f"Performance: {{ns_day:.3f}} 0.001", "Finished mdrun on rank 0"]
pathlib.Path("md.log").write_text("\\n".join(lines) + "\\n")
""",
            )
            cfg = {
                "gmx_bins": {"S": str(mock_gmx), "P": str(mock_gmx), "T": str(mock_gmx), "C03": str(mock_gmx)},
                "tprs": {"B": str(tpr)},
                "timing_steps": {"B": {"nsteps": 2505000, "reset_step": 5000}},
                "stock_winner_verified": True,
                "ntomp": 4,
            }
            stage_dir = root / "stage"
            rep = run_host_queue(
                units=pilot, runs_dir=runs, cfg=cfg, summary_out=root / "sum.json",
                host_label="R1", min_free_gb=0.0, nvidia_smi_bin="/nonexistent/nvidia-smi",
                sync_every_n=2, no_sync=False, stage_tar_dir=stage_dir,
                execute_on_approved_host=True,
            )
            self.assertEqual(rep["stop_reason"], "completed_all")
            self.assertEqual(scan_text_for_privacy(json.dumps(rep)), [])
            # Unit 0 skipped & untouched
            self.assertEqual((pre_dir / "marker.txt").read_text(), "DO_NOT_OVERWRITE")
            self.assertFalse((runs / u0["id"] / "attempt_002").exists())
            # Unit 1: infra_once -> 2 attempts, latest VALID
            s1 = inspect_unit_attempts(runs, pilot[1]["id"])
            self.assertEqual((s1["count"], s1["latest_result"]), (2, "VALID"))
            # Unit 2: infra_always -> 2 attempts, latest INFRA_FAULT, exhausted (never attempt_003)
            s2 = inspect_unit_attempts(runs, pilot[2]["id"])
            self.assertEqual((s2["count"], s2["latest_result"], s2["infra_exhausted"]), (2, "INFRA_FAULT", True))
            self.assertFalse((runs / pilot[2]["id"] / "attempt_003").exists())
            # Unit 3: OOM -> 1 attempt only (0 retries)
            s3 = inspect_unit_attempts(runs, pilot[3]["id"])
            self.assertEqual((s3["count"], s3["latest_result"]), (1, "OOM"))
            # Unit 4: FAIL -> 1 attempt only (0 retries)
            s4 = inspect_unit_attempts(runs, pilot[4]["id"])
            self.assertEqual((s4["count"], s4["latest_result"]), (1, "FAIL"))
            # Staging tarball was emitted
            self.assertGreaterEqual(len(list(stage_dir.glob("*.tar.gz"))), 1)

            # Re-running queue resumes and executes 0 new attempts!
            rep2 = run_host_queue(
                units=pilot, runs_dir=runs, cfg=cfg, summary_out=root / "sum2.json",
                host_label="R1", min_free_gb=0.0, nvidia_smi_bin="/nonexistent/nvidia-smi",
                execute_on_approved_host=True,
            )
            self.assertEqual(rep2["executed_attempts"], 0)

            # Unit 1's VALID receipt passes analysis/ingest.py cleanly!
            ing = ingest_runs(runs, matrix=self.matrix)
            u1_rows = [r for r in ing["ledger"] if r["id"] == pilot[1]["id"]]
            self.assertEqual([r["attempt"] for r in u1_rows], [1, 2])
            self.assertEqual(u1_rows[1]["state"], "VALID")

            # Deadman wall-clock cutoff stops immediately before running a fresh unit
            rep_dm = run_host_queue(
                units=load_queue_units(self.matrix, pilot_subset=True)[5:7],
                runs_dir=runs, cfg=cfg, summary_out=root / "dm.json",
                max_wall_s=0.0, min_free_gb=0.0, execute_on_approved_host=True,
            )
            self.assertEqual(rep_dm["stop_reason"], "deadman_wall_time_reached")
            self.assertEqual(rep_dm["executed_attempts"], 0)

            # Low disk-free cutoff
            rep_dk = run_host_queue(
                units=load_queue_units(self.matrix, pilot_subset=True)[5:7],
                runs_dir=runs, cfg=cfg, summary_out=root / "dk.json",
                min_free_gb=9_999_999.0, execute_on_approved_host=True,
            )
            self.assertEqual(rep_dk["stop_reason"], "low_disk_space")
            self.assertEqual(rep_dk["executed_attempts"], 0)

    def test_nvml_sampler_missing_and_mock_hashing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Missing nvidia-smi -> gracefully unavailable
            s_miss = NvmlBackgroundSampler(root / "none.csv", nvidia_smi_bin="/nonexistent/nvidia-smi")
            s_miss.start()
            res_miss = s_miss.stop()
            self.assertFalse(res_miss["available"])
            self.assertIsNone(res_miss["gpu_J"])

            # Mock nvidia-smi emitting raw UUID -> immediately hashed in nvml.csv
            raw_uuid = "GPU-12345678-90ab-cdef-1234-567890abcdef"
            mock_smi = _make_exec(root / "nvidia-smi", f'print("{raw_uuid}, 300.0, 4096, 98, 2500, 62, 0x0000000000000000")\n')
            csv_p = root / "nvml.csv"
            s_ok = NvmlBackgroundSampler(csv_p, interval_s=0.05, nvidia_smi_bin=str(mock_smi))
            s_ok.start()
            res_ok = s_ok.stop()
            self.assertTrue(res_ok["available"])
            self.assertEqual(res_ok["peak_MiB"], 4096.0)
            self.assertEqual(scan_text_for_privacy(csv_p.read_text()), [])

    def test_classify_outcome_unsupported_and_zero_replays(self) -> None:
        u = {"arm": "P10"}
        self.assertEqual(classify_outcome(rc=1, parsed_log={"fatals": []}, stderr_text="NOVA_UNSUPPORTED", unit=u)[0], "UNSUPPORTED")
        self.assertEqual(
            classify_outcome(rc=0, parsed_log={"finished": True, "fatals": [], "actual_path": "native_graph_zero_replays"}, stderr_text="", unit=u)[0],
            "INVALID",
        )


class TestPublicationFigures345(unittest.TestCase):
    def test_empty_data_emits_headers_and_no_pdfs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = Path(td)
            for fn, args, stem in (
                (plot_g4_margin_forest, (None, fdir), "fig2_g4_margins"),
                (plot_fig3_mechanism, (None, None, fdir), "fig3_mechanism"),
                (plot_fig4_tradeoffs, (None, fdir), "fig4_tradeoffs"),
                (plot_fig5_scaling, (None, fdir), "fig5_scaling"),
            ):
                res = fn(*args)
                self.assertEqual(res["status"], "EMPTY_NO_DATA")
                self.assertEqual(res["data_csv"]["rows"], 0)
                self.assertTrue((fdir / f"{stem}_data.csv").is_file())
                self.assertFalse((fdir / f"{stem}.pdf").exists())
                self.assertFalse((fdir / f"{stem}.svg").exists())

    def test_fig3_fig4_fig5_render_pareto_exclusion_and_disconnected_gaps(self) -> None:
        # Pure helper checks
        segs = contiguous_valid_segments([1, 2, 4], [1.0, None, 3.2])
        self.assertEqual(segs, [([1.0], [1.0]), ([4.0], [3.2])])

        # Pareto frontier strictly excludes FAIL/SCREEN/INCONCLUSIVE even when they dominate in cost/energy!
        pts = [
            {"host": "R1", "system": "B", "endpoint_group": "B", "science": "PASS", "p_j_per_ns": 10.0, "p_usd_per_us": 5.0},
            {"host": "H1", "system": "B", "endpoint_group": "B", "science": "PASS", "p_j_per_ns": 6.0, "p_usd_per_us": 8.0},
            {"host": "G1", "system": "B", "endpoint_group": "B", "science": "PASS", "p_j_per_ns": 12.0, "p_usd_per_us": 9.0},  # dominated
            {"host": "K1", "system": "B", "endpoint_group": "B", "science": "FAIL", "p_j_per_ns": 1.0, "p_usd_per_us": 1.0},    # dominates but FAIL!
            {"host": "R2", "system": "B", "endpoint_group": "B", "science": "SCREEN", "p_j_per_ns": 2.0, "p_usd_per_us": 2.0},  # SCREEN -> excluded!
            {"host": "R1", "system": "A", "endpoint_group": "A", "science": "PASS", "p_j_per_ns": 3.0, "p_usd_per_us": 3.0},    # distinct endpoint group!
        ]
        fr = compute_pareto_frontier_2d_min(pts)
        self.assertEqual([p["host"] for p in fr["B"]], ["H1", "R1"])
        self.assertEqual([p["host"] for p in fr["A"]], ["R1"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            speed_p = root / "speed.json"
            speed_p.write_text(json.dumps({"cells": [
                {"host": "R1", "system": "B", "dt_fs": 20, "expected_particles": 67566, "completed_valid": 12, "decision": "QUALIFIED", "science": "PASS", "release": "2026.4", "gain": 5.2, "low95": 5.0, "high95": 5.4, "Smax_ns_per_day": 14000.0, "S_us_per_step_median": 110.0, "P_us_per_step_median": 21.0, "P_J_per_ns_median": 0.35, "P_usd_per_us": 0.14},
                {"host": "H1", "system": "B", "dt_fs": 20, "expected_particles": 67566, "completed_valid": 12, "decision": "QUALIFIED", "science": "PASS", "release": "2026.4", "gain": 6.1, "low95": 5.8, "high95": 6.4, "S_us_per_step_median": 65.0, "P_us_per_step_median": 10.6, "P_J_per_ns_median": 0.25, "P_usd_per_us": 0.50},
                {"host": "R1", "system": "A", "dt_fs": 20, "expected_particles": 5259, "completed_valid": 12, "decision": "TIMING ONLY", "science": "FAIL", "release": "2026.4", "gain": 7.0, "low95": 6.8, "high95": 7.2, "S_us_per_step_median": 90.0, "P_us_per_step_median": 12.8, "P_J_per_ns_median": 0.05, "P_usd_per_us": 0.02},
                {"host": "K1", "system": "B", "dt_fs": 20, "expected_particles": 67566, "completed_valid": 12, "decision": "TIMING ONLY", "science": "SCREEN", "release": "2026.4", "gain": 5.8, "low95": 5.5, "high95": 6.1, "S_us_per_step_median": 70.0, "P_us_per_step_median": 12.0, "P_J_per_ns_median": 0.10, "P_usd_per_us": 0.05},
            ]}))
            ab_p = root / "ablation.json"
            ab_p.write_text(json.dumps({"entries": [
                {"system": "B", "arm": "Smax", "us_per_step": 123.0},
                {"system": "B", "arm": "S", "us_per_step": 110.0},
                {"system": "B", "arm": "T", "us_per_step": 112.0},
                {"system": "B", "arm": "P-direct", "us_per_step": 29.0, "stages_us": {"list_rebuild": 2.0, "prune": 3.0, "force": 14.0, "coupling": 2.0, "idle": 8.0}},
                {"system": "B", "arm": "P-graph", "us_per_step": 21.0, "stages_us": {"list_rebuild": 2.0, "prune": 3.0, "force": 14.0, "coupling": 1.5, "idle": 0.5}},
            ]}))
            scale_p = root / "scale.json"
            scale_p.write_text(json.dumps({
                "h4a": [
                    {"system": "ST", "active_gpus": 1, "state": "VALID", "ns_per_day_median": 100.0, "speedup": 1.0, "efficiency": 1.0, "ref_gpu_count": 1, "ref_is_alt": False, "whole_node_usd_per_us": 3264.0},
                    {"system": "ST", "active_gpus": 2, "state": "OOM", "ns_per_day_median": None, "speedup": None, "efficiency": None, "ref_gpu_count": 1, "ref_is_alt": False, "whole_node_usd_per_us": None},
                    {"system": "ST", "active_gpus": 4, "state": "VALID", "ns_per_day_median": 320.0, "speedup": 3.2, "efficiency": 0.8, "ref_gpu_count": 1, "ref_is_alt": False, "whole_node_usd_per_us": 1020.0},
                ],
                "h4b": [
                    {"system": "B", "arm": "S", "active_gpus": 1, "state": "VALID", "Qg_ns_per_day": 15000.0, "efficiency": 1.0, "whole_node_usd_per_us": 21.7},
                    {"system": "B", "arm": "S", "active_gpus": 2, "state": "VALID", "Qg_ns_per_day": 29500.0, "efficiency": 0.983, "whole_node_usd_per_us": 11.1},
                    {"system": "B", "arm": "S", "active_gpus": 4, "state": "VALID", "Qg_ns_per_day": 58000.0, "efficiency": 0.967, "whole_node_usd_per_us": 5.6},
                    {"system": "B", "arm": "P10", "active_gpus": 1, "state": "VALID", "Qg_ns_per_day": 80000.0, "efficiency": 1.0, "whole_node_usd_per_us": 4.1},
                    {"system": "B", "arm": "P10", "active_gpus": 2, "state": "INCOMPLETE", "Qg_ns_per_day": None},
                    {"system": "B", "arm": "P10", "active_gpus": 4, "state": "VALID", "Qg_ns_per_day": 310000.0, "efficiency": 0.969, "whole_node_usd_per_us": 1.05},
                ],
            }))
            fdir = root / "figs"
            fdir.mkdir()
            r3 = plot_fig3_mechanism(speed_p, ab_p, fdir)
            r4 = plot_fig4_tradeoffs(speed_p, fdir)
            r5 = plot_fig5_scaling(scale_p, fdir)
            for res, stem in ((r3, "fig3_mechanism"), (r4, "fig4_tradeoffs"), (r5, "fig5_scaling")):
                self.assertEqual(res["status"], "RENDERED")
                self.assertGreater((fdir / f"{stem}.pdf").stat().st_size, 1000)
                self.assertGreater((fdir / f"{stem}.svg").stat().st_size, 1000)
                self.assertGreater(res["data_csv"]["rows"], 0)

            # Confirm FAIL and SCREEN excluded from fig4 Pareto frontier CSV
            self.assertEqual(r4["pareto_groups"], {"B": [("H1", "B"), ("R1", "B")]})
            with open(fdir / "fig4_tradeoffs_data.csv", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["science"] != "PASS":
                        self.assertEqual(row["on_pareto_frontier"], "False")

            # Confirm fig5 SVG contains discrete tick labels & OOM marker
            svg_txt = (fdir / "fig5_scaling.svg").read_text(encoding="utf-8")
            self.assertIn("ST:OOM", svg_txt)

            # Confirm deterministic SVG output across repeated render
            fdir2 = root / "figs2"; fdir2.mkdir()
            r4_b = plot_fig4_tradeoffs(speed_p, fdir2)
            self.assertEqual(r4["files"]["fig4_tradeoffs.svg"]["sha256"], r4_b["files"]["fig4_tradeoffs.svg"]["sha256"])

            # Confirm reproduce_all.sh clean on empty runs/ with new figure hooks
            rel = root / "rel"
            proc = subprocess.run(["bash", str(ANALYSIS_DIR / "reproduce_all.sh"), str(root / "no_runs"), str(rel)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            fm = json.loads((rel / "figures" / "figure_manifest.json").read_text())
            self.assertEqual(fm["figures"]["fig3_mechanism"]["status"], "EMPTY_NO_DATA")
            self.assertEqual(fm["figures"]["fig4_tradeoffs"]["status"], "EMPTY_NO_DATA")
            self.assertEqual(fm["figures"]["fig5_scaling"]["status"], "EMPTY_NO_DATA")
            self.assertEqual(fm["figures"]["fig1_systems_atlas"]["status"], "DEFERRED_AWAITING_50NS_FRAMES")


if __name__ == "__main__":
    unittest.main()
