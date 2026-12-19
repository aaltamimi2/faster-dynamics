#!/usr/bin/env python3
"""Unit tests (pass + intentional failure) for nova_plan.py, nova_remote_runner.py, and validation/builds/."""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import FIGURE_KIT_PATH, STABLE_RELEASE, hash_identifier, load_matrix, scan_text_for_privacy  # noqa: E402
from nova_plan import (  # noqa: E402
    check_authorization,
    expected_output_counts,
    expected_output_steps,
    export_speed_input_skeleton,
    filter_schedule,
    ordered_groups,
    project_host_capacity,
    resolve_timing_steps,
    verify_matrix_invariants,
)
from nova_remote_runner import (  # noqa: E402
    LaunchSpec,
    TRACK3_R_CAP_BYTES,
    build_c03_spec,
    build_h4a_strong_spec,
    build_h4b_replica_specs,
    build_l_control_from_s,
    build_native_p_spec,
    build_receipt,
    build_stock_tuning_grid,
    execute_spec_barrier,
    g0_g3_battery_specs,
    integrate_nvml_csv,
    parse_mdrun_log,
    select_stock_winner,
    sync_to_r_archive,
)


class TestNovaPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matrix = load_matrix()

    def test_matrix_invariants_and_filters(self) -> None:
        res = verify_matrix_invariants(self.matrix)
        self.assertTrue(res["ok"])
        self.assertEqual(res["units"], 510)
        self.assertEqual(res["core_units"], 312)
        self.assertAlmostEqual(res["core_usd"], 70.08, places=2)
        self.assertAlmostEqual(res["full_usd"], 196.22, places=2)
        self.assertEqual(res["speed_legs"], 240)
        self.assertEqual(res["replica_jobs"], 84)

        r1 = filter_schedule(self.matrix, host="R1")
        self.assertEqual(len(r1), 126)
        groups = ordered_groups(r1)
        for g in groups:
            keys = [(u["block"], u["within_block"]) for u in g["units"]]
            self.assertEqual(keys, sorted(keys))

    def test_speed_skeleton_matches_figure_kit(self) -> None:
        gen = export_speed_input_skeleton(self.matrix)
        with zipfile.ZipFile(FIGURE_KIT_PATH, "r") as zf:
            kit = zf.read("figure-kit/speed-input.csv").decode("utf-8").replace("\r\n", "\n")
        gen_rows = list(csv.DictReader(io.StringIO(gen)))
        kit_rows = list(csv.DictReader(io.StringIO(kit)))
        self.assertEqual(len(gen_rows), 240)
        self.assertEqual([r["id"] for r in gen_rows], [r["id"] for r in kit_rows])
        self.assertEqual(list(gen_rows[0].keys()), list(kit_rows[0].keys()))

    def test_expected_output_counts_section12(self) -> None:
        # 100 ns = 5,000,000 steps from step 0 (section 12 table)
        a = expected_output_counts("A", 5_000_000)
        self.assertEqual((a["edr_records"], a["xtc_frames"], a["log_blocks"], a["samples_per_edr_interval"]), (1001, 201, 201, 50))
        b = expected_output_counts("B", 5_000_000)
        self.assertEqual((b["edr_records"], b["xtc_frames"], b["log_blocks"], b["samples_per_edr_interval"]), (201, 501, 101, 25))
        # Off-stride split at 51,253 for G3
        st = expected_output_steps("B", 51253)
        self.assertEqual(st["edr"][-1], 51253)
        self.assertIn(25000, st["edr"])
        self.assertIn(50000, st["edr"])

    def test_resolve_timing_steps(self) -> None:
        r_a = resolve_timing_steps(100000.0, 20.0, profile="A")
        self.assertEqual(r_a["reset_step"], 5000)
        self.assertEqual(r_a["nsteps"] % 25000, 0)
        self.assertGreaterEqual(r_a["estimated_fast_measured_s"], 45.0)
        r_c = resolve_timing_steps(30000.0, 20.0, profile="C", track="sparse")
        self.assertGreaterEqual(r_c["nsteps"], 1_000_000)
        self.assertGreaterEqual(r_c["reset_step"], 20000)
        with self.assertRaises(ValueError):
            resolve_timing_steps(-10.0, 20.0, profile="A")

    def test_capacity_projection_matches_section20_example(self) -> None:
        # Section 20 example: 6,600 ns on R1 at 10,000 ns/day = 15.84 h ensembles
        pilots = {
            "A:S": 10000.0, "A:L": 10000.0, "A:P4": 10000.0, "A:P8": 10000.0,
            "B:S": 10000.0, "B:L": 10000.0, "B:P10": 10000.0, "B:P4": 10000.0,
            "Y:S": 10000.0, "Y:L": 10000.0, "Y:P10": 10000.0,
            "W32768:S": 10000.0, "W32768:P10": 10000.0,
            "M:S": 10000.0, "M:P10": 10000.0,
        }
        proj = project_host_capacity(self.matrix, "R1", pilots, startup_s_per_unit=0.0, reset_s_per_timing_unit=0.0)
        self.assertAlmostEqual(proj["by_track_h"]["ensemble"], 15.84, places=2)
        self.assertTrue(proj["fits_window"])

    def test_authorization_fail_closed_and_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            absent = Path(td) / "VAST_LEASE_PUB.json"
            r_abs = check_authorization(requested_gpus=0, estimated_usd=0.0, lease_path=absent)
            self.assertFalse(r_abs["authorized"])
            self.assertFalse(r_abs["gpu_rental_authorized"])
            self.assertTrue(r_abs["offline_only"])
            self.assertFalse(check_authorization(requested_gpus=1, estimated_usd=5.0, lease_path=absent)["authorized"])

            # Pending lease at gpus=0 must STILL report authorized=False, offline_only=True
            pending = Path(td) / "pending.json"
            pending.write_text(json.dumps({
                "budget_status": "PENDING_PI_APPROVAL_AND_TOPUP",
                "budget_usd_authorized": 0.0,
                "max_active_gpus_authorized": 0,
            }))
            r_pend = check_authorization(requested_gpus=0, estimated_usd=0.0, lease_path=pending)
            self.assertFalse(r_pend["authorized"])
            self.assertFalse(r_pend["gpu_rental_authorized"])
            self.assertTrue(r_pend["offline_only"])

            # Approved lease
            lease = Path(td) / "VAST_LEASE_PUB.json"
            lease.write_text(json.dumps({
                "budget_status": "APPROVED",
                "budget_usd_authorized": 10.0,
                "cumulative_spend_usd": 2.0,
                "max_active_gpus_authorized": 1,
                "active_instances": [],
                "label_prefix": "gmx5x_pub_",
            }))
            r_ok = check_authorization(requested_gpus=1, estimated_usd=4.0, label="gmx5x_pub_pilot", lease_path=lease)
            self.assertTrue(r_ok["authorized"])
            self.assertTrue(r_ok["gpu_rental_authorized"])
            self.assertFalse(r_ok["offline_only"])
            # Missing label when requested_gpus > 0 must be rejected
            r_nolbl = check_authorization(requested_gpus=1, estimated_usd=4.0, label="", lease_path=lease)
            self.assertFalse(r_nolbl["authorized"])
            self.assertIn("label required", r_nolbl["reason"])
            # Bad label prefix
            self.assertFalse(check_authorization(requested_gpus=1, estimated_usd=4.0, label="other_label", lease_path=lease)["authorized"])
            # Over remaining budget (2 + 9 > 10)
            self.assertFalse(check_authorization(requested_gpus=1, estimated_usd=9.0, label="gmx5x_pub_r1", lease_path=lease)["authorized"])
            # Approved status but max_active_gpus_authorized == 0 must stay authorized=False
            zero_gpu = Path(td) / "zero_gpu.json"
            zero_gpu.write_text(json.dumps({"budget_status": "APPROVED", "budget_usd_authorized": 10.0, "max_active_gpus_authorized": 0}))
            r_zg = check_authorization(requested_gpus=0, estimated_usd=0.0, lease_path=zero_gpu)
            self.assertFalse(r_zg["authorized"])
            self.assertTrue(r_zg["offline_only"])
        # Cross-track isolation refusal
        with self.assertRaises(PermissionError):
            check_authorization(lease_path=REPO_ROOT / "VAST_LEASE.json")
        with self.assertRaises(PermissionError):
            check_authorization(lease_path=REPO_ROOT / "VAST_LEASE_VAL.json")


class TestNovaRemoteRunner(unittest.TestCase):
    def test_no_vastai_mutation_codepaths(self) -> None:
        src = (SRC_DIR / "nova_remote_runner.py").read_text(encoding="utf-8")
        # Ensure zero subprocess invocations of vastai
        self.assertNotIn("['vastai'", src)
        self.assertNotIn('["vastai"', src)
        self.assertNotIn("vastai create", src)
        self.assertNotIn("vastai destroy", src)

    def test_tuning_grid_rf_has_no_pme_flags_and_l_toggle(self) -> None:
        rf_grid = build_stock_tuning_grid("/bin/gmx", "/tmp/a.tpr", is_pme=False, nsteps=25000)
        self.assertGreaterEqual(len(rf_grid), 10)
        for g in rf_grid:
            self.assertNotIn("-pme", g.argv)
            self.assertNotIn("-pmefft", g.argv)
            self.assertNotIn("-tunepme", g.argv)
            self.assertIn("GMX5X_NATIVE", g.env_unset)
            self.assertNotIn("GMX5X_NATIVE", g.env_set)

        pme_grid = build_stock_tuning_grid("/bin/gmx", "/tmp/c.tpr", is_pme=True, nsteps=25000)
        self.assertTrue(any("-pme" in g.argv for g in pme_grid))

        s_spec = rf_grid[0]
        l_static = build_l_control_from_s(s_spec, s_uses_dynamic_pruning=True)
        self.assertEqual(l_static.env_set["GMX_DISABLE_DYNAMICPRUNING"], "1")
        l_dyn = build_l_control_from_s(l_static, s_uses_dynamic_pruning=False)
        self.assertNotIn("GMX_DISABLE_DYNAMICPRUNING", l_dyn.env_set)
        self.assertIn("GMX_DISABLE_DYNAMICPRUNING", l_dyn.env_unset)

    def test_winner_selection_and_tiebreak(self) -> None:
        pilots = [
            {"label": "max_gpu", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 6, "measured_s": 20.0, "ns_per_day": 14000.0},
            {"label": "max_gpu", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 6, "measured_s": 20.0, "ns_per_day": 14100.0},
            {"label": "max_gpu", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 6, "measured_s": 20.0, "ns_per_day": 14050.0},
            {"label": "hybrid", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 4, "measured_s": 20.0, "ns_per_day": 16000.0},
            {"label": "hybrid", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 4, "measured_s": 20.0, "ns_per_day": 16100.0},
            {"label": "hybrid", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 4, "measured_s": 20.0, "ns_per_day": 15900.0},
        ]
        sel = select_stock_winner(pilots)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["S"]["label"], "hybrid")
        self.assertEqual(sel["Smax"]["label"], "max_gpu")
        self.assertTrue(sel["Smax"]["distinct_from_S"])

        # Within 2% with only 3 reps -> requires tiebreak to 6
        close = [
            {"label": "a", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 5, "measured_s": 20.0, "ns_per_day": 10000.0},
        ] * 3 + [
            {"label": "b", "phase": "confirm", "valid": True, "gpu_nb_confirmed": True, "offload_rank": 5, "measured_s": 20.0, "ns_per_day": 9900.0},
        ] * 3
        sel_tb = select_stock_winner(close)
        self.assertFalse(sel_tb["ok"])
        self.assertIn("tiebreak", sel_tb["reason"])

    def test_native_c03_and_h4_specs(self) -> None:
        p = build_native_p_spec("/bin/gmxP", "/tmp/a.tpr", arm="P4", profile="A", ntomp=8, nsteps=50000, resetstep=5000)
        self.assertEqual(p.env_set["GMX5X_CELLS"], "1")
        self.assertEqual(p.env_set["GMX5X_PRUNE"], "4")
        self.assertEqual(p.env_set["GMX5X_NATIVE"], "graph")
        pd = build_native_p_spec("/bin/gmxP", "/tmp/b.tpr", arm="P10-direct", profile="B", ntomp=8, nsteps=50000)
        self.assertEqual(pd.env_set["GMX5X_NATIVE"], "direct")
        self.assertEqual(pd.env_set["GMX5X_CELLS"], "2")

        c = build_c03_spec("/bin/gmxC", "/tmp/c.tpr", host="R3", ntomp=8, nsteps=1_000_000, resetstep=20000)
        self.assertEqual(c.env_set["GMX5X_EWALD_SPLITJ"], "16")
        self.assertIn("-noappend", c.argv)
        with self.assertRaises(ValueError):
            build_c03_spec("/bin/gmxC", "/tmp/c.tpr", host="R1", ntomp=8, nsteps=1_000_000)
        with self.assertRaises(ValueError):
            build_c03_spec("/bin/gmxC", "/tmp/c.tpr", host="R3", ntomp=8, nsteps=500_000)

        h4a = build_h4a_strong_spec("/bin/gmxS", "/tmp/st.tpr", active_gpus=4, ntomp_per_rank=8, is_pme=True, nsteps=50000, npme="1")
        self.assertIn("-ntmpi", h4a.argv)
        self.assertIn("4", h4a.argv)
        self.assertIn("-npme", h4a.argv)

        h4b = build_h4b_replica_specs("/bin/gmxP", ["/t1", "/t2", "/t3", "/t4"], arm="P10", profile="B", seed_vector=[1, 2, 3, 4], cores_per_replica=8, nsteps=50000)
        self.assertEqual([x["cpu_offset"] for x in h4b], [0, 8, 16, 24])
        for x in h4b:
            self.assertNotIn("-multidir", x["spec"].argv)

    def test_log_parser_and_nvml_integration(self) -> None:
        log_native = """
GROMACS version:    2027-dev-05a553da8a
1 GPU selected for this run.
GMX5X_NATIVE active mode=graph n=5259 ci=4 cells=1 full=1 mask=atom geometry=1x1 nstlist=25 prune=4 outer=1.3 inner=1.2 rho=9.1 p_loss=0.1 q_all_zero=1 pad=5260
GMX5X_NATIVE complete steps=100000 epochs=1000 graphs=2 replays=1000 searches=4000 prunes=25000 samples=20 frames=4
Time:       320.000      40.000    800.0
Performance:   4104.000        0.006
Finished mdrun on rank 0
"""
        parsed = parse_mdrun_log(log_native, dt_fs=20.0, measured_steps=95000)
        self.assertEqual(parsed["actual_path"], "native_graph")
        self.assertAlmostEqual(parsed["rate_rel_diff"], 0.0, places=6)

        log_zero_rep = log_native.replace("replays=1000", "replays=0")
        self.assertEqual(parse_mdrun_log(log_zero_rep)["actual_path"], "native_graph_zero_replays")

        log_refused = "Fatal error:\nGMX5X_START_REFUSED before init_mdoutf: unsupported physics\n"
        self.assertEqual(parse_mdrun_log(log_refused)["actual_path"], "refused")

        csv_nvml = (
            "timestamp,uuid,power,mem,util,clk,temp,throttle\n"
            "0.0,GPU-12345678-90ab-cdef-1234-567890abcdef,300.0,4000,95,2500,60,0x0000000000000000\n"
            "2.0,GPU-12345678-90ab-cdef-1234-567890abcdef,350.0,4500,99,2550,62,0x0000000000000000\n"
        )
        nv = integrate_nvml_csv(csv_nvml)
        self.assertAlmostEqual(nv["gpu_J"], 650.0, places=4)
        self.assertEqual(nv["peak_MiB"], 4500.0)
        self.assertEqual(scan_text_for_privacy(json.dumps(nv)), [])

    def test_receipt_privacy_and_sync_r_safety(self) -> None:
        m = load_matrix()
        u = m["schedule"][0]
        rec = build_receipt(
            unit=u, attempt=1, fixture_id="A",
            gpu_uuid_hash="GPU-12345678-90ab-cdef-1234-567890abcdef",  # must be auto-hashed
            build_hash="a" * 64, libgromacs_hash="b" * 64, mdp_hash="c" * 64,
            tpr_hash="d" * 64, start_hash="e" * 64,
            argv=["/bin/gmx", "mdrun"], env_diff={"GMX5X_NATIVE": "graph"},
            path_actual="native_graph", reset_step=5000, measured_steps=50000, dt_fs=20.0,
            measured_s=40.0, process_s=42.0, gpu_J=12000.0, peak_MiB=3500.0,
            edr_records=11, xtc_frames=3, result="VALID", reason="ok", artifacts={"log": "md.log"},
            release=STABLE_RELEASE, config_hash="f" * 64,
        )
        self.assertEqual(rec["gpu_uuid_hash"], hash_identifier("GPU-12345678-90ab-cdef-1234-567890abcdef", "gpu-uuid"))
        self.assertEqual(scan_text_for_privacy(json.dumps(rec)), [])

        # Injecting an unredacted IP into reason must fail closed
        with self.assertRaises(RuntimeError):
            build_receipt(
                unit=u, attempt=1, fixture_id="A", gpu_uuid_hash="a" * 64,
                build_hash="a" * 64, libgromacs_hash="b" * 64, mdp_hash="c" * 64,
                tpr_hash="d" * 64, start_hash="e" * 64, argv=[], env_diff={},
                path_actual="native_graph", reset_step=5000, measured_steps=50000, dt_fs=20.0,
                measured_s=40.0, process_s=42.0, gpu_J=None, peak_MiB=None,
                edr_records=1, xtc_frames=1, result="VALID", reason="saw 203.0.113.99", artifacts={},
            )

        # sync_to_r_archive enforces decimal 25 GB cap, mount_checker, frozen dirs, and atomic SHA-256 readback
        self.assertEqual(TRACK3_R_CAP_BYTES, 25_000_000_000)
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "receipt.json").write_text('{"ok": true}\n')
            r_mock = Path(td) / "r"
            r_mock.mkdir()
            with self.assertRaises(PermissionError):
                sync_to_r_archive(src, "b1", r_base=r_mock, subdir="final_20261217", mount_checker=lambda: True, dry_run=False, authorize_r_write=True)
            with self.assertRaisesRegex(RuntimeError, "mountpoint"):
                sync_to_r_archive(src, "b1", r_base=r_mock, mount_checker=lambda: False, dry_run=False, authorize_r_write=True)
            res = sync_to_r_archive(src, "b1", r_base=r_mock, mount_checker=lambda: True, dry_run=False, authorize_r_write=True)
            self.assertTrue(res["written"] and res["readback_ok"])
            self.assertEqual(res["sha256_source"], res["sha256_readback"])
            # Cap exceeded
            with self.assertRaises(RuntimeError):
                sync_to_r_archive(src, "b2", r_base=r_mock, cap_bytes=10, mount_checker=lambda: True, dry_run=False, authorize_r_write=True)

    def test_host_only_execution_guard_and_barrier(self) -> None:
        spec = LaunchSpec("S", (sys.executable, "-c", "print('hi')"), {}, (), 1, "mock")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(PermissionError):
                execute_spec_barrier([{"spec": spec}], [Path(td) / "w0"], execute_on_approved_host=False)
            prev = os.environ.get("NOVA_ALLOW_LOCAL_MOCK")
            os.environ["NOVA_ALLOW_LOCAL_MOCK"] = "1"
            try:
                res = execute_spec_barrier([{"spec": spec}, {"spec": spec}], [Path(td) / "w0", Path(td) / "w1"], execute_on_approved_host=True)
                self.assertEqual(len(res), 2)
                self.assertTrue(all(r["returncode"] == 0 for r in res))
            finally:
                if prev is None:
                    os.environ.pop("NOVA_ALLOW_LOCAL_MOCK", None)
                else:
                    os.environ["NOVA_ALLOW_LOCAL_MOCK"] = prev

    def test_build_script_rejects_c03_off_r3(self) -> None:
        proc = subprocess.run(
            [str(REPO_ROOT / "validation" / "builds" / "build_gromacs.sh"),
             "--host", "R1", "--arm", "C03", "--repo", str(REPO_ROOT), "--work", "/tmp/x", "--sm", "89", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("restricted to host=R3", proc.stderr)
        self.assertIn("G0", g0_g3_battery_specs())


if __name__ == "__main__":
    unittest.main()
