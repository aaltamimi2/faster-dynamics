#!/usr/bin/env python3
"""Unit tests (pass + intentional failure) for executable G0-G3 drivers, A/B prep, and tuning runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent
REPO_ROOT = SRC_DIR.parent
GATES_DIR = REPO_ROOT / "validation" / "gates"
BUILDS_DIR = REPO_ROOT / "validation" / "builds"
INPUTS_DIR = REPO_ROOT / "validation" / "inputs"
for p in (str(SRC_DIR), str(GATES_DIR), str(BUILDS_DIR), str(REPO_ROOT / "analysis")):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_plan import check_authorization  # noqa: E402
from nova_remote_runner import TRACK3_R_CAP_BYTES as RUNNER_R_CAP_BYTES  # noqa: E402
from run_g0 import run_g0_suite, seed_sentinels, verify_sentinels_intact  # noqa: E402
from run_g1 import (  # noqa: E402
    SEAM_4100_LY,
    compare_directed_pairs,
    enumerate_pairs_fp64_brute,
    enumerate_pairs_fp64_cell,
    run_g1_suite,
    run_nextafter_microprobes,
    v713_cell_key_fp32,
)
from run_g2 import load_binary_forces, min_image_position_rms, parse_xvg_single_frame, run_g2_suite  # noqa: E402
from run_g3 import check_monotone_merged_steps, corrupt_file_copy, detect_silent_fresh_start, run_g3_suite  # noqa: E402
from run_pilot_and_tune import run_tune_and_pilot  # noqa: E402


def _make_exec_script(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class _MockExecMixin:
    def setUp(self) -> None:
        self._prev_mock = os.environ.get("NOVA_ALLOW_LOCAL_MOCK")
        os.environ["NOVA_ALLOW_LOCAL_MOCK"] = "1"

    def tearDown(self) -> None:
        if self._prev_mock is None:
            os.environ.pop("NOVA_ALLOW_LOCAL_MOCK", None)
        else:
            os.environ["NOVA_ALLOW_LOCAL_MOCK"] = self._prev_mock


class TestG0Driver(_MockExecMixin, unittest.TestCase):
    def test_g0_dry_run_and_executed_pass_and_sentinel_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpr = root / "valid.tpr"
            tpr.write_text("VALID_TPR\n")
            mdp = root / "base.mdp"
            mdp.write_text("integrator = md\ndt = 0.02\nrvdw = 1.1\nrcoulomb = 1.1\ncoulombtype = reaction-field\n")
            gro = root / "init.gro"
            gro.write_text("t\n1\n    1W        W    1   1.000   1.000   1.000\n   5.00000   5.00000   5.00000\n")
            top = root / "sys.top"
            top.write_text("[ system ]\nW\n[ molecules ]\nW 1\n")

            mock_gmx = _make_exec_script(
                root / "mock_gmx.py",
                """
import os, pathlib, sys
args = sys.argv[1:]
sub = args[0]
def get_arg(flag, default=None):
    return args[args.index(flag)+1] if flag in args else default
if sub == "grompp":
    out = pathlib.Path(get_arg("-o"))
    f = pathlib.Path(get_arg("-f")).read_text()
    out.write_text("MUTANT_TPR:" + f[:40])
    sys.exit(0)
if sub == "mdrun":
    s = get_arg("-s", "")
    txt = pathlib.Path(s).read_text() if pathlib.Path(s).is_file() else ""
    nat = os.environ.get("GMX5X_NATIVE")
    ntmpi = int(get_arg("-ntmpi", "1"))
    upd = get_arg("-update", "cpu")
    mdir = "-multidir" in args
    if nat and ("MUTANT_TPR" in txt or "BAD" in txt or ntmpi > 1 or mdir or upd == "gpu"):
        if os.environ.get("MOCK_MUTATE_SENTINEL") == "1":
            pathlib.Path("md.edr").write_text("CORRUPTED")
        if os.environ.get("MOCK_FALSE_SUCCESS") == "1":
            pathlib.Path("md.log").write_text("Finished mdrun on rank 0\\n")
            sys.exit(0)
        sys.stderr.write("Fatal error:\\nGMX5X_START_REFUSED before init_mdoutf: rejected\\n")
        sys.exit(1)
    lines = ["GROMACS version: 2026.4", "1 GPU selected for this run."]
    if nat:
        lines.append(f"GMX5X_NATIVE active mode={nat} n=64 ci=4 cells=2 full=1 mask=atom geometry=1x1 nstlist=50 prune=10 outer=1.3 inner=1.2 rho=9.0 p_loss=0.1 q_all_zero=1 pad=64")
        reps = 10 if nat == "graph" else 0
        lines.append(f"GMX5X_NATIVE complete steps=200 epochs=10 graphs=1 replays={reps} searches=4 prunes=20 samples=2 frames=2")
    lines.append("Finished mdrun on rank 0")
    pathlib.Path("md.log").write_text("\\n".join(lines) + "\\n")
    sys.exit(0)
""",
            )
            # Dry run
            dr = run_g0_suite(p_bin=str(mock_gmx), s_bin=str(mock_gmx), valid_tpr=tpr, profile="B", expected_natoms=64, out_dir=root / "dry", base_mdp=mdp, gro=gro, top=top, dry_run=True)
            self.assertEqual(dr["mode"], "dry-run")
            self.assertGreaterEqual(dr["planned_count"], 20)

            # Full executed pass
            over = root / "w131073.tpr"; over.write_text("BAD_OVER")
            rep = run_g0_suite(p_bin=str(mock_gmx), s_bin=str(mock_gmx), valid_tpr=tpr, profile="B", expected_natoms=64, out_dir=root / "pass", base_mdp=mdp, gro=gro, top=top, overlimit_tpr=over, execute_on_approved_host=True)
            self.assertTrue(rep["ok"], [c for c in rep["cases"] if not c["ok"]])

            # Intentional failure: sentinel mutated on refusal
            os.environ["MOCK_MUTATE_SENTINEL"] = "1"
            try:
                rep_bad = run_g0_suite(p_bin=str(mock_gmx), s_bin=str(mock_gmx), valid_tpr=tpr, profile="B", expected_natoms=64, out_dir=root / "mut", execute_on_approved_host=True)
                self.assertFalse(rep_bad["ok"])
                self.assertTrue(any(c.get("status") == "FAIL_SENTINEL_MUTATED" for c in rep_bad["cases"]))
            finally:
                os.environ.pop("MOCK_MUTATE_SENTINEL", None)

            # Sentinel helper check
            sb = seed_sentinels(root / "s", "t")
            self.assertTrue(verify_sentinels_intact(root / "s", sb)[0])
            (root / "s" / "md.xtc").unlink()
            self.assertFalse(verify_sentinels_intact(root / "s", sb)[0])


class TestG1Driver(_MockExecMixin, unittest.TestCase):
    def test_offline_microprobes_and_pair_comparator(self) -> None:
        mp = run_nextafter_microprobes()
        self.assertTrue(mp["ok"], mp["checks"])
        # Verify exact V71.2 wrap vs V71.3 clamp at archived step-4100 seam
        y = float(np.nextafter(np.float32(SEAM_4100_LY), np.float32(0.0)))
        self.assertEqual(v713_cell_key_fp32(y, SEAM_4100_LY, 17, buggy_v712=True), 0)
        self.assertEqual(v713_cell_key_fp32(y, SEAM_4100_LY, 17, buggy_v712=False), 16)

        pts = np.array([[0.1, 0.1, 0.1], [4.9, 0.1, 0.1], [2.5, 2.5, 2.5]])
        box = np.array([5.0, 5.0, 5.0])
        ref = enumerate_pairs_fp64_brute(pts, box, 0.5)
        cell = enumerate_pairs_fp64_cell(pts, box, 0.5)
        self.assertTrue(compare_directed_pairs(ref, cell)["ok"])
        self.assertEqual(len(ref), 2)

        # Intentional failures: missing, spurious, duplicated, wrong_shift
        self.assertEqual(compare_directed_pairs(ref, ref[1:])["missing_count"], 1)
        self.assertEqual(compare_directed_pairs(ref, ref + [(0, 2, 0, 0, 0)])["spurious_count"], 1)
        self.assertEqual(compare_directed_pairs(ref, ref + [ref[0]])["duplicated_count"], 1)
        bad_shift = [(ref[0][0], ref[0][1], 0, 0, 0), ref[1]]
        self.assertEqual(compare_directed_pairs(ref, bad_shift)["wrong_shift_count"], 1)

        with tempfile.TemporaryDirectory() as td:
            rep = run_g1_suite(out_dir=Path(td), offline_probes_only=True)
            self.assertTrue(rep["ok"])
            # Mismatched seam CPT SHA must raise ValueError
            fake_cpt = Path(td) / "c.cpt"; fake_cpt.write_bytes(b"wrong")
            fake_tpr = Path(td) / "t.tpr"; fake_tpr.write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                run_g1_suite(out_dir=Path(td) / "r", p_bin="/bin/true", seam_cpt=fake_cpt, seam_tpr=fake_tpr, execute_on_approved_host=True)


class TestG2Driver(_MockExecMixin, unittest.TestCase):
    def test_g2_pforce_pass_fail_and_xtc_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Refuse rounded .xtc input
            with self.assertRaisesRegex(ValueError, "rounded .xtc"):
                run_g2_suite(s_bin="/bin/true", p_bin="/bin/true", state_tprs=[("bad", root / "a.xtc")], profile="B", natoms=4, out_dir=root / "x", dry_run=True)

            tpr = root / "s0.tpr"; tpr.write_text("TPR")
            mock_s = _make_exec_script(
                root / "mock_gmx.py",
                """
import json, os, pathlib, sys
import numpy as np
is_nat = "GMX5X_NATIVE" in os.environ
delta = float(os.environ.get("MOCK_F_DELTA", "1e-6")) if is_nat else 0.0
f = np.array([[10.0, -20.0, 30.0], [-10.0, 20.0, -30.0], [5.0, 5.0, -10.0], [-5.0, -5.0, 10.0]]) + delta
for i in range(4):
    sys.stderr.write(f"step 0: atom {i} x = (0,0,0) f = ({f[i,0]:.8f}, {f[i,1]:.8f}, {f[i,2]:.8f})\\n")
e = {"LJ-(SR)": -1000.0 + delta, "Coulomb-(SR)": 0.0, "Potential": -900.0 + delta, "Temperature": 300.0, "Pressure": 1.0,
     "Vir-XX": 500.0, "Vir-YY": 500.0, "Vir-ZZ": 500.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0}
pathlib.Path("energy.json").write_text(json.dumps(e))
""",
            )
            oa_json = root / "oa.json"
            oa_json.write_text(json.dumps({
                "double_ref": {"Potential": -900.0, "Vir-XX": 500.0, "Vir-YY": 500.0, "Vir-ZZ": 500.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0},
                "stock_simd": {"Potential": -900.01, "Vir-XX": 500.05, "Vir-YY": 500.0, "Vir-ZZ": 500.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0},
                "stock_nosimd": {"Potential": -899.99, "Vir-XX": 499.95, "Vir-YY": 500.0, "Vir-ZZ": 500.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0},
                "candidate": {"Potential": -900.015, "Vir-XX": 500.06, "Vir-YY": 500.0, "Vir-ZZ": 500.0, "Vir-XY": 0.0, "Vir-XZ": 0.0, "Vir-YZ": 0.0},
                "energy_keys": ["Potential"],
                "virial_pressure_keys": ["Vir-XX"],
                "trajectory": {"1": {"cand_vir_rms": 0.1, "stock_worst_vir_rms": 0.1, "cand_pos_rms": 1e-4, "stock_worst_pos_rms": 1e-4}},
            }))
            rep = run_g2_suite(s_bin=str(mock_s), p_bin=str(mock_s), state_tprs=[("step0", tpr)], profile="B", natoms=4, out_dir=root / "ok", option_a_input_json=oa_json, execute_on_approved_host=True)
            self.assertTrue(rep["strict_pass"])
            self.assertTrue(rep["option_a"]["option_a_pass"])

            os.environ["MOCK_F_DELTA"] = "2.5"
            try:
                rep_bad = run_g2_suite(s_bin=str(mock_s), p_bin=str(mock_s), state_tprs=[("step0", tpr)], profile="B", natoms=4, out_dir=root / "bad", execute_on_approved_host=True)
                self.assertFalse(rep_bad["strict_pass"])
            finally:
                os.environ.pop("MOCK_F_DELTA", None)

            # Helpers
            xvg = '@ s0 legend "Potential"\n@ s1 legend "Temperature"\n0.0 -900.0 300.0\n'
            self.assertEqual(parse_xvg_single_frame(xvg), {"Potential": -900.0, "Temperature": 300.0})
            bf = root / "f.f32"
            np.arange(12, dtype=np.float32).tofile(bf)
            self.assertEqual(load_binary_forces(bf, 4, "f32").shape, (4, 3))
            rms = min_image_position_rms(np.array([[0.01, 0.0, 0.0]]), np.array([[9.99, 0.0, 0.0]]), np.array([10.0, 10.0, 10.0]))
            self.assertAlmostEqual(rms, 0.02, places=6)


class TestG3Driver(_MockExecMixin, unittest.TestCase):
    def test_g3_helpers_and_mock_suite(self) -> None:
        self.assertTrue(check_monotone_merged_steps([[0, 25000, 50000, 51253], [51253, 75000, 100000]], 100000)["ok"])
        self.assertFalse(check_monotone_merged_steps([[0, 50000], [25000, 100000]], 100000)["ok"])
        self.assertTrue(detect_silent_fresh_start(0, "step 0, will finish in 100 steps\n"))
        self.assertFalse(detect_silent_fresh_start(0, "Restarting from checkpoint md.cpt\n"))
        self.assertFalse(detect_silent_fresh_start(1, "step 0\n"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f0 = root / "a.bin"; f0.write_bytes(b"0123456789ABCDEF")
            corrupt_file_copy(f0, root / "t.bin", "truncate")
            self.assertEqual((root / "t.bin").read_bytes(), b"01234567")
            corrupt_file_copy(f0, root / "f.bin", "flip")
            self.assertNotEqual((root / "f.bin").read_bytes(), b"0123456789ABCDEF")

            t1 = root / "t100k.tpr"; t1.write_text("TPR_GOOD")
            t2 = root / "t200k.tpr"; t2.write_text("TPR_GOOD")
            tw = root / "wrong.tpr"; tw.write_text("TPR_WRONG")
            mock = _make_exec_script(
                root / "mock_g3.py",
                """
import json, pathlib, signal, sys, time
args = sys.argv[1:]
sub = args[0]
def get_arg(flag, default=None):
    return args[args.index(flag)+1] if flag in args else default
if sub == "check":
    p = pathlib.Path(get_arg("-e") or get_arg("-f"))
    txt = p.read_text()
    d = json.loads(txt)
    if "-e" in args:
        print(f"Last energy frame read {d['frames']-1} time 100.0")
    else:
        print(f"Last frame {d['frames']-1} time 100.0")
    sys.exit(0)
if sub == "mdrun":
    got_sig = {"v": False}
    signal.signal(signal.SIGTERM, lambda *a: got_sig.__setitem__("v", True))
    tpr = pathlib.Path(get_arg("-s")).read_text()
    nsteps_s = get_arg("-nsteps")
    nsteps = int(nsteps_s) if nsteps_s is not None else 200000
    cpi = get_arg("-cpi")
    append = "-append" in args
    noappend = "-noappend" in args
    if cpi:
        cp = pathlib.Path(cpi)
        if not cp.is_file() or "WRONG" in tpr or pathlib.Path("md.part0002.edr").is_file():
            sys.stderr.write("GMX5X_RESTART_REFUSED hostile input\\n"); sys.exit(1)
        try:
            cd = json.loads(cp.read_text())
        except Exception:
            sys.stderr.write("GMX5X_RESTART_REFUSED altered cpt\\n"); sys.exit(1)
        if append:
            if not pathlib.Path("md.edr").is_file():
                sys.stderr.write("GMX5X_RESTART_REFUSED missing output\\n"); sys.exit(1)
            try:
                json.loads(pathlib.Path("md.edr").read_text())
            except Exception:
                sys.stderr.write("GMX5X_RESTART_REFUSED truncated edr\\n"); sys.exit(1)
            pathlib.Path("md.edr").write_text(json.dumps({"frames": 9}))
            pathlib.Path("md.xtc").write_text(json.dumps({"frames": 21}))
            pathlib.Path("md.log").write_text("Restarting from checkpoint\\nFinished mdrun on rank 0\\n")
        else:
            pathlib.Path("md.part0002.edr").write_text(json.dumps({"frames": 6}))
            pathlib.Path("md.part0002.xtc").write_text(json.dumps({"frames": 15}))
            pathlib.Path("md.part0002.log").write_text("Restarting from checkpoint\\nFinished mdrun on rank 0\\n")
        sys.exit(0)
    # Initial run
    if nsteps == 200000:
        pathlib.Path("md_prev.cpt").write_text(json.dumps({"step": 50000}))
        time.sleep(0.15)
        pathlib.Path("md.cpt").write_text(json.dumps({"step": 100000 if got_sig["v"] else 200000}))
        pathlib.Path("md.edr").write_text(json.dumps({"frames": 9}))
        pathlib.Path("md.xtc").write_text(json.dumps({"frames": 21}))
        pathlib.Path("md.log").write_text("Finished mdrun on rank 0\\n")
        sys.exit(0)
    ef = 5 if nsteps == 100000 else 4
    xf = 11 if nsteps == 100000 else 7
    pathlib.Path("md.cpt").write_text(json.dumps({"step": nsteps}))
    pathlib.Path("md.edr").write_text(json.dumps({"frames": ef}))
    pathlib.Path("md.xtc").write_text(json.dumps({"frames": xf}))
    pathlib.Path("md.log").write_text("Finished mdrun on rank 0\\n")
    sys.exit(0)
""",
            )
            rep = run_g3_suite(p_bin=str(mock), s_bin=str(mock), tpr_100k=t1, tpr_200k=t2, wrong_tpr=tw, profile="B", out_dir=root / "g3", sigterm_delay_s=0.05, execute_on_approved_host=True)
            self.assertTrue(rep["ok"], rep["sequences"])

            # Dry run
            dr = run_g3_suite(p_bin=str(mock), s_bin=str(mock), tpr_100k=t1, tpr_200k=t2, wrong_tpr=tw, profile="A", out_dir=root / "dry", dry_run=True)
            self.assertEqual(dr["expected_cont_counts"]["edr_records"], 21)


class TestTuneAndPrep(_MockExecMixin, unittest.TestCase):
    def test_tune_tiebreak_3_to_6_and_p_pilot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpr = root / "b.tpr"; tpr.write_text("TPR")
            # Mock binary where auto_r1_t4 (10000) and max_gpu_r1_t4 (9900, within 1%) trigger 3->6 tiebreak!
            mock = _make_exec_script(
                root / "mock_tune.py",
                """
import os, pathlib, sys
args = sys.argv[1:]
nat = os.environ.get("GMX5X_NATIVE")
cg = os.environ.get("GMX_CUDA_GRAPH") == "1"
upd = args[args.index("-update")+1] if "-update" in args else "default"
ntomp = int(args[args.index("-ntomp")+1])
if nat:
    rate, wall = 50000.0, 20.0
    txt = f"GROMACS version: 2027-dev\\n1 GPU selected for this run.\\nGMX5X_NATIVE active mode=graph n=64 ci=4 cells=2 full=1 mask=atom geometry=1x1 nstlist=50 prune=10 outer=1.3 inner=1.2 rho=9 p_loss=0.1 q_all_zero=1 pad=64\\nGMX5X_NATIVE complete steps=100 epochs=5 graphs=1 replays=5 searches=2 prunes=10 samples=1 frames=1\\nTime: 100.0 {wall:.3f} 500.0\\nPerformance: {rate:.3f} 0.001\\nFinished mdrun on rank 0\\n"
elif ntomp == 4 and upd == "auto":
    rate, wall = 10000.0, 20.0
    txt = f"GROMACS version: 2026.4\\n1 GPU selected for this run.\\nTime: 80.0 {wall:.3f} 400.0\\nPerformance: {rate:.3f} 0.002\\nFinished mdrun on rank 0\\n"
elif ntomp == 4 and upd == "gpu" and not cg:
    rate, wall = 9900.0, 20.0
    txt = f"GROMACS version: 2026.4\\n1 GPU selected for this run.\\nTime: 80.0 {wall:.3f} 400.0\\nPerformance: {rate:.3f} 0.002\\nFinished mdrun on rank 0\\n"
else:
    rate, wall = 7000.0, 20.0
    txt = f"GROMACS version: 2026.4\\n1 GPU selected for this run.\\nTime: 80.0 {wall:.3f} 400.0\\nPerformance: {rate:.3f} 0.003\\nFinished mdrun on rank 0\\n"
pathlib.Path("md.log").write_text(txt)
""",
            )
            res = run_tune_and_pilot(
                host="R1", system="B", s_bin=str(mock), tpr=tpr, out_dir=root / "tune",
                screen_threads=(4,), allow_two_ranks=False, p_bin=str(mock), p_arms=("P10",),
                execute_on_approved_host=True,
            )
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["selection"]["S"]["label"], "auto_r1_t4")
            self.assertEqual(res["selection"]["S"]["n_confirm"], 6)  # tiebreak ran 3 -> 6!
            self.assertEqual(res["selection"]["Smax"]["label"], "max_gpu_graph_r1_t4")
            self.assertTrue(res["selection"]["Smax"]["distinct_from_S"])
            self.assertIn("P10", res["p_pilots"])

    def test_prepare_ab_starts_dry_run_and_wsl_guard(self) -> None:
        script = INPUTS_DIR / "prepare_ab_starts.sh"
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run(
                ["bash", str(script), "--system", "BOTH", "--gmx", "/bin/true", "--repo", str(REPO_ROOT), "--out", td, "--dry-run"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(len([ln for ln in p.stdout.splitlines() if ln.startswith("DRY-RUN ")]), 12)
            # Non-canonical seed must fail
            p_bad = subprocess.run(
                ["bash", str(script), "--system", "A", "--gmx", "/bin/true", "--repo", str(REPO_ROOT), "--out", td, "--seeds", "999999", "--dry-run"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)

    def test_audit_fixes_regression(self) -> None:
        self.assertEqual(RUNNER_R_CAP_BYTES, 25_000_000_000)
        # Live VAST_LEASE_PUB.json (if present & pending) must report authorized=False, offline_only=True
        live = check_authorization(requested_gpus=0, estimated_usd=0.0)
        if live.get("budget_status") != "APPROVED":
            self.assertFalse(live["authorized"])
            self.assertFalse(live["gpu_rental_authorized"])
            self.assertTrue(live["offline_only"])


if __name__ == "__main__":
    unittest.main()
