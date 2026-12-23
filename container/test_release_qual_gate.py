#!/usr/bin/env python3
"""Self-tests for container/release_qual_gate.py and container/gmx5x_hpc_run.sh SPME guard."""
import copy
import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import release_qual_gate as gate

SHA_A = "a" * 64
SHA_B = "b" * 64


def make_valid_manifest():
    return {
        "provenance": {
            "patch_sha256": SHA_A,
            "sif_sha256": SHA_A,
            "gmx_sha256": SHA_A,
            "libgromacs_sha256": SHA_A,
        },
        "compiler_audit": {
            "warnings": 0,
            "prod_spills_by_arch": {a: 0 for a in gate.REQUIRED_ARCHES},
            "fuzz0_clean": True,
            "o2_o5_pass": True,
            "ptx_fp_pass": True,
        },
        "lyra": {
            "sm_89": {
                "sif_sha256": SHA_A,
                "start_check": "PASS",
                "n31_guard_pairs_arch": "sm_89",
                "n31_guard_pairs_verified": True,
                "gates": {k: {"verdict": "PASS", "passed": v, "total": v} for k, v in gate.REQUIRED_LYRA_COUNTS.items()},
            },
            "sm_70": {
                "sif_sha256": SHA_A,
                "start_check": "PASS",
                "n31_guard_pairs_arch": "sm_70",
                "n31_guard_pairs_verified": True,
                "gates": {k: {"verdict": "PASS", "passed": v, "total": v} for k, v in gate.REQUIRED_LYRA_COUNTS.items()},
            },
            "shd_pme_step0_fp64": {"verdict": "PASS", "max_relF": 1.35e-6},
            "shd_replay": {
                "sm_89": {"verdict": "PASS", "cases_passed": 5, "max_ratio": 1.14},
                "sm_70": {"verdict": "PASS", "cases_passed": 3, "max_ratio": 1.09},
            },
        },
        "opus_g3": {
            "bulk_sm89": {
                "sif_sha256": SHA_A,
                "neutral_mdp_pressure_tol_bar": 0.5,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_BULK_ROWS},
            },
            "fluid_membranes_sm_70": {
                "sif_sha256": SHA_A,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_FLUID_MEMBRANE_ROWS},
            },
            "fluid_membranes_sm_89": {
                "sif_sha256": SHA_A,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_FLUID_MEMBRANE_ROWS},
            },
            "p1_sm89": {
                "sif_sha256": SHA_A,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_P1_BULK_ROWS},
            },
            "parity_sm89": {
                "sif_sha256": SHA_A,
                "rule_positive_stock_only": True,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_PARITY_ROWS},
            },
            "extra_31bit_sm89": {
                "sif_sha256": SHA_A,
                "rows": {r: {"verdict": "PASS"} for r in gate.REQUIRED_EXTRA_31BIT_ROWS},
            },
        },
        "spme_resume_guard": {
            "sif_sha256": SHA_A,
            "tests": {t: "PASS" for t in gate.REQUIRED_SPME_GUARD_TESTS},
        },
        "runtime_gates": {
            "sigterm_exit99_autoresume": "PASS",
            "check_rings_neutral_and_charged_pass": "PASS",
        },
    }


def test_release_gate_matrix():
    m = make_valid_manifest()
    ok, passed, errors = gate.check_manifest(m)
    assert ok and not errors and len(passed) >= 50, (ok, len(passed), errors)

    # Planted fault 1: missing sm_70 N31 guard dump (old V76 Item 3a gap)
    m1 = copy.deepcopy(m)
    m1["lyra"]["sm_70"]["n31_guard_pairs_verified"] = False
    ok, _, errs = gate.check_manifest(m1)
    assert not ok and any("sm_70" in e and "N31" in e for e in errs), errs

    # Planted fault 2: missing sm_89 fluid membranes G-3 (old V76 Item 3b gap)
    m2 = copy.deepcopy(m)
    del m2["opus_g3"]["fluid_membranes_sm_89"]
    ok, _, errs = gate.check_manifest(m2)
    assert not ok and any("fluid_membranes_sm_89" in e for e in errs), errs

    # Planted fault 3: neutral rigid ring 0E1 SURF1149 FAIL (old V76 Item 1 gap)
    m3 = copy.deepcopy(m)
    m3["opus_g3"]["bulk_sm89"]["rows"]["SURF1149_rf"]["verdict"] = "FAIL"
    ok, _, errs = gate.check_manifest(m3)
    assert not ok and any("SURF1149_rf" in e for e in errs), errs

    # Planted fault 4: missing SPME cross-binary resume refusal test (old V76 Item 2 gap)
    m4 = copy.deepcopy(m)
    m4["spme_resume_guard"]["tests"]["gpu_legacy_v73_spme_cpt_refused_before_step0"] = "FAIL"
    ok, _, errs = gate.check_manifest(m4)
    assert not ok and any("gpu_legacy_v73_spme_cpt_refused_before_step0" in e for e in errs), errs

    # Planted fault 5: stale SIF hash on one gate
    m5 = copy.deepcopy(m)
    m5["opus_g3"]["fluid_membranes_sm_70"]["sif_sha256"] = SHA_B
    ok, _, errs = gate.check_manifest(m5)
    assert not ok and any("sif_sha256 mismatch" in e for e in errs), errs

    # Planted fault 6: non-zero spill on sm_90
    m6 = copy.deepcopy(m)
    m6["compiler_audit"]["prod_spills_by_arch"]["sm_90"] = 4
    ok, _, errs = gate.check_manifest(m6)
    assert not ok and any("spills.sm_90" in e for e in errs), errs

    # Planted fault 7: Priority #1 row failure (SURF477_20fs CBTDIHS)
    m7 = copy.deepcopy(m)
    m7["opus_g3"]["p1_sm89"]["rows"]["SURF477_20fs"]["verdict"] = "FAIL"
    ok, _, errs = gate.check_manifest(m7)
    assert not ok and any("p1_sm89.SURF477_20fs" in e for e in errs), errs

    # Planted fault 8: PI positive-Stock-only rule flag missing or SURF927_10fs FAIL
    m8 = copy.deepcopy(m)
    m8["opus_g3"]["parity_sm89"]["rule_positive_stock_only"] = False
    m8["opus_g3"]["parity_sm89"]["rows"]["SURF927_10fs"]["verdict"] = "FAIL"
    ok, _, errs = gate.check_manifest(m8)
    assert not ok and any("rule_positive_stock_only" in e for e in errs) and any("SURF927_10fs" in e for e in errs), errs

    # Planted fault 9: >131k 31-bit PME row failure (SURF1033x2_10fs)
    m9 = copy.deepcopy(m)
    m9["opus_g3"]["extra_31bit_sm89"]["rows"]["SURF1033x2_10fs"]["verdict"] = "FAIL"
    ok, _, errs = gate.check_manifest(m9)
    assert not ok and any("extra_31bit_sm89.SURF1033x2_10fs" in e for e in errs), errs


def test_wrapper_exit84_spme_guard():
    """Verify gmx5x_hpc_run.sh fails closed (exit 84) on legacy/mismatched spme_max_radius."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    wrapper = repo_root / "container" / "gmx5x_hpc_run.sh"
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        fake_bin = root / "v76" / "bin"
        fake_lib = root / "v76" / "lib"
        fake_stubs = root / "stubs"
        wd = root / "wd"
        for d in (fake_bin, fake_lib, fake_stubs, wd):
            d.mkdir(parents=True)
        # Fake nvidia-smi and gmx binary
        nv = fake_stubs / "nvidia-smi"
        nv.write_text("#!/usr/bin/env bash\necho 'RTX Test, 550.00, 8.9, 16384 MiB'\n")
        nv.chmod(nv.stat().st_mode | stat.S_IEXEC)
        gmx = fake_bin / "gmx"
        gmx.write_text("#!/usr/bin/env bash\necho FAKE_GMX_RAN \"$@\"\nexit 0\n")
        gmx.chmod(gmx.stat().st_mode | stat.S_IEXEC)
        lib = fake_lib / "libgromacs.so.13.0.0"
        lib.write_bytes(b"fake-libgromacs-v76.1")
        lib_sha = gate.sha256_file(lib)[:12]

        env = os.environ.copy()
        env["GMX5X_ROOT"] = str(root)
        env["PATH"] = f"{fake_stubs}:{env['PATH']}"

        # Case A: legacy meta without spme_max_radius -> MUST exit 84 even with --allow-arch-mismatch
        (wd / "state.cpt").write_bytes(b"legacy-cpt")
        (wd / "state.cpt.meta").write_text(f"sm=sm_89\nlibgromacs={lib_sha}\n")
        res_a = subprocess.run(
            ["bash", str(wrapper), "mdrun", "--allow-arch-mismatch", "--cpt-file", "state.cpt", "-s", "prod.tpr"],
            cwd=wd, env=env, capture_output=True, text=True,
        )
        assert res_a.returncode == 84 and "SPME cutoff mismatch" in res_a.stderr, (res_a.returncode, res_a.stderr)

        # Case B: mismatched spme_max_radius=2.56 -> MUST exit 84
        (wd / "state.cpt.meta").write_text(f"sm=sm_89\nlibgromacs={lib_sha}\nspme_max_radius=2.56\n")
        res_b = subprocess.run(
            ["bash", str(wrapper), "mdrun", "--cpt-file", "state.cpt", "-s", "prod.tpr"],
            cwd=wd, env=env, capture_output=True, text=True,
        )
        assert res_b.returncode == 84 and "2.56" in res_b.stderr, (res_b.returncode, res_b.stderr)

        # Case C: matching spme_max_radius=3.4 + sm + lib -> MUST pass wrapper guard & invoke gmx
        (wd / "state.cpt.meta").write_text(f"sm=sm_89\nlibgromacs={lib_sha}\nspme_max_radius=3.4\n")
        res_c = subprocess.run(
            ["bash", str(wrapper), "mdrun", "--cpt-file", "state.cpt", "-s", "prod.tpr"],
            cwd=wd, env=env, capture_output=True, text=True,
        )
        assert res_c.returncode == 0 and "FAKE_GMX_RAN" in res_c.stdout, (res_c.returncode, res_c.stdout, res_c.stderr)


if __name__ == "__main__":
    test_release_gate_matrix()
    test_wrapper_exit84_spme_guard()
    print("ALL_RELEASE_GATE_AND_WRAPPER_TESTS_PASS")
