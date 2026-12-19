#!/usr/bin/env python3
"""Unit tests (pass + intentional failure) for Track 3 (NOVA) offline fixture builders and MDPs."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent
REPO_ROOT = SRC_DIR.parent
INPUTS_DIR = REPO_ROOT / "validation" / "inputs"
for p in (str(SRC_DIR), str(INPUTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_cg_fixtures import (  # noqa: E402
    DMSO_MASS_DA,
    M_SPEC,
    MixedSpec,
    Y8_ITP_PATH,
    Y8_MASS_DA,
    Y_SPEC,
    build_mixed,
    build_pure_w,
    dmso_template_nm,
    min_intermolecular_distance_pbc,
    render_mdp,
    validate_y8_itp,
    y8_template_nm,
)
from build_wat_tip3p import (  # noqa: E402
    TIP3P_ANGLE_DEG,
    TIP3P_R_OH_NM,
    build_wat_start,
    tip3p_template_nm,
)
from fetch_external import ASSETS, ExternalAsset, download_asset, verify_asset  # noqa: E402
from g0_mutators import (  # noqa: E402
    build_balanced_charged_w_itp,
    build_seventeen_lj_types_itp,
    materialize_mdp_mutants,
    mutate_mdp_text,
    tilt_gro_box_text,
)
from nova_common import (  # noqa: E402
    AMU_TO_KG_M3,
    CANONICAL_SEEDS,
    PROFILE_INTERVALS,
    REF_WATER_DENSITY_KG_M3,
    WAT_SEEDS,
    derive_seed,
    hash_identifier,
    scan_text_for_privacy,
    verify_pinned_docs,
)


def _parse_mdp(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.split(";", 1)[0].strip()
        if not s or "=" not in s:
            continue
        k, v = s.split("=", 1)
        out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


class TestNovaInputsPass(unittest.TestCase):
    def test_pinned_docs_and_figure_kit_match(self) -> None:
        res = verify_pinned_docs()
        self.assertEqual(len(res["files"]), 5)
        self.assertTrue(res["figure_kit_inner_matrix_matches"])

    def test_seed_derivation_deterministic_and_unique(self) -> None:
        seen = set()
        for s in CANONICAL_SEEDS:
            for fid in ("A", "B", "W32768", "M", "Y"):
                for role in ("pack", "gen_vel_eq", "ld_prod"):
                    v1 = derive_seed(s, fid, role)
                    v2 = derive_seed(s, fid, role)
                    self.assertEqual(v1, v2)
                    self.assertGreaterEqual(v1, 1)
                    self.assertLessEqual(v1, 0x7FFFFFFF)
                    seen.add(v1)
        self.assertEqual(len(seen), len(CANONICAL_SEEDS) * 5 * 3)

    def test_y8_itp_and_templates(self) -> None:
        info = validate_y8_itp(Y8_ITP_PATH)
        self.assertEqual(info["natoms"], 8)
        self.assertEqual(info["nbonds"], 7)
        self.assertEqual(info["nangles"], 7)
        self.assertEqual(info["nrexcl"], 1)
        self.assertEqual(info["total_charge_e"], 0.0)
        self.assertEqual(info["total_mass_da"], Y8_MASS_DA)

        pts = y8_template_nm()
        for i, j in ((1, 2), (2, 3), (3, 4), (4, 5), (3, 6), (6, 7), (7, 8)):
            self.assertAlmostEqual(float(np.linalg.norm(pts[i - 1] - pts[j - 1])), 0.470, places=6)
        for i, j, k, deg in (
            (2, 3, 4, 120.0), (2, 3, 6, 120.0), (4, 3, 6, 120.0),
            (1, 2, 3, 160.0), (3, 4, 5, 160.0), (3, 6, 7, 160.0), (6, 7, 8, 160.0),
        ):
            v1 = pts[i - 1] - pts[j - 1]
            v2 = pts[k - 1] - pts[j - 1]
            ang = math.degrees(math.acos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1.0, 1.0)))
            self.assertAlmostEqual(ang, deg, places=5)

        dmso = dmso_template_nm()
        self.assertAlmostEqual(float(np.linalg.norm(dmso[1] - dmso[0])), 0.300, places=6)

        wat = tip3p_template_nm()
        self.assertAlmostEqual(float(np.linalg.norm(wat[1] - wat[0])), TIP3P_R_OH_NM, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(wat[2] - wat[0])), TIP3P_R_OH_NM, places=6)
        u1 = wat[1] - wat[0]
        u2 = wat[2] - wat[0]
        ang = math.degrees(math.acos(np.dot(u1, u2) / (np.linalg.norm(u1) * np.linalg.norm(u2))))
        self.assertAlmostEqual(ang, TIP3P_ANGLE_DEG, places=5)

    def test_pure_w_w8192_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m1 = build_pure_w(8192, CANONICAL_SEEDS[0], root / "run1")
            m2 = build_pure_w(8192, CANONICAL_SEEDS[0], root / "run2")
            m3 = build_pure_w(8192, CANONICAL_SEEDS[1], root / "run3")
            self.assertEqual(m1["gro_sha256"], m2["gro_sha256"])
            self.assertNotEqual(m1["gro_sha256"], m3["gro_sha256"])
            self.assertEqual(m1["natoms"], 8192)
            self.assertEqual(m1["total_mass_da"], 8192 * 72.0)
            self.assertEqual(m1["total_charge_e"], 0.0)
            expected_l = (AMU_TO_KG_M3 * 8192 * 72.0 / REF_WATER_DENSITY_KG_M3) ** (1.0 / 3.0)
            self.assertAlmostEqual(m1["box_l_nm"], expected_l, places=4)
            self.assertGreaterEqual(m1["verified_min_dist_nm"], 0.35)
            # Odd count (non-cube, like W32767)
            mo = build_pure_w(123, CANONICAL_SEEDS[0], root / "odd", fixture_id="W123")
            self.assertEqual(mo["natoms"], 123)
            self.assertEqual(len((root / "odd" / "init.gro").read_text().splitlines()), 126)

    def test_mixed_m_and_y_full_counts_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Determinism on fast small box
            small = MixedSpec("M_SM", "DMSO", "DMS", 16, 400, 2, 1.10, "System")
            s1 = build_mixed(small, CANONICAL_SEEDS[0], root / "s1")
            s2 = build_mixed(small, CANONICAL_SEEDS[0], root / "s2")
            self.assertEqual(s1["gro_sha256"], s2["gro_sha256"])

            # Full production M (32,768 beads) and Y (49,152 beads) — 1 seed each (~3.7 MB temp)
            mm = build_mixed(M_SPEC, CANONICAL_SEEDS[0], root / "M")
            self.assertEqual(mm["natoms"], 32768)
            self.assertAlmostEqual(mm["total_mass_da"], 1024 * DMSO_MASS_DA + 30720 * 72.0, places=4)
            self.assertEqual(mm["total_charge_e"], 0.0)
            self.assertEqual(mm["xtc_group"], "System")
            self.assertGreaterEqual(mm["verified_min_intermol_dist_nm"], 0.338)
            self.assertAlmostEqual(mm["box_l_nm"] / mm["box_l_ref_nm"], 1.10, places=4)

            my = build_mixed(Y_SPEC, CANONICAL_SEEDS[0], root / "Y")
            self.assertEqual(my["natoms"], 49152)
            self.assertAlmostEqual(my["total_mass_da"], 256 * Y8_MASS_DA + 47104 * 72.0, places=4)
            self.assertEqual(my["total_charge_e"], 0.0)
            self.assertEqual(my["xtc_group"], "Y8")
            self.assertGreaterEqual(my["verified_min_intermol_dist_nm"], 0.338)
            self.assertTrue((root / "Y" / "ff" / "Y8.itp").is_file())
            self.assertIn("[ Y8 ]", (root / "Y" / "index.ndx").read_text())

    def test_wat_tip3p_full_10k_and_mdps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w1 = build_wat_start(WAT_SEEDS[0], root / "w1", n_mol=10000)
            self.assertEqual(w1["natoms"], 30000)
            self.assertEqual(w1["dof_nominal"], 60000)
            self.assertEqual(w1["total_charge_e"], 0.0)
            self.assertGreaterEqual(w1["verified_min_ow_ow_nm"], 0.27)
            for name in ("em.mdp", "heat.mdp", "npt.mdp", "nve_2fs.mdp", "nve_1fs.mdp"):
                txt = (root / "w1" / "mdp" / name).read_text()
                self.assertFalse(re.findall(r"__[A-Z0-9_]+__", txt), f"Leftover token in {name}")
            # Determinism on small subset
            a = build_wat_start(WAT_SEEDS[1], root / "a", n_mol=64)
            b = build_wat_start(WAT_SEEDS[1], root / "b", n_mol=64)
            self.assertEqual(a["gro_sha256"], b["gro_sha256"])

    def test_production_mdp_profiles_and_wat_nve(self) -> None:
        mdp_dir = INPUTS_DIR / "mdp"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for prof, extra in (("A", {}), ("B", {"XTC_GRP": "NONWATER"})):
                dst = root / f"prod_{prof}.mdp"
                render_mdp(mdp_dir / f"cg_prod_{prof}.mdp", dst, {"NSTEPS": 5000000, "LD_SEED": 12345, **extra})
                kv = _parse_mdp(dst.read_text())
                for k in ("nstlist", "nsttcouple", "nstpcouple", "nstcomm", "nstcalcenergy", "nstenergy", "nstlog", "nstxout_compressed"):
                    mdp_k = k.replace("_", "-")
                    self.assertEqual(int(kv[mdp_k]), PROFILE_INTERVALS[prof][k], f"{prof} mismatch on {mdp_k}")
                self.assertEqual(float(kv["dt"]), 0.020)
                self.assertEqual(float(kv["rvdw"]), 1.1)
                self.assertEqual(float(kv["rcoulomb"]), 1.1)
                self.assertEqual(kv["coulombtype"].lower(), "reaction-field")
                self.assertEqual(float(kv["verlet-buffer-tolerance"]), 0.005)
                self.assertEqual(float(kv["verlet-buffer-pressure-tolerance"]), 0.5)
                self.assertEqual(kv["dispcorr"].lower(), "no")
                self.assertEqual(int(kv["nstxout"]), 0)
            for fname, exp_dt in (("wat_nve_10ns_2fs.mdp", 0.002), ("wat_nve_1ns_1fs.mdp", 0.001)):
                kv = _parse_mdp((mdp_dir / fname).read_text())
                self.assertEqual(kv["tcoupl"].lower(), "no")
                self.assertEqual(kv["pcoupl"].lower(), "no")
                self.assertEqual(kv["comm-mode"].lower(), "none")
                self.assertAlmostEqual(float(kv["dt"]) * int(kv["nstenergy"]), 0.2, places=9)
                self.assertAlmostEqual(float(kv["dt"]), exp_dt, places=9)

    def test_fetch_external_dry_run_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            proc = subprocess.run(
                [sys.executable, "-B", str(INPUTS_DIR / "fetch_external.py"), "--dest", str(root), "--dry-run"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("DRY-RUN gromacs-2026.4", proc.stdout)

            payload = b"hello-gromacs-mock"
            (root / "mock.bin").write_bytes(payload)
            good = ExternalAsset("m", "mock.bin", "https://example.invalid/m", hashlib.md5(payload).hexdigest(), len(payload), 0.0, ("X",), "", "")
            self.assertTrue(verify_asset(good, root)["ok"])
            bad = ExternalAsset("m", "mock.bin", "https://example.invalid/m", "0" * 32, len(payload), 0.0, ("X",), "", "")
            res = verify_asset(bad, root)
            self.assertFalse(res["ok"])
            self.assertIn("md5_mismatch", res["reason"])

    def test_g0_mutators_and_privacy_scanner(self) -> None:
        base_mdp = INPUTS_DIR / "mdp" / "cg_prod_B.mdp"
        with tempfile.TemporaryDirectory() as td:
            recs = materialize_mdp_mutants(base_mdp, "B", Path(td))
            self.assertGreaterEqual(len(recs), 15)
            pme = mutate_mdp_text(base_mdp.read_text(), {"coulombtype": "PME"}, "pme")
            self.assertEqual(_parse_mdp(pme)["coulombtype"], "PME")
        gro = "title\n1\n    1W        W    1   1.000   1.000   1.000\n   5.00000   5.00000   5.00000\n"
        tilted = tilt_gro_box_text(gro, 0.5)
        self.assertEqual(len(tilted.splitlines()[-1].split()), 9)
        self.assertIn("G0_QPAIR", build_balanced_charged_w_itp(0.1))
        self.assertIn("G0_LJ17", build_seventeen_lj_types_itp())

        # Privacy scanner catches synthetic leaks and passes hashed values
        fake_uuid = "GPU-12345678-90ab-cdef-1234-567890abcdef"
        hashed = hash_identifier(fake_uuid, "gpu-uuid")
        self.assertEqual(len(hashed), 64)
        self.assertEqual(scan_text_for_privacy(f"gpu_uuid_hash={hashed}"), [])
        leaks = scan_text_for_privacy(f"{fake_uuid} 0000:01:00.0 203.0.113.42 ssh4.vast.ai vast_reuse_999 orig_source_sysdir")
        rules = {h["rule"] for h in leaks}
        self.assertTrue({"gpu_uuid", "pci_bus_id", "ipv4", "vast_ssh_host", "vast_reuse_tag", "sp2_receipt_leak"}.issubset(rules))


class TestNovaInputsIntentionalFailures(unittest.TestCase):
    def test_reject_noncanonical_and_invalid_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(ValueError):
                build_pure_w(64, 999999, root / "bad_w")
            with self.assertRaises(ValueError):
                build_mixed(MixedSpec("M", "DMSO", "DMS", 2, 10, 2, 1.1, "System"), 42, root / "bad_m")
            with self.assertRaises(ValueError):
                build_wat_start(CANONICAL_SEEDS[5], root / "bad_wat", n_mol=8)  # only first 3 seeds valid for WAT
        for bad in (0, -1, True):
            with self.assertRaises(ValueError):
                derive_seed(bad, "W8192", "pack")  # type: ignore[arg-type]

    def test_reject_corrupted_y8_itp(self) -> None:
        orig = Y8_ITP_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Charge leak
            p_q = root / "q.itp"
            p_q.write_text(orig.replace("   1  P1        1  Y8       P01      1   0.000", "   1  P1        1  Y8       P01      1   0.100"))
            with self.assertRaisesRegex(ValueError, "charge"):
                validate_y8_itp(p_q)
            # 2. Wrong angle count (drop last line)
            p_a = root / "a.itp"
            p_a.write_text("\n".join(orig.splitlines()[:-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "angles"):
                validate_y8_itp(p_a)
            # 3. Forbidden constraints section
            p_c = root / "c.itp"
            p_c.write_text(orig + "\n[ constraints ]\n1 2 1 0.47\n")
            with self.assertRaisesRegex(ValueError, "forbidden"):
                validate_y8_itp(p_c)
            # 4. Wrong mass
            p_m = root / "m.itp"
            p_m.write_text(orig.replace("  72.000", "  54.000", 1))
            with self.assertRaisesRegex(ValueError, "mass"):
                validate_y8_itp(p_m)

    def test_detect_pbc_overlap(self) -> None:
        coords = np.array([[0.01, 2.0, 2.0], [9.99, 2.0, 2.0]], dtype=np.float64)
        mol_ids = np.array([1, 2], dtype=np.int64)
        d = min_intermolecular_distance_pbc(coords, mol_ids, box_l=10.0, cutoff_nm=0.5)
        self.assertAlmostEqual(d, 0.02, places=6)

    def test_reject_unreplaced_mdp_token_and_bad_mutators(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                render_mdp(INPUTS_DIR / "mdp" / "cg_prod_A.mdp", Path(td) / "x.mdp", {"NSTEPS": 100})
        with self.assertRaises(ValueError):
            build_balanced_charged_w_itp(0.0)
        with self.assertRaises(ValueError):
            build_seventeen_lj_types_itp(("P1",) * 17)
        with self.assertRaises(ValueError):
            build_seventeen_lj_types_itp(("P1", "P2"))

    def test_fetch_external_refuses_repo_tree_download(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "repository tree"):
            download_asset(ASSETS["gromacs-2026.4"], REPO_ROOT / ".work" / "pub" / "nope")


if __name__ == "__main__":
    unittest.main()
