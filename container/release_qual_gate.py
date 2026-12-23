#!/usr/bin/env python3
"""Automated release qualification gate for Faster Dynamics V76.1+.

Hard-enforces every qualification gate required before a release may ship:
  1. Single-build cryptographic provenance (patch, .sif, gmx, libgromacs SHA-256)
  2. Zero compiler warnings and zero production register spills across sm_70..sm_90
  3. Dual-arch LYRA qualification on BOTH sm_89 and sm_70, INCLUDING N31 (4/4) on BOTH arches,
     SHD+PME/SPME step-0 bead-by-bead FP64 forces, and binary-.cpt SHD replay
  4. Dual-arch OPUS G-3 thermodynamic & drift qualification:
       - Neutral bulk (B_rf) AND neutral closed-triangle rigid rings (0E1 SURF1149) at standard 0.5 bar
       - Charged bulk (RF/PME/SPME) on sm_89
       - All 7 fluid-membrane rows on BOTH sm_70 AND sm_89
  5. Hard cross-binary SPME .cpt resume guard (unit tests + GPU integration tests + HPC wrapper exit-84)
  6. Preemption SIGTERM (exit 99) -> auto-resume proof & check_rings.py consistency check

Exit codes:
  0 = RELEASE_QUAL_GATE_PASS (all gates satisfied with consistent provenance)
  1 = RELEASE_QUAL_GATE_FAIL (one or more required gates missing, failed, or hash-mismatched)
  2 = Usage / unreadable manifest error
"""
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

REQUIRED_ARCHES = ("sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
REQUIRED_LYRA_COUNTS = {
    "W1B": 10,
    "W1C": 6,
    "W1D": 9,
    "W2A": 10,
    "W2B": 14,
    "SCHED": 38,
    "N31": 4,
}
REQUIRED_FLUID_MEMBRANE_ROWS = (
    "DOPE_rf",
    "DOPE_pme",
    "DOPE71k_rf",
    "DOPE71k_pme",
    "POPG_rf",
    "POPG_pme",
    "SC13",
)
REQUIRED_BULK_ROWS = (
    "B_rf",
    "SURF1149_rf",
    "SURF103_rf",
    "SURF103_pme",
    "SURF102_rf",
    "SURF102_pme",
    "SURF102_spme",
    "SURF674_rf",
    "SURF674_pme",
)
REQUIRED_P1_BULK_ROWS = (
    "SURF1033_10fs",
    "SURF1033_15fs",
    "SURF1472_10fs",
    "SURF1472_15fs",
    "SURF477_20fs",
    "SURF484_20fs",
    "SURF292_20fs",
    "SURF1491_20fs",
)
REQUIRED_PARITY_ROWS = (
    "SURF561_15fs",
    "SURF1021_10fs",
    "SURF303_10fs",
    "SURF927_10fs",
    "SURF269_15fs",
)
REQUIRED_EXTRA_31BIT_ROWS = (
    "SURF1033x2_10fs",
)
REQUIRED_SPME_GUARD_TESTS = (
    "unit_missing_spme_sidecar_refused",
    "unit_v73_cutoff_grid_mismatch_refused",
    "unit_tier_flip_refused",
    "unit_v76_match_pass",
    "unit_npt_box_growth_same_anchor_pass",
    "gpu_legacy_v73_spme_cpt_refused_before_step0",
    "gpu_tampered_spme_plan_refused_before_step0",
    "gpu_valid_same_binary_spme_cpi_resume_pass",
    "wrapper_exit84_spme_cutoff_mismatch_refused",
)


def is_sha256(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(data: Dict[str, Any], repo_root: pathlib.Path = None) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    passed: List[str] = []

    def req(cond: bool, ok_msg: str, err_msg: str) -> None:
        if cond:
            passed.append(ok_msg)
        else:
            errors.append(err_msg)

    # 1. Single-build cryptographic provenance
    prov = data.get("provenance", {})
    sif_sha = prov.get("sif_sha256")
    patch_sha = prov.get("patch_sha256")
    lib_sha = prov.get("libgromacs_sha256")
    gmx_sha = prov.get("gmx_sha256")
    req(is_sha256(patch_sha), f"provenance.patch_sha256={str(patch_sha)[:12]}", "provenance.patch_sha256 invalid or missing")
    req(is_sha256(sif_sha), f"provenance.sif_sha256={str(sif_sha)[:12]}", "provenance.sif_sha256 invalid or missing")
    req(is_sha256(gmx_sha), f"provenance.gmx_sha256={str(gmx_sha)[:12]}", "provenance.gmx_sha256 invalid or missing")
    req(is_sha256(lib_sha), f"provenance.libgromacs_sha256={str(lib_sha)[:12]}", "provenance.libgromacs_sha256 invalid or missing")

    if repo_root is not None and prov.get("patch_path"):
        pp = repo_root / prov["patch_path"]
        req(pp.is_file() and sha256_file(pp) == patch_sha,
            f"patch_file_sha256_match:{prov['patch_path']}",
            f"patch file missing or SHA mismatch: {prov['patch_path']}")

    # 2. Compiler & 0-spill audit across sm_70..90
    comp = data.get("compiler_audit", {})
    req(comp.get("warnings") == 0, "compiler.warnings=0", f"compiler.warnings must be 0 (got {comp.get('warnings')})")
    spills = comp.get("prod_spills_by_arch", {})
    for arch in REQUIRED_ARCHES:
        val = spills.get(arch)
        req(val == 0, f"spills.{arch}=0", f"spills.{arch} must be 0 (got {val})")
    req(comp.get("fuzz0_clean") is True, "compiler.fuzz0_clean=true", "compiler.fuzz0_clean must be true")
    req(comp.get("o2_o5_pass") is True, "compiler.o2_o5_pass=true", "compiler.o2_o5_pass must be true")
    req(comp.get("ptx_fp_pass") is True, "compiler.ptx_fp_pass=true", "compiler.ptx_fp_pass must be true")

    # 3. Dual-arch LYRA qualification (sm_89 + sm_70, INCLUDING N31 4/4 on BOTH)
    lyra = data.get("lyra", {})
    for arch in ("sm_89", "sm_70"):
        sec = lyra.get(arch, {})
        req(sec.get("sif_sha256") == sif_sha,
            f"lyra.{arch}.sif_sha_match",
            f"lyra.{arch}.sif_sha256 ({sec.get('sif_sha256')}) != release sif_sha256 ({sif_sha})")
        req(sec.get("start_check") == "PASS",
            f"lyra.{arch}.start_check=PASS",
            f"lyra.{arch}.start_check not PASS (got {sec.get('start_check')})")
        gates = sec.get("gates", {})
        for gname, need in REQUIRED_LYRA_COUNTS.items():
            g = gates.get(gname, {})
            ok = g.get("verdict") == "PASS" and g.get("passed") == need and g.get("total") == need
            req(ok,
                f"lyra.{arch}.{gname}={need}/{need}",
                f"lyra.{arch}.{gname} must be PASS {need}/{need} (got {g})")
        req(bool(sec.get("n31_guard_pairs_arch") == arch and sec.get("n31_guard_pairs_verified") is True),
            f"lyra.{arch}.n31_guard_pairs_verified=true",
            f"lyra.{arch} missing same-arch N31 guard pair dump verification (Item 3a)")

    # SHD+PME/SPME step-0 bead-by-bead FP64 force/potential/virial/pressure check
    # (excludes stock GROMACS host FP32 step-0 KE sum for N <= 131,072)
    s0 = lyra.get("shd_pme_step0_fp64", {})
    req(s0.get("verdict") == "PASS" and isinstance(s0.get("max_relF"), (int, float)) and s0["max_relF"] <= 1e-5,
        f"lyra.shd_pme_step0_fp64=PASS(relF={s0.get('max_relF')})",
        f"lyra.shd_pme_step0_fp64 must be PASS with max_relF <= 1e-5 (got {s0})")

    # Binary-.cpt SHD replay across sm_89 and sm_70
    replay = lyra.get("shd_replay", {})
    for arch in ("sm_89", "sm_70"):
        rsec = replay.get(arch, {})
        ok = (
            rsec.get("verdict") == "PASS"
            and isinstance(rsec.get("cases_passed"), int)
            and rsec["cases_passed"] >= 3
            and isinstance(rsec.get("max_ratio"), (int, float))
            and rsec["max_ratio"] <= 10.0
        )
        req(ok,
            f"lyra.shd_replay.{arch}=PASS({rsec.get('cases_passed')} cases, max_ratio={rsec.get('max_ratio')})",
            f"lyra.shd_replay.{arch} must be PASS with >=3 cases and max_ratio<=10.0 (got {rsec})")

    # 4. Dual-arch OPUS G-3 thermodynamic & drift qualification
    opus = data.get("opus_g3", {})
    # 4a. Bulk + Item 1 neutral rigid rings (SURF1149) + standard 0.5 bar B_rf on sm_89
    bulk = opus.get("bulk_sm89", {})
    req(bulk.get("sif_sha256") == sif_sha,
        "opus_g3.bulk_sm89.sif_sha_match",
        f"opus_g3.bulk_sm89.sif_sha256 mismatch ({bulk.get('sif_sha256')} != {sif_sha})")
    req(bulk.get("neutral_mdp_pressure_tol_bar") == 0.5,
        "opus_g3.bulk_sm89.neutral_mdp_pressure_tol_bar=0.5",
        f"Item 1 requires neutral bulk & SURF1149 passing at standard 0.5 bar (got {bulk.get('neutral_mdp_pressure_tol_bar')})")
    brows = bulk.get("rows", {})
    for row in REQUIRED_BULK_ROWS:
        r = brows.get(row, {})
        req(r.get("verdict") == "PASS",
            f"opus_g3.bulk_sm89.{row}=PASS",
            f"opus_g3.bulk_sm89.{row} must be PASS (got {r})")

    # 4b. Fluid membranes on BOTH sm_70 AND sm_89 (Item 3b)
    for arch in ("sm_70", "sm_89"):
        msec = opus.get(f"fluid_membranes_{arch}", {})
        req(msec.get("sif_sha256") == sif_sha,
            f"opus_g3.fluid_membranes_{arch}.sif_sha_match",
            f"opus_g3.fluid_membranes_{arch}.sif_sha256 mismatch ({msec.get('sif_sha256')} != {sif_sha})")
        mrows = msec.get("rows", {})
        for row in REQUIRED_FLUID_MEMBRANE_ROWS:
            r = mrows.get(row, {})
            req(r.get("verdict") == "PASS",
                f"opus_g3.fluid_membranes_{arch}.{row}=PASS",
                f"opus_g3.fluid_membranes_{arch}.{row} must be PASS (Item 3b; got {r})")

    # 4c. Priority #1 full n=2/n=3 coverage G-3 rows (standard 15 kJ/mol/ns/1k NVT limit)
    p1 = opus.get("p1_sm89", {})
    req(p1.get("sif_sha256") == sif_sha,
        "opus_g3.p1_sm89.sif_sha_match",
        f"opus_g3.p1_sm89.sif_sha256 mismatch ({p1.get('sif_sha256')} != {sif_sha})")
    p1rows = p1.get("rows", {})
    for row in REQUIRED_P1_BULK_ROWS:
        r = p1rows.get(row, {})
        req(r.get("verdict") == "PASS",
            f"opus_g3.p1_sm89.{row}=PASS",
            f"opus_g3.p1_sm89.{row} must be PASS (got {r})")

    # 4d. PI pre-registered positive-Stock-parity G-3 rows (proper dihedrals, last Stock NPT > 0 only, +15 margin)
    par = opus.get("parity_sm89", {})
    req(par.get("sif_sha256") == sif_sha,
        "opus_g3.parity_sm89.sif_sha_match",
        f"opus_g3.parity_sm89.sif_sha256 mismatch ({par.get('sif_sha256')} != {sif_sha})")
    req(par.get("rule_positive_stock_only") is True,
        "opus_g3.parity_sm89.rule_positive_stock_only=true",
        "opus_g3.parity_sm89.rule_positive_stock_only must be true (PI positive-Stock-only sign rule)")
    parrows = par.get("rows", {})
    for row in REQUIRED_PARITY_ROWS:
        r = parrows.get(row, {})
        req(r.get("verdict") == "PASS",
            f"opus_g3.parity_sm89.{row}=PASS",
            f"opus_g3.parity_sm89.{row} must be PASS (got {r})")

    # 4e. >131,072-bead 31-bit index PME G-3 row (180,476-bead SURF1033x2)
    ex31 = opus.get("extra_31bit_sm89", {})
    req(ex31.get("sif_sha256") == sif_sha,
        "opus_g3.extra_31bit_sm89.sif_sha_match",
        f"opus_g3.extra_31bit_sm89.sif_sha256 mismatch ({ex31.get('sif_sha256')} != {sif_sha})")
    exrows = ex31.get("rows", {})
    for row in REQUIRED_EXTRA_31BIT_ROWS:
        r = exrows.get(row, {})
        req(r.get("verdict") == "PASS",
            f"opus_g3.extra_31bit_sm89.{row}=PASS",
            f"opus_g3.extra_31bit_sm89.{row} must be PASS (got {r})")

    # 5. Hard cross-binary SPME .cpt resume guard (Item 2)
    spme = data.get("spme_resume_guard", {})
    req(spme.get("sif_sha256") == sif_sha,
        "spme_resume_guard.sif_sha_match",
        f"spme_resume_guard.sif_sha256 mismatch ({spme.get('sif_sha256')} != {sif_sha})")
    tests = spme.get("tests", {})
    for tname in REQUIRED_SPME_GUARD_TESTS:
        req(tests.get(tname) == "PASS",
            f"spme_resume_guard.{tname}=PASS",
            f"spme_resume_guard.{tname} must be PASS (Item 2; got {tests.get(tname)})")

    # 6. Preemption SIGTERM (exit 99) -> auto-resume & check_rings.py consistency
    ops = data.get("runtime_gates", {})
    req(ops.get("sigterm_exit99_autoresume") == "PASS",
        "runtime_gates.sigterm_exit99_autoresume=PASS",
        f"runtime_gates.sigterm_exit99_autoresume must be PASS (got {ops.get('sigterm_exit99_autoresume')})")
    req(ops.get("check_rings_neutral_and_charged_pass") == "PASS",
        "runtime_gates.check_rings_neutral_and_charged_pass=PASS",
        f"runtime_gates.check_rings_neutral_and_charged_pass must be PASS (got {ops.get('check_rings_neutral_and_charged_pass')})")

    return len(errors) == 0, passed, errors


def main(argv: List[str]) -> int:
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print("Usage: release_qual_gate.py <manifest.json> [--repo-root <path>]", file=sys.stderr)
        return 2
    manifest_path = pathlib.Path(argv[1])
    repo_root = None
    if len(argv) >= 4 and argv[2] == "--repo-root":
        repo_root = pathlib.Path(argv[3])
    try:
        data = json.loads(manifest_path.read_text())
    except Exception as exc:
        print(f"RELEASE_QUAL_GATE_ERROR: cannot read {manifest_path}: {exc}", file=sys.stderr)
        return 2

    ok, passed, errors = check_manifest(data, repo_root=repo_root)
    if ok:
        print(f"RELEASE_QUAL_GATE_PASS ({len(passed)} checks passed, 0 failed)")
        return 0
    print(f"RELEASE_QUAL_GATE_FAIL ({len(passed)} passed, {len(errors)} failed):", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
