#!/usr/bin/env python3
"""Build validation/plan/{freeze_manifest.json,input_inventory.json} (read-only audit).

Verifies:
  - All 5 immutable files in docs/validation/ + figure-kit/benchmark-matrix.json
  - Patch digests (V71.3 RF, C03 sparse Ewald, V70 RF) and section-25 header state
  - Local benchmarks/ SHA256SUMS.txt (40/40 OK), GRO atom counts/velocities, NDX groups
  - Read-only R: archive manifests/members.tsv (zero extraction, zero writes to R:,
    no slow `du -sb`)

Never prints or writes raw IPs, GPU UUIDs, PCI IDs, Vast instance IDs, or credentials.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    BENCH_DIR,
    C03_HEADER_SHA256,
    CUPOTENTIAL_COMMIT,
    GMX_REGTEST_MD5,
    GMX_TARBALL_MD5,
    JCP_TARBALL_MD5,
    MARTINI_CORE_ITP_SHA256,
    MARTINI_SOLVENTS_ITP_SHA256,
    PATCH_BASE_COMMIT,
    PINNED_PATCHES_SHA256,
    PLAN_DIR,
    PROTOCOL_REPO_COMMIT,
    SPEC_COMMIT,
    STABLE_RELEASE,
    STABLE_TAG_COMMIT,
    V713_HEADER_SHA256,
    build_seed_table,
    load_matrix,
    scan_text_for_privacy,
    sha256_bytes,
    sha256_file,
    verify_pinned_docs,
    write_json,
)

R_ROOT = Path("/mnt/r/gmx5x-lab")
R_ARCHIVES_TO_INDEX = (
    "final_20261217",
    "sysC_20261217",
    "p2_rf_20261218",
    "p2_rf_v713_20261218",
    "s3_rf_a_20261218",
    "inputs_sp2_bench20_20261218",
    "val_rf_20261218",
)

BENCH_MAP = {
    "A": ("sc_membrane_1x1_cg", "prod_unrestr.gro", "mdp/05_prod_unrestr.mdp"),
    "B": ("sp2_surf1268_rf", "prod.gro", "prod.mdp"),
    "C": ("sp2_surf762_pme", "prod.gro", "prod.mdp"),
}

SEAM_PINNED_SHA256 = {
    "w32768_cpt_4100": "355f22a628df03b50d26d963c94be19babcc57a56f0526024eb0e2626e6792ef",
    "w32768_tpr": "7f87ae204cd96ad710ae1d95c901d492d116119f6b512d16fa931d4c02b64a5e",
    "w32768_mdp": "cd9a4395a3f0c615b18730b4736b9d59f82ed6b39b5a837c8a11d10e28488bda",
    "v713_lib_sm89": "92daff961bef624d7f1d8e033881133dc6d53ab5f7e15a4a19064f5ea9d6abd5",
}


def _run_ro(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, cwd=str(REPO_ROOT), stderr=subprocess.STDOUT, timeout=15)
        return out.decode("utf-8", errors="replace").strip()
    except Exception:
        return None


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _parse_ndx_groups(path: Path) -> dict[str, int]:
    groups: dict[str, int] = {}
    cur: str | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip()
            groups[cur] = 0
        elif cur is not None:
            groups[cur] += len(line.split())
    return groups


def _parse_gro_summary(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"Malformed GRO file: {path}")
    natoms = int(lines[1].strip())
    first_atom = lines[2]
    has_vel = len(first_atom) >= 68
    box_vals = [float(x) for x in lines[2 + natoms].split()]
    return {
        "file": str(path.relative_to(REPO_ROOT)),
        "natoms": natoms,
        "has_velocities": has_vel,
        "box_nm": box_vals,
        "orthorhombic": len(box_vals) == 3,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def inspect_patches_and_headers() -> dict[str, Any]:
    patches: dict[str, Any] = {}
    for key, (rel, expected) in PINNED_PATCHES_SHA256.items():
        p = REPO_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing patch: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError(f"Patch digest mismatch for {rel}: {actual} != {expected}")
        patches[key] = {
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": actual,
            "matches_pinned": True,
        }
    hdr_path = REPO_ROOT / "src" / "neon_coupling_kernels.cuh"
    wt_sha = sha256_file(hdr_path) if hdr_path.is_file() else None
    try:
        head_bytes = subprocess.check_output(
            ["git", "show", "HEAD:src/neon_coupling_kernels.cuh"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        head_sha = sha256_bytes(head_bytes)
    except Exception:
        head_sha = None
    return {
        "patches": patches,
        "section25_header_discrepancy": {
            "file": "src/neon_coupling_kernels.cuh",
            "expected_v713_sha256": V713_HEADER_SHA256,
            "expected_c03_sha256": C03_HEADER_SHA256,
            "head_sha256": head_sha,
            "working_tree_sha256": wt_sha,
            "head_matches_c03": head_sha == C03_HEADER_SHA256,
            "working_tree_matches_v713": wt_sha == V713_HEADER_SHA256,
            "authoritative_source_for_builds": "patches/*.patch (NOT standalone headers in src/)",
            "owner_of_fix": "NEON (0.0) in src/tests/test_neon_v72d.py (unmodified by NOVA)",
        },
    }


def inspect_local_benchmarks() -> dict[str, Any]:
    out: dict[str, Any] = {"systems": {}, "total_checked": 0, "total_ok": 0}
    for sys_id, (dirname, gro_name, mdp_rel) in BENCH_MAP.items():
        bdir = BENCH_DIR / dirname
        sums_path = bdir / "SHA256SUMS.txt"
        entries: list[dict[str, Any]] = []
        ok_count = 0
        for raw in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            expected_sha, rel = line.split(None, 1)
            rel_clean = rel.lstrip("*").strip()
            if rel_clean.startswith("./"):
                rel_clean = rel_clean[2:]
            fpath = bdir / rel_clean
            exists = fpath.is_file()
            actual_sha = sha256_file(fpath) if exists else None
            ok = exists and actual_sha == expected_sha
            if ok:
                ok_count += 1
            entries.append({
                "path": f"benchmarks/{dirname}/{rel_clean}",
                "bytes": fpath.stat().st_size if exists else None,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "ok": ok,
            })
        out["total_checked"] += len(entries)
        out["total_ok"] += ok_count
        out["systems"][sys_id] = {
            "directory": f"benchmarks/{dirname}",
            "sha256sums_file_sha256": sha256_file(sums_path),
            "checked": len(entries),
            "ok": ok_count,
            "all_ok": ok_count == len(entries),
            "gro": _parse_gro_summary(bdir / gro_name),
            "mdp_path": f"benchmarks/{dirname}/{mdp_rel}",
            "mdp_sha256": sha256_file(bdir / mdp_rel),
            "ndx_groups": _parse_ndx_groups(bdir / "index.ndx"),
            "files": entries,
        }
    out["all_ok"] = out["total_ok"] == out["total_checked"] and out["total_checked"] == 40
    out["martini_core_itp_identical_across_ABC"] = (
        sha256_file(BENCH_DIR / "sc_membrane_1x1_cg/ff/martini_v3.0.0.itp")
        == sha256_file(BENCH_DIR / "sp2_surf1268_rf/ff/martini_v3.0.0.itp")
        == sha256_file(BENCH_DIR / "sp2_surf762_pme/ff/martini_v3.0.0.itp")
        == MARTINI_CORE_ITP_SHA256
    )
    out["martini_solvents_v1_identical_across_BC"] = (
        sha256_file(BENCH_DIR / "sp2_surf1268_rf/ff/martini_v3.0.0_solvents_v1.itp")
        == sha256_file(BENCH_DIR / "sp2_surf762_pme/ff/martini_v3.0.0_solvents_v1.itp")
        == MARTINI_SOLVENTS_ITP_SHA256
    )
    return out


def inspect_r_archives(matrix: dict[str, Any]) -> dict[str, Any]:
    """Read-only inspection of SHA256SUMS.txt, manifest.tsv, and members.tsv on R:."""
    if not R_ROOT.is_dir():
        return {"mounted": False, "directories": {}, "reusable_hits": {}}
    needles: dict[str, str] = {
        "historical_tpr_A_v2026.4": matrix["fixtures"]["A"]["historical_tpr_sha256"],
        "historical_tpr_B_v2026.4": matrix["fixtures"]["B"]["historical_tpr_sha256"],
        "historical_tpr_C_v2026.4": matrix["fixtures"]["C"]["historical_tpr_sha256"],
        "v71.3_patch": PINNED_PATCHES_SHA256["v71.3"][1],
        "c03_patch": PINNED_PATCHES_SHA256["c03"][1],
        **SEAM_PINNED_SHA256,
    }
    dirs_info: dict[str, Any] = {}
    hits: dict[str, list[dict[str, Any]]] = {k: [] for k in needles}
    prebuilt_gmx_hits: list[dict[str, Any]] = []
    for name in R_ARCHIVES_TO_INDEX:
        d = R_ROOT / name
        if not d.is_dir():
            continue
        info: dict[str, Any] = {
            "exists": True,
            "has_sha256sums": (d / "SHA256SUMS.txt").is_file(),
            "has_manifest_tsv": (d / "manifest.tsv").is_file(),
            "has_members_tsv": (d / "members.tsv").is_file(),
        }
        if (d / "SHA256SUMS.txt").is_file():
            info["sha256sums_lines"] = len(
                [ln for ln in (d / "SHA256SUMS.txt").read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            )
            info["sha256sums_sha256"] = sha256_file(d / "SHA256SUMS.txt")
        if (d / "manifest.tsv").is_file():
            mlines = (d / "manifest.tsv").read_text(encoding="utf-8", errors="replace").splitlines()
            total_b = 0
            count = 0
            for ln in mlines[1:]:
                parts = ln.split("\t")
                if len(parts) >= 2 and parts[1].isdigit():
                    total_b += int(parts[1])
                    count += 1
            info["manifest_entries"] = count
            info["manifest_total_bytes"] = total_b
            info["manifest_total_gb"] = round(total_b / 1e9, 3)
        if (d / "members.tsv").is_file():
            member_lines = (d / "members.tsv").read_text(encoding="utf-8", errors="replace").splitlines()
            info["members_rows"] = max(0, len(member_lines) - 1)
            for ln in member_lines:
                parts = ln.split("\t")
                if len(parts) < 5:
                    continue
                archive, sz, digest, kind, mpath = parts[0], parts[1], parts[2], parts[3], parts[4]
                for label, needle in needles.items():
                    if digest == needle:
                        hits[label].append({
                            "r_dir": name,
                            "archive": archive,
                            "member": mpath,
                            "bytes": int(sz) if sz.isdigit() else None,
                            "sha256": digest,
                            "kind": kind,
                        })
                if mpath.endswith("/bin/gmx") or mpath.endswith("libgromacs.so.11.0.0") or mpath.endswith("libgromacs.so.13.0.0"):
                    prebuilt_gmx_hits.append({
                        "r_dir": name,
                        "archive": archive,
                        "member": mpath,
                        "bytes": int(sz) if sz.isdigit() else None,
                        "sha256": digest,
                        "note": "Archived SM89 reference binary only; rebuild S/T/P/CPU-double fresh per host per section 09.",
                    })
        dirs_info[name] = info
    return {
        "mounted": True,
        "directories": dirs_info,
        "reusable_hits": hits,
        "archived_binaries_reference_only": prebuilt_gmx_hits,
        "missing_from_indexed_manifests": {
            "historical_tpr_C_v2026.4": (
                "Not present in indexed members.tsv (sysC_20261217 lacks members.tsv); "
                "rebuild cleanly on R3 from verified local benchmarks/sp2_surf762_pme using 2026.4 grompp."
            ),
            "gromacs_2026.4_source_tarball": (
                "Not stored as standalone indexed tarball in p2_rf_* (final_20261217/07_upstream_*.tar.zst is unindexed); "
                "fetch official gromacs-2026.4.tar.gz + shallow git clone 05a553da8a on remote build host."
            ),
        },
        "track3_reservation": {
            "path": "/mnt/r/gmx5x-lab/pub_val_20261218/",
            "cap_gb": 25,
            "created": (R_ROOT / "pub_val_20261218").exists(),
        },
    }


def build_fixture_registry(matrix: dict[str, Any], bench: dict[str, Any]) -> list[dict[str, Any]]:
    registry: list[dict[str, Any]] = []
    for fid, meta in matrix["fixtures"].items():
        scope = meta.get("scope", "")
        if fid in ("A", "B", "C"):
            status = "ORIGINAL_VERIFIED_LOCAL"
            owner = "NOVA (staged from verified local benchmarks/)"
            notes = (
                f"SHA256SUMS {bench['systems'][fid]['ok']}/{bench['systems'][fid]['checked']} OK, "
                f"N={bench['systems'][fid]['gro']['natoms']}, velocities={bench['systems'][fid]['gro']['has_velocities']}."
            )
            if fid in ("A", "B"):
                notes += " Preprocess shared TPR with GROMACS 2026.4; prospective 6-start G4 cohort uses velocity randomization + 20 ns stock relaxation (common-basin)."
            else:
                notes += " Historical C03 replay on R3 SM89 only; never stack patches or qualify C03."
        elif fid.startswith("W") and fid[1:].isdigit():
            status = "GENERATED_OFFLINE_RECIPE"
            owner = "NOVA (validation/inputs/build_cg_fixtures.py)"
            if fid == "W32768":
                notes = "Independent bulk-water box (6 canonical seeds). Strictly distinct from historical seam-4100 G1 replay fixture."
            elif fid == "W2097152":
                notes = "2x2x2 replication of equilibrated cubic W262144 parent, then velocity re-randomization and stock re-equilibration."
            elif int(fid[1:]) > 131072:
                notes = "Exceeds V71.3 kMaxListAtoms=131072; stock timing + G0 forced-native refusal only."
            else:
                notes = "Jittered cubic lattice at 997 kg/m^3; stock equilibration per section 06."
        elif fid in ("M", "Y"):
            status = "GENERATED_OFFLINE_RECIPE"
            owner = "NOVA (validation/inputs/build_cg_fixtures.py)"
            notes = "Holdout transfer system (6 canonical seeds, 1.10x initial box). NEVER use for tuning V71.3; zero prior exposure."
        elif fid == "WAT":
            status = "GENERATED_OFFLINE_RECIPE"
            owner = "NOVA (validation/inputs/build_wat_tip3p.py)"
            notes = "10,000 rigid TIP3P (30,000 atoms, amber99sb-ildn.ff), 3 independent starts. Stock control + G0 refusal only."
        elif fid in ("RN", "GLU", "ST", "MEM", "RIB", "PEP"):
            status = "EXTERNAL_FETCH_REQUIRED"
            owner = "NOVA (validation/inputs/fetch_external.py — remote host only)"
            notes = "Fetch on remote GPU host only (never download large archives locally). Inspect supplied TPR with gmx dump."
        elif fid.startswith("NV-"):
            status = "CONTEXT_ONLY"
            owner = "Read-only external reference (NVIDIA blog / figure-kit)"
            notes = "Do not run OpenMM/cuPotential; plotted strictly as separate external reference panel."
        else:
            status = "UNCLASSIFIED"
            owner = "NOVA"
            notes = ""
        registry.append({
            "fixture_id": fid,
            "name": meta.get("name"),
            "scope": scope,
            "status": status,
            "expected_particles": meta.get("expected_particles"),
            "approx_particles": meta.get("approx_particles"),
            "dt_fs": meta.get("dt_fs"),
            "profile": meta.get("profile"),
            "xtc_group": meta.get("xtc"),
            "historical_tpr_sha256": meta.get("historical_tpr_sha256"),
            "owner": owner,
            "notes": notes,
        })
    return registry


def build_manifests(write_outputs: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    docs_check = verify_pinned_docs()
    matrix = load_matrix()
    patch_check = inspect_patches_and_headers()
    bench = inspect_local_benchmarks()
    r_info = inspect_r_archives(matrix)
    head_commit = _run_ro(["git", "rev-parse", "HEAD"])
    gmx_mpi_ver = _run_ro(["bash", "-lc", "gmx_mpi --version 2>&1 | head -n 1"])

    schedule = matrix["schedule"]
    freeze_manifest: dict[str, Any] = {
        "schema": "nova.freeze.1",
        "frozen_utc": now_utc,
        "campaign": "Track 3 — Faster Dynamics Prospective Validation & Publication Campaign",
        "protocol_version": "1.0",
        "matrix_schema": matrix["schema"],
        "git_commits": {
            "head": head_commit,
            "spec_commit_expected": SPEC_COMMIT,
            "head_matches_spec_commit": head_commit == SPEC_COMMIT,
            "protocol_repo_commit": PROTOCOL_REPO_COMMIT,
            "patch_base_diagnostic_only": PATCH_BASE_COMMIT,
            "cupotential_reference_commit": CUPOTENTIAL_COMMIT,
        },
        "immutable_docs": docs_check,
        "matrix_summary": {
            "scheduled_units": len(schedule),
            "hosts_count": len(matrix["hosts"]),
            "fixtures_count": len(matrix["fixtures"]),
            "by_day_totals": matrix["by_day_totals"],
            "counts_by_track": dict(sorted(Counter(r["track"] for r in schedule).items())),
            "counts_by_host": dict(sorted(Counter(r["host"] for r in schedule).items())),
            "counts_by_day": dict(sorted((str(k), v) for k, v in Counter(r["by_day"] for r in schedule).items())),
            "global_seed": matrix["global_seed"],
            "seeds": matrix["seeds"],
        },
        "gromacs_release_lock": {
            "checked_utc": "2026-12-19T04:33:00Z",
            "checked_url": "https://manual.gromacs.org/current/download.html",
            "latest_stable": STABLE_RELEASE,
            "unchanged_from_spec": True,
            "tag_commit": STABLE_TAG_COMMIT,
            "source_tarball_url": "https://ftp.gromacs.org/gromacs/gromacs-2026.4.tar.gz",
            "source_tarball_bytes": 45967942,
            "source_tarball_md5": GMX_TARBALL_MD5,
            "regressiontests_url": "https://ftp.gromacs.org/regressiontests/regressiontests-2026.4.tar.gz",
            "regressiontests_bytes": 16580781,
            "regressiontests_md5": GMX_REGTEST_MD5,
            "betas_excluded": "2027-beta and all dev/RC tags excluded",
            "remote_verification_required": "git -C $GMX rev-parse 'v2026.4^{commit}' must equal 6c69f720aa7378fddfee67f99d51aff21ccfb0a2",
        },
        "external_checksums": {
            "jcp_zenodo_3893789": {
                "filename": "GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP.tar.gz",
                "bytes": 102089289,
                "md5": JCP_TARBALL_MD5,
            },
        },
        "patches_and_headers": patch_check,
        "local_toolchain": {
            "python": platform.python_version(),
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "matplotlib": _pkg_version("matplotlib"),
            "pandas": _pkg_version("pandas"),
            "pymupdf": _pkg_version("PyMuPDF"),
            "pillow": _pkg_version("pillow"),
            "pyflakes": _pkg_version("pyflakes"),
            "local_gmx_mpi_banner": gmx_mpi_ver,
            "local_gmx_mpi_warning": "Legacy 2021.7-plumed build; MUST NOT be used to generate final 2026.4 TPRs.",
        },
        "seed_table": build_seed_table(),
        "authorization_state": {
            "phase": "PUB-P0 (offline prep only)",
            "budget_usd_authorized": 0.0,
            "max_active_gpus_authorized": 0,
            "blockers": ["PUB-B1 (PI budget/top-up)", "PUB-B2 (V72D-slim off-repo re-entry)"],
            "v72d_included_in_matrix": False,
        },
        "amendments": [],
    }

    input_inventory: dict[str, Any] = {
        "schema": "nova.inventory.1",
        "generated_utc": now_utc,
        "section02_first_blocker_status": (
            "CLEARED LOCALLY: benchmarks/ verified 40/40 OK including velocities, index.ndx, "
            "SURF1268/SURF762 ITPs/GROs, martini_v3.0.0.itp, and martini_v3.0.0_solvents_v1.itp. "
            "(Note: *.gro, index.ndx, and martini_v3.0.0.itp are gitignored for public repo clones.)"
            if bench["all_ok"]
            else "BLOCKED: local benchmark checksum verification failed"
        ),
        "local_benchmarks": bench,
        "r_archive_index": r_info,
        "special_diagnostic_fixtures": {
            "W32768_SEAM_4100": {
                "role": "G1 historical 1-ULP periodic-seam regression replay (distinct from prospective bulk W32768)",
                "bead_index_zero_based": 23523,
                "expected_y_nm": 15.8341703414917,
                "expected_Ly_nm": 15.834171295166016,
                "v712_dropped_directed_entries": 438,
                "cpt_sha256": SEAM_PINNED_SHA256["w32768_cpt_4100"],
                "tpr_sha256": SEAM_PINNED_SHA256["w32768_tpr"],
                "mdp_sha256": SEAM_PINNED_SHA256["w32768_mdp"],
                "recoverable_from_r": bool(r_info.get("reusable_hits", {}).get("w32768_cpt_4100")),
            }
        },
        "fixtures": build_fixture_registry(matrix, bench),
    }

    for label, payload in (("freeze_manifest", freeze_manifest), ("input_inventory", input_inventory)):
        hits = scan_text_for_privacy(json.dumps(payload))
        if hits:
            raise RuntimeError(f"Privacy leak detected in {label}: {hits[:5]}")

    if write_outputs:
        write_json(PLAN_DIR / "freeze_manifest.json", freeze_manifest)
        write_json(PLAN_DIR / "input_inventory.json", input_inventory)
    return freeze_manifest, input_inventory


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-only", action="store_true", help="Verify without writing files.")
    args = ap.parse_args()
    fm, inv = build_manifests(write_outputs=not args.check_only)
    print(
        f"OK docs=5/5 matrix={fm['matrix_summary']['scheduled_units']}u "
        f"bench={inv['local_benchmarks']['total_ok']}/{inv['local_benchmarks']['total_checked']} "
        f"seam_cpt={inv['special_diagnostic_fixtures']['W32768_SEAM_4100']['recoverable_from_r']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
