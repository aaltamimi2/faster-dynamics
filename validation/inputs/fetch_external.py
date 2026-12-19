#!/usr/bin/env python3
"""Remote-host download and checksum verification for external GROMACS & AA benchmark archives.

DO NOT run with --allow-download on the constrained local WSL workstation!
Defaults to --dry-run unless --allow-download or --verify-only is passed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    GMX_REGTEST_MD5,
    GMX_TARBALL_MD5,
    JCP_TARBALL_MD5,
    md5_file,
    sha256_file,
    write_json,
)


@dataclass(frozen=True)
class ExternalAsset:
    key: str
    filename: str
    url: str
    expected_md5: str | None
    expected_bytes: int | None
    min_free_gb: float
    systems: tuple[str, ...]
    citation: str
    notes: str


ASSETS: dict[str, ExternalAsset] = {
    "gromacs-2026.4": ExternalAsset(
        key="gromacs-2026.4",
        filename="gromacs-2026.4.tar.gz",
        url="https://ftp.gromacs.org/gromacs/gromacs-2026.4.tar.gz",
        expected_md5=GMX_TARBALL_MD5,
        expected_bytes=45967942,
        min_free_gb=2.0,
        systems=("S-build",),
        citation="GROMACS 2026.4 [M12], tag commit 6c69f720aa7378fddfee67f99d51aff21ccfb0a2",
        notes="Official stable source archive (verified 2026-12-19T04:33Z).",
    ),
    "regressiontests-2026.4": ExternalAsset(
        key="regressiontests-2026.4",
        filename="regressiontests-2026.4.tar.gz",
        url="https://ftp.gromacs.org/regressiontests/regressiontests-2026.4.tar.gz",
        expected_md5=GMX_REGTEST_MD5,
        expected_bytes=16580781,
        min_free_gb=1.0,
        systems=("S-regtest", "P-optout-regtest"),
        citation="GROMACS 2026.4 regression tests [M13]",
        notes="Official matching regression test pack; also match version for patched P base.",
    ),
    "jcp-zenodo-3893789": ExternalAsset(
        key="jcp-zenodo-3893789",
        filename="GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP.tar.gz",
        url="https://zenodo.org/api/records/3893789/files/GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP.tar.gz/content",
        expected_md5=JCP_TARBALL_MD5,
        expected_bytes=102089289,
        min_free_gb=3.0,
        systems=("RN", "GLU", "ST"),
        citation="Pall et al., JCP 2020, DOI:10.5281/zenodo.3893789 [D2]",
        notes="Contains RNase (~24k), GluCl (~142k), STMV (~1.06M). Inspect TPRs with gmx dump.",
    ),
    "benchMEM": ExternalAsset(
        key="benchMEM",
        filename="benchMEM.zip",
        url="https://www.mpinat.mpg.de/benchMEM",
        expected_md5=None,
        expected_bytes=None,
        min_free_gb=1.0,
        systems=("MEM",),
        citation="Kutzner et al., MPINAT GROMACS benchmark set [D3]",
        notes="No upstream MD5 published; record SHA-256 and archive size upon first verified fetch.",
    ),
    "benchRIB": ExternalAsset(
        key="benchRIB",
        filename="benchRIB.zip",
        url="https://www.mpinat.mpg.de/benchRIB",
        expected_md5=None,
        expected_bytes=None,
        min_free_gb=2.0,
        systems=("RIB",),
        citation="Kutzner et al., MPINAT GROMACS benchmark set [D3]",
        notes="2M-atom ribosome (4 fs, all bonds constrained). Record SHA-256 on fetch.",
    ),
    "benchPEP-h": ExternalAsset(
        key="benchPEP-h",
        filename="benchPEP-h.zip",
        url="https://www.mpinat.mpg.de/benchPEP-h",
        expected_md5=None,
        expected_bytes=None,
        min_free_gb=10.0,
        systems=("PEP",),
        citation="Kutzner et al., MPINAT GROMACS benchmark set [D3]",
        notes="12M-atom benchPEP-h (H4 only). Fetch ONLY on H4 node with ample local scratch.",
    ),
}


def verify_asset(asset: ExternalAsset, dest_dir: Path) -> dict[str, Any]:
    fpath = dest_dir / asset.filename
    if not fpath.is_file():
        return {"key": asset.key, "filename": asset.filename, "exists": False, "ok": False, "reason": "missing"}
    actual_bytes = fpath.stat().st_size
    actual_md5 = md5_file(fpath)
    actual_sha256 = sha256_file(fpath)
    reasons: list[str] = []
    if asset.expected_md5 and actual_md5 != asset.expected_md5:
        reasons.append(f"md5_mismatch:{actual_md5}!={asset.expected_md5}")
    if asset.expected_bytes is not None and actual_bytes != asset.expected_bytes:
        reasons.append(f"size_mismatch:{actual_bytes}!={asset.expected_bytes}")
    return {
        "key": asset.key,
        "filename": asset.filename,
        "exists": True,
        "bytes": actual_bytes,
        "expected_bytes": asset.expected_bytes,
        "md5": actual_md5,
        "expected_md5": asset.expected_md5,
        "md5_verified": bool(asset.expected_md5 and actual_md5 == asset.expected_md5),
        "sha256": actual_sha256,
        "ok": len(reasons) == 0,
        "reason": ";".join(reasons) if reasons else "ok",
        "systems": list(asset.systems),
        "citation": asset.citation,
    }


def download_asset(asset: ExternalAsset, dest_dir: Path) -> dict[str, Any]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Refuse writing inside the local git repository workspace.
    if REPO_ROOT.resolve() in dest_dir.resolve().parents or dest_dir.resolve() == REPO_ROOT.resolve():
        raise RuntimeError(f"Refusing to download large external asset into repository tree: {dest_dir}")
    usage = shutil.disk_usage(dest_dir)
    free_gb = usage.free / (1024 ** 3)
    if free_gb < asset.min_free_gb:
        raise RuntimeError(f"Insufficient free space in {dest_dir}: {free_gb:.2f} GB < {asset.min_free_gb:.2f} GB")
    final_path = dest_dir / asset.filename
    if final_path.is_file():
        chk = verify_asset(asset, dest_dir)
        if chk["ok"]:
            return chk
    tmp_path = dest_dir / f".{asset.filename}.part.{os.getpid()}"
    try:
        subprocess.run(
            ["curl", "-fSL", "--retry", "3", "--retry-delay", "5", "-o", str(tmp_path), asset.url],
            check=True,
        )
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    chk = verify_asset(asset, dest_dir)
    if not chk["ok"]:
        raise RuntimeError(f"Verification failed after downloading {asset.key}: {chk['reason']}")
    return chk


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, required=True, help="Remote scratch directory for downloaded archives.")
    ap.add_argument("--items", nargs="+", default=list(ASSETS.keys()), choices=list(ASSETS.keys()))
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print planned downloads without fetching (default).")
    mode.add_argument("--verify-only", action="store_true", help="Verify already-present archives without fetching.")
    mode.add_argument("--allow-download", action="store_true", help="Actually download missing archives (remote host only).")
    ap.add_argument("--manifest-out", type=Path, default=None, help="Optional JSON receipt output path.")
    args = ap.parse_args()

    selected = [ASSETS[k] for k in args.items]
    records: list[dict[str, Any]] = []
    if args.verify_only:
        all_ok = True
        for a in selected:
            r = verify_asset(a, args.dest)
            records.append(r)
            all_ok = all_ok and r["ok"]
            print(f"VERIFY {a.key:22s} ok={r['ok']} reason={r['reason']} sha256={(r.get('sha256') or '-')[:12]}")
        if args.manifest_out:
            write_json(args.manifest_out, {"mode": "verify-only", "utc": datetime.now(timezone.utc).isoformat(), "assets": records})
        return 0 if all_ok else 1

    if args.allow_download:
        for a in selected:
            r = download_asset(a, args.dest)
            records.append(r)
            print(f"FETCHED {a.key:22s} bytes={r['bytes']} md5_ok={r['md5_verified']} sha256={r['sha256'][:12]}")
        if args.manifest_out:
            write_json(args.manifest_out, {"mode": "download", "utc": datetime.now(timezone.utc).isoformat(), "assets": records})
        return 0

    # Default: dry-run
    for a in selected:
        rec = {
            "key": a.key,
            "filename": a.filename,
            "url": a.url,
            "dest": str(args.dest / a.filename),
            "expected_bytes": a.expected_bytes,
            "expected_md5": a.expected_md5,
            "systems": list(a.systems),
            "min_free_gb": a.min_free_gb,
        }
        records.append(rec)
        print(f"DRY-RUN {a.key:22s} -> {a.filename} (md5={a.expected_md5 or 'record-on-fetch'})")
    if args.manifest_out:
        write_json(args.manifest_out, {"mode": "dry-run", "utc": datetime.now(timezone.utc).isoformat(), "assets": records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
