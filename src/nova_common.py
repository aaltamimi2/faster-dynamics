"""Shared constants, pinned digests, deterministic seeds, and privacy guards for Track 3 (NOVA).

Strictly offline/read-only helpers. Never executes GPU binaries, git writes,
or cloud/Vast mutations.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_VAL_DIR = REPO_ROOT / "docs" / "validation"
MATRIX_PATH = DOCS_VAL_DIR / "benchmark-matrix.json"
FIGURE_KIT_PATH = DOCS_VAL_DIR / "figure-kit.zip"
PATCHES_DIR = REPO_ROOT / "patches"
BENCH_DIR = REPO_ROOT / "benchmarks"
VALIDATION_DIR = REPO_ROOT / "validation"
PLAN_DIR = VALIDATION_DIR / "plan"
INPUTS_DIR = VALIDATION_DIR / "inputs"
BUILDS_DIR = VALIDATION_DIR / "builds"
ANALYSIS_DIR = REPO_ROOT / "analysis"
RELEASE_DIR = REPO_ROOT / "release"
RUNS_DIR = REPO_ROOT / "runs"

SCHEMA_VERSION = "faster-dynamics.plan.1"
SPEC_COMMIT = "f85a9a6680a362d5a90d5dda3477049af595806e"
PROTOCOL_REPO_COMMIT = "677158270da2af086d4610a510a4942f2acf17a7"
PATCH_BASE_COMMIT = "05a553da8ab70cec2657bb669adbc3927ba42d64"
CUPOTENTIAL_COMMIT = "fbfc4cb6282cd52d33f7adbbcbaeaa5c19b47d74"

STABLE_RELEASE = "2026.4"
STABLE_TAG_COMMIT = "6c69f720aa7378fddfee67f99d51aff21ccfb0a2"
GMX_TARBALL_MD5 = "fbe7d5071dee17e3f448502b1fd30d55"
GMX_REGTEST_MD5 = "7098c9e520c3ba3654a7bb5cc4e8adf5"
JCP_TARBALL_MD5 = "3b142fe31972077474967636ab4c69e0"

PINNED_DOCS_SHA256: dict[str, str] = {
    "GROMACS-validation.md": "1ed536d5159402a6be82d474858bda370be2b96ea24054212af7bd9590106d93",
    "GROMACS-validation.pdf": "0e8d36be0d397fea996f2c0402b9fbd16438ead4134f5b788bf5616a243394b0",
    "NVIDIA-figure-companion.pdf": "fdfbb007551e3956dfddc7b43b83daf7dde4357eb2b2ed4b28cbcad51ab69ffc",
    "benchmark-matrix.json": "20cc0878ea037101db89eb43ad2bd276094a6e0efadede655b453e23bef08f05",
    "figure-kit.zip": "f10549138200fe0a039d9042bee6f79c7532f7229e36ce27120e93dfece82f13",
}

PINNED_PATCHES_SHA256: dict[str, tuple[str, str]] = {
    "v71.3": (
        "patches/gromacs-05a553da8a-gmx5x-v71.3-rf.patch",
        "bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e",
    ),
    "c03": (
        "patches/gromacs-05a553da8a-gmx5x-c03-sparse-ewald.patch",
        "3010ae2f02ffeb8d776232279cb86fcfb1e588b1e2b6c68ab748ade84cdbb763",
    ),
    "v70": (
        "patches/gromacs-05a553da8a-gmx5x-v70-rf.patch",
        "5fdd67b58d269fec334d0e72699ef0e71438717800ba2abb0ba202f0714096a7",
    ),
}

V713_HEADER_SHA256 = "a9ffd728497f42e1a69cbb9cd4277918185b44c534cc4b1885c9469799779b5e"
C03_HEADER_SHA256 = "25718aa81ef332db4763e523ed2cc35111b593ff0306e2edb483e73ca67f99dd"

MARTINI_CORE_ITP_SHA256 = "0ecbf0ff334b2ec21dc5e3151aca42167b977bc2aed41eb2a44bd8c997754894"
MARTINI_SOLVENTS_ITP_SHA256 = "e6a78414b317c38a1a816eded4aee6082a5da1ed229a126359f0cc92314dcb4e"

GLOBAL_SEED = 18122026
CANONICAL_SEEDS: tuple[int, ...] = (317101, 317203, 317309, 317419, 317509, 317621)
WAT_SEEDS: tuple[int, ...] = CANONICAL_SEEDS[:3]

# Physical constants (CODATA 2018)
AMU_TO_KG_M3 = 1.6605390666
R_KJ_MOL_K = 0.008314462618
REF_WATER_DENSITY_KG_M3 = 997.0

# V71.3 compiled packed-list limit (1 << 17)
K_MAX_LIST_ATOMS = 131072
K_MAX_LJ_TYPES = 16

# Exact masses from pinned martini_v3.0.0.itp (Da)
MARTINI_MASSES_DA: dict[str, float] = {
    "W": 72.0,
    "SC6": 54.0,
    "TP6": 36.0,
    "P1": 72.0,
    "C2": 72.0,
    "C1": 72.0,
}

# G0/G3/G4/speed canonical schedule intervals from V71.3 scheduleFor & benchmark-matrix.json
PROFILE_INTERVALS: dict[str, dict[str, int]] = {
    "A": {
        "nstlist": 25,
        "nsttcouple": 10,
        "nstpcouple": 10,
        "nstcomm": 100,
        "nstcalcenergy": 100,
        "nstenergy": 5000,
        "nstlog": 25000,
        "nstxout_compressed": 25000,
        "cells": 1,
    },
    "B": {
        "nstlist": 50,
        "nsttcouple": 10,
        "nstpcouple": 5,
        "nstcomm": 100,
        "nstcalcenergy": 1000,
        "nstenergy": 25000,
        "nstlog": 50000,
        "nstxout_compressed": 10000,
        "cells": 2,
    },
}

REQUIRED_RECEIPT_FIELDS: tuple[str, ...] = (
    "id",
    "attempt",
    "system",
    "fixture_id",
    "host",
    "gpu_uuid_hash",
    "build_hash",
    "libgromacs_hash",
    "mdp_hash",
    "tpr_hash",
    "start_hash",
    "seed",
    "argv",
    "env_diff",
    "path_actual",
    "reset_step",
    "measured_steps",
    "dt_fs",
    "measured_s",
    "process_s",
    "gpu_J",
    "peak_MiB",
    "edr_records",
    "xtc_frames",
    "result",
    "reason",
    "artifacts",
)

PRIVACY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gpu_uuid", re.compile(r"\b(?:MIG-)?GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("pci_bus_id", re.compile(r"\b[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")),
    ("ipv4", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("vast_ssh_host", re.compile(r"\bssh\d+\.vast\.ai\b", re.IGNORECASE)),
    ("vast_reuse_tag", re.compile(r"\bvast_reuse_\d+", re.IGNORECASE)),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("git_credentials", re.compile(r"git-credentials", re.IGNORECASE)),
    ("sp2_receipt_leak", re.compile(r"\b(?:SP2_RUN_RECEIPT|orig_source_sysdir|BUILD_OK)\b")),
    ("api_key_literal", re.compile(r"\b(?:vast_api_key|api[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}", re.IGNORECASE)),
    ("machine_id_path", re.compile(r"/etc/machine-id\s*[:=]\s*[0-9a-fA-F]{32}")),
)

SENSITIVE_KEY_TOKENS: tuple[str, ...] = (
    "raw_gpu_uuid",
    "gpu_uuid",
    "pci_bus",
    "host_ip",
    "public_ip",
    "ip_addr",
    "ssh_host",
    "ssh_port",
    "machine_id",
    "vast_id",
    "instance_id",
    "contract_id",
    "api_key",
    "password",
    "secret",
    "token",
    "orig_source_sysdir",
    "credential",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def config_sha256(cfg: dict[str, Any]) -> str:
    """Stable 64-hex SHA-256 of an arm's resolved config (excluding per-run paths/timestamps)."""
    return sha256_bytes(canonical_json_bytes(cfg))


def hash_identifier(value: str, namespace: str = "gpu-uuid") -> str:
    """Deterministic 64-lowercase-hex digest for private host or GPU identifiers."""
    clean = value.strip()
    if not clean:
        raise ValueError(f"Cannot hash empty {namespace} identifier")
    return sha256_bytes(f"gmx5x-pub-v1|{namespace}|{clean}".encode("utf-8"))


def derive_seed(base_seed: int, fixture_id: str, role: str) -> int:
    """Derive a deterministic positive 31-bit integer seed safe for GROMACS and NumPy."""
    if not isinstance(base_seed, int) or isinstance(base_seed, bool) or base_seed <= 0:
        raise ValueError(f"base_seed must be a positive int, got {base_seed!r}")
    if not fixture_id or not role:
        raise ValueError("fixture_id and role must be non-empty strings")
    payload = f"{SCHEMA_VERSION}|{GLOBAL_SEED}|{base_seed}|{fixture_id}|{role}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return val if val >= 1 else 1


def build_seed_table() -> dict[str, Any]:
    """Build the locked derived-seed table for all canonical cohort seeds."""
    cg_roles = ("pack", "gen_vel_eq", "ld_eq1", "ld_eq2", "ld_eq3", "ld_prod")
    ab_roles = ("gen_vel_relax", "ld_relax", "ld_prod")
    wat_roles = ("pack", "gen_vel_heat", "ld_heat", "ld_npt", "ld_nve_2fs", "ld_nve_1fs")
    table: dict[str, Any] = {
        "schema": "nova.seeds.1",
        "global_seed": GLOBAL_SEED,
        "canonical_seeds": list(CANONICAL_SEEDS),
        "derivation": "sha256('faster-dynamics.plan.1|18122026|<base_seed>|<fixture_id>|<role>')[:4] & 0x7fffffff (min 1)",
        "fixtures": {},
    }
    for fid in ("A", "B"):
        table["fixtures"][fid] = {
            str(s): {r: derive_seed(s, fid, r) for r in ab_roles}
            for s in CANONICAL_SEEDS
        }
    for fid in ("W32768", "M", "Y"):
        table["fixtures"][fid] = {
            str(s): {r: derive_seed(s, fid, r) for r in cg_roles}
            for s in CANONICAL_SEEDS
        }
    for n in (8192, 16384, 32767, 32769, 65536, 131071, 131072, 131073, 262144, 1048576, 2097152):
        fid = f"W{n}"
        s = CANONICAL_SEEDS[0]
        table["fixtures"][fid] = {
            str(s): {r: derive_seed(s, fid, r) for r in cg_roles}
        }
    table["fixtures"]["WAT"] = {
        str(s): {r: derive_seed(s, "WAT", r) for r in wat_roles}
        for s in WAT_SEEDS
    }
    return table


def scan_text_for_privacy(text: str, allow_ipv4: tuple[str, ...] = ()) -> list[dict[str, Any]]:
    """Return all privacy-pattern hits found in text (redacting matched tokens beyond prefix)."""
    hits: list[dict[str, Any]] = []
    allowed = set(allow_ipv4)
    for lineno, line in enumerate(text.splitlines(), start=1):
        for name, pat in PRIVACY_PATTERNS:
            for m in pat.finditer(line):
                tok = m.group(0)
                if name == "ipv4" and tok in allowed:
                    continue
                hits.append({
                    "rule": name,
                    "line": lineno,
                    "preview": tok[:8] + "..." if len(tok) > 10 else tok,
                })
    return hits


def sanitize_record(obj: Any) -> Any:
    """Recursively drop or redact raw sensitive keys (preserving already-hashed *_hash fields)."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            kl = k.lower()
            if kl.endswith("_hash") or kl.endswith("_sha256") or kl.endswith("_sha12"):
                out[k] = sanitize_record(v)
            elif any(tok in kl for tok in SENSITIVE_KEY_TOKENS):
                if isinstance(v, str) and v.strip() and "uuid" in kl:
                    out[f"{k}_hash"] = hash_identifier(v, "gpu-uuid")
                elif isinstance(v, str) and v.strip() and ("host" in kl or "machine" in kl):
                    out[f"{k}_hash"] = hash_identifier(v, "host-id")
                else:
                    out[k] = "<REDACTED>"
            else:
                out[k] = sanitize_record(v)
        return out
    if isinstance(obj, list):
        return [sanitize_record(x) for x in obj]
    return obj


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically via sibling .part file (safe on POSIX and WSL 9p/drvfs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.part.{os.getpid()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_matrix(path: Path = MATRIX_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Unexpected matrix schema {data.get('schema')!r}, expected {SCHEMA_VERSION!r}")
    return data


def verify_pinned_docs(docs_dir: Path = DOCS_VAL_DIR) -> dict[str, Any]:
    """Verify SHA-256 of all 5 immutable docs/validation/ files and figure-kit inner matrix."""
    results: dict[str, Any] = {}
    for name, expected in PINNED_DOCS_SHA256.items():
        p = docs_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing pinned validation file: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise ValueError(f"Digest mismatch for {p}: actual={actual}, expected={expected}")
        results[name] = {
            "path": f"docs/validation/{name}",
            "bytes": p.stat().st_size,
            "sha256": actual,
            "matches_pinned": True,
            "immutable": True,
        }
    with zipfile.ZipFile(docs_dir / "figure-kit.zip", "r") as zf:
        inner_matrix = zf.read("figure-kit/benchmark-matrix.json")
        inner_sha = sha256_bytes(inner_matrix)
        kit_members = sorted(zf.namelist())
    if inner_sha != PINNED_DOCS_SHA256["benchmark-matrix.json"]:
        raise ValueError(
            f"figure-kit/benchmark-matrix.json mismatch: {inner_sha} != {PINNED_DOCS_SHA256['benchmark-matrix.json']}"
        )
    return {
        "files": results,
        "figure_kit_inner_matrix_sha256": inner_sha,
        "figure_kit_inner_matrix_matches": True,
        "figure_kit_member_count": len(kit_members),
    }


def is_sha256_hex(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value or ""))


def is_md5_hex(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{32}", value or ""))


def box_length_for_density_nm(total_mass_da: float, density_kg_m3: float = REF_WATER_DENSITY_KG_M3) -> float:
    """Compute cubic box edge L in nm from L = (1.6605390666 * sum_m / rho)^(1/3)."""
    if total_mass_da <= 0 or density_kg_m3 <= 0:
        raise ValueError("total_mass_da and density_kg_m3 must be positive")
    return float((AMU_TO_KG_M3 * total_mass_da / density_kg_m3) ** (1.0 / 3.0))


def density_kg_m3(total_mass_da: float, volume_nm3: float) -> float:
    if total_mass_da <= 0 or volume_nm3 <= 0:
        raise ValueError("total_mass_da and volume_nm3 must be positive")
    return float(AMU_TO_KG_M3 * total_mass_da / volume_nm3)
