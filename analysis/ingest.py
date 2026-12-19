#!/usr/bin/env python3
"""Ingest runs/<id>/<attempt>/receipt.json into a flat release ledger and speed-input.csv.

Enforces GROMACS-validation.md section 24 independent checks (#1, #2, #3 stale-label rejections):
  - Retains EVERY attempt (never overwrites failed/invalid/OOM/blocked trials).
  - Covers every one of the 510 scheduled IDs (marking unrun IDs PLANNED).
  - Rejects: fallback-as-native, mismatched release, unlogged GPU placement,
    comparison to slower denominator, unverified TPR, unsupported-as-zero,
    projected-as-measured, failed rows promoted to qualified summary, external
    number missing provenance, privacy leak, rate cross-check > 0.5%, and
    zero-replay native_graph claims.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import (  # noqa: E402
    REQUIRED_RECEIPT_FIELDS,
    STABLE_RELEASE,
    atomic_write_text,
    is_sha256_hex,
    load_matrix,
    scan_text_for_privacy,
    write_json,
)
from nova_plan import SPEED_INPUT_COLS  # noqa: E402
from thresholds import (  # noqa: E402
    SPEED_MIN_MEASURED_S,
    SPEED_MIN_RESET_STEP,
    SPEED_RATE_CROSSCHECK_REL,
)

LEDGER_COLS: tuple[str, ...] = (
    "id",
    "attempt",
    "by_day",
    "track",
    "host",
    "system",
    "arm",
    "block",
    "within_block",
    "state",
    "stale_label_errors",
    "result_raw",
    "reason",
    "release",
    "path_actual",
    "provenance",
    "gpu_uuid_hash",
    "tpr_hash",
    "config_sha256",
    "reset_step",
    "measured_steps",
    "dt_fs",
    "measured_s",
    "process_s",
    "ns_per_day",
    "gpu_J",
    "peak_MiB",
    "stock_winner_verified",
    "receipt_path",
)


def audit_receipt_stale_labels(
    rec: dict[str, Any],
    unit: dict[str, Any],
    *,
    expected_release: str = STABLE_RELEASE,
) -> list[str]:
    """Return list of section 24 #3 stale-label / integrity errors (empty iff clean)."""
    errors: list[str] = []

    # Missing required receipt fields
    missing = [k for k in REQUIRED_RECEIPT_FIELDS if k not in rec]
    if missing:
        errors.append(f"missing_required_fields:{','.join(missing)}")

    # Privacy check
    if scan_text_for_privacy(json.dumps(rec)):
        errors.append("privacy_leak_detected")

    arm = str(unit["arm"])
    path_actual = str(rec.get("path_actual") or "")
    result = str(rec.get("result") or "")
    provenance = str(rec.get("provenance") or "measured")

    # 1. Projected/estimate mixed as measured
    if provenance.lower() in ("projected", "estimate", "estimated", "extrapolated", "synthetic"):
        errors.append(f"projected_as_measured:{provenance}")

    # 2. External number missing provenance
    if unit["system"].startswith("NV-") and not rec.get("external_source"):
        errors.append("external_missing_provenance")

    # Only enforce execution-level invariants on rows claiming success/validity
    claiming_valid = result.upper() in ("VALID", "PASS", "OK", "QUALIFIED")

    # 3. Unsupported as zero (NEVER represent UNSUPPORTED as numeric 0 throughput)
    if result.upper() == "UNSUPPORTED":
        for k in ("ns_per_day", "measured_s", "process_s"):
            v = rec.get(k)
            if v is not None and isinstance(v, (int, float)) and float(v) == 0.0:
                errors.append(f"unsupported_as_zero:{k}")

    # 4. Failed rows promoted to qualified summary
    if str(rec.get("decision") or "").upper() == "QUALIFIED" and str(rec.get("science") or "").upper() != "PASS":
        errors.append("failed_or_unpassed_promoted_to_qualified")
    if result.upper() == "FAIL" and str(rec.get("decision") or "").upper() == "QUALIFIED":
        errors.append("failed_row_promoted_to_qualified")

    if not claiming_valid:
        return errors

    # 5. Fallback-as-native (including zero-replay graph claim)
    if arm.startswith("P") and not arm.endswith("-direct"):
        if path_actual != "native_graph":
            errors.append(f"fallback_as_native:expected=native_graph,actual={path_actual}")
    elif arm.startswith("P") and arm.endswith("-direct"):
        if path_actual != "native_direct":
            errors.append(f"fallback_as_native:expected=native_direct,actual={path_actual}")
    elif arm == "C03":
        if path_actual != "c03_sparse_ewald":
            errors.append(f"fallback_as_native:expected=c03_sparse_ewald,actual={path_actual}")
    elif arm in ("S", "L", "S-NPT", "S-NVE", "S-NVE-half"):
        if path_actual != "stock_gpu":
            errors.append(f"unlogged_or_cpu_fallback_on_stock:actual={path_actual}")

    # 6. Mismatched release on stock / speed rows
    rel = str(rec.get("release") or "")
    if arm in ("S", "L", "S-NPT", "S-NVE", "S-NVE-half") or unit["track"] == "speed":
        if rel != expected_release:
            errors.append(f"mismatched_release:expected={expected_release},actual={rel}")

    # 7. Unlogged GPU placement
    gpu_h = str(rec.get("gpu_uuid_hash") or "")
    if not is_sha256_hex(gpu_h):
        errors.append("unlogged_or_unhashed_gpu_uuid")
    parsed_log = rec.get("parsed_log")
    if isinstance(parsed_log, dict) and arm in ("S", "L", "S-NPT", "S-NVE", "S-NVE-half"):
        if parsed_log.get("gpu_selected") is False:
            errors.append("unlogged_gpu_placement:gpu_selected=false")

    # 8. Comparison to slower denominator (S speed/ensemble must have verified winner)
    if arm == "S" and unit["track"] in ("speed", "sizes", "ablation", "sparse", "strong", "replicas"):
        if str(rec.get("stock_winner_verified") or "").lower() != "yes":
            errors.append("slower_or_unverified_denominator:stock_winner_verified!=yes")
        s_rate = rec.get("ns_per_day_recomputed")
        smax_pilot = rec.get("smax_pilot_ns_per_day")
        if s_rate is not None and smax_pilot is not None and float(s_rate) < 0.98 * float(smax_pilot):
            if not rec.get("smax_excluded_reason"):
                errors.append("slower_denominator_than_smax_without_exclusion")

    # 9. Unverified TPR / build / config hashes
    if not is_sha256_hex(str(rec.get("tpr_hash") or "")):
        errors.append("unverified_tpr_hash")
    if not is_sha256_hex(str(rec.get("build_hash") or "")):
        errors.append("unverified_build_hash")
    if unit["track"] == "speed" and not is_sha256_hex(str(rec.get("config_sha256") or "")):
        errors.append("unverified_config_sha256")

    # 10. Timing duration & rate cross-check (section 18)
    ms = rec.get("measured_s")
    ps = rec.get("process_s")
    msteps = rec.get("measured_steps")
    rstep = rec.get("reset_step")
    dt_fs = rec.get("dt_fs")
    if unit["track"] == "speed":
        if rstep is None or int(rstep) < SPEED_MIN_RESET_STEP:
            errors.append(f"reset_step_below_min:{rstep}")
        if ms is None or ps is None or not math.isfinite(float(ms)) or not math.isfinite(float(ps)):
            errors.append("nonfinite_timing")
        elif float(ms) < SPEED_MIN_MEASURED_S or float(ps) < float(ms):
            errors.append(f"invalid_duration:measured_s={ms},process_s={ps}")
    if ms and float(ms) > 0 and msteps is not None and int(msteps) > 0 and dt_fs:
        recomp = int(msteps) * float(dt_fs) * 0.0864 / float(ms)
        log_rate = rec.get("ns_per_day_log")
        if log_rate is not None and float(log_rate) > 0 and recomp > 0:
            rel_diff = abs(float(log_rate) - recomp) / recomp
            if rel_diff > SPEED_RATE_CROSSCHECK_REL:
                errors.append(f"rate_crosscheck_mismatch:rel_diff={rel_diff:.5f}>0.005")

    return errors


def ingest_runs(
    runs_dir: Path,
    *,
    matrix: dict[str, Any] | None = None,
    science_verdicts: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Scan runs/<id>/<attempt>/receipt.json and build flat ledger + 240-row speed-input."""
    m = matrix if matrix is not None else load_matrix()
    sched_by_id = {r["id"]: r for r in m["schedule"]}
    verdicts = science_verdicts or {}

    attempts_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unknown_receipts: list[str] = []

    if runs_dir.is_dir():
        for rp in sorted(runs_dir.glob("*/*/receipt.json")):
            raw_text = rp.read_text(encoding="utf-8")
            rec = json.loads(raw_text)
            uid = rec.get("id")
            if uid not in sched_by_id:
                unknown_receipts.append(str(rp))
                continue
            unit = sched_by_id[uid]
            errs = audit_receipt_stale_labels(rec, unit)
            raw_res = str(rec.get("result") or "INVALID").upper()
            if errs and raw_res in ("VALID", "PASS", "OK", "QUALIFIED"):
                state = "INVALID"
            else:
                state = raw_res
            ms = rec.get("measured_s")
            msteps = rec.get("measured_steps")
            dt_fs = rec.get("dt_fs")
            ns_day = None
            if state in ("VALID", "PASS", "OK") and ms and float(ms) > 0 and msteps and dt_fs:
                ns_day = int(msteps) * float(dt_fs) * 0.0864 / float(ms)
            try:
                rel_rp = str(rp.relative_to(runs_dir.parent))
            except ValueError:
                rel_rp = str(rp)
            row = {
                "id": uid,
                "attempt": int(rec.get("attempt", 1)),
                "by_day": unit["by_day"],
                "track": unit["track"],
                "host": unit["host"],
                "system": unit["system"],
                "arm": unit["arm"],
                "block": unit["block"],
                "within_block": unit["within_block"],
                "state": state,
                "stale_label_errors": ";".join(errs),
                "result_raw": raw_res,
                "reason": str(rec.get("reason") or ""),
                "release": str(rec.get("release") or ""),
                "path_actual": str(rec.get("path_actual") or ""),
                "provenance": str(rec.get("provenance") or "measured"),
                "gpu_uuid_hash": str(rec.get("gpu_uuid_hash") or ""),
                "tpr_hash": str(rec.get("tpr_hash") or ""),
                "config_sha256": str(rec.get("config_sha256") or ""),
                "reset_step": rec.get("reset_step", ""),
                "measured_steps": rec.get("measured_steps", ""),
                "dt_fs": rec.get("dt_fs", ""),
                "measured_s": rec.get("measured_s", ""),
                "process_s": rec.get("process_s", ""),
                "ns_per_day": round(ns_day, 6) if ns_day is not None else "",
                "gpu_J": "" if rec.get("gpu_J") is None else rec.get("gpu_J"),
                "peak_MiB": "" if rec.get("peak_MiB") is None else rec.get("peak_MiB"),
                "stock_winner_verified": str(rec.get("stock_winner_verified") or ""),
                "receipt_path": rel_rp,
                "_raw": rec,
            }
            attempts_by_id[uid].append(row)

    # Cross-check paired TPR hashes within each paired (track, host, system, block); reject mismatches.
    paired_tracks = {"speed", "sizes", "ensemble", "transfer", "ablation", "sparse"}
    by_block: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for uid, rows_list in attempts_by_id.items():
        u = sched_by_id[uid]
        if u["track"] in paired_tracks:
            for row in rows_list:
                if row["state"] in ("VALID", "PASS", "OK"):
                    by_block[(u["track"], u["host"], u["system"], int(u["block"]))].append(row)
    for bkey, brows in by_block.items():
        tprs = {r["tpr_hash"] for r in brows if r["tpr_hash"]}
        if len(tprs) > 1:
            for r in brows:
                prev_e = [e for e in r["stale_label_errors"].split(";") if e]
                prev_e.append("paired_tpr_mismatch")
                r["stale_label_errors"] = ";".join(prev_e)
                r["state"] = "INVALID"

    ledger_rows: list[dict[str, Any]] = []
    for unit in m["schedule"]:
        uid = unit["id"]
        if uid in attempts_by_id:
            for row in sorted(attempts_by_id[uid], key=lambda x: x["attempt"]):
                ledger_rows.append({k: row[k] for k in LEDGER_COLS})
        else:
            ledger_rows.append({
                "id": uid,
                "attempt": 0,
                "by_day": unit["by_day"],
                "track": unit["track"],
                "host": unit["host"],
                "system": unit["system"],
                "arm": unit["arm"],
                "block": unit["block"],
                "within_block": unit["within_block"],
                "state": "PLANNED",
                "stale_label_errors": "",
                "result_raw": "PLANNED",
                "reason": "no_attempt_recorded",
                "release": "",
                "path_actual": "",
                "provenance": "planned",
                "gpu_uuid_hash": "",
                "tpr_hash": "",
                "config_sha256": "",
                "reset_step": "",
                "measured_steps": "",
                "dt_fs": m["fixtures"][unit["system"]].get("dt_fs", "") or "",
                "measured_s": "",
                "process_s": "",
                "ns_per_day": "",
                "gpu_J": "",
                "peak_MiB": "",
                "stock_winner_verified": "",
                "receipt_path": "",
            })

    # Build 240-row speed-input.csv (at most 1 latest VALID attempt per speed ID; incomplete stay visible).
    speed_rows: list[dict[str, Any]] = []
    for unit in m["schedule"]:
        if unit["track"] != "speed":
            continue
        uid = unit["id"]
        cands = [r for r in attempts_by_id.get(uid, []) if r["state"] in ("VALID", "PASS", "OK")]
        if cands:
            chosen = sorted(cands, key=lambda x: x["attempt"])[-1]
            cell_key = (unit["host"], unit["system"])
            sci = verdicts.get(cell_key) or chosen["_raw"].get("science") or "SCREEN"
            speed_rows.append({
                "id": uid,
                "state": "VALID",
                "release": chosen["release"],
                "gpu_uuid_hash": chosen["gpu_uuid_hash"],
                "tpr_sha256": chosen["tpr_hash"],
                "config_sha256": chosen["config_sha256"],
                "actual_path": chosen["path_actual"],
                "measured_steps": chosen["measured_steps"],
                "reset_step": chosen["reset_step"],
                "measured_s": chosen["measured_s"],
                "process_s": chosen["process_s"],
                "dt_fs": chosen["dt_fs"],
                "stock_winner_verified": "yes" if unit["arm"] == "S" else "",
                "science": sci,
                "receipt_path": chosen["receipt_path"],
            })
        else:
            prev = attempts_by_id.get(uid, [])
            st_lbl = sorted(prev, key=lambda x: x["attempt"])[-1]["state"] if prev else "PLANNED"
            speed_rows.append({"id": uid, "state": st_lbl})

    return {
        "schema": "nova.ledger.1",
        "scheduled_total": len(m["schedule"]),
        "ledger_row_count": len(ledger_rows),
        "unknown_receipts": unknown_receipts,
        "stale_rejected_count": sum(1 for r in ledger_rows if r["stale_label_errors"]),
        "ledger": ledger_rows,
        "speed_input": speed_rows,
    }


def write_ingest_outputs(data: dict[str, Any], release_dir: Path) -> None:
    release_dir.mkdir(parents=True, exist_ok=True)
    # ledger.csv
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(LEDGER_COLS), lineterminator="\n")
    w.writeheader()
    w.writerows(data["ledger"])
    atomic_write_text(release_dir / "ledger.csv", buf.getvalue())
    # ledger.json
    write_json(release_dir / "ledger.json", {k: v for k, v in data.items() if k != "speed_input"})
    # speed-input.csv
    sbuf = io.StringIO()
    sw = csv.DictWriter(sbuf, fieldnames=list(SPEED_INPUT_COLS), lineterminator="\n")
    sw.writeheader()
    sw.writerows(data["speed_input"])
    atomic_write_text(release_dir / "speed-input.csv", sbuf.getvalue())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    ap.add_argument("--release", type=Path, default=REPO_ROOT / "release")
    ap.add_argument("--verdicts", type=Path, default=None, help="Optional JSON mapping 'HOST:SYS' -> PASS|FAIL|INCONCLUSIVE|SCREEN.")
    args = ap.parse_args()
    verdicts: dict[tuple[str, str], str] = {}
    if args.verdicts and args.verdicts.is_file():
        raw = json.loads(args.verdicts.read_text(encoding="utf-8"))
        for k, v in raw.items():
            h, s = k.split(":", 1)
            verdicts[(h, s)] = str(v)
    data = ingest_runs(args.runs, science_verdicts=verdicts)
    write_ingest_outputs(data, args.release)
    print(
        f"INGEST ok ledger_rows={data['ledger_row_count']} speed_rows={len(data['speed_input'])} "
        f"stale_rejected={data['stale_rejected_count']} unknown={len(data['unknown_receipts'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
