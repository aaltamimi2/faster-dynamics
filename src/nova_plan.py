#!/usr/bin/env python3
"""Read-only schedule planner, capacity projector, and authorization guard for Track 3 (NOVA).

Reads docs/validation/benchmark-matrix.json (faster-dynamics.plan.1) without ever
editing or expanding it. Supports:
  - Invariant verification (510 units, 7 hosts, 30 fixtures, by_day totals, H4a/H4b integrity)
  - Filtering by --by-day, --host, --track, --system, --arm
  - Grouping by (track, host, system) ordered strictly by (block, within_block)
  - Section 18 timing step-count resolution (target 45 s on fast arm, alignment rounding)
  - Section 12 expected EDR/XTC/log record counts & exact step lists
  - Section 20 go/no-go wall-time capacity projection from measured pilot rates
  - Exporting the 240-row speed-input.csv skeleton matching figure-kit/speed-input.csv
  - Fail-closed authorization check against VAST_LEASE_PUB.json ONLY (never reads
    VAST_LEASE.json or VAST_LEASE_VAL.json)
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    MATRIX_PATH,
    PROFILE_INTERVALS,
    SCHEMA_VERSION,
    STABLE_RELEASE,
    atomic_write_text,
    load_matrix,
    write_json,
)

LEASE_PUB_PATH = REPO_ROOT / "VAST_LEASE_PUB.json"
REQUIRED_LABEL_PREFIX = "gmx5x_pub_"

SPEED_INPUT_COLS: tuple[str, ...] = (
    "id",
    "state",
    "release",
    "gpu_uuid_hash",
    "tpr_sha256",
    "config_sha256",
    "actual_path",
    "measured_steps",
    "reset_step",
    "measured_s",
    "process_s",
    "dt_fs",
    "stock_winner_verified",
    "science",
    "receipt_path",
)


def verify_matrix_invariants(matrix: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify structural invariants of the immutable faster-dynamics.plan.1 matrix."""
    m = matrix if matrix is not None else load_matrix(MATRIX_PATH)
    if m.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Bad schema: {m.get('schema')}")
    if m["primary_denominator"]["stable_as_of_20261218"] != STABLE_RELEASE:
        raise ValueError("Unexpected stable release in primary_denominator")
    sched = m["schedule"]
    if len(sched) != 510:
        raise ValueError(f"Expected 510 scheduled units, got {len(sched)}")
    ids = [r["id"] for r in sched]
    if len(set(ids)) != len(ids):
        dups = [k for k, v in Counter(ids).items() if v > 1]
        raise ValueError(f"Duplicate scheduled IDs: {dups[:5]}")
    if len(m["hosts"]) != 7:
        raise ValueError(f"Expected 7 hosts, got {len(m['hosts'])}")
    if len(m["fixtures"]) != 30:
        raise ValueError(f"Expected 30 fixtures, got {len(m['fixtures'])}")

    for day_str, totals in m["by_day_totals"].items():
        day = int(day_str)
        sub = [r for r in sched if r["by_day"] <= day]
        if len(sub) != totals["scheduled_units"]:
            raise ValueError(f"by_day<={day} count {len(sub)} != {totals['scheduled_units']}")
        tc = dict(Counter(r["track"] for r in sub))
        if tc != totals["by_track"]:
            raise ValueError(f"by_day<={day} track mismatch: {tc} != {totals['by_track']}")
        hosts_day = [h for h in m["hosts"].values() if h["by_day"] <= day]
        gpu_h = sum(h["rented_gpus"] * h["window_h"] for h in hosts_day)
        usd = round(sum(h["rented_gpus"] * h["window_h"] * h["illustrative_USD_per_gpu_h"] for h in hosts_day), 2)
        if gpu_h != totals["reserved_gpu_hours"]:
            raise ValueError(f"by_day<={day} GPU-h {gpu_h} != {totals['reserved_gpu_hours']}")
        if abs(usd - totals["nominal_USD"]) > 0.01:
            raise ValueError(f"by_day<={day} USD {usd} != {totals['nominal_USD']}")

    # Check H4a strong-scaling GPU order (1/2/4, 2/4/1, 4/1/2) per system
    strong_orders: dict[tuple[str, int], list[int]] = defaultdict(list)
    for r in sorted((x for x in sched if x["track"] == "strong"), key=lambda x: (x["system"], x["block"], x["within_block"])):
        strong_orders[(r["system"], r["block"])].append(r["active_gpus"])
    expected_cycle = {1: [1, 2, 4], 2: [2, 4, 1], 3: [4, 1, 2]}
    for (sys_id, blk), seq in strong_orders.items():
        if seq != expected_cycle[blk]:
            raise ValueError(f"H4a strong scaling order mismatch for {sys_id} block {blk}: {seq} != {expected_cycle[blk]}")

    # Check H4b replicas: 36 batches, 84 total replica jobs, matching seed_vector length
    reps = [r for r in sched if r["track"] == "replicas"]
    if len(reps) != 36:
        raise ValueError(f"Expected 36 replica batches, got {len(reps)}")
    total_jobs = sum(r["concurrent_processes"] for r in reps)
    if total_jobs != 84:
        raise ValueError(f"Expected 84 replica jobs, got {total_jobs}")
    for r in reps:
        sv = r.get("seed_vector")
        if not isinstance(sv, list) or len(sv) != r["concurrent_processes"] or len(set(sv)) != len(sv):
            raise ValueError(f"Invalid seed_vector in {r['id']}: {sv}")

    return {
        "ok": True,
        "schema": m["schema"],
        "units": len(sched),
        "hosts": len(m["hosts"]),
        "fixtures": len(m["fixtures"]),
        "core_units": m["by_day_totals"]["3"]["scheduled_units"],
        "core_usd": m["by_day_totals"]["3"]["nominal_USD"],
        "full_units": m["by_day_totals"]["5"]["scheduled_units"],
        "full_usd": m["by_day_totals"]["5"]["nominal_USD"],
        "speed_legs": sum(1 for r in sched if r["track"] == "speed"),
        "replica_jobs": total_jobs,
    }


def filter_schedule(
    matrix: dict[str, Any],
    *,
    by_day: int | None = None,
    host: str | None = None,
    track: str | None = None,
    system: str | None = None,
    arm: str | None = None,
) -> list[dict[str, Any]]:
    """Filter schedule rows without mutating them, preserving execution ordering."""
    rows = matrix["schedule"]
    out = []
    for r in rows:
        if by_day is not None and r["by_day"] > by_day:
            continue
        if host is not None and r["host"] != host:
            continue
        if track is not None and r["track"] != track:
            continue
        if system is not None and r["system"] != system:
            continue
        if arm is not None and r["arm"] != arm:
            continue
        out.append(r)
    return out


def ordered_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group units by (track, host, system) and sort strictly by (block, within_block)."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["track"], r["host"], r["system"])].append(r)
    result = []
    for (track, host, system), items in sorted(groups.items()):
        items_sorted = sorted(items, key=lambda x: (x["block"], x["within_block"], x["id"]))
        result.append({
            "track": track,
            "host": host,
            "system": system,
            "count": len(items_sorted),
            "units": items_sorted,
        })
    return result


def resolve_timing_steps(
    fast_arm_ns_per_day: float,
    dt_fs: float,
    *,
    profile: str | None = None,
    track: str = "speed",
    target_fast_s: float = 45.0,
    min_measured_s: float = 30.0,
    reset_step: int | None = None,
    align_multiple: int | None = None,
) -> dict[str, Any]:
    """Resolve locked -nsteps and -resetstep for a timing cell from discarded pilot rate (section 18).

    ns/day = measured_steps * dt_fs * 0.0864 / seconds
    => measured_steps = ns/day * seconds / (dt_fs * 0.0864)
    """
    if fast_arm_ns_per_day <= 0 or dt_fs <= 0:
        raise ValueError("fast_arm_ns_per_day and dt_fs must be positive")
    if target_fast_s < min_measured_s:
        raise ValueError("target_fast_s must be >= min_measured_s")

    if track == "sparse":
        rstep = 20000 if reset_step is None else max(20000, reset_step)
        align = 50000 if align_multiple is None else align_multiple
        min_steps = 1_000_000
    elif profile == "A":
        rstep = 5000 if reset_step is None else max(5000, reset_step)
        align = 25000 if align_multiple is None else align_multiple
        min_steps = align
    elif profile in ("B", "C"):
        rstep = 5000 if reset_step is None else max(5000, reset_step)
        align = 50000 if align_multiple is None else align_multiple
        min_steps = align
    else:
        rstep = 5000 if reset_step is None else max(0, reset_step)
        align = 10000 if align_multiple is None else align_multiple
        min_steps = align

    raw_measured = fast_arm_ns_per_day * target_fast_s / (dt_fs * 0.0864)
    measured = max(min_steps, int(math.ceil(raw_measured / align)) * align)
    # Round total nsteps so (reset_step + measured) is aligned to align_multiple
    total = int(math.ceil((rstep + measured) / align)) * align
    measured_eff = total - rstep
    est_fast_s = measured_eff * dt_fs * 0.0864 / fast_arm_ns_per_day
    while est_fast_s < min_measured_s:
        total += align
        measured_eff = total - rstep
        est_fast_s = measured_eff * dt_fs * 0.0864 / fast_arm_ns_per_day
    return {
        "reset_step": rstep,
        "nsteps": total,
        "measured_steps": measured_eff,
        "align_multiple": align,
        "dt_fs": dt_fs,
        "estimated_fast_measured_s": round(est_fast_s, 3),
    }


def expected_output_counts(
    profile: str,
    nsteps: int,
    *,
    init_step: int = 0,
    include_terminal_unaligned: bool = True,
) -> dict[str, Any]:
    """Compute exact expected EDR, XTC, and thermodynamic log block counts (section 12).

    Counts include the initial record at init_step (when init_step == 0 or aligned) and
    the aligned terminal step (plus unaligned terminal if include_terminal_unaligned).
    """
    if profile not in PROFILE_INTERVALS:
        raise ValueError(f"Unknown CG profile {profile!r}; expected 'A' or 'B'")
    if nsteps < 0 or init_step < 0:
        raise ValueError("nsteps and init_step must be non-negative")
    iv = PROFILE_INTERVALS[profile]
    end_step = init_step + nsteps

    def count_stride(stride: int) -> int:
        first = ((init_step + stride - 1) // stride) * stride
        if first > end_step:
            cnt = 0
        else:
            cnt = ((end_step - first) // stride) + 1
        if include_terminal_unaligned and (end_step % stride != 0):
            cnt += 1
        return cnt

    return {
        "profile": profile,
        "init_step": init_step,
        "nsteps": nsteps,
        "end_step": end_step,
        "edr_records": count_stride(iv["nstenergy"]),
        "xtc_frames": count_stride(iv["nstxout_compressed"]),
        "log_blocks": count_stride(iv["nstlog"]),
        "samples_per_edr_interval": iv["nstenergy"] // iv["nstcalcenergy"],
    }


def expected_output_steps(profile: str, nsteps: int, init_step: int = 0) -> dict[str, list[int]]:
    """Return exact sorted scheduled absolute steps for EDR, XTC, and log (small/G3 runs)."""
    if nsteps > 500_000 and nsteps // PROFILE_INTERVALS[profile]["nstenergy"] > 10000:
        raise ValueError("Use expected_output_counts() for very large runs")
    iv = PROFILE_INTERVALS[profile]
    end_step = init_step + nsteps

    def steps_for(stride: int) -> list[int]:
        first = ((init_step + stride - 1) // stride) * stride
        out = list(range(first, end_step + 1, stride)) if first <= end_step else []
        if not out or out[-1] != end_step:
            out.append(end_step)
        return out

    return {
        "edr": steps_for(iv["nstenergy"]),
        "xtc": steps_for(iv["nstxout_compressed"]),
        "log": steps_for(iv["nstlog"]),
    }


def project_host_capacity(
    matrix: dict[str, Any],
    host: str,
    pilot_ns_per_day: dict[tuple[str, str] | str, float],
    *,
    startup_s_per_unit: float = 10.0,
    reset_s_per_timing_unit: float = 2.0,
    setup_copy_test_h: float = 2.5,
    contingency_frac: float = 0.25,
    target_fast_s: float = 45.0,
) -> dict[str, Any]:
    """Section 20 go/no-go wall-time projection for a single host in hours."""
    if host not in matrix["hosts"]:
        raise ValueError(f"Unknown host {host!r}")
    hmeta = matrix["hosts"][host]
    units = filter_schedule(matrix, host=host)

    def lookup_rate(sys_id: str, arm: str) -> float:
        for key in ((sys_id, arm), f"{sys_id}:{arm}", sys_id, "*"):
            if key in pilot_ns_per_day:
                val = float(pilot_ns_per_day[key])
                if val <= 0:
                    raise ValueError(f"Non-positive pilot rate for {key}: {val}")
                return val
        raise KeyError(f"Missing pilot ns/day for ({sys_id}, {arm}) on host {host}")

    compute_h = 0.0
    by_track_h: dict[str, float] = defaultdict(float)
    # Precompute fastest arm rate per timing block
    fast_by_group: dict[tuple[str, str], float] = {}
    for u in units:
        if u["ns_per_process"] is None:
            r = lookup_rate(u["system"], u["arm"])
            gk = (u["track"], u["system"])
            fast_by_group[gk] = max(fast_by_group.get(gk, 0.0), r)

    for u in units:
        rate = lookup_rate(u["system"], u["arm"])
        if u["ns_per_process"] is not None:
            run_s = (float(u["ns_per_process"]) * 24.0 / rate) * 3600.0
            unit_s = startup_s_per_unit + run_s
        else:
            fast = fast_by_group[(u["track"], u["system"])]
            # Equal step count: slower arm takes target_fast_s * (fast / rate)
            min_win = target_fast_s * (fast / rate)
            if u["track"] == "sparse":
                # 1M steps at 20 fs = 20 ns minimum
                min_win = max(min_win, (20.0 * 24.0 / rate) * 3600.0)
            unit_s = startup_s_per_unit + reset_s_per_timing_unit + min_win
        unit_h = unit_s / 3600.0
        compute_h += unit_h
        by_track_h[u["track"]] += unit_h

    subtotal_h = compute_h + setup_copy_test_h
    total_with_contingency_h = subtotal_h * (1.0 + contingency_frac)
    window_h = float(hmeta["window_h"])
    return {
        "host": host,
        "gpu": hmeta["gpu"],
        "rented_gpus": hmeta["rented_gpus"],
        "window_h": window_h,
        "units": len(units),
        "compute_h": round(compute_h, 3),
        "setup_copy_test_h": round(setup_copy_test_h, 3),
        "subtotal_h": round(subtotal_h, 3),
        "contingency_frac": contingency_frac,
        "total_with_contingency_h": round(total_with_contingency_h, 3),
        "margin_h": round(window_h - total_with_contingency_h, 3),
        "fits_window": total_with_contingency_h <= window_h,
        "by_track_h": {k: round(v, 3) for k, v in sorted(by_track_h.items())},
        "note": "Projection from supplied pilot rates only; never cite as measured results.",
    }


def export_speed_input_skeleton(matrix: dict[str, Any], out_path: Path | None = None) -> str:
    """Emit the 240-row speed-input.csv template matching figure-kit/speed-input.csv."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(SPEED_INPUT_COLS), lineterminator="\n")
    writer.writeheader()
    for r in matrix["schedule"]:
        if r["track"] == "speed":
            writer.writerow({"id": r["id"], "state": "PLANNED"})
    text = buf.getvalue()
    if out_path is not None:
        atomic_write_text(out_path, text)
    return text


def check_authorization(
    requested_gpus: int = 0,
    estimated_usd: float = 0.0,
    label: str = "",
    lease_path: Path = LEASE_PUB_PATH,
) -> dict[str, Any]:
    """Fail-closed authorization check against VAST_LEASE_PUB.json ONLY.

    Never reads VAST_LEASE.json or VAST_LEASE_VAL.json (cross-track isolation).
    """
    if lease_path.name in ("VAST_LEASE.json", "VAST_LEASE_VAL.json"):
        raise PermissionError(f"Cross-track isolation violation: refusing to read {lease_path.name}")
    if not lease_path.is_file():
        return {
            "authorized": False,
            "gpu_rental_authorized": False,
            "offline_only": True,
            "lease_present": False,
            "budget_status": "ABSENT",
            "budget_usd_authorized": 0.0,
            "cumulative_spend_usd": 0.0,
            "max_active_gpus_authorized": 0,
            "active_gpus": 0,
            "reason": "VAST_LEASE_PUB.json absent (Phase 0 offline mode: $0.00 / 0 GPUs authorized)",
        }
    data = json.loads(lease_path.read_text(encoding="utf-8"))
    budget = float(data.get("budget_usd_authorized", 0.0))
    spent = float(data.get("cumulative_spend_usd", 0.0))
    max_gpus = int(data.get("max_active_gpus_authorized", 0))
    active = data.get("active_instances") or []
    active_gpus = sum(
        (0 if str(x.get("state") or "").lower() in ("stopped", "exited", "destroyed") else int(x.get("num_gpus", 1)))
        if isinstance(x, dict) else 1
        for x in active
    )
    prefix = str(data.get("label_prefix") or REQUIRED_LABEL_PREFIX)
    budget_status = str(data.get("budget_status") or "").upper()
    neon_go_flag = data.get("neon_go_approved")
    lease_approved = (
        budget_status == "APPROVED"
        and max_gpus > 0
        and budget > 0.0
        and (neon_go_flag is not False)
    )
    reasons: list[str] = []
    if budget_status != "APPROVED":
        reasons.append(f"budget_status={budget_status or 'UNSET'}!=APPROVED")
    if max_gpus <= 0:
        reasons.append(f"max_active_gpus_authorized={max_gpus}<=0")
    if budget <= 0.0:
        reasons.append(f"budget_usd_authorized={budget:.2f}<=0")
    if neon_go_flag is False:
        reasons.append("neon_go_approved=false")
    if requested_gpus > 0:
        if active_gpus + requested_gpus > max_gpus:
            reasons.append(f"active+requested_gpus={active_gpus + requested_gpus}>max_active_gpus_authorized={max_gpus}")
        if spent + estimated_usd > budget:
            reasons.append(f"spent+estimated_usd={spent + estimated_usd:.2f}>budget_usd_authorized={budget:.2f}")
        if not label:
            reasons.append(f"label required with prefix {prefix!r} when requested_gpus>0")
        elif not label.startswith(prefix):
            reasons.append(f"label={label!r} missing required prefix {prefix!r}")
    elif label and not label.startswith(prefix):
        reasons.append(f"label={label!r} missing required prefix {prefix!r}")
    authorized = lease_approved and len(reasons) == 0
    return {
        "authorized": authorized,
        "gpu_rental_authorized": authorized,
        "offline_only": not lease_approved,
        "lease_present": True,
        "budget_status": budget_status or None,
        "budget_usd_authorized": budget,
        "cumulative_spend_usd": spent,
        "max_active_gpus_authorized": max_gpus,
        "active_gpus": active_gpus,
        "reason": "ok" if not reasons else "; ".join(reasons),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify", help="Verify benchmark-matrix.json invariants.")

    p_q = sub.add_parser("queue", help="Export ordered execution queue for a filter.")
    p_q.add_argument("--by-day", type=int, choices=[3, 5], default=None)
    p_q.add_argument("--host", default=None)
    p_q.add_argument("--track", default=None)
    p_q.add_argument("--system", default=None)
    p_q.add_argument("--arm", default=None)
    p_q.add_argument("--out", type=Path, default=None)

    p_cap = sub.add_parser("capacity", help="Project section 20 host wall time from pilot JSON.")
    p_cap.add_argument("--host", required=True)
    p_cap.add_argument("--pilots", type=Path, required=True, help="JSON mapping 'SYS:ARM' or 'SYS' -> ns/day.")
    p_cap.add_argument("--setup-h", type=float, default=2.5)

    p_sk = sub.add_parser("speed-skeleton", help="Write 240-row speed-input.csv skeleton.")
    p_sk.add_argument("--out", type=Path, required=True)

    sub.add_parser("auth-status", help="Check VAST_LEASE_PUB.json authorization state.")

    args = ap.parse_args()
    matrix = load_matrix()

    if args.cmd == "verify":
        res = verify_matrix_invariants(matrix)
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "queue":
        rows = filter_schedule(matrix, by_day=args.by_day, host=args.host, track=args.track, system=args.system, arm=args.arm)
        payload = {"count": len(rows), "groups": ordered_groups(rows)}
        if args.out:
            write_json(args.out, payload)
            print(f"Wrote {len(rows)} units in {len(payload['groups'])} groups to {args.out}")
        else:
            print(json.dumps({"count": len(rows), "group_count": len(payload["groups"])}, indent=2))
        return 0
    if args.cmd == "capacity":
        pilots = json.loads(args.pilots.read_text(encoding="utf-8"))
        res = project_host_capacity(matrix, args.host, pilots, setup_copy_test_h=args.setup_h)
        print(json.dumps(res, indent=2))
        return 0 if res["fits_window"] else 1
    if args.cmd == "speed-skeleton":
        export_speed_input_skeleton(matrix, args.out)
        print(f"Wrote {args.out}")
        return 0
    if args.cmd == "auth-status":
        print(json.dumps(check_authorization(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
