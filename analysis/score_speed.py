#!/usr/bin/env python3
"""Paired speed, cost/energy, H4a strong-scaling, and H4b replica-throughput scorer.

Implements GROMACS-validation.md sections 18 and 19:
  - 6-block paired geometric mean speedup exp(mean ln ri) with two-sided 95% t CI
    (t = 2.5705818356, df = 5, matching figure-kit/add_results.py).
  - Qualified gain requires low95 > 1.05 AND science == 'PASS' (separate flag low95 >= 5.0).
  - Whole-process gain (process_s), us/step, ns/day, particle-steps/s, J/ns, $/us,
    and optional ESS/day (only when science == 'PASS').
  - Separate P/S and P/Smax ratios when Smax differs from S (or pilot-only flag).
  - H4a strong scaling (Qg, Qg/Q1, Qg/(g*Q1), OOM-safe with labeled alternative reference).
  - H4b independent replica throughput (Qg = 86400 * sum_ns / (latest_end - earliest_start),
    whole-node cost + counterfactual per-active-card sensitivity, incomplete batch flagging).
  - R3 exploratory 3-block ablations (S, T, P-graph, P-direct).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import sys
from typing import Any

from scipy.stats import t as student_t

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import STABLE_RELEASE, is_sha256_hex, load_matrix, write_json  # noqa: E402
from thresholds import (  # noqa: E402
    SPEED_5X_LOWER_CI,
    SPEED_BLOCKS_REQUIRED,
    SPEED_MIN_MEASURED_S,
    SPEED_MIN_RESET_STEP,
    SPEED_QUALIFIED_LOWER_CI,
    T_CRIT_95_DF5,
)


def step_invariant_config_signature(
    receipt_path: str | Path | None,
    *,
    base_dir: Path | None = None,
) -> str | None:
    """Compute a SHA-256 signature of a receipt's runtime configuration ignoring path and step-count flags.

    Returns None if the receipt cannot be read or lacks argv/build metadata so callers never relax
    config consistency checks without verifying the raw receipt on disk.
    """
    if not receipt_path:
        return None
    raw_p = Path(receipt_path)
    p: Path | None = None
    if raw_p.is_absolute():
        if raw_p.is_file():
            p = raw_p
    else:
        candidates: list[Path] = []
        if base_dir is not None:
            candidates.append(base_dir / raw_p)
        candidates.extend([raw_p, REPO_ROOT / raw_p])
        for cand in candidates:
            if cand.is_file():
                p = cand
                break
    if p is None:
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    argv = rec.get("argv")
    if not isinstance(argv, list) or len(argv) < 2:
        return None
    norm_argv: list[str] = []
    skip_next = False
    for tok in argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("-s", "-deffnm", "-cpi", "-cpo", "-n", "-g", "-e", "-x", "-c", "-nsteps", "-resetstep"):
            skip_next = True
            continue
        norm_argv.append(str(tok))
    env_diff = rec.get("env_diff")
    env_norm = dict(sorted((str(k), str(v)) for k, v in env_diff.items())) if isinstance(env_diff, dict) else {}
    payload = {
        "arm": str(rec.get("arm") or ""),
        "release": str(rec.get("release") or ""),
        "build_hash": str(rec.get("build_hash") or ""),
        "libgromacs_hash": str(rec.get("libgromacs_hash") or ""),
        "path_actual": str(rec.get("path_actual") or ""),
        "stock_winner_label": str(rec.get("stock_winner_label") or ""),
        "argv_flags": norm_argv,
        "env_diff": env_norm,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _geom_paired_ci95(ratios: list[float]) -> tuple[float, float, float]:
    n = len(ratios)
    if n < 2:
        raise ValueError("Need at least 2 paired ratios")
    if any(r <= 0 or not math.isfinite(r) for r in ratios):
        raise ValueError("Ratios must be positive and finite")
    z = [math.log(r) for r in ratios]
    m = st.mean(z)
    sd = st.stdev(z)
    tcrit = T_CRIT_95_DF5 if n == 6 else float(student_t.ppf(0.975, n - 1))
    hw = tcrit * sd / math.sqrt(n)
    return math.exp(m), math.exp(m - hw), math.exp(m + hw)


def score_speed_cells(
    ledger_rows: list[dict[str, Any]],
    *,
    matrix: dict[str, Any] | None = None,
    science_verdicts: dict[tuple[str, str], str] | None = None,
    smax_rates: dict[tuple[str, str], dict[str, Any]] | None = None,
    ess_per_day_map: dict[tuple[str, str], float] | None = None,
    receipt_base_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Score all 20 scheduled (host, system) primary 6-block speed cells."""
    m = matrix if matrix is not None else load_matrix()
    sched_speed = [r for r in m["schedule"] if r["track"] == "speed"]
    verdicts = science_verdicts or {}
    smax_map = smax_rates or {}
    ess_map = ess_per_day_map or {}

    attempts_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ledger_rows:
        if row.get("track") == "speed" and int(row.get("attempt", 0)) > 0:
            attempts_by_id[row["id"]].append(row)

    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for u in sched_speed:
        cells[(u["host"], u["system"])].append(u)

    out: list[dict[str, Any]] = []
    for (host, sys_id), units in cells.items():
        hmeta = m["hosts"][host]
        fmeta = m["fixtures"][sys_id]
        n_part = fmeta.get("expected_particles")
        dt_fs = float(fmeta["dt_fs"])
        node_usd_h = float(hmeta["rented_gpus"]) * float(hmeta["illustrative_USD_per_gpu_h"])
        total_attempts = sum(len(attempts_by_id.get(u["id"], [])) for u in units)

        chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for u in units:
            valids = [r for r in attempts_by_id.get(u["id"], []) if str(r.get("state")) in ("VALID", "PASS", "OK")]
            if valids:
                chosen.append((u, sorted(valids, key=lambda x: int(x["attempt"]))[-1]))

        summary: dict[str, Any] = {
            "host": host,
            "gpu": hmeta["gpu"],
            "gpu_count": hmeta["rented_gpus"],
            "system": sys_id,
            "dt_fs": dt_fs,
            "expected_particles": n_part,
            "attempts": total_attempts,
            "completed_valid": len(chosen),
            "decision": "INCOMPLETE",
            "science": verdicts.get((host, sys_id), "PENDING"),
            "meets_5x": False,
            "release": STABLE_RELEASE,
            "errors": [],
        }
        if len(chosen) != 2 * SPEED_BLOCKS_REQUIRED:
            out.append(summary)
            continue

        # Verify cell-wide pairing invariants (exact release, hardware, TPR, and dt_fs;
        # allow different measured_steps/reset_step across arms or blocks when each leg
        # meets SPEED_MIN_RESET_STEP & SPEED_MIN_MEASURED_S via PI short-stock protocol,
        # normalizing paired block ratios by exact per-row throughput rate).
        errs: list[str] = []
        for field in ("release", "gpu_uuid_hash", "tpr_hash"):
            if len({str(r.get(field)) for _, r in chosen}) != 1:
                errs.append(f"mixed_{field}")
        equal_steps = (
            len({str(r.get("measured_steps")) for _, r in chosen}) == 1
            and len({str(r.get("reset_step")) for _, r in chosen}) == 1
        )
        sample = chosen[0][1]
        if str(sample.get("release")) != STABLE_RELEASE:
            errs.append("release_mismatch")
        if not is_sha256_hex(str(sample.get("tpr_hash") or "")):
            errs.append("invalid_tpr_hash")

        pairs: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
        configs: dict[str, set[str]] = defaultdict(set)
        role_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for u, r in chosen:
            is_s = u["arm"] == "S"
            role = "S" if is_s else "P"
            ms, ps = float(r["measured_s"]), float(r["process_s"])
            r_msteps = int(r.get("measured_steps", 0))
            r_rstep = int(r.get("reset_step", 0))
            if r_rstep < SPEED_MIN_RESET_STEP:
                errs.append(f"reset_step_lt_5000:{u['id']}")
            if r_msteps <= 0:
                errs.append(f"bad_measured_steps:{u['id']}")
            if ms < SPEED_MIN_MEASURED_S or ps < ms or not (math.isfinite(ms) and math.isfinite(ps)):
                errs.append(f"bad_duration:{u['id']}")
            if is_s and str(r.get("stock_winner_verified")).lower() != "yes":
                errs.append(f"unverified_stock_winner:{u['id']}")
            if is_s and r.get("path_actual") != "stock_gpu":
                errs.append(f"bad_path:{u['id']}")
            if (not is_s) and r.get("path_actual") != "native_graph":
                errs.append(f"bad_path:{u['id']}")
            configs[role].add(str(r.get("config_sha256") or ""))
            role_rows[role].append(r)
            pairs[int(u["block"])][role] = r
        config_ok = True
        for role, cfgs in configs.items():
            if len(cfgs) == 1:
                continue
            if not equal_steps:
                sigs = {
                    step_invariant_config_signature(rr.get("receipt_path"), base_dir=receipt_base_dir)
                    for rr in role_rows[role]
                }
                if None not in sigs and len(sigs) == 1:
                    continue
            config_ok = False
        if (not config_ok) or len(pairs) != SPEED_BLOCKS_REQUIRED:
            errs.append("config_or_block_pairing_invalid")
        if errs:
            summary["decision"] = "INVALID"
            summary["errors"] = errs
            out.append(summary)
            continue

        ri_steady: list[float] = []
        ri_whole: list[float] = []
        s_rates: list[float] = []
        p_rates: list[float] = []
        s_sps_list: list[float] = []
        p_sps_list: list[float] = []
        s_j_ns: list[float] = []
        p_j_ns: list[float] = []
        s_msteps_all: list[int] = []
        p_msteps_all: list[int] = []
        for blk in sorted(pairs):
            rs, rp = pairs[blk]["S"], pairs[blk]["P"]
            ts, tp = float(rs["measured_s"]), float(rp["measured_s"])
            ws, wp = float(rs["process_s"]), float(rp["process_s"])
            ms_s, ms_p = int(rs["measured_steps"]), int(rp["measured_steps"])
            rst_s, rst_p = int(rs["reset_step"]), int(rp["reset_step"])
            s_msteps_all.append(ms_s)
            p_msteps_all.append(ms_p)
            rate_s = ms_s / ts
            rate_p = ms_p / tp
            s_sps_list.append(rate_s)
            p_sps_list.append(rate_p)
            ri_steady.append(rate_p / rate_s)
            if equal_steps:
                ri_whole.append(ws / wp)
            else:
                # Exact step-normalized whole-process throughput ratio (reduces to ws/wp when steps equal)
                whole_rate_s = (ms_s + rst_s) / ws
                whole_rate_p = (ms_p + rst_p) / wp
                ri_whole.append(whole_rate_p / whole_rate_s)
            s_rates.append(ms_s * dt_fs * 0.0864 / ts)
            p_rates.append(ms_p * dt_fs * 0.0864 / tp)
            ns_leg_s = ms_s * dt_fs * 1e-6
            ns_leg_p = ms_p * dt_fs * 1e-6
            if rs.get("gpu_J") not in ("", None) and ns_leg_s > 0:
                s_j_ns.append(float(rs["gpu_J"]) / ns_leg_s)
            if rp.get("gpu_J") not in ("", None) and ns_leg_p > 0:
                p_j_ns.append(float(rp["gpu_J"]) / ns_leg_p)

        msteps = int(sample["measured_steps"]) if equal_steps else int(st.median(p_msteps_all))
        gain, lo95, hi95 = _geom_paired_ci95(ri_steady)
        wgain, wlo95, whi95 = _geom_paired_ci95(ri_whole)
        s_med = float(st.median(s_rates))
        p_med = float(st.median(p_rates))
        sci = verdicts.get((host, sys_id), "SCREEN")
        decision = "QUALIFIED" if (lo95 > SPEED_QUALIFIED_LOWER_CI and sci == "PASS") else "TIMING ONLY"
        smax_info = smax_map.get((host, sys_id))
        smax_ns = float(smax_info["ns_per_day"]) if (smax_info and smax_info.get("ns_per_day")) else None

        summary.update({
            "decision": decision,
            "science": sci,
            "meets_5x": bool(lo95 >= SPEED_5X_LOWER_CI and sci == "PASS"),
            "meets_5x_timing_only": bool(lo95 >= SPEED_5X_LOWER_CI),
            "step_matching": "equal_steps" if equal_steps else "rate_normalized_short_stock",
            "measured_steps": msteps,
            "S_measured_steps_range": [min(s_msteps_all), max(s_msteps_all)],
            "P_measured_steps_range": [min(p_msteps_all), max(p_msteps_all)],
            "reset_step": int(sample["reset_step"]),
            "per_block_ri": ri_steady,
            "gain": gain,
            "low95": lo95,
            "high95": hi95,
            "whole_gain": wgain,
            "whole_low95": wlo95,
            "whole_high95": whi95,
            "S_ns_per_day_median": s_med,
            "P_ns_per_day_median": p_med,
            "S_ns_per_day_range": [min(s_rates), max(s_rates)],
            "P_ns_per_day_range": [min(p_rates), max(p_rates)],
            "S_us_per_step_median": 86400.0 * dt_fs / s_med,
            "P_us_per_step_median": 86400.0 * dt_fs / p_med,
            "S_particle_steps_per_s": (n_part * float(st.median(s_sps_list))) if n_part else None,
            "P_particle_steps_per_s": (n_part * float(st.median(p_sps_list))) if n_part else None,
            "S_J_per_ns_median": float(st.median(s_j_ns)) if s_j_ns else None,
            "P_J_per_ns_median": float(st.median(p_j_ns)) if p_j_ns else None,
            "S_usd_per_us": 24000.0 * node_usd_h / s_med,
            "P_usd_per_us": 24000.0 * node_usd_h / p_med,
            "Smax_ns_per_day": smax_ns,
            "Smax_status": (smax_info.get("status") if smax_info else None),
            "P_over_Smax": (p_med / smax_ns) if smax_ns and smax_ns > 0 else None,
            # ESS/day only emitted for stable, equivalent (PASS) observables
            "ESS_per_day": ess_map.get((host, sys_id)) if sci == "PASS" else None,
        })
        out.append(summary)
    return out


def score_h4a_strong_scaling(
    records: list[dict[str, Any]],
    *,
    node_usd_per_h: float = 4 * 3.40,
) -> list[dict[str, Any]]:
    """Score H4a stock strong scaling (1/2/4 GPUs). Each rec: system, active_gpus, state, ns_per_day, peak_MiB."""
    by_sys_g: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    systems: set[str] = set()
    for r in records:
        by_sys_g[(r["system"], int(r["active_gpus"]))].append(r)
        systems.add(r["system"])

    out: list[dict[str, Any]] = []
    for sys_id in sorted(systems):
        meds: dict[int, float | None] = {}
        statuses: dict[int, str] = {}
        for g in (1, 2, 4):
            items = by_sys_g.get((sys_id, g), [])
            vals = [float(x["ns_per_day"]) for x in items if x.get("state") in ("VALID", "PASS", "OK") and x.get("ns_per_day")]
            if vals:
                meds[g] = float(st.median(vals))
                statuses[g] = "VALID"
            elif any(x.get("state") == "OOM" for x in items):
                meds[g] = None
                statuses[g] = "OOM"
            elif items:
                meds[g] = None
                statuses[g] = str(items[-1].get("state", "MISSING"))
            else:
                meds[g] = None
                statuses[g] = "MISSING"
        # Reference Q1 = g=1 if available; else smallest available g explicitly labeled
        ref_g = next((g for g in (1, 2, 4) if meds[g] is not None), None)
        ref_q = meds[ref_g] if ref_g is not None else None
        for g in (1, 2, 4):
            q = meds[g]
            if q is not None and ref_q is not None and ref_g is not None:
                speedup = q / ref_q
                eff = q / ((g / ref_g) * ref_q)
                cost = 24000.0 * node_usd_per_h / q
            else:
                speedup = None
                eff = None
                cost = None
            out.append({
                "system": sys_id,
                "mode": "one trajectory",
                "active_gpus": g,
                "state": statuses[g],
                "ns_per_day_median": q,
                "ref_gpu_count": ref_g,
                "ref_is_alt": bool(ref_g is not None and ref_g != 1),
                "speedup": speedup,
                "efficiency": eff,
                "whole_node_usd_per_us": cost,
            })
    return out


def score_h4b_replicas(
    batches: list[dict[str, Any]],
    *,
    rented_node_gpus: int = 4,
    usd_per_gpu_h: float = 3.40,
) -> list[dict[str, Any]]:
    """Score H4b independent replica batches (section 19).

    Each batch expects: id, system, arm, active_gpus, block, jobs: list[{ok, completed_ns, t_start_s, t_end_s}].
    """
    node_usd_h = rented_node_gpus * usd_per_gpu_h
    scored: list[dict[str, Any]] = []
    q1_by_sys_arm: dict[tuple[str, str], list[float]] = defaultdict(list)

    for b in batches:
        g = int(b["active_gpus"])
        jobs = b["jobs"]
        if len(jobs) != g or not all(j.get("ok") for j in jobs):
            scored.append({
                "id": b["id"], "system": b["system"], "arm": b["arm"], "active_gpus": g,
                "block": b["block"], "state": "INCOMPLETE", "Qg_ns_per_day": None,
                "failed_jobs": sum(1 for j in jobs if not j.get("ok")),
            })
            continue
        t_start = min(float(j["t_start_s"]) for j in jobs)
        t_end = max(float(j["t_end_s"]) for j in jobs)
        span_s = t_end - t_start
        sum_ns = sum(float(j["completed_ns"]) for j in jobs)
        if span_s <= 0:
            raise ValueError(f"Non-positive batch span in {b['id']}")
        qg = 86400.0 * sum_ns / span_s
        latencies = [float(j["t_end_s"]) - float(j["t_start_s"]) for j in jobs]
        if g == 1:
            q1_by_sys_arm[(b["system"], b["arm"])].append(qg)
        scored.append({
            "id": b["id"],
            "system": b["system"],
            "arm": b["arm"],
            "active_gpus": g,
            "block": b["block"],
            "mode": "replicas",
            "state": "VALID",
            "Qg_ns_per_day": qg,
            "batch_span_s": span_s,
            "median_job_s": float(st.median(latencies)),
            "slowest_job_s": max(latencies),
            "job_spread_s": max(latencies) - min(latencies),
            "whole_node_usd_per_us": 24000.0 * node_usd_h / qg,
            "counterfactual_active_card_usd_per_us": 24000.0 * (g * usd_per_gpu_h) / qg,
        })

    for row in scored:
        if row["state"] == "VALID":
            q1_vals = q1_by_sys_arm.get((row["system"], row["arm"]), [])
            if q1_vals:
                q1 = float(st.median(q1_vals))
                row["efficiency"] = row["Qg_ns_per_day"] / (row["active_gpus"] * q1)
            else:
                row["efficiency"] = None
    return scored


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", type=Path, required=True, help="Path to release/ledger.csv.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--verdicts", type=Path, default=None)
    args = ap.parse_args()
    with open(args.ledger, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    verdicts: dict[tuple[str, str], str] = {}
    if args.verdicts and args.verdicts.is_file():
        for k, v in json.loads(args.verdicts.read_text(encoding="utf-8")).items():
            h, s = k.split(":", 1)
            verdicts[(h, s)] = str(v)
    cells = score_speed_cells(
        rows,
        science_verdicts=verdicts,
        receipt_base_dir=args.ledger.resolve().parent.parent,
    )
    write_json(args.out, {"schema": "nova.speed_score.1", "cells": cells})
    complete = sum(1 for c in cells if c["completed_valid"] == 12)
    print(f"SPEED scored {complete}/{len(cells)} complete cells -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
