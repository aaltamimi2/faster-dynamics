#!/usr/bin/env python3
"""Executable S/Smax stock tuning sweep, P pilot, and section 20 Go/No-Go driver.

Implements GROMACS-validation.md sections 17, 18, 20, and 26:
  1. Screen admissible stock 2026.4 GPU configurations (build_stock_tuning_grid).
     Retains every valid, fallback, and rejected pilot record.
  2. Confirm top 2 legal finalists (+ Smax if distinct) with 3 independent replicates each.
  3. If top 2 confirmation medians are within 2%, run 3 extra confirmations on each (total 6)
     and re-select winner by all 6 medians.
  4. Run native P pilot(s) under the locked CPU budget, resolve section 18 timing step counts,
     and write pilots.json, s_winner.json, pilot_rates.json, and go_nogo_capacity.json.

Supports --dry-run (plan only) and --from-pilots (offline re-selection from saved JSON).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    PROFILE_INTERVALS,
    STABLE_RELEASE,
    atomic_write_text,
    config_sha256,
    load_matrix,
    scan_text_for_privacy,
    write_json,
)
from nova_plan import project_host_capacity, resolve_timing_steps  # noqa: E402
from nova_remote_runner import (  # noqa: E402
    LaunchSpec,
    assert_execution_allowed,
    build_native_p_spec,
    build_stock_tuning_grid,
    parse_mdrun_log,
    select_stock_winner,
)


def _exec_pilot(
    spec: LaunchSpec,
    wdir: Path,
    *,
    phase: str,
    dt_fs: float,
    measured_steps: int,
    rep_index: int,
) -> dict[str, Any]:
    wdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k in spec.env_unset:
        env.pop(k, None)
    env.update(spec.env_set)
    proc = subprocess.run(list(spec.argv), cwd=str(wdir), env=env, capture_output=True, text=True, check=False)
    atomic_write_text(wdir / "stdout.txt", proc.stdout)
    atomic_write_text(wdir / "stderr.txt", proc.stderr)
    log_path = wdir / "md.log"
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else (proc.stdout + proc.stderr)
    parsed = parse_mdrun_log(log_txt, dt_fs=dt_fs, measured_steps=measured_steps)
    wall_s = parsed.get("wall_s") or 0.0
    ns_day = parsed.get("ns_per_day_log")
    if ns_day is None and wall_s > 0:
        ns_day = measured_steps * dt_fs * 0.0864 / wall_s
    is_native = spec.arm.startswith("P")
    gpu_nb_ok = (parsed["actual_path"] == "native_graph") if is_native else bool(parsed["gpu_selected"] and parsed["tasks"].get("nb") != "CPU")
    valid = (proc.returncode == 0) and parsed["finished"] and (not parsed["fatals"]) and gpu_nb_ok and (ns_day is not None and ns_day > 0)
    reason = "ok"
    if not valid:
        if proc.returncode != 0:
            reason = f"rc={proc.returncode}"
        elif not gpu_nb_ok:
            reason = f"no_gpu_nb:{parsed['actual_path']}"
        elif parsed["fatals"]:
            reason = "fatal_error"
        elif not parsed["finished"]:
            reason = "not_finished"
        else:
            reason = "missing_rate"
    return {
        "arm": spec.arm,
        "label": spec.label,
        "phase": phase,
        "rep": rep_index,
        "offload_rank": spec.offload_rank,
        "rc": proc.returncode,
        "valid": valid,
        "gpu_nb_confirmed": gpu_nb_ok,
        "actual_path": parsed["actual_path"],
        "tasks": parsed["tasks"],
        "cuda_graph_stock": parsed["cuda_graph_stock"],
        "pairlist": parsed["pairlist"],
        "measured_s": float(wall_s),
        "ns_per_day": float(ns_day) if ns_day is not None else None,
        "reason": reason,
        "env_set": spec.env_set,
        "argv_flags": list(spec.argv[1:]),
        "config_payload": spec.config_payload(release=STABLE_RELEASE, build_hash="0" * 64, libgromacs_hash="0" * 64),
    }


def run_tune_and_pilot(
    *,
    host: str,
    system: str,
    s_bin: str,
    tpr: Path,
    out_dir: Path,
    is_pme: bool = False,
    dt_fs: float = 20.0,
    profile: str = "B",
    screen_nsteps: int = 25000,
    confirm_nsteps: int = 75000,
    resetstep: int = 5000,
    screen_threads: tuple[int, ...] = (4, 8),
    allow_two_ranks: bool = True,
    p_bin: str | None = None,
    p_arms: tuple[str, ...] = (),
    p_ntomp: int = 8,
    min_screen_s: float = 5.0,
    min_confirm_s: float = 15.0,
    extra_pilot_rates: dict[str, float] | None = None,
    from_pilots: Path | None = None,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    screen_specs = build_stock_tuning_grid(
        s_bin, str(tpr), is_pme=is_pme, nsteps=screen_nsteps, resetstep=resetstep,
        screen_threads=screen_threads, allow_two_ranks_one_gpu=allow_two_ranks,
    )
    confirm_spec_map = {
        sp.label: sp
        for sp in build_stock_tuning_grid(
            s_bin, str(tpr), is_pme=is_pme, nsteps=confirm_nsteps, resetstep=resetstep,
            screen_threads=screen_threads, allow_two_ranks_one_gpu=allow_two_ranks,
        )
    }

    if from_pilots is not None and from_pilots.is_file():
        pilots = json.loads(from_pilots.read_text(encoding="utf-8"))
        sel = select_stock_winner(pilots, min_screen_s=min_screen_s, min_confirm_s=min_confirm_s)
        out = {
            "schema": "nova.tune_result.1",
            "mode": "from-pilots",
            "host": host,
            "system": system,
            "selection": sel,
            "pilots_count": len(pilots),
            "ok": bool(sel["ok"]),
        }
        write_json(out_dir / "s_winner.json", out)
        return out

    if dry_run or not execute_on_approved_host:
        rep = {
            "schema": "nova.tune_result.1",
            "mode": "dry-run",
            "host": host,
            "system": system,
            "screen_candidates": len(screen_specs),
            "candidate_labels": [s.label for s in screen_specs],
            "p_arms": list(p_arms),
            "ok": None,
        }
        write_json(out_dir / "s_winner.json", rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    pilots: list[dict[str, Any]] = []
    msteps_screen = max(1, screen_nsteps - resetstep)
    msteps_confirm = max(1, confirm_nsteps - resetstep)

    # Phase 1: screen
    for sp in screen_specs:
        rec = _exec_pilot(sp, out_dir / "screen" / sp.label, phase="screen", dt_fs=dt_fs, measured_steps=msteps_screen, rep_index=1)
        pilots.append(rec)

    sel1 = select_stock_winner(pilots, min_screen_s=min_screen_s, min_confirm_s=min_confirm_s)
    finalists = list(sel1.get("finalists_to_confirm") or [])
    if sel1.get("Smax") and sel1["Smax"]["label"] not in finalists:
        finalists.append(sel1["Smax"]["label"])

    # Phase 2: 3 confirmations each on finalists
    for lbl in finalists:
        sp = confirm_spec_map.get(lbl)
        if sp is None:
            continue
        for r in (1, 2, 3):
            pilots.append(_exec_pilot(sp, out_dir / "confirm" / f"{lbl}_r{r}", phase="confirm", dt_fs=dt_fs, measured_steps=msteps_confirm, rep_index=r))

    sel = select_stock_winner(pilots, min_screen_s=min_screen_s, min_confirm_s=min_confirm_s)

    # Phase 3: automatic 3 -> 6 tiebreak when top two are within 2%
    if not sel["ok"] and sel.get("reason") == "tiebreak_requires_6_confirmations_each":
        tb_labels = [sel["S"]["label"]]
        if sel.get("runner_up"):
            tb_labels.append(sel["runner_up"]["label"])
        for lbl in tb_labels:
            sp = confirm_spec_map[lbl]
            existing = sum(1 for p in pilots if p["phase"] == "confirm" and p["label"] == lbl and p["valid"])
            for r in range(existing + 1, 7):
                pilots.append(_exec_pilot(sp, out_dir / "confirm" / f"{lbl}_r{r}", phase="confirm", dt_fs=dt_fs, measured_steps=msteps_confirm, rep_index=r))
        sel = select_stock_winner(pilots, min_screen_s=min_screen_s, min_confirm_s=min_confirm_s)

    # Phase 4: optional native P pilot(s)
    p_pilots: dict[str, dict[str, Any]] = {}
    rates: dict[str, float] = dict(extra_pilot_rates or {})
    if sel.get("S") and sel["S"].get("median_ns_per_day"):
        rates[f"{system}:S"] = float(sel["S"]["median_ns_per_day"])
        rates[f"{system}:L"] = float(sel["S"]["median_ns_per_day"])  # conservative initial parity estimate for L
    if p_bin and p_arms and profile in PROFILE_INTERVALS:
        for arm in p_arms:
            sp_p = build_native_p_spec(p_bin, str(tpr), arm=arm, profile=profile, ntomp=p_ntomp, nsteps=confirm_nsteps, resetstep=resetstep)
            recs_p = [
                _exec_pilot(sp_p, out_dir / "p_pilot" / f"{arm}_r{r}", phase="confirm", dt_fs=dt_fs, measured_steps=msteps_confirm, rep_index=r)
                for r in (1, 2)
            ]
            pilots.extend(recs_p)
            ok_rates = [x["ns_per_day"] for x in recs_p if x["valid"] and x["ns_per_day"]]
            if ok_rates:
                med_p = float(st.median(ok_rates))
                rates[f"{system}:{arm}"] = med_p
                p_pilots[arm] = {
                    "median_ns_per_day": med_p,
                    "resolved_timing": resolve_timing_steps(med_p, dt_fs, profile=profile, track="speed"),
                    "config_sha256_placeholder": config_sha256(sp_p.config_payload(release=STABLE_RELEASE, build_hash="0" * 64, libgromacs_hash="0" * 64)),
                }

    write_json(out_dir / "pilots.json", pilots)
    write_json(out_dir / "pilot_rates.json", rates)

    capacity = None
    matrix = load_matrix()
    if host in matrix["hosts"]:
        try:
            capacity = project_host_capacity(matrix, host, rates)
            write_json(out_dir / "go_nogo_capacity.json", capacity)
        except KeyError:
            capacity = {"note": "Partial system rates only; supply all host systems in --extra-rates for full host Go/No-Go."}

    res = {
        "schema": "nova.tune_result.1",
        "mode": "executed",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": host,
        "system": system,
        "selection": sel,
        "p_pilots": p_pilots,
        "pilots_count": len(pilots),
        "capacity": capacity,
        "ok": bool(sel["ok"]),
    }
    if scan_text_for_privacy(json.dumps(res)):
        raise RuntimeError("Privacy leak in tune_result")
    write_json(out_dir / "s_winner.json", res)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--s-bin", required=True)
    ap.add_argument("--tpr", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pme", action="store_true")
    ap.add_argument("--dt-fs", type=float, default=20.0)
    ap.add_argument("--profile", default="B")
    ap.add_argument("--screen-nsteps", type=int, default=25000)
    ap.add_argument("--confirm-nsteps", type=int, default=75000)
    ap.add_argument("--resetstep", type=int, default=5000)
    ap.add_argument("--p-bin", default=None)
    ap.add_argument("--p-arms", nargs="*", default=[])
    ap.add_argument("--p-ntomp", type=int, default=8)
    ap.add_argument("--extra-rates", type=Path, default=None)
    ap.add_argument("--from-pilots", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()
    extra = json.loads(args.extra_rates.read_text(encoding="utf-8")) if (args.extra_rates and args.extra_rates.is_file()) else None
    rep = run_tune_and_pilot(
        host=args.host, system=args.system, s_bin=args.s_bin, tpr=args.tpr, out_dir=args.out,
        is_pme=args.pme, dt_fs=args.dt_fs, profile=args.profile,
        screen_nsteps=args.screen_nsteps, confirm_nsteps=args.confirm_nsteps, resetstep=args.resetstep,
        p_bin=args.p_bin, p_arms=tuple(args.p_arms), p_ntomp=args.p_ntomp,
        extra_pilot_rates=extra, from_pilots=args.from_pilots,
        execute_on_approved_host=args.execute_on_approved_host, dry_run=args.dry_run,
    )
    print(f"TUNE mode={rep['mode']} ok={rep['ok']} -> {args.out / 's_winner.json'}")
    return 0 if rep["ok"] in (True, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
