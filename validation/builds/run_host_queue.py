#!/usr/bin/env python3
"""Unattended, resume-safe host campaign loop for Track 3 (NOVA).

Consumes an ordered queue from src/nova_plan.py (or --host / --pilot-subset) and runs
units sequentially in (block, within_block) order on an approved remote host.

Safety & section 24 #1 invariants:
  - ZERO `vastai` calls anywhere.
  - Defaults to --dry-run; enforces assert_execution_allowed() (refuses local WSL
    unless --execute-on-approved-host and NOVA_ALLOW_LOCAL_MOCK=1).
  - Resume-safe attempt directories: runs/<id>/attempt_001/, attempt_002/, ...
    (NEVER overwrites any prior attempt directory).
  - At most 1 retry (max 2 attempts) on classified INFRA_FAULT only; NEVER retries
    FAIL (physics/gate/LINCS), OOM, UNSUPPORTED, or INVALID.
  - Background NVML sampling at 5 Hz (immediately hashes raw GPU UUIDs; gracefully
    skips/nulls when nvidia-smi is unavailable).
  - Deadman wall-time cutoff (--max-wall-s) and local disk-free check (--min-free-gb).
  - Optional periodic atomic R: sync via sync_to_r_archive() (disabled with --no-sync).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    STABLE_RELEASE,
    atomic_write_text,
    config_sha256,
    hash_identifier,
    load_matrix,
    scan_text_for_privacy,
    sha256_file,
    write_json,
)
from nova_plan import filter_schedule, ordered_groups  # noqa: E402
from nova_remote_runner import (  # noqa: E402
    LaunchSpec,
    assert_execution_allowed,
    build_h4b_replica_specs,
    build_receipt,
    execute_spec_barrier,
    integrate_nvml_csv,
    parse_mdrun_log,
    plan_unit_command,
    sync_to_r_archive,
)

TERMINAL_NONRETRYABLE: frozenset[str] = frozenset({
    "VALID", "PASS", "OK", "FAIL", "OOM", "UNSUPPORTED", "INVALID", "BLOCKED",
})
MAX_ATTEMPTS_INFRA = 2  # initial attempt + at most 1 retry on INFRA_FAULT

_OOM_RE = re.compile(
    r"out of memory|cudaErrorMemoryAllocation|std::bad_alloc|cannot allocate memory|OOMKilled",
    re.IGNORECASE,
)
_INFRA_RE = re.compile(
    r"NOVA_INFRA_FAULT|cudaErrorECCUncorrectable|cudaErrorDevicesUnavailable|cudaErrorLaunchTimeout|"
    r"cudaErrorNoDevice|cudaErrorInvalidDevice|NVRM: Xid|Input/output error|No space left on device|"
    r"Transport endpoint is not connected|Stale file handle|ECC error",
    re.IGNORECASE,
)


def classify_outcome(
    *,
    rc: int,
    parsed_log: dict[str, Any],
    stderr_text: str,
    unit: dict[str, Any],
    timed_out: bool = False,
) -> tuple[str, str]:
    """Classify a single engine attempt into (result, reason) per section 24 #1."""
    combined = stderr_text + "\n" + "\n".join(parsed_log.get("fatals", ()))
    if timed_out:
        return "INFRA_FAULT", "subprocess_timeout"
    if _OOM_RE.search(combined) or rc == 137 or rc == -9:
        return "OOM", f"oom_rc={rc}"
    if _INFRA_RE.search(combined) or rc in (-15, 143, -2, 130, -7, 135):
        return "INFRA_FAULT", f"infra_fault_rc={rc}"
    if "NOVA_UNSUPPORTED" in combined:
        return "UNSUPPORTED", "explicit_unsupported"
    if parsed_log.get("start_refused") or parsed_log.get("restart_refused"):
        return "INVALID", "native_start_or_restart_refused"
    if rc != 0:
        return "FAIL", f"nonzero_exit_rc={rc}"
    if parsed_log.get("fatals"):
        return "FAIL", "fatal_error_in_log"
    if not parsed_log.get("finished"):
        return "FAIL", "mdrun_not_finished"

    arm = str(unit["arm"])
    actual = str(parsed_log.get("actual_path") or "unknown")
    if arm.startswith("P") and not arm.endswith("-direct") and actual != "native_graph":
        return "INVALID", f"expected_native_graph_got_{actual}"
    if arm.startswith("P") and arm.endswith("-direct") and actual != "native_direct":
        return "INVALID", f"expected_native_direct_got_{actual}"
    if arm == "C03" and actual != "c03_sparse_ewald":
        return "INVALID", f"expected_c03_sparse_ewald_got_{actual}"
    if arm in ("S", "L", "S-NPT", "S-NVE", "S-NVE-half") and actual != "stock_gpu":
        return "INVALID", f"expected_stock_gpu_got_{actual}"
    return "VALID", "ok"


class NvmlBackgroundSampler:
    """5 Hz nvidia-smi CSV logger that immediately hashes GPU UUIDs and nulls gracefully if absent."""

    def __init__(self, out_csv: Path, *, interval_s: float = 0.2, nvidia_smi_bin: str = "nvidia-smi") -> None:
        self.out_csv = out_csv
        self.interval_s = max(0.05, float(interval_s))
        self.nvidia_smi_bin = nvidia_smi_bin
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        self.lines: list[str] = ["timestamp_s,gpu_uuid_hash,power_w,memory_mib,util_gpu,sm_clk_mhz,temp_c,throttle"]

    def _poll_once(self) -> list[str] | None:
        try:
            proc = subprocess.run(
                [
                    self.nvidia_smi_bin,
                    "--query-gpu=uuid,power.draw,memory.used,utilization.gpu,clocks.sm,temperature.gpu,clocks_throttle_reasons.active",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True, text=True, timeout=2.0, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        ts = f"{time.monotonic():.4f}"
        rows: list[str] = []
        for raw in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) < 3:
                continue
            gid = parts[0]
            if gid and not re.fullmatch(r"[0-9a-f]{64}", gid):
                gid = hash_identifier(gid, "gpu-uuid")
            rows.append(",".join([ts, gid, *parts[1:]]))
        return rows if rows else None

    def start(self) -> None:
        if shutil.which(self.nvidia_smi_bin) is None and not Path(self.nvidia_smi_bin).is_file():
            self.available = False
            return
        first = self._poll_once()
        if first is None:
            self.available = False
            return
        self.available = True
        self.lines.extend(first)

        def _loop() -> None:
            while not self._stop.wait(self.interval_s):
                sample = self._poll_once()
                if sample:
                    self.lines.extend(sample)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.available:
            return {"available": False, "gpu_J": None, "peak_MiB": None, "samples_total": 0}
        sample = self._poll_once()
        if sample:
            self.lines.extend(sample)
        text = "\n".join(self.lines) + "\n"
        atomic_write_text(self.out_csv, text)
        summary = integrate_nvml_csv(text)
        summary["available"] = True
        return summary


def inspect_unit_attempts(runs_dir: Path, unit_id: str) -> dict[str, Any]:
    """Inspect existing runs/<id>/attempt_* directories without mutating them."""
    udir = runs_dir / unit_id
    if not udir.is_dir():
        return {"count": 0, "next_attempt": 1, "latest_result": None, "terminal": False, "infra_exhausted": False}
    attempts: list[tuple[int, Path]] = []
    for child in sorted(udir.iterdir()):
        if not child.is_dir():
            continue
        m = re.fullmatch(r"attempt_(\d+)|(\d+)", child.name)
        if m:
            num = int(m.group(1) or m.group(2))
            attempts.append((num, child))
    if not attempts:
        return {"count": 0, "next_attempt": 1, "latest_result": None, "terminal": False, "infra_exhausted": False}
    attempts.sort(key=lambda x: x[0])
    last_num, last_dir = attempts[-1]
    rp = last_dir / "receipt.json"
    if rp.is_file():
        rec = json.loads(rp.read_text(encoding="utf-8"))
        res = str(rec.get("result") or "INVALID").upper()
    else:
        # Prior attempt died mid-flight before writing receipt; treat as INFRA_FAULT without overwriting it.
        res = "INFRA_FAULT"
    terminal = res in TERMINAL_NONRETRYABLE
    infra_exhausted = (res == "INFRA_FAULT") and (len(attempts) >= MAX_ATTEMPTS_INFRA)
    return {
        "count": len(attempts),
        "next_attempt": last_num + 1,
        "latest_result": res,
        "terminal": terminal,
        "infra_exhausted": infra_exhausted,
    }


def load_queue_units(
    matrix: dict[str, Any],
    *,
    queue_json: Path | None = None,
    host: str | None = None,
    by_day: int | None = None,
    pilot_subset: bool = False,
) -> list[dict[str, Any]]:
    """Return flat ordered list of scheduled units."""
    if queue_json is not None:
        data = json.loads(queue_json.read_text(encoding="utf-8"))
        if "groups" in data:
            units: list[dict[str, Any]] = []
            for g in data["groups"]:
                units.extend(sorted(g["units"], key=lambda x: (x["block"], x["within_block"], x["id"])))
            return units
        if "units" in data:
            return list(data["units"])
        raise ValueError(f"Unrecognized queue JSON layout in {queue_json}")
    if pilot_subset:
        rows = filter_schedule(matrix, host="R1", track="speed", system="B")
        return [u for g in ordered_groups(rows) for u in g["units"]]
    if not host:
        raise ValueError("Provide --queue-json, --host, or --pilot-subset")
    rows = filter_schedule(matrix, host=host, by_day=by_day)
    return [u for g in ordered_groups(rows) for u in g["units"]]


def _resolve_unit_launch(
    unit: dict[str, Any],
    matrix: dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, int, int, float, str]:
    """Resolve (barrier_items, tpr_path, nsteps, resetstep, dt_fs, stock_winner_verified)."""
    sys_id = unit["system"]
    arm = unit["arm"]
    track = unit["track"]
    fmeta = matrix["fixtures"][sys_id]
    profile = fmeta.get("profile") or "B"
    dt_fs = float(unit.get("dt_fs") or fmeta.get("dt_fs") or 20.0)
    bins = cfg.get("gmx_bins", {k: f"/workspace/install_{k}/bin/gmx" for k in ("S", "T", "P", "C03")})
    tprs = cfg.get("tprs", {})
    tpr_key = f"{sys_id}:seed_{unit['seed']}" if (unit.get("seed") and f"{sys_id}:seed_{unit['seed']}" in tprs) else sys_id
    tpr_path = str(tprs.get(tpr_key, f"/workspace/inputs/{sys_id}.tpr"))
    ntomp = int(cfg.get("ntomp", 8))

    timing_cfg = cfg.get("timing_steps", {}).get(f"{track}:{sys_id}") or cfg.get("timing_steps", {}).get(sys_id) or {}
    if unit.get("ns_per_process") is not None:
        nsteps = int(round(float(unit["ns_per_process"]) * 1_000_000.0 / dt_fs))
        resetstep = 0
    else:
        nsteps = int(timing_cfg.get("nsteps", 50000))
        resetstep = int(timing_cfg.get("reset_step", 20000 if track == "sparse" else 5000))

    s_winners = cfg.get("s_winners", {})
    s_win_verified = "yes" if (arm == "S" and (sys_id in s_winners or cfg.get("stock_winner_verified"))) else ""

    if track == "replicas" and int(unit.get("concurrent_processes", 1)) > 1:
        sv = list(unit["seed_vector"])
        rep_tprs = [str(tprs.get(f"{sys_id}:seed_{s}", tpr_path)) for s in sv]
        bin_p = bins["P"] if arm.startswith("P") else bins["S"]
        items = build_h4b_replica_specs(
            bin_p, rep_tprs, arm=arm, profile=profile, seed_vector=sv,
            cores_per_replica=ntomp, nsteps=nsteps, resetstep=resetstep,
        )
        return items, rep_tprs[0], nsteps, resetstep, dt_fs, s_win_verified

    spec = plan_unit_command(unit, matrix, gmx_bins=bins, tpr_path=tpr_path, ntomp=ntomp, nsteps=nsteps, resetstep=resetstep)
    # Apply tuned S winner flags/env when registered for this system
    if arm == "S" and sys_id in s_winners:
        sw = s_winners[sys_id]
        extra_flags = list(sw.get("flags", []))
        argv_base = [bins["S"], "mdrun", "-s", tpr_path, "-deffnm", "md", "-ntmpi", str(sw.get("ntmpi", 1)), "-ntomp", str(sw.get("ntomp", ntomp)), "-pin", "on", "-nsteps", str(nsteps)]
        if resetstep > 0:
            argv_base += ["-resetstep", str(resetstep)]
        argv_base += extra_flags
        env_set = dict(spec.env_set)
        env_set.update(sw.get("env_set", {}))
        env_set["OMP_NUM_THREADS"] = str(sw.get("ntomp", ntomp))
        spec = LaunchSpec("S", tuple(argv_base), env_set, tuple(k for k in spec.env_unset if k not in env_set), int(sw.get("offload_rank", spec.offload_rank)), str(sw.get("label", spec.label)))
    return [{"replica_index": 0, "spec": spec}], tpr_path, nsteps, resetstep, dt_fs, s_win_verified


def run_host_queue(
    *,
    units: list[dict[str, Any]],
    runs_dir: Path,
    cfg: dict[str, Any],
    summary_out: Path | None = None,
    host_label: str = "HOST",
    pilot_subset: bool = False,
    max_wall_s: float | None = None,
    wall_buffer_s: float = 0.0,
    min_free_gb: float = 2.0,
    unit_timeout_s: int | None = None,
    nvml_interval_s: float = 0.2,
    nvidia_smi_bin: str = "nvidia-smi",
    sync_every_n: int = 0,
    no_sync: bool = True,
    stage_tar_dir: Path | None = None,
    authorize_r_write: bool = False,
    r_base: Path = Path("/mnt/r/gmx5x-lab"),
    mount_checker: Callable[[], bool] | None = None,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
    matrix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute or dry-run an ordered list of units with resume, 1-retry infra fault, and guards."""
    m = matrix if matrix is not None else load_matrix()
    pilot_pointers = (
        {
            "g0": "validation/gates/run_g0.py",
            "g1": "validation/gates/run_g1.py",
            "g2": "validation/gates/run_g2.py",
            "g3": "validation/gates/run_g3.py",
            "tune": "validation/builds/run_pilot_and_tune.py",
            "prep_ab": "validation/inputs/prepare_ab_starts.sh",
        }
        if pilot_subset
        else None
    )

    if dry_run or not execute_on_approved_host:
        rep = {
            "schema": "nova.host_queue_summary.1",
            "mode": "dry-run",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": host_label,
            "pilot_subset": pilot_subset,
            "pilot_gate_pointers": pilot_pointers,
            "total_units": len(units),
            "unit_ids": [u["id"] for u in units],
            "executed_attempts": 0,
            "stop_reason": "dry_run",
        }
        leaks = scan_text_for_privacy(json.dumps(rep))
        if leaks:
            raise RuntimeError(f"Privacy leak in dry-run host_queue_summary: {leaks[:3]}")
        if summary_out is not None:
            write_json(summary_out, rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    runs_dir.mkdir(parents=True, exist_ok=True)
    eff_summary_out = summary_out or (runs_dir / "host_queue_summary.json")
    t_queue_start = time.monotonic()
    events: list[dict[str, Any]] = []
    completed_since_sync = 0
    sync_count = 0
    stop_reason = "completed_all"
    executed_attempts = 0
    counts: dict[str, int] = {}

    raw_gpu_hash = str(cfg.get("gpu_uuid_hash") or hash_identifier(f"unknown-gpu-{host_label}", "gpu-uuid"))
    if raw_gpu_hash.startswith("GPU-") or raw_gpu_hash.startswith("MIG-"):
        raw_gpu_hash = hash_identifier(raw_gpu_hash, "gpu-uuid")
    host_id_hash = str(cfg.get("host_id_hash") or hash_identifier(f"unknown-host-{host_label}", "host-id"))
    zero_sha = "0" * 64

    for unit in units:
        uid = unit["id"]
        while True:
            state = inspect_unit_attempts(runs_dir, uid)
            if state["terminal"]:
                counts["SKIPPED_TERMINAL"] = counts.get("SKIPPED_TERMINAL", 0) + 1
                events.append({"id": uid, "action": "SKIPPED_TERMINAL", "latest_result": state["latest_result"], "attempts": state["count"]})
                break
            if state["infra_exhausted"]:
                counts["SKIPPED_RETRY_EXHAUSTED"] = counts.get("SKIPPED_RETRY_EXHAUSTED", 0) + 1
                events.append({"id": uid, "action": "SKIPPED_RETRY_EXHAUSTED", "attempts": state["count"]})
                break

            # Deadman wall-time guard
            if max_wall_s is not None and (time.monotonic() - t_queue_start) >= (float(max_wall_s) - float(wall_buffer_s)):
                stop_reason = "deadman_wall_time_reached"
                break
            # Local disk-free guard
            free_gb = shutil.disk_usage(runs_dir).free / 1e9
            if free_gb < float(min_free_gb):
                stop_reason = "low_disk_space"
                break

            att_num = state["next_attempt"]
            att_dir = runs_dir / uid / f"attempt_{att_num:03d}"
            # Strict non-overwrite guard
            if att_dir.exists():
                raise FileExistsError(f"Refusing to overwrite existing attempt directory: {att_dir}")
            att_dir.mkdir(parents=True, exist_ok=False)

            items, tpr_path, nsteps, resetstep, dt_fs, s_win_verified = _resolve_unit_launch(unit, m, cfg)
            is_replica_batch = len(items) > 1
            work_dirs = [att_dir / f"replica_{i}" for i in range(len(items))] if is_replica_batch else [att_dir]

            sampler = NvmlBackgroundSampler(att_dir / "nvml.csv", interval_s=nvml_interval_s, nvidia_smi_bin=nvidia_smi_bin)
            sampler.start()
            timed_out = False
            try:
                if is_replica_batch:
                    run_res = execute_spec_barrier(items, work_dirs, execute_on_approved_host=True)
                    rc = 0 if all(r["returncode"] == 0 for r in run_res) else max(abs(r["returncode"]) for r in run_res)
                    proc_s = max(r["t_end_mono"] for r in run_res) - min(r["t_start_mono"] for r in run_res)
                else:
                    spec: LaunchSpec = items[0]["spec"]
                    env = dict(os.environ)
                    for k in spec.env_unset:
                        env.pop(k, None)
                    env.update(spec.env_set)
                    t0 = time.monotonic()
                    try:
                        proc = subprocess.run(list(spec.argv), cwd=str(att_dir), env=env, capture_output=True, text=True, timeout=unit_timeout_s, check=False)
                        rc = proc.returncode
                        atomic_write_text(att_dir / "stdout.txt", proc.stdout)
                        atomic_write_text(att_dir / "stderr.txt", proc.stderr)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        rc = -15
                        atomic_write_text(att_dir / "stderr.txt", "NOVA_INFRA_FAULT: subprocess timeout\n")
                    proc_s = time.monotonic() - t0
            finally:
                nvml_summary = sampler.stop()

            executed_attempts += 1
            log_file = work_dirs[0] / "md.log"
            log_txt = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
            stderr_file = work_dirs[0] / "stderr.txt"
            stderr_txt = stderr_file.read_text(encoding="utf-8", errors="replace") if stderr_file.is_file() else ""
            measured_steps = max(0, nsteps - resetstep)
            parsed = parse_mdrun_log(log_txt, dt_fs=dt_fs, measured_steps=measured_steps)
            result, reason = classify_outcome(rc=rc, parsed_log=parsed, stderr_text=stderr_txt, unit=unit, timed_out=timed_out)

            # For H4b replica batches, verify every replica finished cleanly
            extra: dict[str, Any] = {
                "stock_winner_verified": s_win_verified,
                "provenance": "measured",
                "nvml_summary": nvml_summary,
                "parsed_log": {"gpu_selected": parsed["gpu_selected"], "finished": parsed["finished"], "actual_path": parsed["actual_path"]},
                "ns_per_day_log": parsed["ns_per_day_log"],
                "returncode": rc,
                "timed_out": timed_out,
            }
            if is_replica_batch:
                jobs_info = []
                for idx_r, wd in enumerate(work_dirs):
                    rl = (wd / "md.log").read_text(encoding="utf-8", errors="replace") if (wd / "md.log").is_file() else ""
                    rp = parse_mdrun_log(rl, dt_fs=dt_fs, measured_steps=measured_steps)
                    jobs_info.append({
                        "replica_index": idx_r,
                        "ok": run_res[idx_r]["returncode"] == 0 and rp["finished"],
                        "completed_ns": measured_steps * dt_fs * 1e-6,
                        "t_start_s": run_res[idx_r]["t_start_mono"],
                        "t_end_s": run_res[idx_r]["t_end_mono"],
                    })
                if not all(j["ok"] for j in jobs_info) and result == "VALID":
                    result, reason = "FAIL", "replica_batch_incomplete"
                extra["jobs"] = jobs_info

            arm_bin_key = "P" if unit["arm"].startswith("P") else ("C03" if unit["arm"] == "C03" else ("T" if unit["arm"] == "T" else "S"))
            build_hash = str(cfg.get("build_hashes", {}).get(arm_bin_key, zero_sha))
            lib_hash = str(cfg.get("libgromacs_hashes", {}).get(arm_bin_key, zero_sha))
            tpr_hash = sha256_file(Path(tpr_path)) if Path(tpr_path).is_file() else str(cfg.get("tpr_hashes", {}).get(unit["system"], zero_sha))
            mdp_hash = str(cfg.get("mdp_hashes", {}).get(unit["system"], zero_sha))
            start_hash = str(cfg.get("start_hashes", {}).get(unit["system"], zero_sha))
            measured_s = parsed["wall_s"] if parsed["wall_s"] is not None else proc_s
            if measured_s is not None and proc_s is not None and proc_s < measured_s:
                proc_s = measured_s

            spec0: LaunchSpec = items[0]["spec"]
            rel = STABLE_RELEASE if arm_bin_key == "S" or unit["track"] == "speed" else str(cfg.get("release", STABLE_RELEASE))
            cfg_hash = config_sha256(spec0.config_payload(release=rel, build_hash=build_hash, libgromacs_hash=lib_hash, gpu_count=len(items)))
            gpu_hash_eff = (nvml_summary.get("gpu_uuid_hashes") or [raw_gpu_hash])[0]
            artifacts = {"log": "md.log"}
            if (att_dir / "nvml.csv").is_file():
                artifacts["nvml"] = "nvml.csv"

            receipt = build_receipt(
                unit=unit, attempt=att_num, fixture_id=unit["system"],
                gpu_uuid_hash=gpu_hash_eff, build_hash=build_hash, libgromacs_hash=lib_hash,
                mdp_hash=mdp_hash, tpr_hash=tpr_hash, start_hash=start_hash,
                argv=list(spec0.argv), env_diff=dict(spec0.env_set),
                path_actual=parsed["actual_path"], reset_step=resetstep,
                measured_steps=measured_steps, dt_fs=dt_fs,
                measured_s=measured_s, process_s=proc_s,
                gpu_J=nvml_summary.get("gpu_J"), peak_MiB=nvml_summary.get("peak_MiB"),
                edr_records=None, xtc_frames=None, result=result, reason=reason,
                artifacts=artifacts, release=rel, config_hash=cfg_hash,
                host_id_hash=host_id_hash, extra=extra,
            )
            write_json(att_dir / "receipt.json", receipt)
            counts[result] = counts.get(result, 0) + 1
            events.append({"id": uid, "attempt": att_num, "action": "EXECUTED", "result": result, "reason": reason})

            if result == "INFRA_FAULT" and att_num < MAX_ATTEMPTS_INFRA:
                continue  # exactly 1 retry under identical settings
            completed_since_sync += 1
            break

        if stop_reason != "completed_all":
            break
        if (not no_sync) and sync_every_n > 0 and completed_since_sync >= sync_every_n:
            sync_count += 1
            bname = f"{host_label.lower()}_ckpt_{sync_count:03d}"
            if stage_tar_dir is not None:
                stage_tar_dir.mkdir(parents=True, exist_ok=True)
                dst_tar = stage_tar_dir / f"{bname}.tar.gz"
                tmp_tar = stage_tar_dir / f".{bname}.tar.gz.part.{os.getpid()}"
                try:
                    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
                        for item in sorted(runs_dir.rglob("*")):
                            tf.add(item, arcname=str(item.relative_to(runs_dir)), recursive=False)
                    os.replace(tmp_tar, dst_tar)
                    atomic_write_text(stage_tar_dir / f"{bname}.tar.gz.sha256", f"{sha256_file(dst_tar)}  {dst_tar.name}\n")
                finally:
                    if tmp_tar.exists():
                        tmp_tar.unlink(missing_ok=True)
            else:
                sync_to_r_archive(
                    runs_dir, bname,
                    r_base=r_base, mount_checker=mount_checker,
                    dry_run=not authorize_r_write, authorize_r_write=authorize_r_write,
                )
            completed_since_sync = 0

    rep = {
        "schema": "nova.host_queue_summary.1",
        "mode": "executed",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": host_label,
        "host_id_hash": host_id_hash,
        "pilot_subset": pilot_subset,
        "pilot_gate_pointers": pilot_pointers,
        "total_units": len(units),
        "executed_attempts": executed_attempts,
        "counts": counts,
        "sync_batches": sync_count,
        "elapsed_s": round(time.monotonic() - t_queue_start, 3),
        "stop_reason": stop_reason,
        "events": events,
    }
    leaks = scan_text_for_privacy(json.dumps(rep))
    if leaks:
        raise RuntimeError(f"Privacy leak in host_queue_summary: {leaks[:3]}")
    write_json(eff_summary_out, rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-json", type=Path, default=None)
    ap.add_argument("--host", default=None)
    ap.add_argument("--by-day", type=int, choices=[3, 5], default=None)
    ap.add_argument("--pilot-subset", action="store_true", help="Run P0-PILOT subset (R1 B 6-block speed cell).")
    ap.add_argument("--runs-dir", type=Path, default=Path("/workspace/runs"))
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--summary-out", type=Path, default=None)
    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--wall-buffer-s", type=float, default=60.0)
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    ap.add_argument("--unit-timeout-s", type=int, default=None)
    ap.add_argument("--nvml-interval-s", type=float, default=0.2)
    ap.add_argument("--sync-every-n", type=int, default=0)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--stage-tar-dir", type=Path, default=None, help="Remote-only local staging tarball dir (no /mnt/r required).")
    ap.add_argument("--authorize-r-write", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()

    matrix = load_matrix()
    units = load_queue_units(matrix, queue_json=args.queue_json, host=args.host, by_day=args.by_day, pilot_subset=args.pilot_subset)
    cfg = json.loads(args.config.read_text(encoding="utf-8")) if (args.config and args.config.is_file()) else {}
    host_label = "PILOT" if args.pilot_subset else (args.host or "QUEUE")
    is_dry = args.dry_run or not args.execute_on_approved_host
    summary_out = args.summary_out if is_dry else (args.summary_out or (args.runs_dir / "host_queue_summary.json"))
    rep = run_host_queue(
        units=units, runs_dir=args.runs_dir, cfg=cfg, summary_out=summary_out,
        host_label=host_label, pilot_subset=args.pilot_subset,
        max_wall_s=args.max_wall_s, wall_buffer_s=args.wall_buffer_s,
        min_free_gb=args.min_free_gb, unit_timeout_s=args.unit_timeout_s,
        nvml_interval_s=args.nvml_interval_s, sync_every_n=args.sync_every_n,
        no_sync=args.no_sync or (args.sync_every_n <= 0),
        stage_tar_dir=args.stage_tar_dir,
        authorize_r_write=args.authorize_r_write,
        execute_on_approved_host=args.execute_on_approved_host,
        dry_run=args.dry_run, matrix=matrix,
    )
    dest = str(summary_out) if summary_out is not None else "stdout"
    print(f"QUEUE mode={rep['mode']} units={rep['total_units']} executed={rep['executed_attempts']} stop={rep['stop_reason']} -> {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
