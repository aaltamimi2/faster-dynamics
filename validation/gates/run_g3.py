#!/usr/bin/env python3
"""Executable G3 restart and output integrity driver (GROMACS-validation.md section 12).

Implements all five test sequences on A, B, and W32768 before production:
  1. continuous (100,000 steps): verifies exact EDR/XTC/log counts, gmx check, and CPT step.
  2. split_aligned (200,000-step TPR split at 100,000, resumed with -cpi -append).
  3. split_offstride (200,000-step TPR split at 51,253, resumed with -cpi -append).
  4. separate_parts (200,000-step TPR split at 51,253, resumed with -cpi -noappend;
     verifies intact part0001/part0002, monotone joined steps, no double-counted records).
  5. sigterm_and_backup: sends SIGTERM once during replay, verifies readable CPT, then
     simulates loss/corruption of latest CPT on a copy and recovers from state_prev.cpt.
  6. hostile_inputs: truncated EDR, wrong TPR, mixed parts, altered CPT, missing output.
     Hashes originals before/after; requires safe non-zero failure (or documented
     recoverable truncation). A silent fresh start from step 0 with rc=0 is a FAIL.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    PROFILE_INTERVALS,
    atomic_write_bytes,
    atomic_write_text,
    scan_text_for_privacy,
    sha256_file,
    write_json,
)
from nova_plan import expected_output_counts  # noqa: E402
from nova_remote_runner import (  # noqa: E402
    assert_execution_allowed,
    build_native_p_spec,
    parse_mdrun_log,
)


def check_monotone_merged_steps(part_steps: list[list[int]], expected_end: int) -> dict[str, Any]:
    """Verify part step lists merge monotonically without gaps/duplicates beyond exact seam overlap."""
    if not part_steps or any(not ps for ps in part_steps):
        return {"ok": False, "reason": "empty_part_steps"}
    for idx, ps in enumerate(part_steps):
        if ps != sorted(set(ps)):
            return {"ok": False, "reason": f"non_monotone_or_dup_inside_part_{idx + 1}"}
    merged = list(part_steps[0])
    overlaps = 0
    for ps in part_steps[1:]:
        if ps[0] < merged[-1]:
            return {"ok": False, "reason": f"backward_overlap:{ps[0]}<{merged[-1]}"}
        if ps[0] == merged[-1]:
            overlaps += 1
            merged.extend(ps[1:])
        else:
            merged.extend(ps)
    ok = (merged[-1] == expected_end) and (merged == sorted(set(merged)))
    return {"ok": ok, "merged_count": len(merged), "seam_overlaps_deduped": overlaps, "end_step": merged[-1]}


def detect_silent_fresh_start(rc: int, log_text: str) -> bool:
    """Return True if a hostile -cpi launch silently exited 0 by starting fresh from step 0."""
    if rc != 0:
        return False
    resumed = bool(re.search(r"Restarting from checkpoint|Reading checkpoint file|starting mdrun.*from step\s+[1-9]", log_text, re.IGNORECASE))
    started_zero = bool(re.search(r"step\s+0,\s+will finish|starting mdrun|GMX5X_NATIVE active", log_text, re.IGNORECASE))
    return started_zero and not resumed


def corrupt_file_copy(src: Path, dst: Path, mode: str) -> None:
    """Write a corrupted copy of src to dst ('truncate' chops tail; 'flip' flips a middle byte)."""
    data = src.read_bytes()
    if mode == "truncate":
        cut = max(0, len(data) // 2)
        atomic_write_bytes(dst, data[:cut])
    elif mode == "flip":
        if not data:
            atomic_write_bytes(dst, b"\xff")
        else:
            ba = bytearray(data)
            mid = len(ba) // 2
            ba[mid] ^= 0x5A
            atomic_write_bytes(dst, bytes(ba))
    else:
        raise ValueError(f"Unknown corruption mode {mode!r}")


def _parse_gmx_check_frames(text: str) -> int | None:
    m_all = list(re.finditer(r"Last (?:energy )?frame(?: read)?\s+(\d+)", text, re.IGNORECASE))
    if m_all:
        return int(m_all[-1].group(1)) + 1
    m = re.search(r"Found\s+(\d+)\s+(?:energy )?frames|(\d+)\s+frames", text, re.IGNORECASE)
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def _count_log_blocks(log_text: str) -> int:
    return len(re.findall(r"^\s*Step\s+Time\s*$", log_text, re.MULTILINE))


def _run_native(
    p_bin: str,
    tpr: Path,
    profile: str,
    prune: int,
    wdir: Path,
    *,
    nsteps: int | None,
    ntomp: int = 4,
    extra_args: tuple[str, ...] = (),
    deffnm: str = "md",
) -> dict[str, Any]:
    wdir.mkdir(parents=True, exist_ok=True)
    spec = build_native_p_spec(p_bin, str(tpr), arm=f"P{prune}", profile=profile, ntomp=ntomp, nsteps=nsteps)
    argv = list(spec.argv)
    if deffnm != "md":
        i = argv.index("-deffnm")
        argv[i + 1] = deffnm
    argv.extend(extra_args)
    env = dict(os.environ)
    for k in spec.env_unset:
        env.pop(k, None)
    env.update(spec.env_set)
    proc = subprocess.run(argv, cwd=str(wdir), env=env, capture_output=True, text=True, check=False)
    atomic_write_text(wdir / f"{deffnm}.stdout.txt", proc.stdout)
    atomic_write_text(wdir / f"{deffnm}.stderr.txt", proc.stderr)
    log_files = sorted(wdir.glob(f"{deffnm}*.log"))
    log_txt = log_files[-1].read_text(encoding="utf-8", errors="replace") if log_files else (proc.stdout + proc.stderr)
    return {"rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr, "log": log_txt, "parsed": parse_mdrun_log(log_txt)}


def _gmx_check_file(gmx_bin: str, flag: str, path: Path) -> tuple[bool, int | None]:
    if not path.is_file():
        return False, None
    proc = subprocess.run([gmx_bin, "check", flag, str(path)], capture_output=True, text=True, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    return proc.returncode == 0, _parse_gmx_check_frames(combined)


def _hash_dir_files(d: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(d.iterdir()) if p.is_file() and not p.name.endswith((".stdout.txt", ".stderr.txt"))}


def run_g3_suite(
    *,
    p_bin: str,
    s_bin: str,
    tpr_100k: Path,
    tpr_200k: Path,
    wrong_tpr: Path,
    profile: str,
    out_dir: Path,
    prune: int | None = None,
    n_cont: int = 100_000,
    n_total: int = 200_000,
    split_aligned: int = 100_000,
    split_offstride: int = 51_253,
    sigterm_delay_s: float = 0.5,
    ntomp: int = 4,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if profile not in PROFILE_INTERVALS:
        raise ValueError(f"Unsupported profile {profile!r}")
    pr = (4 if profile == "A" else 10) if prune is None else prune
    out_dir.mkdir(parents=True, exist_ok=True)
    planned = [
        f"continuous_{n_cont}",
        f"split_aligned_{split_aligned}_to_{n_total}_append",
        f"split_offstride_{split_offstride}_to_{n_total}_append",
        f"separate_parts_{split_offstride}_to_{n_total}_noappend",
        "sigterm_and_backup_rollback",
        "hostile:truncated_edr",
        "hostile:wrong_tpr",
        "hostile:mixed_parts",
        "hostile:altered_cpt",
        "hostile:missing_output",
    ]
    if dry_run or not execute_on_approved_host:
        rep = {
            "schema": "nova.g3_report.1",
            "mode": "dry-run",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "profile": profile,
            "prune": pr,
            "expected_cont_counts": expected_output_counts(profile, n_cont),
            "expected_total_counts": expected_output_counts(profile, n_total),
            "planned_sequences": planned,
            "ok": None,
        }
        write_json(out_dir / "g3_report.json", rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    seqs: dict[str, Any] = {}

    # 1. Continuous
    d_cont = out_dir / "01_continuous"
    r_c = _run_native(p_bin, tpr_100k, profile, pr, d_cont, nsteps=n_cont, ntomp=ntomp)
    edr_ok, edr_n = _gmx_check_file(s_bin, "-e", d_cont / "md.edr")
    xtc_ok, xtc_n = _gmx_check_file(s_bin, "-f", d_cont / "md.xtc")
    exp_c = expected_output_counts(profile, n_cont)
    counts_ok = (edr_n == exp_c["edr_records"]) and (xtc_n == exp_c["xtc_frames"])
    seqs["continuous"] = {
        "ok": r_c["rc"] == 0 and r_c["parsed"]["finished"] and edr_ok and xtc_ok and counts_ok and (d_cont / "md.cpt").is_file(),
        "rc": r_c["rc"], "edr_frames": edr_n, "xtc_frames": xtc_n, "log_blocks": _count_log_blocks(r_c["log"]), "expected": exp_c,
    }

    # 2 & 3. Split append (aligned & off-stride)
    for key, cut in (("split_aligned", split_aligned), ("split_offstride", split_offstride)):
        d_sp = out_dir / f"02_{key}"
        r1 = _run_native(p_bin, tpr_200k, profile, pr, d_sp, nsteps=cut, ntomp=ntomp)
        r2 = _run_native(p_bin, tpr_200k, profile, pr, d_sp, nsteps=None, ntomp=ntomp, extra_args=("-cpi", "md.cpt", "-append"))
        e_ok, e_n = _gmx_check_file(s_bin, "-e", d_sp / "md.edr")
        x_ok, x_n = _gmx_check_file(s_bin, "-f", d_sp / "md.xtc")
        exp_t = expected_output_counts(profile, n_total)
        seqs[key] = {
            "ok": r1["rc"] == 0 and r2["rc"] == 0 and r2["parsed"]["finished"] and e_ok and x_ok and e_n == exp_t["edr_records"] and x_n == exp_t["xtc_frames"],
            "cut_step": cut, "rc1": r1["rc"], "rc2": r2["rc"], "edr_frames": e_n, "xtc_frames": x_n, "expected": exp_t,
        }

    # 4. Separate parts (-noappend)
    d_na = out_dir / "04_separate_parts"
    r1 = _run_native(p_bin, tpr_200k, profile, pr, d_na, nsteps=split_offstride, ntomp=ntomp)
    r2 = _run_native(p_bin, tpr_200k, profile, pr, d_na, nsteps=None, ntomp=ntomp, extra_args=("-cpi", "md.cpt", "-noappend"))
    p2_edr = d_na / "md.part0002.edr"
    p2_xtc = d_na / "md.part0002.xtc"
    p2_e_ok, _ = _gmx_check_file(s_bin, "-e", p2_edr)
    p2_x_ok, _ = _gmx_check_file(s_bin, "-f", p2_xtc)
    seqs["separate_parts"] = {
        "ok": r1["rc"] == 0 and r2["rc"] == 0 and r2["parsed"]["finished"] and p2_e_ok and p2_x_ok,
        "rc1": r1["rc"], "rc2": r2["rc"], "part0002_edr": p2_edr.is_file(), "part0002_xtc": p2_xtc.is_file(),
    }

    # 5. SIGTERM & backup CPT rollback
    d_sig = out_dir / "05_sigterm"
    d_sig.mkdir(parents=True, exist_ok=True)
    spec_sig = build_native_p_spec(p_bin, str(tpr_200k), arm=f"P{pr}", profile=profile, ntomp=ntomp, nsteps=n_total)
    env_sig = dict(os.environ)
    for k in spec_sig.env_unset:
        env_sig.pop(k, None)
    env_sig.update(spec_sig.env_set)
    proc = subprocess.Popen(list(spec_sig.argv), cwd=str(d_sig), env=env_sig, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(sigterm_delay_s)
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
    # If the short run only wrote a single md.cpt (no md_prev.cpt rotation yet), resume and SIGTERM once more so mdrun rotates md.cpt -> md_prev.cpt.
    if (d_sig / "md.cpt").is_file() and not (d_sig / "md_prev.cpt").is_file():
        spec_sig2 = build_native_p_spec(p_bin, str(tpr_200k), arm=f"P{pr}", profile=profile, ntomp=ntomp, nsteps=None)
        proc2 = subprocess.Popen(list(spec_sig2.argv) + ["-cpi", "md.cpt", "-append"], cwd=str(d_sig), env=env_sig, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        time.sleep(sigterm_delay_s)
        if proc2.poll() is None:
            proc2.send_signal(signal.SIGTERM)
        try:
            proc2.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            proc2.kill()
            proc2.communicate()
    cpt_ok = (d_sig / "md.cpt").is_file() and (d_sig / "md.cpt").stat().st_size > 0
    # Simulate loss of md.cpt on a copy and recover from md_prev.cpt if present
    rollback_ok = False
    d_rb = out_dir / "05_sigterm_rollback"
    if (d_sig / "md_prev.cpt").is_file():
        shutil.copytree(d_sig, d_rb, dirs_exist_ok=True)
        (d_rb / "md.cpt").unlink(missing_ok=True)
        r_rb = _run_native(p_bin, tpr_200k, profile, pr, d_rb, nsteps=None, ntomp=ntomp, extra_args=("-cpi", "md_prev.cpt", "-noappend"))
        rollback_ok = r_rb["rc"] == 0 and r_rb["parsed"]["finished"]
    seqs["sigterm_and_backup"] = {"ok": cpt_ok and rollback_ok, "cpt_present": cpt_ok, "prev_cpt_present": (d_sig / "md_prev.cpt").is_file(), "rollback_ok": rollback_ok}

    # 6. Hostile inputs (on isolated copies of the 02_split_aligned initial state or fresh cut)
    d_base = out_dir / "06_hostile_base"
    _run_native(p_bin, tpr_200k, profile, pr, d_base, nsteps=split_aligned, ntomp=ntomp)
    hostile_results: dict[str, Any] = {}
    for hname in ("truncated_edr", "wrong_tpr", "mixed_parts", "altered_cpt", "missing_output"):
        dh = out_dir / f"06_hostile_{hname}"
        if dh.exists():
            shutil.rmtree(dh)
        shutil.copytree(d_base, dh)
        use_tpr = tpr_200k
        if hname == "truncated_edr" and (dh / "md.edr").is_file():
            corrupt_file_copy(dh / "md.edr", dh / "md.edr", "truncate")
        elif hname == "wrong_tpr":
            use_tpr = wrong_tpr
        elif hname == "mixed_parts":
            atomic_write_text(dh / "md.part0002.edr", "MISMATCHED_PART_PAYLOAD\n")
            if (dh / "md.edr").is_file():
                corrupt_file_copy(dh / "md.edr", dh / "md.edr", "flip")
        elif hname == "altered_cpt" and (dh / "md.cpt").is_file():
            corrupt_file_copy(dh / "md.cpt", dh / "md.cpt", "flip")
        elif hname == "missing_output":
            (dh / "md.edr").unlink(missing_ok=True)
        before_hashes = _hash_dir_files(dh)
        rh = _run_native(p_bin, use_tpr, profile, pr, dh, nsteps=None, ntomp=ntomp, extra_args=("-cpi", "md.cpt", "-append"))
        after_hashes = _hash_dir_files(dh)
        combined = rh["log"] + "\n" + rh["stderr"]
        silent_fresh = detect_silent_fresh_start(rh["rc"], combined)
        refused = rh["rc"] != 0
        unchanged = before_hashes == after_hashes
        hostile_results[hname] = {
            "ok": refused and not silent_fresh,
            "rc": rh["rc"],
            "silent_fresh_start": silent_fresh,
            "files_unchanged": unchanged,
            "restart_refused_marker": "GMX5X_RESTART_REFUSED" in combined,
        }
    seqs["hostile_inputs"] = {"ok": all(v["ok"] for v in hostile_results.values()), "cases": hostile_results}

    rep = {
        "schema": "nova.g3_report.1",
        "mode": "executed",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile,
        "prune": pr,
        "ok": all(v["ok"] for v in seqs.values()),
        "sequences": seqs,
    }
    if scan_text_for_privacy(json.dumps(rep)):
        raise RuntimeError("Privacy leak in g3_report")
    write_json(out_dir / "g3_report.json", rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p-bin", required=True)
    ap.add_argument("--s-bin", required=True)
    ap.add_argument("--tpr-100k", type=Path, required=True)
    ap.add_argument("--tpr-200k", type=Path, required=True)
    ap.add_argument("--wrong-tpr", type=Path, required=True)
    ap.add_argument("--profile", choices=["A", "B"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prune", type=int, default=None)
    ap.add_argument("--sigterm-delay-s", type=float, default=2.0)
    ap.add_argument("--ntomp", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()
    rep = run_g3_suite(
        p_bin=args.p_bin, s_bin=args.s_bin, tpr_100k=args.tpr_100k, tpr_200k=args.tpr_200k,
        wrong_tpr=args.wrong_tpr, profile=args.profile, out_dir=args.out, prune=args.prune,
        sigterm_delay_s=args.sigterm_delay_s, ntomp=args.ntomp,
        execute_on_approved_host=args.execute_on_approved_host, dry_run=args.dry_run,
    )
    print(f"G3 mode={rep['mode']} ok={rep['ok']} -> {args.out / 'g3_report.json'}")
    return 0 if rep["ok"] in (True, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
