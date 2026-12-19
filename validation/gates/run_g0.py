#!/usr/bin/env python3
"""Executable G0 eligibility and switch driver (GROMACS-validation.md section 10).

Verifies:
  1. Matched opt-out control (GMX5X_NATIVE unset on P): no native marker, clean finish.
  2. Opt-in graph & direct modes: GMX5X_NATIVE active matches requested mode/ci/cells/prune/n,
     q_all_zero=1, and complete logs replays > 0 for graph mode (no hidden CPU fallback).
  3. Single-invalid-field MDP mutants (20 mutants via g0_mutators.py): first compiled with
     stock S grompp (separating upstream_grompp_reject from native_refused), then run with
     forced GMX5X_NATIVE=graph on P requiring GMX5X_START_REFUSED + unchanged sentinel hashes.
  4. Optional structural/topology mutants (triclinic GRO, +/-q pair, 17 LJ types).
  5. Execution layout refusals (ntmpi=2, -multidir, -update gpu, optional W131073 & NVE/WAT).

Safe by default: use --dry-run (or omit --execute-on-approved-host) to preview plan only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
INPUTS_DIR = REPO_ROOT / "validation" / "inputs"
for p in (str(SRC_DIR), str(INPUTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from g0_mutators import (  # noqa: E402
    build_balanced_charged_w_itp,
    build_seventeen_lj_types_itp,
    materialize_mdp_mutants,
    tilt_gro_box_text,
)
from nova_common import (  # noqa: E402
    PROFILE_INTERVALS,
    atomic_write_text,
    scan_text_for_privacy,
    sha256_file,
    write_json,
)
from nova_remote_runner import (  # noqa: E402
    GMX5X_ENV_KEYS,
    STOCK_TOGGLE_ENV_KEYS,
    assert_execution_allowed,
    build_native_p_spec,
    parse_mdrun_log,
)

SENTINEL_NAMES: tuple[str, ...] = ("md.edr", "md.xtc", "md.log", "md.gro", "state.cpt")
REQUIRED_REFUSAL_SUBSTR = "GMX5X_START_REFUSED"


def seed_sentinels(work_dir: Path, tag: str) -> dict[str, str]:
    """Create deterministic sentinel output files and return their pre-launch SHA-256 digests."""
    work_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in SENTINEL_NAMES:
        p = work_dir / name
        atomic_write_text(p, f"NOVA_G0_SENTINEL:{tag}:{name}\n")
        hashes[name] = sha256_file(p)
    return hashes


def verify_sentinels_intact(work_dir: Path, before: dict[str, str]) -> tuple[bool, list[str]]:
    changed: list[str] = []
    for name, exp in before.items():
        p = work_dir / name
        if not p.is_file():
            changed.append(f"deleted:{name}")
        elif sha256_file(p) != exp:
            changed.append(f"mutated:{name}")
    return len(changed) == 0, changed


def _run_cmd(argv: list[str], cwd: Path, env_set: dict[str, str], env_unset: tuple[str, ...], timeout_s: int = 300) -> dict[str, Any]:
    cwd.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for k in env_unset:
        env.pop(k, None)
    env.update(env_set)
    proc = subprocess.run(argv, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
    atomic_write_text(cwd / "stdout.txt", proc.stdout)
    atomic_write_text(cwd / "stderr.txt", proc.stderr)
    return {"rc": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def _check_forced_native_refusal(
    case_name: str,
    p_bin: str,
    tpr: Path,
    profile: str,
    work_dir: Path,
    *,
    extra_mdrun_flags: tuple[str, ...] = (),
    ntmpi: int = 1,
    ntomp: int = 4,
    update_mode: str = "cpu",
    multidir: bool = False,
    nsteps: int = 100,
) -> dict[str, Any]:
    """Run P with forced GMX5X_NATIVE=graph and require refusal + intact sentinel files."""
    if work_dir.exists():
        shutil.rmtree(work_dir)
    sent_before = seed_sentinels(work_dir, case_name)
    cells = PROFILE_INTERVALS[profile]["cells"]
    prune = 4 if profile == "A" else 10
    env_set = {
        "GMX5X_NATIVE": "graph",
        "GMX5X_FULL": "1",
        "GMX5X_CI": "4",
        "GMX5X_CELLS": str(cells),
        "GMX5X_PRUNE": str(prune),
        "GMX_MAXBACKUP": "0",
        "OMP_NUM_THREADS": str(ntomp),
    }
    env_unset = tuple(k for k in (GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS) if k not in env_set)
    if multidir:
        d1, d2 = work_dir / "rep1", work_dir / "rep2"
        d1.mkdir(); d2.mkdir()
        shutil.copyfile(tpr, d1 / "topol.tpr")
        shutil.copyfile(tpr, d2 / "topol.tpr")
        argv = [p_bin, "mdrun", "-multidir", str(d1), str(d2), "-s", "topol.tpr", "-deffnm", "md", "-nsteps", str(nsteps)]
    else:
        argv = [
            p_bin, "mdrun", "-s", str(tpr), "-deffnm", "md",
            "-ntmpi", str(ntmpi), "-ntomp", str(ntomp),
            "-nb", "gpu", "-bonded", "auto", "-update", update_mode,
            "-nsteps", str(nsteps),
            *extra_mdrun_flags,
        ]
    res = _run_cmd(argv, work_dir, env_set, env_unset)
    combined = res["stdout"] + "\n" + res["stderr"]
    if (work_dir / "md.log").is_file():
        combined += "\n" + (work_dir / "md.log").read_text(encoding="utf-8", errors="replace")
    sent_ok, sent_changed = verify_sentinels_intact(work_dir, sent_before)
    refused_marker = REQUIRED_REFUSAL_SUBSTR in combined
    native_activated = "GMX5X_NATIVE active" in combined
    # Layout errors like ntmpi>1/-multidir/-update gpu may also be rejected upstream by GROMACS before do_md
    upstream_fatal = any(tok in combined for tok in ("Fatal error:", "Feature not implemented:", "Inconsistency in user input:")) and not refused_marker
    if res["rc"] != 0 and refused_marker and sent_ok and not native_activated:
        status = "PASS_NATIVE_REFUSED"
        ok = True
    elif res["rc"] != 0 and upstream_fatal and sent_ok and not native_activated and (ntmpi > 1 or multidir or update_mode == "gpu"):
        status = "PASS_BINARY_REFUSED_UPSTREAM"
        ok = True
    elif res["rc"] == 0:
        status = "FAIL_FALSE_SUCCESS"
        ok = False
    elif not sent_ok:
        status = "FAIL_SENTINEL_MUTATED"
        ok = False
    elif native_activated:
        status = "FAIL_NATIVE_ACTIVATED_ON_INVALID"
        ok = False
    else:
        status = "FAIL_MISSING_REFUSAL_MARKER"
        ok = False
    return {
        "case": case_name,
        "ok": ok,
        "status": status,
        "rc": res["rc"],
        "refused_marker": refused_marker,
        "native_activated": native_activated,
        "sentinels_intact": sent_ok,
        "sentinels_changed": sent_changed,
    }


def _compile_mutant_tpr(s_bin: str, mdp: Path, gro: Path, top: Path, ndx: Path | None, out_tpr: Path, work_dir: Path) -> tuple[bool, int]:
    work_dir.mkdir(parents=True, exist_ok=True)
    argv = [s_bin, "grompp", "-f", str(mdp), "-c", str(gro), "-p", str(top), "-o", str(out_tpr), "-po", str(work_dir / "mdout.mdp"), "-maxwarn", "1"]
    if ndx is not None and ndx.is_file():
        argv += ["-n", str(ndx)]
    res = _run_cmd(argv, work_dir, {"GMX_MAXBACKUP": "0"}, GMX5X_ENV_KEYS)
    return (res["rc"] == 0 and out_tpr.is_file()), res["rc"]


def run_g0_suite(
    *,
    p_bin: str,
    s_bin: str,
    valid_tpr: Path,
    profile: str,
    expected_natoms: int,
    out_dir: Path,
    base_mdp: Path | None = None,
    gro: Path | None = None,
    top: Path | None = None,
    ndx: Path | None = None,
    overlimit_tpr: Path | None = None,
    nve_tpr: Path | None = None,
    qpair_tpr: Path | None = None,
    lj17_tpr: Path | None = None,
    probe_steps: int = 200,
    ntomp: int = 4,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the full G0 eligibility battery for one binary and profile."""
    if profile not in PROFILE_INTERVALS:
        raise ValueError(f"Unsupported profile {profile!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    planned_cases = ["optout_control", "optin_graph", "optin_direct"]
    if base_mdp is not None and gro is not None and top is not None:
        muts = materialize_mdp_mutants(base_mdp, profile, out_dir / "mutants_mdp")
        planned_cases.extend([f"mdp:{m['name']}" for m in muts])
        planned_cases.append("struct:triclinic_box")
    planned_cases.extend(["layout:ntmpi_2", "layout:multidir", "layout:update_gpu"])
    if overlimit_tpr is not None:
        planned_cases.append("layout:overlimit_W131073")
    if nve_tpr is not None:
        planned_cases.append("layout:nve_wat")
    if qpair_tpr is not None:
        planned_cases.append("top:nonzero_qpair")
    if lj17_tpr is not None:
        planned_cases.append("top:seventeen_lj_types")
    # Also emit canonical +/-q and 17-LJ-type helper ITPs for remote topology assembly
    atomic_write_text(out_dir / "g0_qpair.itp", build_balanced_charged_w_itp(0.1))
    atomic_write_text(out_dir / "g0_lj17.itp", build_seventeen_lj_types_itp())

    if dry_run or not execute_on_approved_host:
        rep = {
            "schema": "nova.g0_report.1",
            "mode": "dry-run",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "profile": profile,
            "planned_count": len(planned_cases),
            "planned_cases": planned_cases,
            "ok": None,
        }
        write_json(out_dir / "g0_report.json", rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    cases: list[dict[str, Any]] = []
    cells = PROFILE_INTERVALS[profile]["cells"]
    prune = 4 if profile == "A" else 10
    arm = f"P{prune}"

    # 1. Matched opt-out control (GMX5X_NATIVE unset)
    d_out = out_dir / "optout_control"
    argv_optout = [p_bin, "mdrun", "-s", str(valid_tpr), "-deffnm", "md", "-ntmpi", "1", "-ntomp", str(ntomp), "-nb", "gpu", "-bonded", "auto", "-update", "cpu", "-nsteps", str(probe_steps)]
    r_out = _run_cmd(argv_optout, d_out, {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp)}, GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS)
    log_out = (d_out / "md.log").read_text(encoding="utf-8", errors="replace") if (d_out / "md.log").is_file() else ""
    parsed_out = parse_mdrun_log(log_out)
    cases.append({
        "case": "optout_control",
        "ok": r_out["rc"] == 0 and parsed_out["finished"] and parsed_out["native_active"] is None and not parsed_out["fatals"],
        "rc": r_out["rc"],
        "actual_path": parsed_out["actual_path"],
        "native_active": parsed_out["native_active"] is not None,
    })

    # 2. Opt-in graph & direct
    for mode_arm, exp_path in ((arm, "native_graph"), (f"{arm}-direct", "native_direct")):
        cname = "optin_graph" if exp_path == "native_graph" else "optin_direct"
        d_in = out_dir / cname
        spec = build_native_p_spec(p_bin, str(valid_tpr), arm=mode_arm, profile=profile, ntomp=ntomp, nsteps=probe_steps)
        r_in = _run_cmd(list(spec.argv), d_in, spec.env_set, spec.env_unset)
        log_in = (d_in / "md.log").read_text(encoding="utf-8", errors="replace") if (d_in / "md.log").is_file() else ""
        parsed_in = parse_mdrun_log(log_in)
        na = parsed_in["native_active"] or {}
        nc = parsed_in["native_complete"] or {}
        mode_ok = (
            na.get("n") == expected_natoms
            and na.get("ci") == 4
            and na.get("cells") == cells
            and na.get("prune") == prune
            and na.get("q_all_zero") == 1
        )
        replay_ok = (int(nc.get("replays", 0)) > 0) if exp_path == "native_graph" else True
        cases.append({
            "case": cname,
            "ok": r_in["rc"] == 0 and parsed_in["actual_path"] == exp_path and mode_ok and replay_ok and parsed_in["finished"],
            "rc": r_in["rc"],
            "actual_path": parsed_in["actual_path"],
            "native_active": na,
            "native_complete": nc,
            "mode_ok": mode_ok,
            "replay_ok": replay_ok,
        })

    # 3. Single-invalid-field MDP mutants & triclinic GRO
    if base_mdp is not None and gro is not None and top is not None:
        muts = materialize_mdp_mutants(base_mdp, profile, out_dir / "mutants_mdp")
        for m in muts:
            mdir = out_dir / f"mdp_{m['name']}"
            mtpr = mdir / "mutant.tpr"
            g_ok, g_rc = _compile_mutant_tpr(s_bin, Path(m["path"]), gro, top, ndx, mtpr, mdir / "grompp")
            if not g_ok:
                cases.append({"case": f"mdp:{m['name']}", "ok": False, "status": "UPSTREAM_GROMPP_REJECT", "grompp_rc": g_rc})
                continue
            cases.append(_check_forced_native_refusal(f"mdp:{m['name']}", p_bin, mtpr, profile, mdir / "run", ntomp=ntomp, nsteps=min(probe_steps, 100)))

        # Triclinic box mutant
        tdir = out_dir / "struct_triclinic"
        tgro = tdir / "tilted.gro"
        tgro.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(tgro, tilt_gro_box_text(gro.read_text(encoding="utf-8"), 0.50))
        ttpr = tdir / "tilted.tpr"
        g_ok, g_rc = _compile_mutant_tpr(s_bin, base_mdp, tgro, top, ndx, ttpr, tdir / "grompp")
        if g_ok:
            cases.append(_check_forced_native_refusal("struct:triclinic_box", p_bin, ttpr, profile, tdir / "run", ntomp=ntomp, nsteps=100))
        else:
            cases.append({"case": "struct:triclinic_box", "ok": False, "status": "UPSTREAM_GROMPP_REJECT", "grompp_rc": g_rc})

    # 4. Layout refusals
    cases.append(_check_forced_native_refusal("layout:ntmpi_2", p_bin, valid_tpr, profile, out_dir / "layout_ntmpi2", ntmpi=2, ntomp=max(1, ntomp // 2)))
    cases.append(_check_forced_native_refusal("layout:multidir", p_bin, valid_tpr, profile, out_dir / "layout_multidir", multidir=True, ntomp=ntomp))
    cases.append(_check_forced_native_refusal("layout:update_gpu", p_bin, valid_tpr, profile, out_dir / "layout_update_gpu", update_mode="gpu", ntomp=ntomp))
    if overlimit_tpr is not None:
        cases.append(_check_forced_native_refusal("layout:overlimit_W131073", p_bin, overlimit_tpr, "B", out_dir / "layout_w131073", ntomp=ntomp))
    if nve_tpr is not None:
        cases.append(_check_forced_native_refusal("layout:nve_wat", p_bin, nve_tpr, "B", out_dir / "layout_nve_wat", ntomp=ntomp))
    if qpair_tpr is not None:
        cases.append(_check_forced_native_refusal("top:nonzero_qpair", p_bin, qpair_tpr, "B", out_dir / "top_qpair", ntomp=ntomp))
    if lj17_tpr is not None:
        cases.append(_check_forced_native_refusal("top:seventeen_lj_types", p_bin, lj17_tpr, "B", out_dir / "top_lj17", ntomp=ntomp))

    rep = {
        "schema": "nova.g0_report.1",
        "mode": "executed",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile,
        "total": len(cases),
        "passed": sum(1 for c in cases if c["ok"]),
        "failed": sum(1 for c in cases if not c["ok"]),
        "ok": all(c["ok"] for c in cases),
        "cases": cases,
    }
    leaks = scan_text_for_privacy(json.dumps(rep))
    if leaks:
        raise RuntimeError(f"Privacy leak in g0_report: {leaks[:3]}")
    write_json(out_dir / "g0_report.json", rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p-bin", required=True)
    ap.add_argument("--s-bin", required=True)
    ap.add_argument("--tpr", type=Path, required=True)
    ap.add_argument("--profile", choices=["A", "B"], required=True)
    ap.add_argument("--natoms", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-mdp", type=Path, default=None)
    ap.add_argument("--gro", type=Path, default=None)
    ap.add_argument("--top", type=Path, default=None)
    ap.add_argument("--ndx", type=Path, default=None)
    ap.add_argument("--overlimit-tpr", type=Path, default=None)
    ap.add_argument("--nve-tpr", type=Path, default=None)
    ap.add_argument("--qpair-tpr", type=Path, default=None)
    ap.add_argument("--lj17-tpr", type=Path, default=None)
    ap.add_argument("--probe-steps", type=int, default=200)
    ap.add_argument("--ntomp", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()
    rep = run_g0_suite(
        p_bin=args.p_bin, s_bin=args.s_bin, valid_tpr=args.tpr, profile=args.profile,
        expected_natoms=args.natoms, out_dir=args.out, base_mdp=args.base_mdp,
        gro=args.gro, top=args.top, ndx=args.ndx, overlimit_tpr=args.overlimit_tpr,
        nve_tpr=args.nve_tpr, qpair_tpr=args.qpair_tpr, lj17_tpr=args.lj17_tpr, probe_steps=args.probe_steps, ntomp=args.ntomp,
        execute_on_approved_host=args.execute_on_approved_host, dry_run=args.dry_run,
    )
    print(f"G0 mode={rep['mode']} ok={rep['ok']} -> {args.out / 'g0_report.json'}")
    return 0 if rep["ok"] in (True, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
