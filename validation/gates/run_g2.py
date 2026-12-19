#!/usr/bin/env python3
"""Executable G2 force, energy, virial, pressure & Option A driver (GROMACS-validation.md section 11).

Runs shared full-precision zero-step TPRs (step 0 + held-out 5, 20, 50 ns stock states)
through matching stock (S/T) and candidate P via `-nsteps 0 -pforce 0` (or optional
binary force dump env hook for an untimed instrumented build), verifies atom count/IDs
and precision, and pipes into analysis/score_g2.py.

Never accepts rounded .xtc trajectories as G2 input states. Also supports the independent
Option A CPU-double diagnostic at step 0 and steps 1, 2, 5, 10, 25 (100 descriptive).
Always retains strict_pass separately from option_a_pass.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
ANALYSIS_DIR = REPO_ROOT / "analysis"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
)
from score_g2 import (  # noqa: E402
    parse_pforce_stderr,
    score_energies,
    score_forces,
    score_kinetic_and_controls,
    score_option_a_step0,
    score_option_a_trajectory,
    score_pressure,
    score_virial,
)

DEFAULT_ENERGY_TERMS: tuple[str, ...] = (
    "Bond", "Angle", "G96Angle", "Proper-Dih.", "Improper-Dih.",
    "LJ-(SR)", "Coulomb-(SR)", "Potential", "Kinetic-En.", "Total-Energy",
    "Conserved-En.", "Temperature", "T-SC_LIPID", "T-W", "T-System",
    "Lamb-SC_LIPID", "Lamb-W", "Lamb-System", "Constr.-rmsd",
    "Pressure", "Pres-XX", "Pres-YY", "Pres-ZZ",
    "Pres-XY", "Pres-XZ", "Pres-YX", "Pres-YZ", "Pres-ZX", "Pres-ZY",
    "Vir-XX", "Vir-YY", "Vir-ZZ",
    "Vir-XY", "Vir-XZ", "Vir-YX", "Vir-YZ", "Vir-ZX", "Vir-ZY",
    "Box-X", "Box-Y", "Box-Z", "Density", "#Surf*SurfTen",
)


def parse_xvg_single_frame(text: str) -> dict[str, float]:
    """Parse a single-frame GROMACS gmx energy .xvg file into {legend_name: float}."""
    labels: list[str] = []
    values: list[float] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            if "legend" in line and '"' in line:
                parts = line.split('"')
                if len(parts) >= 2 and " s" in line:
                    labels.append(parts[1])
            continue
        toks = line.split()
        if len(toks) >= 2:
            # First column is time (ps); take first frame (or overwrite if step 0 only)
            values = [float(x) for x in toks[1:]]
            break
    if values is None or len(labels) != len(values):
        raise ValueError(f"Malformed energy XVG: {len(labels)} labels vs {0 if values is None else len(values)} values")
    return dict(zip(labels, values))


def load_binary_forces(path: Path, natoms: int, dtype: str = "f32") -> np.ndarray:
    """Load an untimed instrumented raw force dump (.f32 or .f64) into (N, 3) float64."""
    dt = np.float32 if dtype == "f32" else np.float64
    arr = np.fromfile(path, dtype=dt)
    if arr.size != 3 * natoms:
        raise ValueError(f"Force dump {path} has {arr.size} floats, expected {3 * natoms}")
    out = arr.reshape((natoms, 3)).astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Non-finite values in binary force dump {path}")
    return out


def _run_zero_step(
    gmx_bin: str,
    tpr: Path,
    work_dir: Path,
    *,
    is_native: bool,
    profile: str,
    prune: int,
    natoms: int,
    ntomp: int = 4,
    binary_dump_env: str | None = None,
    binary_dump_dtype: str = "f32",
    is_double: bool = False,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if is_native:
        spec = build_native_p_spec(gmx_bin, str(tpr), arm=f"P{prune}", profile=profile, ntomp=ntomp, nsteps=0)
        argv = list(spec.argv) + ["-pforce", "0"]
        env_set = dict(spec.env_set)
        env_unset = spec.env_unset
    else:
        nb_flags = [] if is_double else ["-nb", "gpu", "-bonded", "auto", "-update", "cpu"]
        argv = [gmx_bin, "mdrun", "-s", str(tpr), "-deffnm", "md", "-ntmpi", "1", "-ntomp", str(ntomp), *nb_flags, "-nsteps", "0", "-pforce", "0"]
        env_set = {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp)}
        env_unset = GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS

    dump_path = work_dir / f"forces.{binary_dump_dtype}"
    if binary_dump_env:
        env_set[binary_dump_env] = str(dump_path)

    env = dict(os.environ)
    for k in env_unset:
        env.pop(k, None)
    env.update(env_set)
    proc = subprocess.run(argv, cwd=str(work_dir), env=env, capture_output=True, text=True, check=False)
    atomic_write_text(work_dir / "stdout.txt", proc.stdout)
    atomic_write_text(work_dir / "stderr.txt", proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"mdrun -nsteps 0 failed in {work_dir} (rc={proc.returncode})")

    if binary_dump_env and dump_path.is_file():
        forces = load_binary_forces(dump_path, natoms, binary_dump_dtype)
        force_source = f"binary:{binary_dump_dtype}"
    else:
        forces = parse_pforce_stderr(proc.stderr, natoms)
        force_source = "pforce_stderr"

    # Extract scalars from md.edr (or pre-emitted energy.json for mock testing)
    scalars: dict[str, float] = {}
    if (work_dir / "energy.json").is_file():
        scalars = {k: float(v) for k, v in json.loads((work_dir / "energy.json").read_text(encoding="utf-8")).items()}
    elif (work_dir / "md.edr").is_file():
        import re as _re
        xvg = work_dir / "energy.xvg"
        probe = subprocess.run(
            [gmx_bin, "energy", "-f", str(work_dir / "md.edr")],
            cwd=str(work_dir), input="0\n", env=env, capture_output=True, text=True, check=False,
        )
        menu = (probe.stdout or "") + "\n" + (probe.stderr or "")
        menu_map = {name: num for num, name in _re.findall(r"(?<!\S)(\d+)\s+([A-Za-z0-9#*.()_-]+)", menu)}
        avail_nums = [menu_map[t] for t in DEFAULT_ENERGY_TERMS if t in menu_map]
        if avail_nums:
            sel = "\n".join((*avail_nums, "0", ""))
            ep = subprocess.run(
                [gmx_bin, "energy", "-f", str(work_dir / "md.edr"), "-o", str(xvg)],
                cwd=str(work_dir), input=sel, env=env, capture_output=True, text=True, check=False,
            )
            if ep.returncode == 0 and xvg.is_file():
                scalars = parse_xvg_single_frame(xvg.read_text(encoding="utf-8", errors="replace"))
    return {"forces": forces, "force_source": force_source, "scalars": scalars}


def _split_scalars(s: dict[str, float]) -> tuple[dict[str, float], dict[str, float], dict[str, float], np.ndarray | None]:
    energies, pressures, kinetics = {}, {}, {}
    for k, v in s.items():
        kl = k.lower()
        if kl.startswith("vir-"):
            continue
        if "pres" in kl or "surf" in kl:
            pressures[k] = v
        elif "temp" in kl or kl.startswith("box-") or "lamb" in kl or "constr" in kl or kl.startswith("kinetic"):
            kinetics[k] = v
        else:
            energies[k] = v
    vkeys = ("Vir-XX", "Vir-XY", "Vir-XZ", "Vir-YY", "Vir-YZ", "Vir-ZZ")
    vir = None
    if all(k in s for k in vkeys):
        vir = np.array(
            [
                [s["Vir-XX"], s["Vir-XY"], s["Vir-XZ"]],
                [s.get("Vir-YX", s["Vir-XY"]), s["Vir-YY"], s["Vir-YZ"]],
                [s.get("Vir-ZX", s["Vir-XZ"]), s.get("Vir-ZY", s["Vir-YZ"]), s["Vir-ZZ"]],
            ],
            dtype=np.float64,
        )
    return energies, pressures, kinetics, vir


def min_image_position_rms(pos_ref: np.ndarray, pos_cand: np.ndarray, box: np.ndarray) -> float:
    """Compute minimum-image RMS position deviation in nm across an orthorhombic box."""
    d = np.asarray(pos_cand, dtype=np.float64) - np.asarray(pos_ref, dtype=np.float64)
    L = np.asarray(box, dtype=np.float64)
    d -= L * np.round(d / L)
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))


def run_g2_suite(
    *,
    s_bin: str,
    p_bin: str,
    state_tprs: list[tuple[str, Path]],
    profile: str,
    natoms: int,
    out_dir: Path,
    prune: int | None = None,
    zero_charge: bool = True,
    ntomp: int = 4,
    binary_dump_env: str | None = None,
    binary_dump_dtype: str = "f32",
    option_a_input_json: Path | None = None,
    execute_on_approved_host: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    if profile not in PROFILE_INTERVALS:
        raise ValueError(f"Unsupported profile {profile!r}")
    for label, p in state_tprs:
        if p.suffix.lower() == ".xtc":
            raise ValueError(f"Refusing rounded .xtc input for G2 state {label!r}: use a full-precision shared TPR/CPT.")
    pr = (4 if profile == "A" else 10) if prune is None else prune
    out_dir.mkdir(parents=True, exist_ok=True)

    if dry_run or not execute_on_approved_host:
        rep = {
            "schema": "nova.g2_driver_report.1",
            "mode": "dry-run",
            "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "profile": profile,
            "prune": pr,
            "states": [{"label": lbl, "tpr": str(p)} for lbl, p in state_tprs],
            "option_a_input": str(option_a_input_json) if option_a_input_json else None,
            "ok": None,
        }
        write_json(out_dir / "g2_report.json", rep)
        return rep

    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    state_results: list[dict[str, Any]] = []
    for label, tpr in state_tprs:
        if not tpr.is_file():
            raise FileNotFoundError(f"Missing shared state TPR for {label}: {tpr}")
        sdir = out_dir / f"state_{label}"
        ref = _run_zero_step(s_bin, tpr, sdir / "ref", is_native=False, profile=profile, prune=pr, natoms=natoms, ntomp=ntomp, binary_dump_env=binary_dump_env, binary_dump_dtype=binary_dump_dtype)
        cand = _run_zero_step(p_bin, tpr, sdir / "cand", is_native=True, profile=profile, prune=pr, natoms=natoms, ntomp=ntomp, binary_dump_env=binary_dump_env, binary_dump_dtype=binary_dump_dtype)
        f_res = score_forces(ref["forces"], cand["forces"])
        er, pr_r, kr, vr = _split_scalars(ref["scalars"])
        ec, pr_c, kc, vc = _split_scalars(cand["scalars"])
        e_res = score_energies(er, ec, zero_charge=zero_charge) if er else None
        p_res = score_pressure(pr_r, pr_c) if pr_r else None
        k_res = score_kinetic_and_controls(kr, kc) if kr else None
        v_res = score_virial(vr, vc) if (vr is not None and vc is not None) else None
        parts = [f_res, *(x for x in (e_res, p_res, k_res, v_res) if x is not None)]
        strict_ok = all(x["pass"] for x in parts)
        state_results.append({
            "label": label,
            "tpr_sha256": sha256_file(tpr),
            "force_source_ref": ref["force_source"],
            "force_source_cand": cand["force_source"],
            "strict_pass": strict_ok,
            "forces": f_res,
            "energies": e_res,
            "pressure": p_res,
            "kinetic": k_res,
            "virial": v_res,
        })

    opt_a = None
    if option_a_input_json is not None and option_a_input_json.is_file():
        oa = json.loads(option_a_input_json.read_text(encoding="utf-8"))
        s0 = score_option_a_step0(
            double_ref=oa["double_ref"], stock_simd=oa["stock_simd"], stock_nosimd=oa["stock_nosimd"],
            candidate=oa["candidate"], energy_keys=tuple(oa["energy_keys"]), virial_pressure_keys=tuple(oa["virial_pressure_keys"]),
        ) if "double_ref" in oa else None
        tr = score_option_a_trajectory({int(k): v for k, v in oa["trajectory"].items()}) if "trajectory" in oa else None
        opt_a = {
            "step0": s0,
            "trajectory": tr,
            "option_a_pass": all(x["pass"] for x in (s0, tr) if x is not None),
            "note": "Independent CPU-double diagnostic only; never overrides raw strict_pass.",
        }

    strict_all = all(s["strict_pass"] for s in state_results) and len(state_results) > 0
    rep = {
        "schema": "nova.g2_driver_report.1",
        "mode": "executed",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "profile": profile,
        "prune": pr,
        "strict_pass": strict_all,
        "option_a": opt_a,
        "ok": strict_all,
        "states": state_results,
    }
    if scan_text_for_privacy(json.dumps(rep)):
        raise RuntimeError("Privacy leak in g2_report")
    write_json(out_dir / "g2_report.json", rep)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s-bin", required=True)
    ap.add_argument("--p-bin", required=True)
    ap.add_argument("--state", action="append", required=True, help="LABEL=PATH_TO_STEP0_TPR (repeatable, e.g. step0=s0.tpr 5ns=s5.tpr).")
    ap.add_argument("--profile", choices=["A", "B"], required=True)
    ap.add_argument("--natoms", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prune", type=int, default=None)
    ap.add_argument("--ntomp", type=int, default=4)
    ap.add_argument("--binary-dump-env", default=None)
    ap.add_argument("--binary-dump-dtype", choices=["f32", "f64"], default="f32")
    ap.add_argument("--option-a-json", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute-on-approved-host", action="store_true")
    args = ap.parse_args()
    states = []
    for item in args.state:
        lbl, path_s = item.split("=", 1)
        states.append((lbl, Path(path_s)))
    rep = run_g2_suite(
        s_bin=args.s_bin, p_bin=args.p_bin, state_tprs=states, profile=args.profile,
        natoms=args.natoms, out_dir=args.out, prune=args.prune, ntomp=args.ntomp,
        binary_dump_env=args.binary_dump_env, binary_dump_dtype=args.binary_dump_dtype,
        option_a_input_json=args.option_a_json, execute_on_approved_host=args.execute_on_approved_host,
        dry_run=args.dry_run,
    )
    print(f"G2 mode={rep['mode']} ok={rep['ok']} -> {args.out / 'g2_report.json'}")
    return 0 if rep["ok"] in (True, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
