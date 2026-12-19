#!/usr/bin/env python3
"""G2 force, energy, kinetic, virial, pressure, Option A (CPU-double), and C03 FP64 scorer.

Implements GROMACS-validation.md section 11 and section 16 exactly. Never relaxes
thresholds; always reports raw strict parity failures even when Option A passes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import write_json  # noqa: E402
from thresholds import (  # noqa: E402
    C03_CHARGED_PEAK_MAX,
    C03_CHARGED_REL_L2_MAX,
    C03_CHARGED_RMS_MAX,
    C03_CHARGED_VS_MESH_FRAC,
    C03_ENERGY_ABS,
    C03_ENERGY_REL,
    C03_ENERGY_VS_MESH_FRAC,
    G2_BOX_NM_MAX,
    G2_CONSTR_RMSD_MAX,
    G2_COULOMB_ZERO_Q_MAX,
    G2_ENERGY_ABS,
    G2_ENERGY_REL,
    G2_FORCE_ATOM_MAX_FLOOR,
    G2_FORCE_ATOM_MAX_REL,
    G2_FORCE_ATOM_RMS_MAX,
    G2_FORCE_COMP_ABS,
    G2_FORCE_COMP_REL,
    G2_FORCE_REL_L2_MAX,
    G2_LAMBDA_MAX,
    G2_PRESSURE_ABS,
    G2_PRESSURE_REL,
    G2_SURF_TENS_ABS,
    G2_SURF_TENS_REL,
    G2_TEMP_REL_MAX,
    G2_VIRIAL_ASYM_REL_MAX,
    G2_VIRIAL_COMP_ABS,
    G2_VIRIAL_COMP_REL,
    G2_VIRIAL_REL_FROB_MAX,
    OPTION_A_ENERGY_FLOOR,
    OPTION_A_SCALAR_MULT,
    OPTION_A_TRAJ_MULT,
    OPTION_A_VIRIAL_FLOOR,
    OPTION_A_VIRIAL_RMS_MULT,
)

_PFORCE_RE = re.compile(
    r"step\s+\d+:\s*atom\s+(\d+).*?f\s*=\s*\(\s*([^,\s]+)[,\s]+([^,\s]+)[,\s]+([^)\s]+)\s*\)",
    re.IGNORECASE,
)
_PFORCE_MAG_RE = re.compile(
    r"step\s+\d+\s+atom\s+(\d+)\s+x\s+\S+\s+\S+\s+\S+\s+force\s+(\S+)",
    re.IGNORECASE,
)


def parse_pforce_stderr(text: str, expected_natoms: int) -> np.ndarray:
    """Parse `gmx mdrun -nsteps 0 -pforce 0` stderr lines into an (N, 3) float64 array.

    Supports both 3-component `f=(fx, fy, fz)` lines and standard GROMACS
    `step 0 atom <id> x <x> <y> <z> force <mag>` scalar-magnitude output.
    """
    found: dict[int, tuple[float, float, float]] = {}
    for m in _PFORCE_RE.finditer(text):
        aid = int(m.group(1))
        fx, fy, fz = float(m.group(2)), float(m.group(3)), float(m.group(4))
        if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(fz)):
            raise ValueError(f"Non-finite force on atom {aid}")
        found[aid] = (fx, fy, fz)
    if not found:
        for m in _PFORCE_MAG_RE.finditer(text):
            aid = int(m.group(1))
            fmag = float(m.group(2))
            if not math.isfinite(fmag):
                raise ValueError(f"Non-finite force magnitude on atom {aid}")
            found[aid] = (fmag, 0.0, 0.0)
    if len(found) != expected_natoms:
        raise ValueError(f"Incomplete -pforce dump: got {len(found)} unique atoms, expected {expected_natoms}")
    # Support 0-based or 1-based contiguous atom IDs
    keys = sorted(found.keys())
    if keys == list(range(expected_natoms)):
        offset = 0
    elif keys == list(range(1, expected_natoms + 1)):
        offset = 1
    else:
        raise ValueError(f"Non-contiguous atom IDs in -pforce dump: first={keys[0]}, last={keys[-1]}")
    arr = np.empty((expected_natoms, 3), dtype=np.float64)
    for k, v in found.items():
        arr[k - offset] = v
    return arr


def score_forces(f_ref: np.ndarray, f_cand: np.ndarray) -> dict[str, Any]:
    """Score (N, 3) candidate forces against matching stock reference (section 11)."""
    fr = np.asarray(f_ref, dtype=np.float64)
    fc = np.asarray(f_cand, dtype=np.float64)
    if fr.shape != fc.shape or fr.ndim != 2 or fr.shape[1] != 3:
        raise ValueError(f"Force shape mismatch: ref={fr.shape}, cand={fc.shape}")
    if not (np.all(np.isfinite(fr)) and np.all(np.isfinite(fc))):
        return {"pass": False, "reason": "nonfinite_force"}
    df = fc - fr
    ref_l2 = float(np.linalg.norm(fr))
    diff_l2 = float(np.linalg.norm(df))
    rel_l2 = diff_l2 / ref_l2 if ref_l2 > 0 else (0.0 if diff_l2 == 0 else float("inf"))
    atom_err = np.linalg.norm(df, axis=1)
    atom_ref = np.linalg.norm(fr, axis=1)
    atom_rms = float(np.sqrt(np.mean(atom_err ** 2)))
    worst_atom = int(np.argmax(atom_err))
    max_atom_err = float(atom_err[worst_atom])
    max_atom_ref = float(np.max(atom_ref))
    max_atom_limit = max(G2_FORCE_ATOM_MAX_FLOOR, G2_FORCE_ATOM_MAX_REL * max_atom_ref)

    comp_limit = G2_FORCE_COMP_ABS + G2_FORCE_COMP_REL * np.abs(fr)
    comp_abs = np.abs(df)
    comp_excess = comp_abs - comp_limit
    comp_fail_count = int(np.sum(comp_excess > 0.0))
    worst_flat = int(np.argmax(comp_excess))
    wa, wc = divmod(worst_flat, 3)
    axes = ("x", "y", "z")

    checks = {
        "rel_l2": {"value": rel_l2, "limit": G2_FORCE_REL_L2_MAX, "pass": rel_l2 <= G2_FORCE_REL_L2_MAX},
        "atom_rms": {"value": atom_rms, "limit": G2_FORCE_ATOM_RMS_MAX, "pass": atom_rms <= G2_FORCE_ATOM_RMS_MAX},
        "max_atom_norm": {"value": max_atom_err, "limit": max_atom_limit, "worst_atom_0based": worst_atom, "pass": max_atom_err <= max_atom_limit},
        "component": {
            "fail_count": comp_fail_count,
            "worst_atom_0based": int(wa),
            "worst_axis": axes[wc],
            "worst_abs_err": float(comp_abs[wa, wc]),
            "worst_ref": float(fr[wa, wc]),
            "worst_limit": float(comp_limit[wa, wc]),
            "pass": comp_fail_count == 0,
        },
    }
    return {
        "natoms": int(fr.shape[0]),
        "pass": all(c["pass"] for c in checks.values()),
        "checks": checks,
    }


def score_energies(e_ref: dict[str, float], e_cand: dict[str, float], *, zero_charge: bool = True) -> dict[str, Any]:
    """Score per-term energies in kJ/mol (section 11)."""
    terms: dict[str, Any] = {}
    all_ok = True
    for k, rv in e_ref.items():
        if k not in e_cand:
            terms[k] = {"pass": False, "reason": "missing_candidate_term"}
            all_ok = False
            continue
        cv = float(e_cand[k])
        rv_f = float(rv)
        if not (math.isfinite(rv_f) and math.isfinite(cv)):
            terms[k] = {"pass": False, "reason": "nonfinite"}
            all_ok = False
            continue
        diff = abs(cv - rv_f)
        if zero_charge and "coulomb" in k.lower() and "sr" in k.lower():
            ok = abs(cv) <= G2_COULOMB_ZERO_Q_MAX and diff <= G2_COULOMB_ZERO_Q_MAX
            lim = G2_COULOMB_ZERO_Q_MAX
        else:
            lim = G2_ENERGY_ABS + G2_ENERGY_REL * abs(rv_f)
            ok = diff <= lim
        terms[k] = {"ref": rv_f, "cand": cv, "abs_diff": diff, "limit": lim, "pass": ok}
        all_ok = all_ok and ok
    return {"pass": all_ok, "terms": terms}


def score_virial(v_ref: np.ndarray, v_cand: np.ndarray) -> dict[str, Any]:
    """Score 3x3 virial tensor (kJ/mol) including relative Frobenius, asymmetry, and components."""
    vr = np.asarray(v_ref, dtype=np.float64)
    vc = np.asarray(v_cand, dtype=np.float64)
    if vr.shape != (3, 3) or vc.shape != (3, 3):
        raise ValueError("Virial must be 3x3")
    frob_ref = float(np.linalg.norm(vr, "fro"))
    frob_diff = float(np.linalg.norm(vc - vr, "fro"))
    rel_frob = frob_diff / frob_ref if frob_ref > 0 else (0.0 if frob_diff == 0 else float("inf"))
    asym = float(np.max(np.abs(vc - vc.T)))
    asym_lim = G2_VIRIAL_ASYM_REL_MAX * frob_ref
    comp_fails = []
    for i in range(3):
        for j in range(3):
            lim = G2_VIRIAL_COMP_ABS + G2_VIRIAL_COMP_REL * abs(float(vr[i, j]))
            if i != j:
                lim = max(lim, asym_lim)
            err = abs(float(vc[i, j] - vr[i, j]))
            if err > lim:
                comp_fails.append({"i": i, "j": j, "err": err, "limit": lim})
    ok = (rel_frob <= G2_VIRIAL_REL_FROB_MAX) and (asym <= asym_lim or (frob_ref == 0 and asym == 0)) and (len(comp_fails) == 0)
    return {
        "pass": ok,
        "rel_frob": rel_frob,
        "rel_frob_limit": G2_VIRIAL_REL_FROB_MAX,
        "max_asymmetry": asym,
        "asymmetry_limit": asym_lim,
        "component_failures": comp_fails,
    }


def score_pressure(
    p_ref: dict[str, float],
    p_cand: dict[str, float],
) -> dict[str, Any]:
    """Score scalar/tensor pressure components (bar) and optional Surface-Tension."""
    terms: dict[str, Any] = {}
    all_ok = True
    for k, rv in p_ref.items():
        if k not in p_cand:
            terms[k] = {"pass": False, "reason": "missing_candidate_term"}
            all_ok = False
            continue
        rv_f, cv_f = float(rv), float(p_cand[k])
        diff = abs(cv_f - rv_f)
        if "surf" in k.lower() or "tens" in k.lower():
            lim = G2_SURF_TENS_ABS + G2_SURF_TENS_REL * abs(rv_f)
        else:
            lim = G2_PRESSURE_ABS + G2_PRESSURE_REL * abs(rv_f)
        ok = diff <= lim
        terms[k] = {"ref": rv_f, "cand": cv_f, "abs_diff": diff, "limit": lim, "pass": ok}
        all_ok = all_ok and ok
    return {"pass": all_ok, "terms": terms}


def score_kinetic_and_controls(ref: dict[str, float], cand: dict[str, float]) -> dict[str, Any]:
    """Score temperatures (<=1e-5 rel), box sides (<=1e-6 nm), Lamb (<=1e-6), constraint RMSD (<=1e-5)."""
    terms: dict[str, Any] = {}
    all_ok = True
    for k, rv in ref.items():
        if k not in cand:
            terms[k] = {"pass": False, "reason": "missing"}
            all_ok = False
            continue
        rv_f, cv_f = float(rv), float(cand[k])
        diff = abs(cv_f - rv_f)
        kl = k.lower()
        if "temp" in kl or kl == "kinetic":
            lim = G2_TEMP_REL_MAX * max(abs(rv_f), 1e-12)
        elif "box" in kl:
            lim = G2_BOX_NM_MAX
        elif "lamb" in kl:
            lim = G2_LAMBDA_MAX
        elif "constr" in kl:
            lim = G2_CONSTR_RMSD_MAX
        else:
            lim = G2_TEMP_REL_MAX * max(abs(rv_f), 1.0)
        ok = diff <= lim
        terms[k] = {"ref": rv_f, "cand": cv_f, "abs_diff": diff, "limit": lim, "pass": ok}
        all_ok = all_ok and ok
    return {"pass": all_ok, "terms": terms}


def score_option_a_step0(
    *,
    double_ref: dict[str, float],
    stock_simd: dict[str, float],
    stock_nosimd: dict[str, float],
    candidate: dict[str, float],
    energy_keys: tuple[str, ...],
    virial_pressure_keys: tuple[str, ...],
    virial6_keys: tuple[str, ...] = ("Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ"),
) -> dict[str, Any]:
    """Independent System A step-0 diagnostic against CPU double (section 11)."""
    scalars: dict[str, Any] = {}
    all_ok = True
    for group_keys, floor in ((energy_keys, OPTION_A_ENERGY_FLOOR), (virial_pressure_keys, OPTION_A_VIRIAL_FLOOR)):
        for k in group_keys:
            d = float(double_ref[k])
            e_simd = abs(float(stock_simd[k]) - d)
            e_no = abs(float(stock_nosimd[k]) - d)
            e_cand = abs(float(candidate[k]) - d)
            lim = max(floor, OPTION_A_SCALAR_MULT * max(e_simd, e_no))
            ok = e_cand <= lim
            scalars[k] = {"cand_err": e_cand, "stock_worst_err": max(e_simd, e_no), "limit": lim, "pass": ok}
            all_ok = all_ok and ok

    def v6_rms(src: dict[str, float]) -> float:
        diffs = [float(src[k]) - float(double_ref[k]) for k in virial6_keys]
        return float(math.sqrt(sum(x * x for x in diffs) / len(diffs)))

    rms_simd = v6_rms(stock_simd)
    rms_no = v6_rms(stock_nosimd)
    rms_cand = v6_rms(candidate)
    rms_lim = OPTION_A_VIRIAL_RMS_MULT * max(rms_simd, rms_no)
    rms_ok = rms_cand <= rms_lim
    return {
        "pass": all_ok and rms_ok,
        "scalars": scalars,
        "virial6_rms": {"cand": rms_cand, "stock_worst": max(rms_simd, rms_no), "limit": rms_lim, "pass": rms_ok},
    }


def score_option_a_trajectory(
    steps_data: dict[int, dict[str, float]],
) -> dict[str, Any]:
    """Option A short-trajectory prefix checks at steps 1, 2, 5, 10, 25 (100 descriptive).

    Each entry expects: cand_vir_rms, stock_worst_vir_rms, cand_pos_rms, stock_worst_pos_rms.
    """
    out: dict[str, Any] = {}
    all_ok = True
    for step, row in sorted(steps_data.items()):
        descriptive = int(step) >= 100
        v_lim = OPTION_A_TRAJ_MULT * float(row["stock_worst_vir_rms"])
        p_lim = OPTION_A_TRAJ_MULT * float(row["stock_worst_pos_rms"])
        v_ok = float(row["cand_vir_rms"]) <= v_lim
        p_ok = float(row["cand_pos_rms"]) <= p_lim
        out[str(step)] = {
            "descriptive": descriptive,
            "vir_rms_pass": v_ok,
            "vir_rms": float(row["cand_vir_rms"]),
            "vir_rms_limit": v_lim,
            "pos_rms_pass": p_ok,
            "pos_rms": float(row["cand_pos_rms"]),
            "pos_rms_limit": p_lim,
            "pass": True if descriptive else (v_ok and p_ok),
        }
        if not descriptive:
            all_ok = all_ok and v_ok and p_ok
    return {"pass": all_ok, "steps": out}


def score_c03_charged_fp64(
    *,
    f_oracle: np.ndarray,
    f_mesh: np.ndarray,
    f_c03: np.ndarray,
    e_oracle: dict[str, float],
    e_mesh: dict[str, float],
    e_c03: dict[str, float],
) -> dict[str, Any]:
    """Section 16 C03 FP64 converged-Ewald charged-site accuracy check."""
    fo = np.asarray(f_oracle, dtype=np.float64)
    fm = np.asarray(f_mesh, dtype=np.float64)
    fc = np.asarray(f_c03, dtype=np.float64)
    dc = fc - fo
    dm = fm - fo
    rel_l2 = float(np.linalg.norm(dc) / np.linalg.norm(fo)) if np.linalg.norm(fo) > 0 else float("inf")
    rms_c = float(np.sqrt(np.mean(np.sum(dc ** 2, axis=1))))
    rms_m = float(np.sqrt(np.mean(np.sum(dm ** 2, axis=1))))
    peak_c = float(np.max(np.abs(dc)))
    f_checks = {
        "rel_l2": {"value": rel_l2, "limit": C03_CHARGED_REL_L2_MAX, "pass": rel_l2 <= C03_CHARGED_REL_L2_MAX},
        "rms": {"value": rms_c, "limit": C03_CHARGED_RMS_MAX, "pass": rms_c <= C03_CHARGED_RMS_MAX},
        "peak_comp": {"value": peak_c, "limit": C03_CHARGED_PEAK_MAX, "pass": peak_c <= C03_CHARGED_PEAK_MAX},
        "rms_vs_mesh": {"value": rms_c, "mesh_rms": rms_m, "limit": C03_CHARGED_VS_MESH_FRAC * rms_m, "pass": rms_c <= C03_CHARGED_VS_MESH_FRAC * rms_m},
    }
    e_checks: dict[str, Any] = {}
    for k, ov in e_oracle.items():
        ec = abs(float(e_c03[k]) - float(ov))
        em = abs(float(e_mesh[k]) - float(ov))
        lim = C03_ENERGY_ABS + C03_ENERGY_REL * abs(float(ov))
        ok = ec <= lim
        if k.lower() in ("reciprocal", "coul_recip", "total", "coul_total"):
            ok = ok and (ec <= C03_ENERGY_VS_MESH_FRAC * em)
        e_checks[k] = {"cand_err": ec, "mesh_err": em, "limit": lim, "pass": ok}
    return {
        "pass": all(c["pass"] for c in f_checks.values()) and all(c["pass"] for c in e_checks.values()),
        "forces": f_checks,
        "energies": e_checks,
        "note": "Historical C03 solver accuracy only; does NOT convert fixed-mesh parity into a pass or qualify C03.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="JSON bundle containing ref/cand arrays/dicts.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"schema": "nova.g2_score.1"}
    if "forces_ref" in data and "forces_cand" in data:
        out["forces"] = score_forces(np.asarray(data["forces_ref"]), np.asarray(data["forces_cand"]))
    if "energies_ref" in data and "energies_cand" in data:
        out["energies"] = score_energies(data["energies_ref"], data["energies_cand"], zero_charge=bool(data.get("zero_charge", True)))
    if "virial_ref" in data and "virial_cand" in data:
        out["virial"] = score_virial(np.asarray(data["virial_ref"]), np.asarray(data["virial_cand"]))
    if "pressure_ref" in data and "pressure_cand" in data:
        out["pressure"] = score_pressure(data["pressure_ref"], data["pressure_cand"])
    if "kinetic_ref" in data and "kinetic_cand" in data:
        out["kinetic"] = score_kinetic_and_controls(data["kinetic_ref"], data["kinetic_cand"])
    out["strict_pass"] = all(out[k]["pass"] for k in ("forces", "energies", "virial", "pressure", "kinetic") if k in out)
    write_json(args.out, out)
    print(f"G2 strict_pass={out['strict_pass']} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
