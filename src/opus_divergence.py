#!/usr/bin/env python3
"""Twin-run trajectory divergence diagnostics for gmx5x-triad (Gate 2b, DIAGNOSTIC ONLY).

Several runs start from the identical .tpr; their full-precision states (x, v, box) are
compared at matching step counts against a reference run:

    --ref  stock1=DIR     reference (stock run 1)
    --env  stock2=DIR     envelope: stock run 2, or a stock variant that only changes the
                          summation order (e.g. -nb cpu vs gpu, another -ntomp)
    --cand NAME=DIR       candidate engine run(s); repeatable

Per step: RMS/max |dx| (minimum image), RMS/max |dv|, relative box difference, bitwise
identity, and RMS |dx| per residue name (e.g. CHOL vs W). Per run: fit of
ln d(t) = ln d0 + lambda*t over the pre-saturation window (floor < d < ceil).

Reading: roundoff-seeded divergence grows ~exponentially (lambda = the system's Lyapunov
exponent, independent of the seed). A candidate with exact physics tracks the envelope up to
a constant factor (summation-order noise level), so ratio = d_cand/d_env stays O(1-10). A
systematic force/vsite/constraint/virial error eps adds ~0.5*eps*(F/m)*t^2 and shows up as an
early excess of orders of magnitude, long before multi-ns averages could see it.

Not a formal gate: stock may be bitwise deterministic (then --env carries no information;
use a summation-order variant), and a different but exact summation order legitimately shifts
the curve by about one decade.

Inputs: DIR/<pattern> with placeholders {n} (step) and optional {label}; default
'twin/{n}/md.cpt'. A missing .cpt falls back to a same-stem .trr. .cpt files are converted
with `gmx trjconv` via the shared reader in src/neon_struct_metrics.py (needs a gmx at least
as new as the writer); .trr/.gro are read directly (no gmx needed).

Usage:
  python3 -I src/opus_divergence.py analyze --ref stock1=R1 --env stock2=R2 --cand fast=C \
      [--steps 1,2,5,10,20,50,100,200,500,1000] [--pattern 'twin/{n}/md.cpt'] [--gro auto] \
      [--dt 0.02] [--gmx PATH] [--json OUT.json]
  python3 -I src/opus_divergence.py selftest

Owner lock in BOARD.md: src/opus_* ([OPUS], 2026-12-17). Dependencies: stdlib + numpy
(+ scipy, imported by the shared neon reader).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

_SELF = globals().get("__file__") or ""
if _SELF and not _SELF.startswith("<"):
    HERE = Path(_SELF).resolve().parent
else:  # executed as `python3 -` over ssh (__file__ == '<stdin>'): use $GMX5X_SRC or ./src from the repo root
    HERE = Path(os.environ.get("GMX5X_SRC", "src")).resolve()
REPO = HERE.parent
DEFAULT_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
DEFAULT_GRO = {
    5259: REPO / "benchmarks/sc_membrane_1x1_cg/prod_unrestr.gro",
    67566: REPO / "benchmarks/sp2_surf1268_rf/prod.gro",
}


def load_reader():
    """Import src/neon_struct_metrics.py by path (works under python3 -I, no sys.path edits)."""
    path = HERE / "neon_struct_metrics.py"
    spec = importlib.util.spec_from_file_location("neon_struct_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def resolve(dir_: Path, pattern: str, label: str, n: int) -> Path | None:
    p = dir_ / pattern.format(n=n, label=label)
    if p.exists():
        return p
    if p.suffix.lower() == ".cpt" and p.with_suffix(".trr").exists():
        return p.with_suffix(".trr")
    return None


def load_state(path: Path, nsm, gmx: str | None) -> dict:
    suf = path.suffix.lower()
    if suf == ".cpt":
        d = nsm.read_cpt_via_gmx(path, gmx)
        box = np.asarray(d["box"], dtype=np.float64)
        box = np.diag(box).copy() if box.ndim == 2 else box
        return {"step": d["step"], "x": d["x"], "v": d["v"], "box": box}
    if suf == ".trr":
        frames = list(nsm.iter_trr(path))
        if not frames:
            raise ValueError(f"empty trr {path}")
        step, _t, bdiag, x, v = frames[-1]
        return {"step": step, "x": x, "v": v, "box": np.asarray(bdiag, dtype=np.float64)}
    if suf == ".gro":
        x, v, box = nsm.read_gro(path)
        return {"step": None, "x": x, "v": v, "box": box}
    raise ValueError(f"unsupported state file {path}")


def residue_groups(gro: Path | None, natoms: int) -> dict[str, np.ndarray]:
    if gro is None or not gro.exists():
        return {}
    lines = gro.read_text().splitlines()
    if int(lines[1].strip()) != natoms:
        return {}
    names = np.array([lines[2 + i][5:10].strip() for i in range(natoms)])
    return {str(r): np.flatnonzero(names == r) for r in dict.fromkeys(names.tolist())}


def compare(a: dict, b: dict, groups: dict[str, np.ndarray]) -> dict:
    box = a["box"]
    dx = b["x"] - a["x"]
    dx = dx - box * np.rint(dx / box)
    d2 = np.einsum("ij,ij->i", dx, dx)
    out = {
        "dx_rms_nm": float(math.sqrt(d2.mean())),
        "dx_max_nm": float(math.sqrt(d2.max())),
        "bitwise_x": bool(np.array_equal(a["x"], b["x"])),
        "dbox_rel": float(np.max(np.abs(b["box"] - a["box"]) / a["box"])),
    }
    if a["v"] is not None and b["v"] is not None:
        dv = b["v"] - a["v"]
        v2 = np.einsum("ij,ij->i", dv, dv)
        out["dv_rms_nm_ps"] = float(math.sqrt(v2.mean()))
        out["dv_max_nm_ps"] = float(math.sqrt(v2.max()))
        out["bitwise_v"] = bool(np.array_equal(a["v"], b["v"]))
    if groups:
        out["dx_rms_by_resname_nm"] = {g: float(math.sqrt(d2[idx].mean())) for g, idx in groups.items()}
    return out


def fit_growth(series: list[tuple[int, float]], dt: float, floor: float, ceil: float) -> dict | None:
    pts = [(n * dt, math.log(d)) for n, d in series if floor < d < ceil]
    if len(pts) < 2:
        return None
    t = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    lam, c = np.linalg.lstsq(np.vstack([t, np.ones_like(t)]).T, y, rcond=None)[0]
    return {"lambda_per_ps": float(lam), "d0_nm": float(math.exp(c)), "n_points": len(pts),
            "t_window_ps": [float(t.min()), float(t.max())]}


def verdict(cand: dict[int, dict], env: dict[int, dict] | None, args) -> dict:
    """Heuristic classification; thresholds are CLI-tunable and documented in the JSON."""
    steps = sorted(cand)
    if all(cand[n]["bitwise_x"] and cand[n].get("bitwise_v", True) for n in steps):
        return {"verdict": "IDENTICAL", "note": "bitwise identical to reference at every step"}
    env_det = env is not None and all(env[n]["bitwise_x"] and env[n].get("bitwise_v", True)
                                      for n in steps if n in env)
    if env is None or env_det or not any(n in env for n in steps):
        early = [cand[n]["dx_rms_nm"] for n in steps if n <= args.abs_steps]
        worst = max(early) if early else float("nan")
        ok = bool(early) and worst <= args.abs_limit
        return {"verdict": ("CONSISTENT_ABS" if ok else "SUSPECT_ABS"),
                "envelope": ("bitwise-deterministic stock" if env_det else "none"),
                "max_early_dx_rms_nm": worst, "abs_limit_nm": args.abs_limit, "abs_steps": args.abs_steps,
                "note": "no usable envelope: compare to a summation-order stock variant "
                        "(-nb cpu vs gpu, other -ntomp) for a relative check"}
    ratios = {}
    skipped_floor = []
    for n in steps:
        if n not in env:
            continue
        e, c = env[n]["dx_rms_nm"], cand[n]["dx_rms_nm"]
        if e >= args.ceil and c >= args.ceil:
            continue  # both saturated: no information
        if max(e, c) < args.floor:
            skipped_floor.append(n)  # both at the float32 quantization floor (sub-ULP rounding flips)
            continue
        ratios[n] = c / max(e, args.floor)  # finite by construction
    if not ratios:
        return {"verdict": "NO_INFORMATIVE_STEPS", "skipped_below_floor": skipped_floor,
                "note": "all common steps below the floor or saturated; add intermediate steps"}
    mx = max(ratios.values())
    v = "CONSISTENT" if mx <= args.ratio_ok else ("INVESTIGATE" if mx <= args.ratio_bad else "SUSPECT")
    worst_step = max(ratios, key=lambda k: ratios[k])
    return {"verdict": v, "max_ratio_to_envelope": mx, "worst_step": worst_step,
            "ratio_by_step": {str(k): r for k, r in ratios.items()},
            "skipped_below_floor": skipped_floor, "floor_nm": args.floor,
            "thresholds": {"ok": args.ratio_ok, "bad": args.ratio_bad}}


def finite(obj):
    """Recursively replace non-finite floats by None so the JSON stays standard (no Infinity/NaN)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [finite(v) for v in obj]
    return obj


def reassess(args) -> dict:
    """Recompute candidate verdicts from an existing analyze-JSON (no state files or gmx needed)."""
    rep = json.loads(Path(args.report).read_text())  # tolerates legacy bare Infinity
    env_lab = rep.get("envelope")

    def per_run(lab):
        return {int(n): ps for n, ps in rep["runs"][lab]["per_step"].items()}

    env = per_run(env_lab) if env_lab in rep["runs"] else None
    for lab, r in rep["runs"].items():
        if r.get("kind") == "cand" and r["per_step"]:
            r["assessment"] = verdict(per_run(lab), env, args)
    rep["reassessed_with"] = {"floor_nm": args.floor, "saturation_nm": args.ceil,
                              "ratio_ok": args.ratio_ok, "ratio_bad": args.ratio_bad}
    return rep


def parse_runs(items: list[str] | None) -> list[tuple[str, Path]]:
    out = []
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected LABEL=DIR, got {it!r}")
        lab, d = it.split("=", 1)
        out.append((lab, Path(d)))
    return out


def analyze(args) -> dict:
    nsm = load_reader()
    steps = [int(s) for s in args.steps.split(",") if s.strip()]
    (ref_lab, ref_dir), = parse_runs([args.ref])
    env_runs = parse_runs([args.env] if args.env else None)
    cand_runs = parse_runs(args.cand)
    runs = [("ref", ref_lab, ref_dir)] + [("env", l, d) for l, d in env_runs] + [("cand", l, d) for l, d in cand_runs]

    report: dict = {"tool": "opus_divergence.py", "version": 1, "diagnostic_only": True,
                    "reference": ref_lab, "envelope": env_runs[0][0] if env_runs else None,
                    "candidates": [l for l, _ in cand_runs], "steps": steps, "dt_ps": args.dt,
                    "fit_floor_nm": args.floor, "saturation_nm": args.ceil, "runs": {}, "missing": []}
    groups: dict[str, np.ndarray] | None = None
    per_run: dict[str, dict[int, dict]] = {l: {} for _, l, _ in runs if _ != "ref"}
    for n in steps:
        pref = resolve(ref_dir, args.pattern, ref_lab, n)
        if pref is None:
            report["missing"].append(f"{ref_lab}:{n}")
            continue
        a = load_state(pref, nsm, args.gmx)
        if a["step"] is not None and a["step"] != n:
            report.setdefault("step_mismatch", []).append(f"{ref_lab}:{n}->{a['step']}")
        if groups is None:
            gro = DEFAULT_GRO.get(a["x"].shape[0]) if args.gro == "auto" else (Path(args.gro) if args.gro else None)
            groups = residue_groups(gro, a["x"].shape[0])
            report["natoms"] = int(a["x"].shape[0])
            report["groups"] = {g: int(len(i)) for g, i in groups.items()}
        for kind, lab, d in runs:
            if kind == "ref":
                continue
            p = resolve(d, args.pattern, lab, n)
            if p is None:
                report["missing"].append(f"{lab}:{n}")
                continue
            b = load_state(p, nsm, args.gmx)
            if b["x"].shape != a["x"].shape:
                raise SystemExit(f"natoms mismatch {lab}:{n}")
            if b["step"] is not None and b["step"] != n:
                report.setdefault("step_mismatch", []).append(f"{lab}:{n}->{b['step']}")
            per_run[lab][n] = compare(a, b, groups or {})

    env_lab = env_runs[0][0] if env_runs else None
    for kind, lab, _ in runs:
        if kind == "ref":
            continue
        series = [(n, per_run[lab][n]["dx_rms_nm"]) for n in sorted(per_run[lab])]
        sat = next((n for n, d in series if d >= args.ceil), None)
        entry = {"kind": kind, "per_step": {str(n): per_run[lab][n] for n in sorted(per_run[lab])},
                 "fit_dx": fit_growth(series, args.dt, args.floor, args.ceil), "saturation_step": sat}
        if kind == "cand" and per_run[lab]:
            entry["assessment"] = verdict(per_run[lab], per_run.get(env_lab) if env_lab else None, args)
        report["runs"][lab] = entry
    return report


def print_table(rep: dict) -> None:
    labs = list(rep["runs"])
    print(f"# opus_divergence  ref={rep['reference']}  env={rep['envelope']}  natoms={rep.get('natoms')}  "
          f"groups={rep.get('groups')}")
    print("step " + " ".join(f"{l + ':dx_rms':>18s} {l + ':dv_rms':>18s}" for l in labs))
    for n in rep["steps"]:
        row = [f"{n:4d}"]
        for l in labs:
            ps = rep["runs"][l]["per_step"].get(str(n))
            if ps is None:
                row.append(f"{'-':>18s} {'-':>18s}")
            else:
                tag = "=" if ps["bitwise_x"] else ""
                row.append(f"{ps['dx_rms_nm']:17.3e}{tag:1s} {ps.get('dv_rms_nm_ps', float('nan')):18.3e}")
        print(" ".join(row))
    for l in labs:
        r = rep["runs"][l]
        print(f"{l}: fit={r['fit_dx']}  saturation_step={r['saturation_step']}")
        if "assessment" in r:
            print(f"{l}: {r['assessment']['verdict']}  {json.dumps(r['assessment'])}")
    if rep["missing"]:
        print(f"missing: {rep['missing']}")
    if rep.get("step_mismatch"):
        print(f"step mismatch: {rep['step_mismatch']}")


# ----------------------------------------------------------------------------- selftest
def _write_trr(path: Path, step: int, t: float, box: np.ndarray, x: np.ndarray, v: np.ndarray) -> None:
    n = x.shape[0]
    with path.open("wb") as f:
        f.write(struct.pack(">i", 1993))
        f.write(struct.pack(">ii", 13, 12))
        f.write(b"GMX_trn_file")
        f.write(struct.pack(">13i", 0, 0, 36, 0, 0, 0, 0, 12 * n, 12 * n, 0, n, step, 0))
        f.write(struct.pack(">ff", t, 0.0))
        f.write(np.diag(box).astype(">f4").tobytes())
        f.write(x.astype(">f4").tobytes())
        f.write(v.astype(">f4").tobytes())


def selftest() -> int:
    rng = np.random.default_rng(12345)
    n, L, dt, lam = 3000, 5.0, 0.02, 2.0
    box = np.array([L, L, L])
    x0 = rng.uniform(0, L, (n, 3))
    v0 = rng.normal(0, 0.2, (n, 3))

    def perturbed(d_rms: float, seed: int) -> np.ndarray:
        u = np.random.default_rng(seed).normal(size=(n, 3))
        u *= d_rms / math.sqrt(np.einsum("ij,ij->i", u, u).mean())
        return np.mod(x0 + u, L)

    def chaos(t: float, d0: float) -> float:
        return min(d0 * math.exp(lam * t), 0.5)

    variants = {
        "stock1": lambda t, s: x0,
        "stock2": lambda t, s: perturbed(chaos(t, 2e-6), s),
        "exact": lambda t, s: perturbed(chaos(t, 5e-6), s + 1),  # different summation order
        "bug1e-2": lambda t, s: perturbed(chaos(t, 2e-6) + 0.5 * 1e-2 * 1.4 * t * t, s + 2),
        "same": lambda t, s: x0,
    }
    with tempfile.TemporaryDirectory(prefix="opus_div_selftest_") as td:
        root = Path(td)
        for lab, fn in variants.items():
            for k, step in enumerate(DEFAULT_STEPS):
                p = root / lab / "twin" / str(step)
                p.mkdir(parents=True)
                _write_trr(p / "md.trr", step, step * dt, box, fn(step * dt, 1000 * k), v0)
        ns = argparse.Namespace(
            ref=f"stock1={root / 'stock1'}", env=f"stock2={root / 'stock2'}",
            cand=[f"exact={root / 'exact'}", f"bug1e-2={root / 'bug1e-2'}", f"same={root / 'same'}"],
            steps=",".join(map(str, DEFAULT_STEPS)), pattern="twin/{n}/md.cpt", gro=None, dt=dt,
            gmx=None, floor=1e-6, ceil=0.05, ratio_ok=10.0, ratio_bad=100.0, abs_limit=1e-5, abs_steps=20)
        rep = analyze(ns)
        print_table(rep)
        got = {l: rep["runs"][l]["assessment"]["verdict"] for l in ("exact", "bug1e-2", "same")}
        lam_fit = rep["runs"]["stock2"]["fit_dx"]["lambda_per_ps"]
        # deterministic-envelope branch
        ns.env = f"stock2={root / 'same'}"
        ns.cand = [f"exact={root / 'exact'}"]
        det = analyze(ns)["runs"]["exact"]["assessment"]["verdict"]
    # regression (2026-12-17 Astra twins): step-1 envelope exactly 0 / candidate sub-ULP must not flag
    def ps(d):
        return {"dx_rms_nm": d, "bitwise_x": d == 0.0, "bitwise_v": False}
    env_q = {1: ps(0.0), 2: ps(1.8e-9), 5: ps(8.1e-7), 10: ps(2.4e-6), 50: ps(3.0e-5), 100: ps(1.7e-4)}
    cand_q = {1: ps(9.2e-10), 2: ps(1.0e-10), 5: ps(8.6e-7), 10: ps(3.2e-6), 50: ps(3.8e-5), 100: ps(1.8e-4)}
    quant = verdict(cand_q, env_q, ns)["verdict"]
    ok = (got == {"exact": "CONSISTENT", "bug1e-2": "SUSPECT", "same": "IDENTICAL"}
          and abs(lam_fit - lam) < 0.3 and det in ("CONSISTENT_ABS", "SUSPECT_ABS") and quant == "CONSISTENT")
    print(f"selftest verdicts={got} lambda_fit={lam_fit:.3f} (true {lam}) deterministic_env->{det} "
          f"quantization_case->{quant}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pa = sub.add_parser("analyze", help="compare twin runs against a reference")
    pa.add_argument("--ref", required=True, help="LABEL=DIR of the reference (stock run 1)")
    pa.add_argument("--env", default=None, help="LABEL=DIR of the envelope run (stock run 2 / variant)")
    pa.add_argument("--cand", action="append", default=[], help="LABEL=DIR of a candidate; repeatable")
    pa.add_argument("--steps", default=",".join(map(str, DEFAULT_STEPS)))
    pa.add_argument("--pattern", default="twin/{n}/md.cpt", help="path under DIR; {n}=step, {label}=label")
    pa.add_argument("--gro", default="auto", help="residue-name source .gro ('auto' = benchmark .gro by natoms)")
    pa.add_argument("--dt", type=float, default=0.02)
    pa.add_argument("--gmx", default=None, help="gmx binary for .cpt conversion (default: PATH)")
    pa.add_argument("--floor", type=float, default=1e-6, help="fit floor for RMS dx [nm]")
    pa.add_argument("--ceil", type=float, default=0.05, help="saturation threshold for RMS dx [nm]")
    pa.add_argument("--ratio-ok", dest="ratio_ok", type=float, default=10.0)
    pa.add_argument("--ratio-bad", dest="ratio_bad", type=float, default=100.0)
    pa.add_argument("--abs-limit", dest="abs_limit", type=float, default=1e-5,
                    help="no-envelope fallback: max RMS dx [nm] allowed at steps <= --abs-steps")
    pa.add_argument("--abs-steps", dest="abs_steps", type=int, default=20)
    pa.add_argument("--json", default=None)
    pr = sub.add_parser("reassess", help="recompute verdicts from an existing analyze JSON")
    pr.add_argument("report")
    pr.add_argument("--floor", type=float, default=1e-6)
    pr.add_argument("--ceil", type=float, default=0.05)
    pr.add_argument("--ratio-ok", dest="ratio_ok", type=float, default=10.0)
    pr.add_argument("--ratio-bad", dest="ratio_bad", type=float, default=100.0)
    pr.add_argument("--abs-limit", dest="abs_limit", type=float, default=1e-5)
    pr.add_argument("--abs-steps", dest="abs_steps", type=int, default=20)
    pr.add_argument("--json", default=None)
    sub.add_parser("selftest", help="synthetic check of the analysis logic")
    args = ap.parse_args()
    if args.cmd == "selftest":
        return selftest()
    rep = reassess(args) if args.cmd == "reassess" else analyze(args)
    print_table(rep)
    if args.json:
        Path(args.json).write_text(json.dumps(finite(rep), indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
