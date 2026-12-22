#!/usr/bin/env python3
"""Selftest of scorer v1.8. Parts are independent and can run at the same time:

  sealed   the complete battery of the sealed scorer v1.5 with the v1.8 overrides active
  flow     C22b v2: planted faults in real GCC 11.4 code, optional real libraries
  g22      section 8.11.1 on every archived restart arm, leave-one-out tests, controls that must fail or pass
  drift    section 8.11.2: segments, list plans, bookkeeping, oracle frames, decisions, complete rows
  binding  live-vs-guard comparison and its false-failure rate on archived same-engine runs
  frames   section 8.11.2 (c): every archived end state against the FP64 oracle, damaged constraint virials must fail
  runner   manifests, run parameters of real dumps, coverage of every phase, comparison with v1.7, g0 command line
  g3cli    every kind of G-3 row through the command line
  g2cli    the archived 2C restart manifest through the command line

usage: selftest_v18.py PART [PART ...] --config selftest_paths.json --out DIR
The config names the read-only data (see selftest_paths.json); nothing outside --out and TMPDIR is written."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import re
import struct
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("opus_v73_scorer_v18", HERE / "opus_v73_scorer_v18.py")
V = importlib.util.module_from_spec(_s)
sys.modules[_s.name] = V
_s.loader.exec_module(V)
J = V.J
RES: list = []
CFG: dict = {}
V17 = "b82d6148bda505da43c0d646c5f47d5c76823bce32cf102e0bc6b32a4dcbf0a6"


def check(name: str, ok: bool, detail=None) -> None:
    RES.append({"name": name, "pass": bool(ok), "detail": detail})
    if not ok:
        print("NOT OK", name, json.dumps(detail, default=str)[:600], flush=True)


def refused(name: str, fn, text: str = "") -> None:
    """fn must raise ScoreError (message containing text)."""
    try:
        r = fn()
    except J.ScoreError as ex:
        check(name, text in str(ex), {"refused": str(ex)[:300]})
        return
    except Exception as ex:                          # noqa: BLE001
        check(name, False, {"wrong exception": f"{type(ex).__name__}: {ex}"[:300]})
        return
    check(name, False, {"not refused": str(r)[:300]})


def cfg_path(*keys: str) -> Path:
    v = CFG
    for k in keys:
        v = v[k]
    return Path(v)


def cfg(key: str) -> Path:
    p = Path(CFG[key])
    if not p.exists():
        raise SystemExit(f"config {key}: {p} does not exist")
    return p


def oracle():
    return J.load_module(V.find("opus_v73_oracle.py"), J.ORACLE_SHA_SEALED, "opus_v73_oracle")[0]


# ------------------------------------------------------------------------------------------------- sealed
def part_sealed(tmp: Path) -> None:
    """The synthetic observer listing of the v1.5 battery uses [rbp-..] slots without the prologue line that makes rbp a frame
    pointer. The value-flow rule rightly refuses that, so the harness (not the scorer) completes the listing."""
    keep = J.plf_fingerprint
    completed = []

    def complete(dis):
        def d(lib, sym):
            t = dis(lib, sym)
            if "[rbp-" in t and not re.search(r"\bmov\s+rbp,rsp", t):
                t, n = re.subn(r"(?m)^(\s*1000:\s+endbr64)$", "\\1\n    1001:\tmov    rbp,rsp", t, count=1)
                completed.append(n)
            return t
        return d
    J.plf_fingerprint = lambda lib, disasm=None, cstr=None: V.FLOW.fingerprint(J, lib, complete(disasm) if disasm else None, cstr)
    argv = ["--oracle", str(V.find("opus_v73_oracle.py")), "selftest", "--out", str(tmp / "sealed.json")]
    for k in ("g0", "no_dd", "fixtures", "n11", "sc13_ref", "scope2_root", "pforce_ref"):
        argv += ["--" + k.replace("_", "-"), str(cfg(k))]
    for p in CFG["pforce_libs"]:
        argv += ["--pforce-lib", p]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = J.main(argv)
    finally:
        J.plf_fingerprint = keep
    rep = json.loads((tmp / "sealed.json").read_text())
    s = rep.get("summary", rep)
    tests = next(v for v in (rep.get("tests"), rep.get("results"), rep.get("items"), s.get("tests")) if isinstance(v, list))
    bad = [t for t in tests if not (t.get("ok", t.get("pass")))]
    fp = [t["name"] for t in tests if "fingerprint" in str(t.get("name"))]
    check("sealed_v15_battery_with_v18_overrides", rc == 0 and not bad and len(tests) == 324,
          {"rc": rc, "tests": len(tests), "failed": [t.get("name") for t in bad], "fingerprint_cases": len(fp), "listings_completed": sum(completed)})
    check("sealed_v15_file_is_unchanged", V.sha256(V.find("opus_v73_scorer.py")) == V.PINS["opus_v73_scorer.py"], V.PINS["opus_v73_scorer.py"][:16])


# ------------------------------------------------------------------------------------------------- flow
def part_flow(tmp: Path) -> None:
    sp = importlib.util.spec_from_file_location("plf_planted_faults", HERE / "fixtures" / "plf_planted_faults.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    for nm, want, got, det in m.run_all(J, V.FLOW, HERE / "fixtures" / "plf_gcc114_listings.json"):
        check(f"flow_{nm}", want == got, {"want": want, "got": got, "detail": det})
    check("flow_is_what_the_zero_regression_row_calls", J.plf_fingerprint is not V.V15_FINGERPRINT and set(V.OVERRIDES) == {"plf_fingerprint"})
    shapes = set()
    for p in CFG["fingerprint_libs"]:
        r = J.plf_fingerprint(Path(p).resolve())
        shapes.add(r["fingerprint_sha256"])
        check(f"flow_real_library_{r['sha256'][:8]}", r["pass"], {"sqrt_sites": len(r["sqrt_sites"]), "sqrtf_calls": len(r["sqrtf_calls"]), "printf_calls": len(r["printf_calls"])})
    check("flow_real_libraries_share_one_shape", len(shapes) == 1, sorted(s[:16] for s in shapes))


# ------------------------------------------------------------------------------------------------- g22
def _res(roots):
    def res(p):
        for r in roots:
            q = Path(r) / p
            if q.exists():
                return q
        raise J.ScoreError(f"{p} not found under any archive root")
    return res


def _without_first_term(o, sysm, x, box):
    """Force of one bonded interaction: the difference of the oracle's bonded forces with and without it."""
    import copy
    kind = next(k for k in ("BONDS", "G96ANGLES", "ANGLES", "IDIHS", "PDIHS") if k in sysm.terms and len(sysm.terms[k]["atoms"]))
    less = copy.copy(sysm)
    less.terms = dict(sysm.terms)
    less.terms[kind] = {q: (v[1:] if isinstance(v, np.ndarray) and len(v) == len(sysm.terms[kind]["atoms"]) else v) for q, v in sysm.terms[kind].items()}
    F = []
    for s in (sysm, less):
        acc = o.Acc(s.natoms, 0.0)
        o.bonded(acc, s, x.astype(np.float64), box.astype(np.float64), {})
        F.append(acc.F)
    return kind, F[0] - F[1]


def _g22_arm(job) -> dict:
    label, arm, roots = job
    o = oracle()
    ctx = {"res": _res(roots), "stock_g0": cfg("g0"), "fixtures": cfg("fixtures")}
    S, sysm = V.load_seam(o, arm, ctx)
    env = S.envelopes()
    tag = f"{arm['id']}-{arm['mode']}-{arm['tier']}-N{arm['N']}"
    out = {"root": label, "arm": tag, "natoms": sysm.natoms, "response": S.response, "env": env, "sets": len(S.H), "branch": {}, "controls": {}}
    loo = [S.judge(j, S.envelopes(without=j)) for j in range(1, S.nn)]
    out["loo"] = {"cases": len(loo), "passed": sum(r["pass"] for r in loo), "max_ratio": max(r["forces"]["ratio"] for r in loo),
                  "pairs": S.envelopes(without=1)["pairs"]}
    for k, w in enumerate(("append", "noappend")):
        i = S.nn + k
        r = S.judge(i, env)
        old = J.env_gate_forces(S.F[i], S.F[0], S.F[:S.nn])
        out["branch"][w] = {"pass": r["pass"], "D15": r["forces"]["D15"], "D2": r["forces"]["D2"], "ratio": r["forces"]["ratio"],
                            "K": [r[q]["pass"] for q in ("K1_box", "K2_positions", "K3_velocities")], "K2": r["K2_positions"]["max_ratio"],
                            "v15_pass": old["pass"], "sign_flipped_pass": S.judge(i, env, sign=-1.0)["forces"]["pass"]}
    # controls on the append branch
    i, c = S.nn, out["controls"]
    lim = J.ENV_K * max(env["E15"], env["E2"], S.floor)
    d15, d2 = S.F[i] - S.F[0], S.residual(i, 0)
    still = np.all(S.X[i] == S.X[0], axis=1)
    k = int(np.where(still, np.maximum(V.norms(d15), V.norms(d2)), np.inf).argmin())
    now = S.judge(i, env)["forces"]                 # the larger limit among the measures that pass today decides just below it
    below = max(now[f"limit_{q}"] for q in ("D15", "D2") if now[q] <= 1.0)
    for nm, f in (("force_error_1.05_limits", 1.05 * lim), ("force_error_0.95_limits", 0.95 * below)):
        F = S.F[i].copy()
        F[k, 0] += f * (1.0 if d15[k, 0] >= 0 else -1.0)
        c[nm] = S.judge(i, env, F_i=F)["pass"]
    L = float(S.B[0][0, 0])
    m = int(np.abs(S.X[0][:, 0] - 0.4 * L).argmin())
    sp = float(np.spacing(np.float32(L)))
    for nm, f in (("coordinate_moved_2_spacings", 2.0), ("coordinate_moved_1_spacing", 1.0)):
        x = S.X[0].copy()
        x[m, 0] = np.float32(float(x[m, 0]) + f * sp)
        c[nm] = S.judge(i, env, x_i=x)["pass"]
    q = int(np.abs(S.V[0][:, 0]).argmin())
    lv = S.judge(i, env)["K3_velocities"]["limit"]
    for nm, f in (("velocity_error_1.05_limits", 1.05), ("velocity_error_0.95_limits", 0.95)):
        v = S.V[0].copy()
        v[q, 0] = np.float32(float(v[q, 0]) + f * lv)
        c[nm] = S.judge(i, env, v_i=v)["pass"]
    b = S.B[0].copy()
    b[1, 1] = np.nextafter(b[1, 1], np.float32(np.inf))
    c["box_changed_1_ulp"] = S.judge(i, env, b_i=b)["pass"]
    kind, dF = _without_first_term(o, sysm, S.X[i], S.B[i])
    c[f"deleted_{kind}_term"] = S.judge(i, env, F_i=S.F[i] - dF)["pass"]
    return out


def part_g22(tmp: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for label, key in (("scope2b-replay", "scope2b"), ("readback2c", "scope2c")):
        roots = [str(Path(p)) for p in CFG[key]["roots"]]
        man = json.loads(Path(CFG[key]["g2_manifest"]).read_text())
        jobs += [(label, a, roots) for a in man["g2"] if a.get("r1")]
    big = lambda j: -("M16384" in j[1]["id"]) * 10 - ("MEM_POPC" in j[1]["id"])  # noqa: E731
    jobs.sort(key=big)
    with ProcessPoolExecutor(8) as ex:
        arms = list(ex.map(_g22_arm, jobs))
    want = {(a["root"], a["arm"]): a for a in json.loads(cfg("g22_calibration").read_text())["arms"]}
    check("g22_all_32_archived_arms_scored", len(arms) == 32 and {(a["root"], a["arm"]) for a in arms} == set(want), len(arms))
    allb = [(a, w, b) for a in arms for w, b in a["branch"].items()]
    for a, w, b in allb:
        check(f"g22_{a['root']}_{a['arm']}_{w}_passes", b["pass"] and all(b["K"]), {k: b[k] for k in ("D15", "D2", "ratio", "K2")})
    for a in arms:
        c = want[(a["root"], a["arm"])]
        d = max(abs(a["branch"][w][q] - c[w][k]) for w in ("append", "noappend") for q, k in (("D15", "ratio_v15"), ("D2", "ratio_v2")))
        check(f"g22_{a['root']}_{a['arm']}_agrees_with_the_separate_calibration_code", d <= 1e-3, d)
        check(f"g22_{a['root']}_{a['arm']}_leave_one_out", a["loo"]["cases"] == a["loo"]["passed"] == 19 and a["loo"]["pairs"] == 171, a["loo"])
        for nm, got in a["controls"].items():
            check(f"g22_{a['root']}_{a['arm']}_{nm}", got is (("0.95" in nm) or ("1_spacing" in nm)), got)
    mx = {"D2": max(b["D2"] for _, _, b in allb), "ratio": max(b["ratio"] for _, _, b in allb), "loo": max(a["loo"]["max_ratio"] for a in arms),
          "loo_cases": sum(a["loo"]["cases"] for a in arms)}
    check("g22_pre_registered_maxima_reproduced", abs(mx["D2"] - 0.897) < 1e-3 and abs(mx["loo"] - 0.402) < 1e-3 and mx["loo_cases"] == 608, mx)
    e = next(a for a in arms if a["root"] == "readback2c" and a["arm"] == "MEM_POPC_POPG_Q4-pme-direct-N50")["branch"]
    check("g22_scope2c_arm11_v15_rule_still_fails_both_branches", not e["append"]["v15_pass"] and not e["noappend"]["v15_pass"]
          and abs(e["append"]["D15"] - 2.374) < 1e-3 and abs(e["noappend"]["D15"] - 1.845) < 1e-3, e)
    check("g22_scope2c_arm11_v2_rule_passes_at_0.787", all(e[w]["pass"] and abs(e[w]["ratio"] - 0.787) < 1e-3 for w in e), e)
    check("g22_scope2c_arm11_response_with_flipped_sign_fails", not any(e[w]["sign_flipped_pass"] for w in e))
    big = [a for a in arms if a["arm"].startswith("GEMINI_M16384")]
    check("g22_reciprocal_space_left_out_for_M16384_only", all((a["response"] == "short_range") == (a in big) for a in arms), sorted({a["response"] for a in arms}))
    (tmp / "g22_arms.json").write_text(json.dumps(arms, indent=1, default=J.jdefault))


# ------------------------------------------------------------------------------------------------- drift
def _drift_oracle():
    """The oracle with a memory: many synthetic replicas share one coordinate frame."""
    import hashlib
    o = oracle()
    real, mem = o.evaluate, {}

    def evaluate(sysm, x, box, opts=None):
        k = (sysm.natoms, sysm.ir["coulombtype"], hashlib.sha256(np.asarray(x).tobytes() + np.asarray(box).tobytes()).hexdigest())
        if k not in mem:
            mem[k] = real(sysm, x, box, opts)
        return mem[k]
    o.evaluate = evaluate
    return o


def _ctx(tmp: Path, **kw) -> dict:
    return dict({"res": Path, "counter_bits": 0x40000, "cache": tmp}, **kw)


def _edit(src: Path, dst: Path, fn) -> Path:
    dst.write_text(fn(Path(src).read_text(errors="replace")))
    return dst


def _token(text: str, tag: str, step: int, key: str, fn) -> str:
    """Change one key=value token of one printed row."""
    r = re.compile(rf"(?m)^({tag} step={step} .*?\b{key}=)(\S+)")
    assert len(r.findall(text)) == 1, (tag, step, key)
    return r.sub(lambda m: m.group(1) + fn(m.group(2)), text)


def _seg_leg(name: str) -> dict:
    d, w = cfg("two_segment_runs") / name, cfg("derived")
    return {"mdrun_out": [d / "mdrun.part1.out", d / "mdrun.part2.out"], "log": d / "prod.log", "edr_xvg": w / f"energy_{name}.xvg",
            "dump": w / f"dump_{name}.txt", "steps": 50000, "label": name,
            "frames": [{"step": 25000, "trr": d / "part1_frame.trr"}, {"step": 50000, "trr": d / "part2_frame.trr"}]}


def _no_pcoupl(t: str) -> str:
    """The dump gmx prints for the same run without pressure coupling: the five fields (11 lines) are gone, not only switched off."""
    t, k = re.subn(r"(?m)^(\s*pcoupl\s*=\s*)\S+\n(?:.*\n){11}(?=\s*refcoord-scaling\b)", r"\g<1>No\n", t, count=1)
    assert k == 1
    return t


def _dump(tmp: Path, name: str, seed=None, nvt=False, full=False) -> Path:
    """A TPR dump with another seed or without pressure coupling (tests only)."""
    t = (cfg("derived") / f"dump_{name}.txt").read_text()
    if seed is not None:
        t, k = re.subn(r"(?m)^(\s*ld-seed\s*=\s*)\S+", rf"\g<1>{seed}", t, count=1)
        assert k == 1
    if nvt:
        t = _no_pcoupl(t)
    p = tmp / f"dump_{name}_{seed}_{'nvt' if nvt else 'npt'}.txt"
    p.write_text(t if full else t[:1 << 18])
    return p


def _leg_2c(tmp: Path, rel: str, dump: str, npt: bool) -> dict:
    d = Path(CFG["scope2c"]["roots"][0]) / "runs/drift" / rel
    steps = max(int(s) for s in re.findall(r"(?m)^GMX5X_SCALAR step=(\d+) ", (d / "mdrun.out").read_text(errors="replace")))
    return {"mdrun_out": [d / "mdrun.out"], "log": d / "md.log", "edr_xvg": d / "energy.xvg", "steps": steps, "label": rel,
            "dump": cfg("derived") / f"dump_{dump}.txt" if npt else _dump(tmp, dump, nvt=True)}


RUNS_2C = [(f"primary/{i}/{t}/{e}/candidate", f"{i}_{'rf' if t in ('rf', 'none') else 'pme'}", e == "npt")
           for i, ts in (("GEMINI_Q4_PURE", ("rf", "direct", "spme")), ("MEM_POPC_POPG_Q4", ("rf", "direct", "spme")),
                         ("Q1_PURE_PLUS", ("rf", "direct", "spme")), ("MEM_NEUT_SC13", ("none",))) for t in ts for e in ("npt", "nvt")]


def _synth(o, tmp: Path, name: str, base: dict, dump: str, seed: int, slope: float, noise: float = 0.0, npt: bool = True) -> dict:
    """A replica with a chosen drift: a real run whose heat, barostat work and conserved energy are rewritten consistently for `seed`."""
    d = tmp / name
    d.mkdir(exist_ok=True)
    dp = _dump(d, dump, seed=seed, nvt=not npt, full=npt)
    prm = V.run_params(dp)
    rng = np.random.default_rng(seed)
    parts, outs, work0, cons = [V.read_part(p) for p in base["mdrun_out"]], [], None, {}
    x = parts[0]
    f = lambda kv, k: float.fromhex(kv[k])  # noqa: E731
    first = x["first"]
    if npt:
        a0 = {k: np.array([f(x["sc"][first], k)]) for k in V.SC_KEYS}
        work0 = float(V.crescale_fp64(prm, seed, np.array([first]), a0)[1][0])
    b0 = float(x["ch"][first]["baros_integral"])
    e0 = f(x["sc"][first], "total")
    new = {}
    for p in parts:
        for s in p["sc"]:
            if s in new:
                continue
            sc, ch = p["sc"][s], p["ch"][s]
            m = e0 + slope * s * prm["dt"] / 1000.0 + noise * float(rng.standard_normal())
            ba = (work0 + float(ch["baros_integral"]) - b0) if npt else 0.0
            th = m - f(sc, "total") + float(ch["cutoff_jump_integral"])
            cons[s] = float(np.float32(f(sc, "total") + th + ba))
            new[s] = (cons[s].hex(), f"{th!r},0,0", repr(ba))
    for k, p in enumerate(base["mdrun_out"]):
        lines = []
        for ln in Path(p).read_text(errors="replace").splitlines():
            m = re.match(r"GMX5X_(SCALAR|CHARGE) step=(\d+) ", ln)
            if m:
                c, th, ba = new[int(m.group(2))]
                ln = (re.sub(r"\bconserved=\S+", "conserved=" + c, ln) if m.group(1) == "SCALAR" else
                      re.sub(r"\bbaros_integral=\S+", "baros_integral=" + ba, re.sub(r"\btherm_integral=\S+", "therm_integral=" + th, ln)))
            lines.append(ln)
        outs.append(d / f"mdrun.part{k + 1}.out")
        outs[-1].write_text("\n".join(lines) + "\n")
    e = J.read_xvg(o, base["edr_xvg"])
    tm = e.pop("time")
    e["Conserved En."] = np.array([cons[int(round(q / prm["dt"]))] for q in tm])
    J.write_xvg(d / "energy.xvg", tm, e)
    return dict(base, mdrun_out=outs, edr_xvg=d / "energy.xvg", dump=dp, label=name)


def part_drift(tmp: Path) -> None:
    from scipy.stats import theilslopes
    o = _drift_oracle()
    tool = J.load_module(V.find("opus_vals6_drift_decomp.py"), J.DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")[0]
    ctx = _ctx(tmp)

    # --- segments: four real two-segment runs of the release library, then damaged copies of one
    runs = {}
    for nm in ("iso_B", "iso_SystemC", "semiiso_SC13", "semiiso_POPC_POPG_Q4"):
        r = runs[nm] = V.merged_run(o, _seg_leg(nm), ctx, True)
        check(f"seg_{nm}_merges", len(r["seams"]) == 1 and r["seams"][0]["pass"] and r["span_ps"] == 1000.0, r["seams"])
        b = V.score_bookkeeping(o, r, ctx)
        check(f"seg_{nm}_bookkeeping_passes", b["pass"], b)
        check(f"seg_{nm}_slope_equals_scipy", V.theil_sen(r["t"], r["metric"]) == float(theilslopes(r["metric"], r["t"])[0]) * 1000.0, r["R"])
    leg = _seg_leg("semiiso_POPC_POPG_Q4")
    p1, p2 = leg["mdrun_out"]
    row = lambda t, tag, s: re.sub(rf"(?m)^{tag} step={s} .*\n", "", t, count=1)  # noqa: E731

    def bad(nm, text, **kw):
        q = dict(leg, **kw)
        refused(f"seg_refuses_{nm}", lambda: V.merged_run(o, q, ctx, True), text)
    t1, t2 = tmp / "p1.out", tmp / "p2.out"
    bad("a_missing_row", "missing or extra rows", mdrun_out=[_edit(p1, t1, lambda t: row(row(t, "GMX5X_SCALAR", 5000), "GMX5X_CHARGE", 5000)), p2])
    bad("a_row_without_its_charge_line", "same rising steps", mdrun_out=[_edit(p1, t1, lambda t: row(t, "GMX5X_CHARGE", 5000)), p2])
    bad("a_row_printed_twice", "printed twice", mdrun_out=[_edit(p1, t1, lambda t: t + "GMX5X_SCALAR step=100 time=0x0p+0\n"), p2])
    bad("a_barostat_event_counted_twice_at_the_seam", "not one state",
        mdrun_out=[p1, _edit(p2, t2, lambda t: _token(t, "GMX5X_CHARGE", 25000, "baros_integral", lambda v: repr(float(v) + 1.0)))])
    bad("a_box_changed_by_1_ulp_at_the_seam", "not one state",
        mdrun_out=[p1, _edit(p2, t2, lambda t: _token(t, "GMX5X_SCALAR", 25000, "Lz", lambda v: float(np.nextafter(np.float32(float.fromhex(v)), np.float32(99))).hex()))])
    bad("a_conserved_energy_jump_at_the_seam", "not one state",
        mdrun_out=[p1, _edit(p2, t2, lambda t: _token(t, "GMX5X_SCALAR", 25000, "conserved", lambda v: (float.fromhex(v) + 1.0).hex()))])
    bad("segments_in_the_wrong_order", "starts at step", mdrun_out=[p2, p1])
    bad("one_segment_listed_twice", "listed twice", mdrun_out=[p1, p1])
    bad("a_missing_last_segment", "the run ends at step", mdrun_out=[p1])
    bad("a_failure_flag", "failure flags", mdrun_out=[p1, _edit(p2, t2, lambda t: t.replace("failure_flags=0x0", "failure_flags=0x2"))])
    bad("a_cutoff_jump_that_does_not_telescope", "telescoping",
        mdrun_out=[p1, _edit(p2, t2, lambda t: _token(t, "GMX5X_CHARGE", 30000, "cutoff_jump_integral", lambda v: repr(float(v) + 0.5)))])
    bad("an_unplanned_restart_in_md_log", "engine starts", log=_edit(leg["log"], tmp / "log", lambda t: t + re.search(r"(?m)^GMX5X_NATIVE active .*$", t).group(0) + "\n"))
    lines = Path(leg["edr_xvg"]).read_text().splitlines()
    bad("an_energy_file_without_the_last_row", "every nstenergy step", edr_xvg=_edit(leg["edr_xvg"], tmp / "e.xvg", lambda t: "\n".join(lines[:-1]) + "\n"))
    k = next(i for i, v in enumerate(re.findall(r'legend "(.*?)"', "\n".join(lines))) if v == "Pressure") + 1
    cells = lines[-3].split()
    cells[k] = f"{float(cells[k]) + 0.01:.6f}"
    bad("an_energy_file_that_differs_from_the_printed_rows", "differs from the printed rows",
        edr_xvg=_edit(leg["edr_xvg"], tmp / "e.xvg", lambda t: "\n".join(lines[:-3] + [" ".join(cells)] + lines[-2:]) + "\n"))
    refused("seg_refuses_an_npt_run_scored_as_nvt", lambda: V.merged_run(o, leg, ctx, False), "NVT run with pcoupl")
    q = dict(leg, dump=_dump(tmp, "semiiso_POPC_POPG_Q4", nvt=True))
    refused("seg_refuses_an_nvt_run_with_barostat_work", lambda: V.merged_run(o, q, ctx, False), "barostat work")
    lg = _leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/nvt/candidate", "MEM_POPC_POPG_Q4_rf", False)
    q = dict(lg, mdrun_out=[_edit(lg["mdrun_out"][0], tmp / "nvtbox.out", lambda t: _token(t, "GMX5X_SCALAR", 50000, "Lx", lambda v: float(np.nextafter(np.float32(float.fromhex(v)), np.float32(99))).hex()))])
    refused("seg_refuses_an_nvt_run_scored_as_npt", lambda: V.merged_run(o, lg, ctx, True), "NPT run with pcoupl")
    refused("seg_refuses_an_nvt_run_whose_box_changes_by_1_ulp", lambda: V.merged_run(o, q, ctx, False), "box of an NVT run changes")
    e = J.read_xvg(o, leg["edr_xvg"])
    tm = e.pop("time")
    J.write_xvg(tmp / "nobox.xvg", tm, {k: v for k, v in e.items() if k != "Box-X"})
    bad("an_npt_energy_file_without_box_terms", "lacks Box-X", edr_xvg=tmp / "nobox.xvg")
    refused("seg_refuses_two_segments_where_four_are_planned", lambda: V.score_frames(o, leg, runs["semiiso_POPC_POPG_Q4"], ctx, "MEM_POPC_POPG_Q4"), "are planned")
    refused("seg_refuses_two_segments_where_one_is_planned", lambda: V.score_frames(o, leg, runs["semiiso_POPC_POPG_Q4"], ctx, "GEMINI_M16384"), "are planned")

    # --- all 2C runs: same slope as the sealed v1.5 code, bookkeeping passes
    real = {}
    for rel, dump, npt in RUNS_2C:
        lg = _leg_2c(tmp, rel, dump, npt)
        r = real[rel] = V.merged_run(o, lg, ctx, npt)
        side = Path(lg["mdrun_out"][0]).with_name("thermo.decimal")
        old = J.drift_leg(o, {"series": {"thermo": [str(side)], "dt": 0.02}, "mdrun_out": [str(lg["mdrun_out"][0])]}, ctx, npt, True)
        R5 = J.theil_sen_per_ns(old["t"], old["full"])
        check(f"run2c_{rel}_slope_equals_v15", abs(r["R"] - R5) <= 1e-9 * max(1.0, abs(R5)), {"v18": r["R"], "v15": R5})
        if npt:
            b = V.score_bookkeeping(o, r, ctx)
            check(f"run2c_{rel}_bookkeeping_passes", b["pass"], b)

    # --- bookkeeping: what must be caught
    r = real["primary/MEM_POPC_POPG_Q4/rf/npt/candidate"]
    refused("work_refuses_another_seed", lambda: V.score_bookkeeping(o, dict(r, seed=r["seed"] + 1), ctx), "seed or the coupling parameters")
    refused("work_refuses_another_tau_p", lambda: V.score_bookkeeping(o, dict(r, prm=dict(r["prm"], **{"tau-p": 5.0})), ctx), "seed or the coupling parameters")
    keep = V.crescale_engine
    V.crescale_engine = lambda *q: keep(*q) * (1.0 + 1e-6)
    check("work_error_of_1e-6_relative_fails", not V.score_bookkeeping(o, r, ctx)["work"]["pass"])
    V.crescale_engine = keep
    a = dict(r["a"], pressure=r["a"]["pressure"].copy())
    a["pressure"][500] += 0.002
    b = V.score_bookkeeping(o, dict(r, a=a), ctx)
    check("pressure_identity_error_of_0.002_bar_in_one_row_fails", not b["pressure_identity"]["pass"] and b["work"]["pass"], b["pressure_identity"])
    for f, ok in ((0.2, False), (0.02, True)):
        a = dict(r["a"], therm=r["a"]["therm"] + f * r["t"] / 1000.0)
        b = V.score_bookkeeping(o, dict(r, a=a), ctx)
        check(f"slope_identity_with_{f}_kJ_mol_ns_{'passes' if ok else 'fails'}", b["slope_identity"]["pass"] is ok, b["slope_identity"])
    g = V.barostat_normals(int(r["seed"]), np.arange(0, 2_000_000, 5))
    check("barostat_normals_have_unit_variance_and_no_correlation", abs(g.mean()) < 0.01 and abs(g.std() - 1) < 0.01 and abs(np.corrcoef(g.T)[0, 1]) < 0.01,
          [float(g.mean()), float(g.std()), float(np.corrcoef(g.T)[0, 1])])

    # --- decisions
    D = lambda *q, **kw: V.decide_npt(*q, **kw)  # noqa: E731
    n = 10000                                        # limits: 150 (NVT), 726 (NPT)
    for nm, got, st in (
            ("nvt_small_mean_passes", V.decide_nvt([10, 12, 8], [], n), "PASS"),
            ("nvt_large_mean_fails", V.decide_nvt([200, 202, 198], [], n), "FAIL"),
            ("nvt_negative_mean_fails_too", V.decide_nvt([-200, -202, -198], [], n), "FAIL"),
            ("nvt_large_spread_is_undecidable", V.decide_nvt([-120, 0, 120], [], n), "UNDECIDABLE"),
            ("nvt_extension_can_decide", V.decide_nvt([-90, 0, 90], [1, 2, 3], n), "PASS"),
            ("nvt_extension_can_stay_undecidable", V.decide_nvt([-300, 0, 300], [-200, 0, 200], n), "UNDECIDABLE"),
            ("nvt_extension_cannot_rescue_a_fail", V.decide_nvt([200, 202, 198], [0, 0, 0], n), "FAIL"),
            ("npt_difference_passes", D([100, 110, 90], [10, 12, 8], {"npt": [], "nvt": []}, n), "PASS"),
            ("npt_difference_fails", D([800, 810, 790], [10, 12, 8], {"npt": [], "nvt": []}, n), "FAIL"),
            ("npt_spread_is_undecidable", D([-500, 100, 700], [10, 12, 8], {"npt": [], "nvt": []}, n), "UNDECIDABLE"),
            ("npt_extension_of_the_noisier_kind_decides", D([-500, 100, 700], [10, 12, 8], {"npt": [90, 100, 110], "nvt": []}, n), "PASS"),
            ("npt_extension_of_the_quieter_kind_does_not_count", D([-500, 100, 700], [10, 12, 8], {"npt": [], "nvt": [9, 10, 11]}, n), "UNDECIDABLE"),
            ("npt_extension_cannot_rescue_a_fail", D([800, 810, 790], [10, 12, 8], {"npt": [0, 0, 0], "nvt": []}, n), "FAIL"),
            ("npt_extension_can_fail", D([200, 800, 1400], [10, 12, 8], {"npt": [900, 910, 920], "nvt": []}, n), "FAIL")):
        check(f"decision_{nm}", got["status"] == st and got["pass"] is (st == "PASS"), got)
    check("decision_limits_per_1000_beads", abs(V.LIM31 - 15.0) < 1e-12 and abs(V.LIM32 - 72.6) < 1e-12, [V.LIM31, V.LIM32])
    refused("decision_refuses_two_replicas", lambda: V.decide_nvt([1, 2], [], n), "3 are required")
    refused("decision_refuses_a_two_run_extension", lambda: V.decide_nvt([-90, 0, 90], [1, 2], n), "exactly 3")

    # --- complete rows from synthetic replicas of real runs (RF, one segment, one frame)
    top = cfg("fixtures") / "MEM_POPC_POPG_Q4" / "system.top"
    npt0 = dict(_leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/npt/candidate", "MEM_POPC_POPG_Q4_rf", True), top=top)
    npt0["frames"] = [{"step": npt0["steps"], "trr": cfg("end_states") / "runs_drift_primary_MEM_POPC_POPG_Q4_rf_npt_candidate.trr"}]
    nvt0 = _leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/nvt/candidate", "MEM_POPC_POPG_Q4_rf", False)
    nvt0["log"] = npt0["log"]                        # 2C rescaled its NVT boxes, so the real plans differ; the replicas share one
    P = lambda s, sl, **kw: _synth(o, tmp, f"npt{s}", npt0, "MEM_POPC_POPG_Q4_rf", s, sl, **kw)  # noqa: E731
    N = lambda s, sl, **kw: _synth(o, tmp, f"nvt{s}", nvt0, "MEM_POPC_POPG_Q4_rf", s, sl, npt=False, **kw)  # noqa: E731
    pg = [P(101, 100.0), P(102, 112.0), P(103, 88.0)]
    ng = [N(201, 10.0), N(202, 12.0), N(203, 8.0)]
    c2 = _ctx(tmp, segments_selftest=1, npt_min_ps_selftest=1998.0)
    base = {"id": "MEM_POPC_POPG_Q4", "model": "rf", "npt": pg, "nvt": ng}

    def rows(ctx_=None, **kw):
        return V.score_drift_v2(o, dict(base, **kw), ctx_ or c2, tool)

    def expect(nm, st31, st32, **kw):
        q = rows(**kw)
        got = [w["status"] for w in q]
        check(f"row_{nm}", got == [st31, st32] and [w["pass"] for w in q] == [s == "PASS" for s in got],
              {"status": got, "want": [st31, st32], "R_nvt": q[0]["a_mean_slope"]["mean_R"], "dR": q[1]["a_increment"]["delta_R"]})
        return q
    q = q0 = expect("complete_pair_passes", "PASS", "PASS")
    check("row_reproduces_the_planted_slopes", abs(q[0]["a_mean_slope"]["mean_R"] - 10.0) < 0.02 and abs(q[1]["a_increment"]["delta_R"] - 90.0) < 0.02,
          [q[0]["a_mean_slope"]["mean_R"], q[1]["a_increment"]["delta_R"]])
    check("row_limits_use_the_atom_count_of_the_tpr", abs(q[0]["a_mean_slope"]["limit"] - 15 * 9.839) < 1e-9 and q[0]["natoms"] == 9839, q[0]["a_mean_slope"]["limit"])
    expect("nvt_drift_fails_3.1_only", "FAIL", "PASS", nvt=[N(211, 200.0), N(212, 202.0), N(213, 198.0)])
    expect("npt_increment_fails_3.2_only", "PASS", "FAIL", npt=[P(111, 1000.0), P(112, 1010.0), P(113, 990.0)])
    wide = [P(121, -500.0), P(122, 100.0), P(123, 700.0)]
    more = [P(124, 90.0), P(125, 100.0), P(126, 110.0)]
    expect("wide_spread_is_undecidable_and_not_a_pass", "PASS", "UNDECIDABLE", npt=wide)
    expect("one_extension_decides", "PASS", "PASS", npt=wide, extension={"npt": more})
    expect("extension_of_the_wrong_kind_changes_nothing", "PASS", "UNDECIDABLE", npt=wide, extension={"nvt": [N(221, 9.1), N(222, 10.1), N(223, 11.1)]})
    other = dict(ng[0], log=_edit(npt0["log"], tmp / "other.log", lambda t: re.sub(r"\binner=\S+", "inner=1.16700006", t)))
    expect("another_list_plan_makes_both_rows_invalid", "INVALID", "INVALID", nvt=[other] + ng[1:])
    far = dict(pg[0], mdrun_out=[_edit(pg[0]["mdrun_out"][0], tmp / "far.out", lambda t: t.replace("k_half=0", "k_half=7"))])
    expect("another_k_count_makes_both_rows_invalid", "INVALID", "INVALID", npt=[far] + pg[1:])
    refused("row_refuses_two_replicas_with_one_seed", lambda: rows(npt=[pg[0], dict(P(104, 90.0), dump=pg[0]["dump"]), pg[2]]))
    refused("row_refuses_one_output_used_twice", lambda: rows(nvt=[ng[0], dict(ng[0], dump=ng[1]["dump"]), ng[2]]), "same output")
    refused("row_refuses_two_replicas", lambda: rows(npt=pg[:2]), "are required")
    refused("row_refuses_a_run_without_its_oracle_frame", lambda: rows(npt=[dict(pg[0], frames=[])] + pg[1:]), "oracle frames")
    refused("row_refuses_the_wrong_model_name", lambda: rows(model="pme-direct"), "the engine used tier")
    refused("row_refuses_an_unknown_model_name", lambda: rows(model="pme"), "model must be")
    refused("row_refuses_short_npt_runs", lambda: rows(ctx_=_ctx(tmp, segments_selftest=1)), "9998 ps")
    end = npt0["steps"]
    up = lambda v: (float.fromhex(v) + 0.1).hex()  # noqa: E731
    lj = q0[1]["c_frames"][0]["frames"][0]["energies"]["LJ (SR)"]
    for f, st in ((1.05, "FAIL"), (0.95, "PASS")):
        add = f * lj["tol"] - lj["diff"]["printed_row"]
        fault = dict(pg[0], mdrun_out=[_edit(pg[0]["mdrun_out"][0], tmp / f"lj{f}.out", lambda t: _token(t, "GMX5X_SCALAR", end, "lj", lambda v: (float.fromhex(v) + add).hex()))])
        q = expect(f"an_lj_energy_off_by_{f}_limits_at_the_frame_gives_{st}", "PASS", st, npt=[fault] + pg[1:])
        got = q[1]["c_frames"][0]["frames"][0]
        check(f"row_names_the_lj_term_at_{f}_limits", got["energies"]["LJ (SR)"]["pass"] is (st == "PASS") and got["pressure"]["pass"], {"tol_kJ_mol": lj["tol"], "real_difference": lj["diff"]})
    e = J.read_xvg(o, pg[0]["edr_xvg"])
    tm = e.pop("time")
    e["Pressure"][-1] += 0.1
    J.write_xvg(tmp / "p01.xvg", tm, e)
    fault = dict(pg[0], edr_xvg=tmp / "p01.xvg", mdrun_out=[_edit(pg[0]["mdrun_out"][0], tmp / "p01.out", lambda t: _token(t, "GMX5X_SCALAR", end, "pressure", up))])
    q = expect("a_pressure_off_by_0.1_bar_at_the_frame_fails", "PASS", "FAIL", npt=[fault] + pg[1:])
    check("row_pressure_fault_is_seen_by_identity_and_oracle", not q[1]["b_bookkeeping"][0]["pressure_identity"]["pass"] and not q[1]["c_frames"][0]["frames"][0]["pressure"]["pass"])


# ------------------------------------------------------------------------------------------------- frames
def _frame_job(job):
    try:                                             # an exception of the oracle module cannot be unpickled by the parent
        return _frame_rows(job)
    except Exception as ex:  # noqa: BLE001
        import traceback
        return [{"run": job[1], "error": f"{type(ex).__name__}: {ex}", "trace": traceback.format_exc()[-1500:]}]


def _frame_rows(job):
    """One archived end state: score it, then score it with a damaged constraint virial."""
    kind, rel, dump, npt, tmp = job
    o, ctx = oracle(), _ctx(Path(tmp))
    if kind == "2c":
        leg = _leg_2c(Path(tmp), rel, dump, npt)
        trr = [(leg["steps"], 0, cfg("end_states") / ("runs_drift_" + rel.replace("/", "_") + ".trr"))]
        top = cfg("fixtures") / rel.split("/")[1] / "system.top"
    else:
        leg, top = _seg_leg(rel), CFG["tops"].get(rel)
        trr = [(f["step"], k, f["trr"]) for k, f in enumerate(leg["frames"])]
    run = V.merged_run(o, leg, ctx, npt)
    full = cfg("derived") / f"dump_{dump}.txt"
    sysm = J.build_sysm(o, full, Path(top)) if top else o.build_system(o.parse_tpr_dump(full.read_text()))
    if run["prm"]["natoms"] != sysm.natoms:
        raise J.ScoreError("atom count")
    out = []
    ev = o.evaluate
    for step, k, p in trr:
        got = {}

        def memo(*q, **kw):
            if "r" not in got:
                got["r"] = ev(*q, **kw)
            return got["r"]
        o.evaluate = memo
        fr = J.frame_at(o, p, step, ("x", "v", "box"))
        r = V.score_frame(o, run, run["parts"][k], fr, sysm, step)
        row = {"run": rel, "step": step, "pass": r["pass"], "dP": r["pressure"]["diff_bar"], "without": r["pressure"]["diff_without_constraint_virial"],
               "energies_pass": r["energies_pass"], "terms": sorted(r["energies"]), "constraints": r["reported"]["constraints"],
               "worst_term": max((abs(d) / t["tol"], n) for n, t in r["energies"].items() if t.get("tol") for d in t["diff"].values()), "bad": {}}
        keep = V.C.pressure
        if row["constraints"]:
            def damaged(f):
                def pressure(o_, s_, x_, v_, F_, Xi_, box_, dt_):
                    c = dict(keep(o_, s_, x_, v_, F_, Xi_, box_, dt_))
                    c["P"] = f(c, s_, x_, F_, Xi_, box_, v_, dt_)
                    return c
                return pressure

            def scaled(q):
                return lambda c, s_, x_, F_, Xi_, box_, v_, dt_: c["P_without_constraints"] + q * (c["P"] - c["P_without_constraints"])

            def one_molecule_missing(c, s_, x_, F_, Xi_, box_, v_, dt_):
                import copy
                at = s_.terms["CONSTR"]["atoms"]
                comp = V.C.components(at)
                first = comp[0][0] if isinstance(comp[0], tuple) else comp[0]
                mask = np.ones(len(at), bool)
                mask[np.asarray(first, int)[np.asarray(first, int) < len(at)]] = False
                less = copy.copy(s_)
                less.terms = dict(s_.terms, CONSTR={q: (w[mask] if isinstance(w, np.ndarray) and len(w) == len(at) else w) for q, w in s_.terms["CONSTR"].items()})
                part = keep(o, less, x_, v_, F_, Xi_, box_, dt_)["vir_constr"]
                return c["P"] + 2.0 * V.PRESFAC * float(np.trace(c["vir_constr"]) - np.trace(part)) / (3.0 * c["volume"])
            for nm, f in (("no_constraint_virial", scaled(0.0)), ("constraint_virial_x1.01", scaled(1.01)), ("one_constrained_group_missing", one_molecule_missing)):
                V.C.pressure = damaged(f)
                q = V.score_frame(o, run, run["parts"][k], fr, sysm, step)["pressure"]
                row["bad"][nm] = [q["pass"], q["diff_bar"]]
            V.C.pressure = keep
        out.append(row)
    o.evaluate = ev
    if kind == "seg":                                # the frame of the first segment presented as the second one
        fr = J.frame_at(o, trr[0][2], trr[0][0], ("x", "v", "box"))
        try:
            V.score_frame(o, run, run["parts"][1], fr, sysm, trr[1][0])
            out[0]["swapped"] = "accepted"
        except J.ScoreError as ex:
            out[0]["swapped"] = str(ex)
    return out


def part_frames(tmp: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor
    have = [(rel, d, npt) for rel, d, npt in RUNS_2C if (cfg("end_states") / ("runs_drift_" + rel.replace("/", "_") + ".trr")).exists()]
    jobs = [("seg", nm, nm, True, str(tmp)) for nm in ("iso_SystemC", "semiiso_POPC_POPG_Q4", "iso_B", "semiiso_SC13")]
    for k, (rel, d, npt) in enumerate(have):
        w = tmp / f"w{k}"
        w.mkdir(exist_ok=True)
        jobs.append(("2c", rel, d, npt, str(w)))
    with ProcessPoolExecutor(6) as ex:
        rows = [r for rs in ex.map(_frame_job, jobs) for r in rs]
    for r in [q for q in rows if "error" in q]:
        check(f"frame_{r['run']}_runs", False, r)
    rows = [q for q in rows if "error" not in q]
    for r in rows:
        nm = f"frame_{r['run']}_{r['step']}"
        check(f"{nm}_passes", r["pass"], {k: r[k] for k in ("dP", "without", "worst_term", "terms", "constraints")})
        for b, (ok, d) in r["bad"].items():
            check(f"{nm}_{b}_fails", not ok, d)
        if "swapped" in r:
            check(f"{nm}_offered_as_the_next_segment_is_refused", "another box" in r["swapped"], r["swapped"])
    check("frames_cover_all_kinds", {"exact", "rf"} <= {("exact" if "Coul. recip." in r["terms"] else "rf" if "Coulomb (SR)" in r["terms"] else "none") for r in rows} and len(rows) >= 18, len(rows))
    check("frames_worst_pressure_difference", max(abs(r["dP"]) for r in rows) < 0.05, max(abs(r["dP"]) for r in rows))
    (tmp / "frames.json").write_text(json.dumps(rows, indent=1, default=J.jdefault))


# ------------------------------------------------------------------------------------------------- binding
def _trr(path: Path, step: int, box, x, f=None, dt: float = 0.02) -> Path:
    n = len(x)
    head = struct.pack(">3i12s10i3i2f", 1993, 13, 12, b"GMX_trn_file", 0, 0, 36, 0, 0, 0, 0, 12 * n, 0, 12 * n if f is not None else 0, n, step, 0, step * dt, 0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head + b"".join(np.asarray(q, ">f4").tobytes() for q in (box, x) + ((f,) if f is not None else ())))
    return path


def _nulls(o, tier: str, k_max: int = 20):
    d = cfg("same_engine_seams") / tier / "N7-R1" / "proof"
    out = []
    for k in range(k_max):
        f = {q.step: q for q in o.read_trr(d / f"null-{k:02d}" / "diagnostic.trr")}
        out.append(f[107])
    return out


def part_binding(tmp: Path) -> None:
    o, osha = oracle(), J.ORACLE_SHA_SEALED
    ctx = _ctx(tmp / "cache")
    ctx["cache"].mkdir(exist_ok=True)
    s0 = cfg("step0_repeats") / "Q1_BINARY_PM" / "pme" / "direct"
    fr = _nulls(o, "direct")
    box = fr[0].box.astype(np.float64)
    files = [_trr(tmp / f"n{k:02d}.trr", 100, f.box, f.x) for k, f in enumerate(fr)]
    base = {"id": "Q1_BINARY_PM", "mode": "pme", "tier": "direct", "gpu": "sm_89", "dump": cfg("g0") / "Q1_BINARY_PM" / "pme" / "probe.dump",
            "top": cfg("fixtures") / "Q1_BINARY_PM" / "system.top", "step0": {"live": s0 / "1", "guard": s0 / "2"}}

    def run(live, guard, **kw):
        return V.score_binding(o, osha, dict(base, ordinary={"live": live, "guard": guard}, **kw), ctx)
    for k in range(5):
        r = run(files[4 * k:4 * k + 3], files[4 * k + 3:4 * k + 4])
        check(f"binding_same_engine_draw_{k}_passes", r["pass"], {"step0": r["step0"], "ratio": r["ordinary"]["guard"][0]["ratio"], "envelope_nm": r["ordinary"]["live_envelope_nm"]})
    r = run(files[:3], files[3:20])
    check("binding_accepts_more_guard_runs", r["pass"] and len(r["ordinary"]["guard"]) == 17, [round(g["ratio"], 2) for g in r["ordinary"]["guard"]])
    # a guard state at a chosen distance from the three live ones
    x = [f.x.astype(np.float64) for f in fr[:3]]
    env = r["ordinary"]["live_envelope_nm"]
    d = np.random.default_rng(7).normal(size=x[0].shape)
    d /= math.sqrt(float(np.mean(np.sum(d * d, 1))))

    def dist(a):
        return float(np.mean([J.rmsd_min_image((x[0] + a * d).astype(np.float32).astype(np.float64), q, box) for q in x])) / env
    for want, ok in ((1.05, False), (0.95, True)):
        lo, hi = 0.0, 10.0 * env
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if dist(mid) < want * V.BIND_K else (lo, mid)
        r = run(files[:3], [_trr(tmp / f"off{want}.trr", 100, fr[0].box, x[0] + hi * d)])
        check(f"binding_state_at_{want}_limits_{'passes' if ok else 'fails'}", r["pass"] is ok and abs(r["ordinary"]["guard"][0]["ratio"] / V.BIND_K - want) < 0.02, r["ordinary"]["guard"])
    rf = _nulls(o, "rf", 1)[0]
    r = run(files[:3], [_trr(tmp / "rf.trr", 100, rf.box, rf.x)])
    check("binding_another_hamiltonian_fails", not r["pass"] and r["step0"]["pass"], r["ordinary"]["guard"])
    # step 0
    g = J.frame_at(o, s0 / "2" / "traj.trr", 0, ("x", "f", "box"))
    odir, _ = J.oracle_eval(o, osha, base["dump"], base["top"], s0 / "1" / "traj.trr", 0, ctx["cache"])
    L = J.limit_parts(o, odir, "engine")["L"]
    live_f = J.frame_at(o, s0 / "1" / "traj.trr", 0, ("x", "f", "box")).f.astype(np.float64)
    text = (s0 / "2" / "mdrun.out").read_text(errors="replace")
    k = int(np.argmin(np.linalg.norm(g.f.astype(np.float64), axis=1)))

    def folder(nm, f, x_=None, out=text):
        w = tmp / nm
        _trr(w / "traj.trr", 0, g.box, g.x if x_ is None else x_, f)
        (w / "mdrun.out").write_text(out)
        return {"live": s0 / "1", "guard": w}
    for f, ok in ((1.05, False), (0.95, True)):
        F = live_f.copy()
        F[k, 2] += f * J.G05_FRACTION * L[k]
        r = run(files[:3], files[3:4], step0=folder(f"f{f}", F))
        check(f"binding_step0_force_at_{f}_limits_{'passes' if ok else 'fails'}", r["pass"] is ok and r["ordinary"]["pass"], r["step0"])
    line = next(q for q in text.splitlines() if q.lstrip().startswith("GMX5X_CHARGE step=0 "))
    r = run(files[:3], files[3:4], step0=folder("charge", g.f, out=text.replace(line, re.sub(r"n_excl=\d+", "n_excl=1", line))))
    check("binding_another_charge_line_fails", not r["pass"] and r["step0"]["charge_fields_that_differ"] == ["n_excl"], r["step0"])
    for add, ok in ((0.011, False), (0.009, True)):
        new = re.sub(r"baros_integral=(\S+)", lambda m: f"baros_integral={float(m.group(1)) + add!r}", (s0 / "1" / "mdrun.out").read_text(errors="replace"))
        r = run(files[:3], files[3:4], step0=folder(f"w{add}", g.f, out=new))
        check(f"binding_step0_barostat_work_off_by_{add}_kJ_mol_{'passes' if ok else 'fails'}", r["pass"] is ok, r["step0"])
    x1 = g.x.copy()
    x1[5, 1] = np.nextafter(x1[5, 1], np.float32(99))
    refused("binding_refuses_another_start", lambda: run(files[:3], files[3:4], step0=folder("x1", g.f, x_=x1)), "different x/box")
    refused("binding_refuses_two_live_runs", lambda: run(files[:2], files[3:4]), "3 live runs")
    refused("binding_refuses_a_missing_guard_run", lambda: run(files[:3], []), "at least one guard")
    refused("binding_refuses_one_file_listed_twice", lambda: run(files[:3], files[:1]), "listed twice")
    refused("binding_refuses_states_at_another_step", lambda: run(files[:3], [_trr(tmp / "s200.trr", 200, fr[3].box, fr[3].x)]))


# ------------------------------------------------------------------------------------------------- runner
def _long_leg(o, tmp: Path, leg: dict, N: int, nseg: int) -> dict:
    """A 10 ns run in planned segments made of the rows of a real 2 ns run; every seam row is the real end state, so that its frame scores."""
    p = V.read_part(leg["mdrun_out"][0])
    text = Path(leg["mdrun_out"][0]).read_text(errors="replace").splitlines()
    prm = V.run_params(leg["dump"])
    src = sorted(p["sc"])
    raw = {}
    for ln in text:
        m = re.match(r"GMX5X_(SCALAR|CHARGE) step=(\d+) ", ln)
        if m:
            raw.setdefault(int(m.group(2)), {})[m.group(1)] = ln
    rest = [ln for ln in text if not ln.startswith(("GMX5X_SCALAR ", "GMX5X_CHARGE "))]
    k_sum = next(i for i, ln in enumerate(rest) if ln.startswith("GMX5X_SUMMARY"))
    stride, seg = prm["nstcalcenergy"], N // nseg
    tmp.mkdir(exist_ok=True)
    pick, outs = {}, []
    for k in range(nseg):
        rows = []
        for s in range(k * seg, (k + 1) * seg + 1, stride):
            pick[s] = src[-1] if s and s % seg == 0 else src[(s // stride) % (len(src) - 1)]
            rows += [re.sub(r"\bstep=\d+", f"step={s}", raw[pick[s]][t], count=1) for t in ("SCALAR", "CHARGE")]
        outs.append(tmp / f"mdrun.part{k + 1}.out")
        outs[-1].write_text("\n".join(rest[:k_sum] + rows + rest[k_sum:]) + "\n")
    sc = lambda s, q: float.fromhex(p["sc"][pick[s]][q])  # noqa: E731
    tm = np.arange(0, N + 1, prm["nstenergy"])
    e = J.read_xvg(o, leg["edr_xvg"])
    es = np.rint(e.pop("time") / prm["dt"]).astype(np.int64)
    last = {nm: v[-1] for nm, v in e.items()}        # bonded terms exist at energy-file steps only; the frames need the last one
    cols = {nm: np.array([sc(s, q) for s in tm.tolist()]) for q, nm in V.SC2EDR.items()}
    cols.update({nm: np.full(len(tm), last[nm]) for nm in e if nm not in cols})
    assert es[-1] == src[-1]
    J.write_xvg(tmp / "energy.xvg", tm * prm["dt"], cols)
    log = Path(leg["log"]).read_text(errors="replace")
    plan = [m.group(0) for m in re.finditer(r"(?m)^\s*GMX5X_NATIVE (?:budget|active) .*$", log)]
    (tmp / "md.log").write_text("\n".join(plan * nseg) + "\n")
    frames = []
    for k in range(nseg):
        b = bytearray(Path(leg["frames"][0]["trr"]).read_bytes())
        struct.pack_into(">i", b, 68, (k + 1) * seg)
        struct.pack_into(">f", b, 76, (k + 1) * seg * prm["dt"])
        (tmp / f"frame{k + 1}.trr").write_bytes(b)
        frames.append({"step": (k + 1) * seg, "trr": tmp / f"frame{k + 1}.trr"})
    return dict(leg, mdrun_out=outs, edr_xvg=tmp / "energy.xvg", log=tmp / "md.log", frames=frames, steps=N)


def _cli(gate: str, man: dict, tmp: Path, name: str, jobs: int = 2):
    """The command line on a manifest: (exit code, receipt or None, stderr)."""
    import subprocess
    m, out = tmp / f"{name}.json", tmp / f"out_{name}"
    m.write_text(json.dumps(man, default=str, indent=1))
    r = subprocess.run([sys.executable, "-I", "-B", str(Path(V.__file__)), gate, "--manifest", str(m), "--out", str(out), "--jobs", str(jobs)], capture_output=True, text=True)
    f = out / f"{gate}_receipt.json"
    return r.returncode, json.loads(f.read_text()) if f.exists() else None, r.stderr.strip()[-600:]


def _head(phase: str, **kw) -> dict:
    return dict({"schema": V.SCHEMA, "phase": phase, "gpus": ["sm_89"], "engine": {"library_sha256": "selftest"},
                 "stock": {"g0": str(cfg("g0")), "no_dd": str(cfg("no_dd")), "fixtures": str(cfg("fixtures"))}}, **kw)


def part_runner(tmp: Path) -> None:
    o = oracle()
    # --- manifests
    def man(nm, d):
        p = tmp / f"{nm}.json"
        p.write_text(json.dumps(d))
        return p
    good = _head("0A")
    check("manifest_v18_loads", V.load_manifest(man("m", good))[0]["phase"] == "0A")
    refused("manifest_v18_refuses_schema_1", lambda: V.load_manifest(man("m1", dict(good, schema=J.SCHEMA))), "manifest schema must be")
    refused("manifest_v15_refuses_schema_2", lambda: J.load_manifest(man("m2", good)), "manifest schema must be")
    for k in ("phase", "gpus", "engine"):
        refused(f"manifest_refuses_a_missing_{k}", lambda: V.load_manifest(man("m3", {q: v for q, v in good.items() if q != k})), k)
    refused("manifest_refuses_an_unknown_phase", lambda: V.load_manifest(man("m4", dict(good, phase="1"))), "phase must be")
    ctx = V.load_manifest(man("m", good))[1]
    ctx["cache"] = tmp / "cache"
    ctx["cache"].mkdir(exist_ok=True)

    # --- run parameters from real gmx dump excerpts, with and without pressure coupling
    text = {e: (HERE / "fixtures" / f"dump_head_{e}_rf.txt").read_text() for e in ("nvt", "npt")}

    def prm(nm, s):
        p = tmp / f"dump_{nm}.txt"
        p.write_text(s)
        return V.run_params(p)
    both = {"nstlist": 50, "nstcalcenergy": 1000, "nstenergy": 25000, "nsttcouple": 10, "nstcomm": 100, "dt": 0.02, "tcoupl": "V-rescale", "ref_t": [300.0], "natoms": 89340}
    npt = dict(both, **{"ld-seed": -545587521, "pcoupl": "C-rescale", "pcoupltype": "Isotropic", "nstpcouple": 5, "tau-p": 12.0, "compress": [3e-4] * 3, "ref_p": [1.0] * 3})
    check("run_params_of_a_real_dump_without_pressure_coupling", prm("nvt", text["nvt"]) == dict(both, **{"ld-seed": 20261221, "pcoupl": "No"}), prm("nvt", text["nvt"]))
    check("run_params_of_a_real_dump_with_pressure_coupling", prm("npt", text["npt"]) == npt, prm("npt", text["npt"]))
    block = {k: "".join(re.findall(r"(?m)^\s*" + k + r"(?![\w-]).*\n", text["npt"])) for k in V.PCOUPL_FIELDS}
    check("run_params_test_blocks_are_the_11_hidden_lines", sum(b.count("\n") for b in block.values()) == 11 and _no_pcoupl(text["npt"]).count("\n") == text["npt"].count("\n") - 11, block)
    for k, b in block.items():
        s = text["npt"]
        for ln in b.splitlines(True):
            s = s.replace(ln, "", 1)
        refused(f"run_params_refuses_an_npt_dump_without_{k}", lambda: prm("a", s), k)
        refused(f"run_params_refuses_a_dump_without_pressure_coupling_that_shows_{k}",
                lambda: prm("b", re.sub(r"(?m)^(\s*pcoupl\s*=\s*No\n)", lambda m: m.group(1) + b, text["nvt"], count=1)), f"pcoupl is No, but the dump shows {k}")
    refused("run_params_refuses_an_npt_dump_with_pcoupl_only_switched_off", lambda: prm("c", re.sub(r"(?m)^(\s*pcoupl\s*=\s*)\S+", r"\g<1>No", text["npt"], count=1)), "pcoupl is No")
    refused("run_params_refuses_a_dump_without_pcoupl", lambda: prm("d", re.sub(r"(?m)^\s*pcoupl\s*=.*\n", "", text["nvt"], count=1)), "has no pcoupl")
    cut = lambda s: re.search(r"(?ms)^\s*tcoupl\b.*?^\s*refcoord-scaling", s).group(0)  # noqa: E731
    check("the_tests_constant_volume_dumps_look_like_the_real_one", cut(_no_pcoupl(text["npt"])) == cut(text["nvt"]))

    # --- coverage: complete lists pass, and each single missing row is named
    A, B, C, D = (V.PHASES[k] for k in ("0A", "0B", "0C", "0D"))
    pos, ref = J.g0_expected(ctx)
    gp = [{"kind": "positive", "id": i, "mode": m, "tier": t, "gpu": "sm_89", "pass": True, "tag": f"{i}-{m}-{t}-sm_89"} for i, m, t in sorted(pos) + list(A["g0"])]
    gr = [{"kind": "refusal", "id": i, "mode": m, "tier": None, "gpu": "sm_89", "pass": True} for i, m in sorted(ref)]
    check("coverage_0A_G0_is_122_rows", len(gp + gr) == 122 and V.census_g0(gp + gr, ctx, ["sm_89"], A) == [], V.census_g0(gp + gr, ctx, ["sm_89"], A)[:3])
    bad = [k for k in range(122) if len(V.census_g0((gp + gr)[:k] + (gp + gr)[k + 1:], ctx, ["sm_89"], A)) != 1]
    check("coverage_0A_G0_names_each_missing_row", not bad, bad[:5])
    check("coverage_0A_G0_counts_only_passing_rows", len(V.census_g0([dict(gp[0], **{"pass": False})] + gp[1:] + gr, ctx, ["sm_89"], A)) == 1)
    check("coverage_0A_G0_needs_every_gpu", len(V.census_g0(gp + gr, ctx, ["sm_89", "sm_86"], A)) >= 100)
    less = dict(ctx, stock_g0=cfg("n11"), _expected={})
    refused("coverage_refuses_an_incomplete_stock_tree", lambda: V.census_g0(gp + gr, less, ["sm_89"], A), "the sealed census has")
    ctl = _controls()
    g1 = [q for q in gp if q["id"] != "SWARM_SURF74"]
    miss = V.census_g1(g1 + ctl, ctx, ["sm_89"], A)
    check("the_two_mesh_runs_of_N11_are_not_a_duplicate", len({c["tag"] for c in ctl}) == 12 and V.listed_twice(g1 + ctl) == [], sorted(c["tag"] for c in ctl))
    keep = J.score_control
    J.score_control = lambda o_, h_, c_, x_: {"tag": f"control-{c_['name']}-{c_['mode']}-{c_['gpu']}", "name": c_["name"], "mode": c_["mode"], "gpu": c_["gpu"], "kind": "control", "pass": True}
    rows = [V.score_control(None, "", {"name": n, "mode": m, "tier": t, "gpu": "sm_89"}, {}) for n, m, t in (("N11", "pme", "direct"), ("N11", "pme", "spme"), ("N11", "rf", "rf"))]
    J.score_control = keep
    check("control_rows_carry_their_tier", [r["tag"] for r in rows] == ["control-N11-pme-direct-sm_89", "control-N11-pme-spme-sm_89", "control-N11-rf-rf-sm_89"]
          and V.census_g1(g1 + ctl[:-3] + rows, ctx, ["sm_89"], A) == [] and V.listed_twice(rows) == [] and V.listed_twice(rows + rows[:1]) == [rows[0]["tag"]], rows)
    check("a_repeated_control_is_a_duplicate", V.listed_twice(ctl + ctl[-1:]) == ["control-N11-pme-sm_89"] and V.listed_twice(g1 + g1[:1]) != [])
    check("coverage_0A_G1_is_128_rows", len(g1) + len(ctl) == 128 and miss == [], {"arms": len(g1), "controls": len(ctl), "missing": miss[:4]})
    bad = [k for k in range(len(g1)) if len(V.census_g1(g1[:k] + g1[k + 1:] + ctl, ctx, ["sm_89"], A)) != 1]
    bad += [f"control {k}" for k in range(len(ctl)) if len(V.census_g1(g1 + ctl[:k] + ctl[k + 1:], ctx, ["sm_89"], A)) != 1]
    check("coverage_0A_G1_names_each_missing_row", not bad, bad[:5])
    names = lambda miss, rows: miss(rows) == [] and all(len(miss(rows[:k] + rows[k + 1:])) == 1 for k in range(len(rows)))  # noqa: E731
    pos = lambda keys: [{"kind": "positive", "id": i, "mode": m, "tier": t, "gpu": "sm_89", "pass": True} for i, m, t in keys]  # noqa: E731
    three = lambda *ids: {(i, m, t) for i in ids for m, t in (("rf", "rf"), ("pme", "direct"), ("pme", "spme"))}  # noqa: E731
    for tag, ph, g0, g1 in (("0B", B, three("MEM_POPC_DOPE"), three("MEM_POPC_DOPE")), ("0C", C, three("SURF1033", "SURF1137"), three("SURF1033")),
                            ("0D", D, three("SURF674", "SURF1137"), three("SURF674"))):
        check(f"coverage_{tag}_G0_is_exactly_the_agreed_arms", set(ph["g0"]) == g0 and len(ph["g0"]) == len(g0) and names(lambda r: V.census_g0(r, ctx, ["sm_89"], ph), pos(sorted(g0))))
        check(f"coverage_{tag}_G1_is_exactly_the_agreed_arms", set(ph["g1"]) == g1 and len(ph["g1"]) == len(g1) and names(lambda r: V.census_g1(r, ctx, ["sm_89"], ph), pos(sorted(g1))))
    bn = [{"kind": "binding", "id": i, "mode": m, "tier": t, "pass": True} for i, m, t in A["binding"]]
    check("coverage_0A_binding", len(bn) == 6 and V.census_binding(bn, A) == [] and all(len(V.census_binding(bn[:k] + bn[k + 1:], A)) == 1 for k in range(6)))
    g2a = [{"kind": "restart", "id": i, "mode": m, "N": n, "r1": r, "pass": True} for i, m, n, r in A["g2"]]
    check("coverage_0A_G2_needs_the_two_neutral_bulk_arms", V.census_g2(g2a, A) == [] and len(V.census_g2(g2a[1:], A)) == 1)
    g3a = [{"gate": "G-3.6", "frozen_engine": z, "thermo": 1, "bitwise": 1, "pass": True} for z in A["zero"]]
    g3a += [{"gate": "G-3.2", "id": i, "model": m, "ensemble": e, "gated": True, "pass": True} for i, m, e in A["drift_v15"]]
    check("coverage_0A_G3", V.census_g3(g3a, A) == [] and all(len(V.census_g3(g3a[:k] + g3a[k + 1:], A)) == 1 for k in range(len(g3a))), V.census_g3(g3a, A))
    seams = lambda ph: V.census_g2([], ph)  # noqa: E731
    check("coverage_0B_G2_is_the_24_core_arms_and_POPC_DOPE", len(seams(B)) == 25 and seams(B)[24:] == ["MEM_POPC_DOPE-pme-N50-r1"] and len(J.g2_coverage([])["missing"]) == 24, seams(B)[-2:])
    check("coverage_0C_G2_is_one_SURF1033_arm", seams(C) == ["SURF1033-pme-N50-r1"] and V.census_g2([{"kind": "restart", "id": "SURF1033", "mode": "pme", "N": 50, "r1": True, "pass": True}], C) == [], seams(C))
    check("coverage_0D_G2_is_one_SURF674_arm", seams(D) == ["SURF674-pme-N50-r1"] and V.census_g2([{"kind": "restart", "id": "SURF674", "mode": "pme", "N": 50, "r1": True, "pass": True}], D) == [], seams(D))
    for tag, ph, n, ids in (("0B", B, 26, set(V.CORE) | {"MEM_POPC_DOPE"}), ("0C", C, 4, {"SURF1033"}), ("0D", D, 4, {"SURF674"})):
        d2 = [{"gate": f"G-3.{'1' if e == 'nvt' else '2'}v2", "id": i, "model": m.replace("*", "direct"), "ensemble": e, "pass": True}
              for i, ms in ph["drift_v2"].items() for m in ms for e in ("nvt", "npt")]
        check(f"coverage_{tag}_drift_v2_is_exactly_the_agreed_rows", len(d2) == n and {q["id"] for q in d2} == ids
              and names(lambda r: [m for m in V.census_g3(r, ph) if m.startswith("drift v2")], d2), len(d2))
    check("coverage_0C_G3_asks_for_nothing_else", all(m.startswith("drift v2 SURF1033/") for m in V.census_g3([], C)) and len(V.census_g3([], C)) == 4, V.census_g3([], C))
    check("coverage_0D_G3_asks_for_nothing_else", all(m.startswith("drift v2 SURF674/") for m in V.census_g3([], D)) and len(V.census_g3([], D)) == 4, V.census_g3([], D))
    check("phase_0D_is_phase_0C_with_SURF674", repr(C).replace("SURF1033", "SURF674") == repr(D) and "SURF1033" not in repr(D) and set(V.PHASES) == {"0A", "0B", "0C", "0D"}, sorted(V.PHASES))
    # a complete set of Phase 0C rows must not satisfy Phase 0D: no result of 0C can count there
    c0, c1 = pos(sorted(C["g0"])), pos(sorted(C["g1"]))
    c2 = [{"kind": "restart", "id": i, "mode": m, "N": n, "r1": r, "pass": True} for i, m, n, r in C["g2"]]
    c3 = [{"gate": f"G-3.{'1' if e == 'nvt' else '2'}v2", "id": i, "model": m.replace("*", "direct"), "ensemble": e, "pass": True} for i, ms in C["drift_v2"].items() for m in ms for e in ("nvt", "npt")]
    n0d = [len(V.census_g0(c0, ctx, ["sm_89"], D)), len(V.census_g1(c1, ctx, ["sm_89"], D)), len(V.census_g2(c2, D)), len(V.census_g3(c3, D))]
    check("rows_of_0C_do_not_fill_0D", n0d == [3, 3, 1, 4] and V.census_g0(c0, ctx, ["sm_89"], C) == V.census_g1(c1, ctx, ["sm_89"], C) == V.census_g2(c2, C) == V.census_g3(c3, C) == [], n0d)
    same_as_v17()
    old = [m for m in J.g3_coverage([])["missing"] if m.startswith("drift ")]
    now = [m for m in V.census_g3([], B) if m.startswith("drift ") and not m.startswith("drift v2")]
    check("coverage_0B_keeps_only_the_sc13_drift_rows_of_v15", {m.split()[1].split("/")[0] for m in now} == {"MEM_NEUT_SC13"} and
          {m.split()[1].split("/")[0] for m in old} - {"MEM_NEUT_SC13"} == set(V.CORE), {"v15": len(old), "v18": now})

    # --- process pool: order kept, an exception fails its own row only
    def job(q):
        if q == 3:
            raise ValueError("planted")
        return {"tag": str(q), "pass": True}
    rows = V.run_tasks([(k % 3, job, {"tag": f"t{k}"}, (k,)) for k in range(10)], 3)
    check("pool_keeps_order_and_isolates_a_crash", [r.get("pass") for r in rows] == [k != 3 for k in range(10)] and "planted" in rows[3]["exception"] and rows[4]["tag"] == "4")

    # --- the command line on real G-0 arms: same rows as v1.5, incomplete coverage gives exit 1
    s0 = cfg("step0_repeats")
    arms = [{"id": i, "mode": m, "tier": t, "gpu": "sm_89", "run": str(s0 / i / m / t / "1"), "rep": str(s0 / i / m / t / "2")}
            for i, m, t in (("Q1_BINARY_PM", "pme", "direct"), ("Q1_BINARY_PM", "pme", "spme"), ("GEMINI_Q4_N3", "rf", "rf"), ("MEM_NEUT_SC13", "rf", "none"))]
    rc, rep, err = _cli("g0", _head("0A", g0=arms), tmp, "g0")
    want = [json.loads(json.dumps(J.score_g0_arm(o, J.ORACLE_SHA_SEALED, a, ctx), default=J.jdefault)) for a in arms]
    same = rep is not None and [{k: v for k, v in i.items()} for i in rep["items"]] == want
    check("cli_g0_rows_equal_v15", rc == 1 and same and all(i["pass"] for i in rep["items"]), {"rc": rc, "err": err, "missing": rep and rep["body"]["coverage"]["n_missing"]})
    check("cli_g0_missing_rows_are_named", rep["body"]["coverage"]["n_missing"] == 118 and not rep["summary"]["complete"] and not rep["summary"]["gate_pass"], rep["body"]["coverage"]["n_missing"])
    rc, rep, err = _cli("g0", _head("0A", g0=arms[:1] * 2), tmp, "g0dup", 1)
    check("cli_one_arm_listed_twice_fails", rc == 1 and rep["body"]["coverage"]["listed_twice"] == ["Q1_BINARY_PM-pme-direct-sm_89"] and not rep["summary"]["all_pass"], rep["body"]["coverage"]["listed_twice"])
    rc, rep, err = _cli("g0", dict(_head("0A", g0=arms), schema=J.SCHEMA), tmp, "g0old")
    check("cli_refuses_a_v15_manifest_with_exit_2", rc == 2 and rep is None and "schema" in err, err)
    V.PHASES["selftest"] = {"census": False, "g0": (("Q1_BINARY_PM", "pme", "direct"),)}
    rc = V.main(["g0", "--manifest", str(man("one", _head("selftest", g0=arms[:1]))), "--out", str(tmp / "out_one"), "--jobs", "1"])
    rep = json.loads((tmp / "out_one" / "g0_receipt.json").read_text())
    check("cli_a_complete_passing_gate_gives_exit_0", rc == 0 and rep["summary"]["gate_pass"] and rep["summary"]["pins"] == V.PINS, rep["summary"]["gate_pass"])
    del V.PHASES["selftest"]


def same_as_v17() -> None:
    """v1.8 is the sealed v1.7 plus one phase: every function, class, import and constant is the same code, except for three constants and the header."""
    import ast
    f = HERE.parent / "scorer_v17" / "opus_v73_scorer_v17.py"
    if not f.is_file():
        check("the_sealed_v17_is_there_to_compare_with", False, str(f.name))
        return
    check("compared_with_the_sealed_v17", V.sha256(f) == V17, V.sha256(f)[:16])

    def parts(path):
        out = {}
        for k, n in enumerate(ast.parse(Path(path).read_text()).body):
            name = getattr(n, "name", None) or (ast.unparse(n.targets[0]) if isinstance(n, ast.Assign) else ast.unparse(n.target) if isinstance(n, ast.AnnAssign) else None)
            out[name or ("header" if k == 0 else ast.unparse(n)[:80])] = ast.dump(n)
        return out
    a, b = parts(f), parts(V.__file__)
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    check("only_the_phase_table_the_version_and_the_header_differ_from_v17", list(a) == list(b) and diff == ["DRIFT_V2_ADDED", "PHASES", "VERSION", "header"], {"differ": diff, "compared": len(a)})
    s = importlib.util.spec_from_file_location("opus_v73_scorer_v17", f)
    w = importlib.util.module_from_spec(s)
    sys.modules[s.name] = w
    s.loader.exec_module(w)
    check("phases_0A_0B_0C_are_those_of_v17", all(w.PHASES[k] == V.PHASES[k] for k in ("0A", "0B", "0C")) and w.PINS == V.PINS and w.OVERRIDES == V.OVERRIDES)


def part_g3cli(tmp: Path) -> None:
    """The g3 command line: a production-shaped drift set (10 ns, 4 segments, 4 oracle frames), the 2C parity rows and every sealed kind of row."""
    o = oracle()
    (tmp / "m.json").write_text(json.dumps(_head("0A")))
    ctx = V.load_manifest(tmp / "m.json")[1]
    ctx["cache"] = tmp / "cache"
    ctx["cache"].mkdir(exist_ok=True)
    top = cfg("fixtures") / "MEM_POPC_POPG_Q4" / "system.top"
    npt0 = dict(_leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/npt/candidate", "MEM_POPC_POPG_Q4_rf", True), top=top)
    npt0["frames"] = [{"step": npt0["steps"], "trr": cfg("end_states") / "runs_drift_primary_MEM_POPC_POPG_Q4_rf_npt_candidate.trr"}]
    long0 = _long_leg(o, tmp / "long", npt0, 500000, 4)
    nvt0 = dict(_leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/nvt/candidate", "MEM_POPC_POPG_Q4_rf", False), log=npt0["log"])
    d = {"id": "MEM_POPC_POPG_Q4", "model": "rf",
         "npt": [_synth(o, tmp, f"L{s}", long0, "MEM_POPC_POPG_Q4_rf", s, sl, noise=0.5) for s, sl in ((301, 80.0), (302, 95.0), (303, 65.0))],
         "nvt": [_synth(o, tmp, f"V{s}", nvt0, "MEM_POPC_POPG_Q4_rf", s, sl, noise=0.5, npt=False) for s, sl in ((401, 5.0), (402, 9.0), (403, 1.0))]}
    zero = _zero_rows()
    tool = J.load_module(V.find("opus_vals6_drift_decomp.py"), J.DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")[0]
    old = _v15_rows(tmp)
    sealed = lambda f, *q: json.loads(json.dumps(f(o, *q), default=J.jdefault))  # noqa: E731
    want = [sealed(J.score_drift, old["drift"], ctx, tool), sealed(J.score_start, old["start"], ctx), sealed(J.score_cross, old["cross"], ctx),
            sealed(J.score_sanity, old["sanity"], ctx)]
    check("the_v15_drift_row_has_its_own_rows_field", want[0]["gated"] and want[0]["pass"] and [type(q) for q in want[0]["rows"]] == [int, int], want[0]["rows"])
    # Phase 0A as it ran on Euler (job 179525), which stopped v1.6 with a TypeError
    rc, rep, err = _cli("g3", _head("0A", g3={"drift": [old["drift"]], "zero_regression": zero}), tmp, "g3a", 3)
    check("cli_g3_phase_0A_with_a_real_sc13_drift_row", rc == 1 and rep is not None and rep["items"][0] == want[0] and len(rep["items"]) == 1 + len(zero) and
          rep["summary"]["all_pass"] and rep["body"]["coverage"]["missing"] == ["zero-regression V71.4-bulkB"], {"rc": rc, "err": err, "missing": rep and rep["body"]["coverage"]["missing"]})
    # all six kinds of rows in one Phase 0B manifest
    rc, rep, err = _cli("g3", _head("0B", g3={"drift_v2": [d], "drift": [old["drift"]], "starts": [old["start"]], "cross": [old["cross"]],
                                              "sanity": [old["sanity"]], "zero_regression": zero}), tmp, "g3", 3)
    check("cli_g3_every_kind_of_row_comes_out_once_and_unchanged", rep is not None and len(rep["items"]) == 2 + 4 + len(zero) and rep["items"][2:6] == want and
          all(q["pass"] for q in want), {"rc": rc, "err": err, "n": rep and len(rep["items"]), "tags": rep and [q.get("tag") for q in rep["items"]]})
    if rep is None:
        return                                       # the check above has failed; nothing below can be read
    check("no_receipt_field_uses_the_private_key", V.MANY not in json.dumps(rep["items"]) and "rows" in json.dumps(rep["items"]))
    it = {i["tag"]: i for i in rep["items"]} if rep else {}
    v31, v32 = it.get("drift2-MEM_POPC_POPG_Q4-rf-nvt", {}), it.get("drift2-MEM_POPC_POPG_Q4-rf-npt", {})
    check("cli_g3_production_shaped_drift_set_passes", rc == 1 and v31.get("status") == "PASS" and v32.get("status") == "PASS" and
          [len(c["frames"]) for c in v32["c_frames"]] == [4, 4, 4] and all(len(r["seams"]) == 3 for r in v32["runs"]),
          {"rc": rc, "err": err, "R31": v31.get("a_mean_slope", {}).get("mean_R"), "dR": v32.get("a_increment", {}).get("delta_R"), "errors": [i.get("error") or i.get("exception") for i in it.values()]})
    ms = rep["body"]["coverage"]["missing"]
    check("cli_g3_drops_only_the_delivered_rows_from_the_missing_list", not any(m.startswith("drift v2 MEM_POPC_POPG_Q4/rf") for m in ms) and sum(m.startswith("drift v2") for m in ms) == 24, [m for m in ms if m.startswith("drift v2")][:2])
    z = [i for i in rep["items"] if i.get("gate") == "G-3.6"]
    check("cli_g3_the_2C_parity_rows_pass_with_the_new_fingerprint", len(z) == len(zero) and all(i["pass"] for i in z) and any("v2" in json.dumps(i.get("pforce_binary", "")) for i in z),
          [(i["tag"], i["pass"], i.get("error")) for i in z])
    rc, rep, err = _cli("g3", _head("0B", g3={"drift": [{"id": "Q1_PURE_PLUS", "model": "rf"}]}), tmp, "g3old")
    check("cli_g3_refuses_a_retired_drift_row", rc == 2 and rep is None and "retired" in err, err)


def part_g2cli(tmp: Path) -> None:
    """The archived 2C manifest, unchanged except for its schema and phase, through the v1.8 command line."""
    root = Path(CFG["scope2c"]["roots"][0])
    m = json.loads(cfg_path("scope2c", "g2_manifest").read_text())

    def fix(v):
        if isinstance(v, dict):
            return {k: fix(q) for k, q in v.items()}
        if isinstance(v, list):
            return [fix(q) for q in v]
        if isinstance(v, str) and "/" in v:
            for r in map(Path, CFG["scope2c"]["roots"]):
                if (r / v).exists():
                    return str(r / v)
        return v
    man = _head("0B", g2=fix(m["g2"]))
    check("g2cli_all_paths_resolve", str(root) in json.dumps(man["g2"]))
    rc, rep, err = _cli("g2", man, tmp, "g2", 8)
    arms = [i for i in rep["items"] if i.get("kind") == "restart"] if rep else []
    check("g2cli_24_of_24_arms_pass", len(arms) == 24 and all(i["pass"] for i in arms), {"rc": rc, "err": err, "failed": [(i.get("tag"), i.get("error") or i.get("exception")) for i in arms if not i["pass"]]})
    fam = rep["body"].get("G-2.3", {}) if rep else {}
    check("g2cli_family_is_gated_and_passes", fam.get("verdict") == "PASS" and any(i.get("tag") == "G-2.3-v2-family" for i in rep["items"]), {k: fam.get(k) for k in ("verdict", "p_family", "p_power")})
    check("g2cli_only_the_added_arm_is_missing", rc == 1 and rep["body"]["coverage"]["missing"] == ["MEM_POPC_DOPE-pme-N50-r1"], rep["body"]["coverage"]["missing"])
    v15 = {(i["tag"], b): i[b]["G-2.2_v15"]["pass"] for i in arms for b in ("append", "noappend") if "G-2.2_v15" in (i.get(b) or {})}
    check("g2cli_the_v15_verdict_is_kept_beside_the_new_one", len(v15) == 32 and sum(not q for q in v15.values()) == 2, [k for k, q in v15.items() if not q])


def _controls() -> list:
    """Passing items for every control the sealed census asks for."""
    want = [(n, "rf", None) for n in (*J.CONTROL_CODES, *J.CONTROL_PLANT)] + [("N11", "rf", "rf"), ("N11", "pme", "direct"), ("N11", "pme", "spme")]
    return [dict({"kind": "control", "name": n, "mode": m, "gpu": "sm_89", "pass": True, "tag": f"control-{n}-{m}-sm_89"},      # the fields of the sealed rows
                 **({"telemetry": {"arm_tier": t}} if t else {})) for n, m, t in want]


def _v15_rows(tmp: Path) -> dict:
    """One row of each kind that is still scored by the sealed v1.5 functions: the 2C SC13 drift row and start, and small synthetic series."""
    root = Path(CFG["scope2c"]["roots"][0])

    def fix(v):
        if isinstance(v, dict):
            return {k: fix(q) for k, q in v.items()}
        if isinstance(v, list):
            return [fix(q) for q in v]
        return str(root / v) if isinstance(v, str) and "/" in v and (root / v).exists() else v
    st = fix(json.loads((root / "runs/starts/MEM_NEUT_SC13/none/arm.json").read_text()))
    rng, t = np.random.default_rng(17), np.arange(0.0, 10000.0, 10.0)
    A, B = ([tmp / f"{q}{k}.xvg" for k in range(3)] for q in "AB")
    for p in A + B:
        J.write_xvg(p, t, {"Temperature": 310.0 + rng.normal(size=t.size) * 2.0, "Pressure": 1.0 + rng.normal(size=t.size) * 20.0})
    J.write_xvg(tmp / "contact.xvg", t, {"mindist": np.full(t.size, 0.45)})
    (tmp / "ok.out").write_text(J.summary_text(steps=500000))
    return {"drift": fix(json.loads((root / "runs/drift/primary/MEM_NEUT_SC13/none/npt/arm.json").read_text())),
            "start": dict(st, series=st["attempts"][-1]["series"]),
            "cross": {"id": "same", "observables": ["Temperature"], "A": [str(p) for p in A], "B": [str(p) for p in B]},
            "sanity": {"id": "brief", "series": str(A[0]), "ref_t": 310.0, "p_names": ["P"], "ref_p": 1.0, "contact_series": str(tmp / "contact.xvg"),
                       "logs": [str(tmp / "ok.out")]}}


def _zero_rows() -> list:
    """The two parity rows of Scope 2C (SC13, Swarm-CG) with absolute paths, built as the signed driver built them."""
    root = Path(CFG["scope2c"]["roots"][0])
    names = ("Temperature", "Pressure", "Volume", "Potential")

    def fix(v):
        if isinstance(v, dict):
            return {k: fix(q) for k, q in v.items()}
        if isinstance(v, list):
            return [fix(q) for q in v]
        return str(root / v) if isinstance(v, str) and "/" in v and (root / v).exists() else v
    out = []
    for key in ("SC13", "SwarmCG"):
        row = json.loads((root / "runs/zero" / key / "forces.json").read_text())
        s = json.loads((root / "runs/zero" / key / "primary.json").read_text())
        use = all(set(names) <= set(leg["aver"]) for k in ("v73", "frozen") for leg in s[k])
        th = {"blocks": "edr_interval_mean" if use else "edr_frames", "observables": [*names, "Conserved En."]}
        for k in ("v73", "frozen"):
            th[k] = [leg["xvg"] for leg in s[k]]
            if use:
                th[k + "_aver"] = {nm: [leg["aver"][nm] for leg in s[k]] for nm in names}
        out.append(fix(dict(row, thermo=th)))
    return out


PARTS = {k[5:]: f for k, f in list(globals().items()) if k.startswith("part_")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="+", choices=sorted(PARTS))
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    CFG.update(json.loads(Path(a.config).read_text()))
    out = Path(a.out)
    bad = 0
    for part in a.parts:
        RES.clear()
        t0 = time.time()
        tmp = out / f"tmp_{part}"
        tmp.mkdir(parents=True, exist_ok=True)
        PARTS[part](tmp)
        n, k = len(RES), sum(r["pass"] for r in RES)
        bad += n - k
        (out / f"selftest_{part}.json").write_text(json.dumps(
            {"summary": {"part": part, "tests": n, "passed": k, "all_pass": n == k, "scorer": V.VERSION, "scorer_sha256": V.sha256(V.__file__),
                         "selftest_sha256": V.sha256(__file__), "pins": V.PINS}, "tests": RES}, indent=1, default=J.jdefault) + "\n")
        print(f"{part}: {k}/{n} {'PASS' if n == k else 'FAIL'}  ({time.time() - t0:.0f} s)", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
