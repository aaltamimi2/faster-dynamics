#!/usr/bin/env python3
"""Selftest of score_0e.py. usage: selftest_0e.py --config PATHS.json --out RESULT.json [--part tables|drift|cli]

The path file is that of the v1.8 selftest. Its helpers are used as they are, and every run in these tests is a real V73 run:
  0E1 (neutral, rings)          SC13 membrane, which is neutral and has rigid rings
  0E3 (charged, no constraints) Q1_BINARY_PM
0E2 has no local raw data. Its rows are scored by the functions that scored SURF674 in Phase 0D; here only its table is tested.
"""
import argparse
import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V18_DIR = HERE.parent / "scorer_v18"


def module(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


T = module("selftest_v18", V18_DIR / "selftest_v18.py")
E = module("score_0e", HERE / "score_0e.py")
check, refused, J = T.check, T.refused, T.J
PLAIN = {k: getattr(T.V, k) for k in ("PHASES", "TIER_OF", "OVERRIDES")}
BEFORE = json.dumps(PLAIN, sort_keys=True, default=str)
V = E.extend(T.V)

THREE = lambda i: [(i, "rf", "rf"), (i, "pme", "direct"), (i, "pme", "spme")]  # noqa: E731
WANT = {  # written out again on purpose: forces and pair lists, restart, drift
    "0E1": ([("SURF1149", "rf", "none")], ("SURF1149", "rf"), [("SURF1149", "neutral")]),
    "0E2": (THREE("SURF102"), ("SURF102", "pme"), [("SURF102", "rf"), ("SURF102", "pme-direct"), ("SURF102", "pme-spme")]),
    "0E3": (THREE("SURF103"), ("SURF103", "pme"), [("SURF103", "rf"), ("SURF103", "pme-direct")]),
}


def rows_of(ph):
    pos, (i, m), dr = WANT[ph]
    a = [{"kind": "positive", "id": i_, "mode": m_, "tier": t, "gpu": "sm_89", "pass": True} for i_, m_, t in pos]
    r = [{"kind": "restart", "id": i, "mode": m, "N": 50, "r1": True, "pass": True}]
    d = [{"gate": f"G-3.{'1' if e == 'nvt' else '2'}v2", "id": i_, "model": q, "ensemble": e, "pass": True} for i_, q in dr for e in ("nvt", "npt")]
    return {"g0": a, "g1": a, "g2": r, "g3": d}


def missing(gate, rows, ph):
    p = V.PHASES[ph]
    return {"g0": lambda: V.census_g0(rows, {}, ["sm_89"], p), "g1": lambda: V.census_g1(rows, {}, ["sm_89"], p),
            "g2": lambda: V.census_g2(rows, p), "g3": lambda: V.census_g3(rows, p)}[gate]()


def part_tables(tmp):
    check("v18_is_the_sealed_file", J.sha256(V18_DIR / "opus_v73_scorer_v18.py") == E.V18)
    # what differs from an untouched copy of v1.8: new keys in three tables, nothing else
    U = module("untouched_v18", V18_DIR / "opus_v73_scorer_v18.py")
    check("the_untouched_copy_has_the_old_tables", json.dumps({k: getattr(U, k) for k in PLAIN}, sort_keys=True, default=str) == BEFORE)
    new = {k: sorted(set(getattr(V, k)) - set(getattr(U, k))) for k in PLAIN}
    check("only_the_expected_entries_are_new", new == {"PHASES": ["0E1", "0E2", "0E3"], "TIER_OF": ["neutral"], "OVERRIDES": ["phase_0E"]}, new)
    check("all_old_entries_are_the_same", all(getattr(V, k)[q] == w for k in PLAIN for q, w in getattr(U, k).items()))
    data = lambda m: {k: repr(w) for k, w in vars(m).items() if isinstance(w, (int, float, str, tuple, list, dict, set)) and not k.startswith("__") and k not in PLAIN}  # noqa: E731
    a, b = data(U), data(V)
    check("no_other_constant_changed", a == b and len(a) > 40, {"compared": len(a), "differ": [k for k in a if a[k] != b.get(k)][:5]})
    code = lambda m: {k: w.__code__.co_code for k, w in vars(m).items() if callable(w) and hasattr(w, "__code__")}  # noqa: E731
    check("no_function_changed", code(U) == code(V) and len(code(U)) > 40, len(code(U)))
    names = {n.name for n in ast.parse((HERE / "score_0e.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    check("the_new_file_defines_no_scoring_function", names == {"_phase", "_charged", "extend", "load"}, sorted(names))
    bad = tmp / "changed.py"
    bad.write_bytes((V18_DIR / "opus_v73_scorer_v18.py").read_bytes() + b"\n")
    try:
        E.load(bad)
        check("a_changed_v18_is_refused", False)
    except SystemExit as ex:
        check("a_changed_v18_is_refused", "not the sealed" in str(ex), str(ex))
    try:
        E.extend(V)
        check("the_tables_cannot_be_added_twice", False)
    except SystemExit as ex:
        check("the_tables_cannot_be_added_twice", "already" in str(ex), str(ex))
    n = {}
    for ph in WANT:
        full = rows_of(ph)
        n[ph] = sum(map(len, full.values()))
        for g, r in full.items():
            check(f"{ph}_{g}_complete_list_passes", missing(g, r, ph) == [], missing(g, r, ph))
            each = [missing(g, r[:k] + r[k + 1:], ph) for k in range(len(r))]
            check(f"{ph}_{g}_names_each_missing_row", all(len(q) == 1 for q in each) and len({q[0] for q in each}) == len(r), each)
            each = [missing(g, r[:k] + [dict(r[k], **{"pass": False})] + r[k + 1:], ph) for k in range(len(r))]
            check(f"{ph}_{g}_counts_only_passing_rows", all(len(q) == 1 for q in each))
            for other in [q for q in V.PHASES if q != ph and q in WANT]:
                check(f"{ph}_{g}_is_not_filled_by_{other}", len(missing(g, rows_of(other)[g], ph)) == len(r))
        p = V.PHASES[ph]
        check(f"{ph}_asks_for_no_other_kind_of_row", not (p["census"] or p["g2_census"] or p["g3_census"] or p["binding"] or p["zero"] or p["drift_v15"]))
    check("rows_per_phase", n == {"0E1": 5, "0E2": 13, "0E3": 11}, n)
    r = rows_of("0E1")
    check("a_charged_run_does_not_count_as_the_neutral_row", len(missing("g0", [dict(r["g0"][0], tier="rf")], "0E1")) == 1 and len(missing("g3", [dict(q, model="rf") for q in r["g3"]], "0E1")) == 2)
    r = rows_of("0E2")["g3"]
    check("0E2_wants_direct_and_spme", len(missing("g3", [dict(q, model=q["model"].replace("spme", "direct")) for q in r], "0E2")) == 2 and
          len(missing("g3", [dict(q, model=q["model"].replace("direct", "spme")) for q in r], "0E2")) == 2)
    r = rows_of("0E3")["g3"]
    check("0E3_wants_direct_not_spme", len(missing("g3", [dict(q, model=q["model"].replace("direct", "spme")) for q in r], "0E3")) == 2)
    for q in ("without R1", "N = 7"):
        w = dict(rows_of("0E1")["g2"][0], **({"r1": False} if q == "without R1" else {"N": 7}))
        check(f"0E1_restart_{q.replace(' ', '_')}_does_not_count", len(missing("g2", [w], "0E1")) == 1)


def sc13(o, tmp):
    """Neutral pair with rings: real SC13 runs, rewritten to replicas with a chosen drift (helpers of v1.8)"""
    rel, dump = "primary/MEM_NEUT_SC13/none/{}/candidate", "MEM_NEUT_SC13_rf"
    npt0 = dict(T._leg_2c(tmp, rel.format("npt"), dump, True), top=T.cfg("fixtures") / "MEM_NEUT_SC13" / "system.top")
    npt0["frames"] = [{"step": npt0["steps"], "trr": T.cfg("end_states") / "runs_drift_primary_MEM_NEUT_SC13_none_npt_candidate.trr"}]
    nvt0 = dict(T._leg_2c(tmp, rel.format("nvt"), dump, False), log=npt0["log"])
    return npt0, nvt0, dump


def part_drift(tmp):
    o = T._drift_oracle()
    tool = J.load_module(V.find("opus_vals6_drift_decomp.py"), J.DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")[0]
    ctx = T._ctx(tmp, segments_selftest=1, npt_min_ps_selftest=1998.0)
    npt0, nvt0, dump = sc13(o, tmp)
    P = lambda s, sl: T._synth(o, tmp, f"npt{s}", npt0, dump, s, sl)  # noqa: E731
    N = lambda s, sl: T._synth(o, tmp, f"nvt{s}", nvt0, dump, s, sl, npt=False)  # noqa: E731
    pg, ng = [P(101, 100.0), P(102, 112.0), P(103, 88.0)], [N(201, 10.0), N(202, 12.0), N(203, 8.0)]

    def rows(**kw):
        return V.score_drift_v2(o, dict({"id": "SURF1149", "model": "neutral", "npt": pg, "nvt": ng}, **kw), ctx, tool)

    def expect(nm, st31, st32, **kw):
        q = rows(**kw)
        check(f"neutral_{nm}", [w["status"] for w in q] == [st31, st32], {"status": [w["status"] for w in q], "want": [st31, st32]})
        return q
    q = expect("complete_pair_passes", "PASS", "PASS")
    n = q[0]["natoms"]
    fr = q[1]["c_frames"][0]["frames"][0]
    check("neutral_row_reproduces_the_planted_slopes", abs(q[0]["a_mean_slope"]["mean_R"] - 10.0) < 0.05 and abs(q[1]["a_increment"]["delta_R"] - 90.0) < 0.05, [q[0]["a_mean_slope"]["mean_R"], q[1]["a_increment"]["delta_R"]])
    check("neutral_row_has_the_ratified_limits", abs(q[0]["a_mean_slope"]["limit"] - 15e-3 * n) < 1e-9 and abs(q[1]["a_increment"]["limit"] - 72.6e-3 * n) < 1e-9, [n, q[0]["a_mean_slope"]["limit"]])
    check("neutral_frame_was_compared_with_rings_and_without_charges", fr["reported"]["constraints"] > 0 and fr["pass"] and q[1]["list_plan"]["plan"]["tier"] == "none",
          {"constraints": fr["reported"]["constraints"], "tier": q[1]["list_plan"]["plan"]["tier"], "pressure": fr["pressure"]})
    check("neutral_pressure_would_fail_without_the_constraints", abs(fr["pressure"]["diff_without_constraint_virial"]) > V.P_ORACLE_TOL, fr["pressure"])
    lim = q[0]["a_mean_slope"]["limit"]
    expect("nvt_drift_fails", "FAIL", "PASS", nvt=[N(211, lim + 40), N(212, lim + 42), N(213, lim + 38)])
    lim = q[1]["a_increment"]["limit"]
    expect("npt_increment_fails", "PASS", "FAIL", npt=[P(111, lim + 100), P(112, lim + 110), P(113, lim + 90)])
    end = npt0["steps"]
    e = J.read_xvg(o, pg[0]["edr_xvg"])
    tm = e.pop("time")
    e["Pressure"][-1] += 0.1
    J.write_xvg(tmp / "p01.xvg", tm, e)
    off = T._edit(pg[0]["mdrun_out"][0], tmp / "p01.out", lambda t: T._token(t, "GMX5X_SCALAR", end, "pressure", lambda v: (float.fromhex(v) + 0.1).hex()))
    expect("pressure_off_by_0.1_bar_fails", "PASS", "FAIL", npt=[dict(pg[0], edr_xvg=tmp / "p01.xvg", mdrun_out=[off])] + pg[1:])
    refused("neutral_data_under_the_name_rf_are_refused", lambda: rows(model="rf"), "the engine used tier")
    refused("neutral_data_under_the_name_pme-spme_are_refused", lambda: rows(model="pme-spme"), "the engine used tier")
    dmp = "MEM_POPC_POPG_Q4_rf"
    c = dict(T._leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/npt/candidate", dmp, True), top=T.cfg("fixtures") / "MEM_POPC_POPG_Q4" / "system.top")
    c["frames"] = [{"step": c["steps"], "trr": T.cfg("end_states") / "runs_drift_primary_MEM_POPC_POPG_Q4_rf_npt_candidate.trr"}]
    cv = dict(T._leg_2c(tmp, "primary/MEM_POPC_POPG_Q4/rf/nvt/candidate", dmp, False), log=c["log"])
    cp = [T._synth(o, tmp, f"cp{s}", c, dmp, s, 90.0 + s % 3) for s in (301, 302, 303)]
    cn = [T._synth(o, tmp, f"cn{s}", cv, dmp, s, 9.0 + s % 3, npt=False) for s in (401, 402, 403)]
    refused("charged_data_under_the_name_neutral_are_refused", lambda: rows(npt=cp, nvt=cn), "the engine used tier")
    check("charged_data_under_their_own_name_still_pass", [w["status"] for w in rows(model="rf", npt=cp, nvt=cn)] == ["PASS", "PASS"])


def cli(gate, man, tmp, name, jobs=2):
    m, out = tmp / f"{name}.json", tmp / f"out_{name}"
    m.write_text(json.dumps(man, default=str))
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "score_0e.py"), gate, "--manifest", str(m), "--out", str(out), "--jobs", str(jobs)], capture_output=True, text=True)
    f = out / f"{gate}_receipt.json"
    return r.returncode, json.loads(f.read_text()) if f.exists() else None, (r.stderr or r.stdout)[-600:]


def part_cli(tmp):
    """Every gate that has local raw data, through the real command line: a complete phase gives exit 0"""
    o = T.oracle()
    st = {}
    for key in ("g0", "no_dd", "fixtures"):          # the new names, as links to the real systems
        d = st[key] = tmp / f"stock_{key}"
        d.mkdir()
        for new, old in (("SURF1149", "MEM_NEUT_SC13"), ("SURF103", "Q1_BINARY_PM")):
            if (T.cfg(key) / old).exists():
                (d / new).symlink_to(T.cfg(key) / old)
    head = lambda ph, **kw: dict({"schema": V.SCHEMA, "phase": ph, "gpus": ["sm_89"], "engine": {"library_sha256": "selftest"}, "stock": st}, **kw)  # noqa: E731
    s0 = T.cfg("step0_repeats")
    arm = lambda new, old, m, t: {"id": new, "mode": m, "tier": t, "gpu": "sm_89", "run": s0 / old / m / t / "1", "rep": s0 / old / m / t / "2"}  # noqa: E731
    n0 = [arm("SURF1149", "MEM_NEUT_SC13", "rf", "none")]
    p0 = [arm("SURF103", "Q1_BINARY_PM", m, t) for m, t in (("rf", "rf"), ("pme", "direct"), ("pme", "spme"))]
    done = lambda rc, rep, k: rc == 0 and rep["summary"]["gate_pass"] and len(rep["items"]) == k  # noqa: E731
    say = lambda rc, rep, err: {"rc": rc, "err": err, "missing": rep and rep["body"]["coverage"]["missing"], "failed": rep and [i.get("error") or i.get("exception") or i["tag"] for i in rep["items"] if not i.get("pass")]}  # noqa: E731
    r = cli("g0", head("0E1", g0=n0), tmp, "n0")
    check("cli_0E1_forces_complete_gives_exit_0", done(r[0], r[1], 1), say(*r))
    own = J.sha256(HERE / "score_0e.py")
    check("the_receipt_names_this_file_and_v18", r[1]["summary"]["overrides"].get("phase_0E") == f"score_0e.py {own}" and r[1]["summary"]["scorer_sha256"] == E.V18 and r[1]["summary"]["phase"] == "0E1", r[1]["summary"]["overrides"])
    r = cli("g0", head("0E3", g0=p0), tmp, "p0")
    check("cli_0E3_forces_complete_gives_exit_0", done(r[0], r[1], 3), say(*r))
    r = cli("g0", head("0E3", g0=p0[:2]), tmp, "p0less")
    check("cli_0E3_without_spme_gives_exit_1", r[0] == 1 and r[1]["body"]["coverage"]["missing"] == ["G-0 SURF103/pme/spme@sm_89"], say(*r))
    r = cli("g0", head("0E1", g0=p0), tmp, "wrong")
    check("cli_0E1_is_not_filled_by_the_charged_molecule", r[0] == 1 and r[1]["body"]["coverage"]["missing"] == ["G-0 SURF1149/rf/none@sm_89"], say(*r))
    rf = subprocess.run([sys.executable, "-I", "-B", str(V18_DIR / "opus_v73_scorer_v18.py"), "g0", "--manifest", str(tmp / "n0.json"), "--out", str(tmp / "plain18")], capture_output=True, text=True)
    check("v18_alone_does_not_know_the_phase", rf.returncode == 2 and "phase must be" in rf.stderr, rf.stderr[-200:])
    # restarts: the archived 2C arms under the new names
    root = [Path(q) for q in T.CFG["scope2c"]["roots"]]

    def fix(v):
        if isinstance(v, (dict, list)):
            return {k: fix(q) for k, q in v.items()} if isinstance(v, dict) else [fix(q) for q in v]
        return next((str(r / v) for r in root if isinstance(v, str) and "/" in v and (r / v).exists()), v)
    m = json.loads(Path(T.CFG["scope2c"]["g2_manifest"]).read_text())["g2"]
    for ph, new, old, mode in (("0E1", "SURF1149", "MEM_NEUT_SC13", "rf"), ("0E3", "SURF103", "Q1_BINARY_PM", "pme")):
        a = [dict(fix(q), id=new) for q in m if (q["id"], q["mode"], q["N"], q["r1"]) == (old, mode, 50, True)]
        r = cli("g2", head(ph, g2=a), tmp, f"g2{ph}", 1)
        check(f"cli_{ph}_restart_complete_gives_exit_0", len(a) == 1 and done(r[0], r[1], 1), say(*r))
    # drift of the neutral molecule in the shape of the real job: 10 ns in four segments with four frames, and 2 ns at constant volume
    npt0, nvt0, dump = sc13(o, tmp)
    long0 = T._long_leg(o, tmp / "long", npt0, 500000, 4)
    d = {"id": "SURF1149", "model": "neutral",
         "npt": [T._synth(o, tmp, f"L{s}", long0, dump, s, sl, noise=0.5) for s, sl in ((301, 80.0), (302, 95.0), (303, 65.0))],
         "nvt": [T._synth(o, tmp, f"V{s}", nvt0, dump, s, sl, noise=0.5, npt=False) for s, sl in ((401, 5.0), (402, 9.0), (403, 1.0))]}
    r = cli("g3", head("0E1", g3={"drift_v2": [d]}), tmp, "g3", 1)
    check("cli_0E1_drift_complete_gives_exit_0", done(r[0], r[1], 2) and [len(c["frames"]) for c in r[1]["items"][1]["c_frames"]] == [4, 4, 4], say(*r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", action="append", choices=("tables", "drift", "cli"))
    a = ap.parse_args()
    T.CFG.update(json.loads(Path(a.config).read_text()))
    for p in ("tables", "drift", "cli"):      # always in this order: the drift part fills a cache that part_tables would report as a changed constant
        if a.part and p not in a.part:
            continue
        tmp = Path(tempfile.mkdtemp(prefix=f"selftest0e_{p}_"))
        try:
            {"tables": part_tables, "drift": part_drift, "cli": part_cli}[p](tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    ok = all(r["pass"] for r in T.RES)
    Path(a.out).write_text(json.dumps({"score_0e_sha256": J.sha256(HERE / "score_0e.py"), "selftest_sha256": J.sha256(__file__), "v18_sha256": E.V18, "tests": len(T.RES), "all_pass": ok,
                                       "results": T.RES}, indent=1, default=J.jdefault) + "\n")
    print(f"{sum(r['pass'] for r in T.RES)}/{len(T.RES)} {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
