#!/usr/bin/env python3
"""Tests of aa_v2_release_qual_gate.py: one complete release that passes, then one planted fault at a time.

The timing and parity receipts come from the real tools (synthetic runs), the G0 and list receipts from LYRA's archive of
the previous engine, so the formats are the ones the gate will meet.   python3 -B -I container/test_aa_v2_release_qual_gate.py
"""
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "src")]
import numpy as np  # noqa: E402

import aa_bench  # noqa: E402
import aa_v2_abba as A  # noqa: E402
import aa_v2_parity as P  # noqa: E402
import aa_v2_release_qual_gate as Q  # noqa: E402
import aa_v2_site_check as S  # noqa: E402

LYRA = ROOT / ".work/lyra/runs"
G0 = {"ddao": LYRA / "m5v_score_v1/g0_ddao_m5v_poly_25_5/g0_engine_ddao_m5v_poly_25_5.json", "w7018": LYRA / "g0_engine_m1_w7018_dc73644/g0_engine_w7018.json"}
LIST = LYRA / "m5v_score_v1/list_mult_v3/g0__ddao_m5v_lut_25_5__g0_inner.json"
US = {"s2": 170.0, "s4": 170.0, "m1": 90.0, "m2": 78.0, "m3a": 92.0, "m3b": 80.0}
DT = {"s2": .002, "s4": .004, "m1": .002, "m2": .002, "m3a": .004, "m3b": .004}


def settings(arm):
    return None if arm.startswith("s") else dict(water_mode='full', nstlist=25, prune_stride=5, rlist_outer=1.3, dt=DT[arm], npme=2 if arm in ("m2", "m3b") else 1, hmr=DT[arm] > 0.003,
                                                      lincs_order=A.LINCS[DT[arm]][0], lincs_iter=A.LINCS[DT[arm]][1])


def timing(sif, us=US, arms=("s2", "s4", "m1", "m2", "m3a", "m3b"), reps=3):
    legs, n = [], 0
    for s in Q.SYSTEMS:
        for rep in range(0, reps + 1):
            for arm in arms if rep == 0 else (*arms, *arms[::-1]):
                n += 1
                k = int(33.0 / us[arm] * 1e6)
                w = k * us[arm] * 1e-6 * (1 + 0.002 * (n % 3))
                legs.append(dict(n=n, system=s, arm=arm, rep=rep, ok=True, steps=k, wall_s=w, ns_day=k * DT[arm] * 86.4 / w, summary=settings(arm), gpu=dict(power_limit_w=[320.0]), host=dict(cpu_busy=0.3)))
    meta = dict(systems=list(Q.SYSTEMS), arms=list(arms), reps=reps, engine=dict(kind="sif", path="x.sif", sha256=sif), stock=dict(libgromacs=aa_bench.STOCK["lib_sha256"]), layout={}, profile="cert")
    return meta, legs


def site_timing(sif, reps=1):
    legs = timing(sif, reps=reps)[1]
    return dict(S.paired(legs, reps), site="euler", sif_sha256=sif, stock_sif_sha256=Q.STOCK_SIF + "0" * 48, reps=reps, legs=legs)


def parity(sif):
    rng, runs = np.random.default_rng(3), {}
    ps = {"nve": 500.0, "nvt": 20200.0, "npt": 5200.0}
    for s in Q.SYSTEMS:
        for e in ps:
            for arm in ("s2", "s4", "s2m", "s4m", *Q.MODES):
                if e == "nve" or not arm.endswith("m"):
                    runs[f"{s}.{e}.{arm}"] = dict(P.synth(rng, s, e, ps[e], drift=2e-5), engine=sif if arm in Q.MODES else None, settings=settings(arm))
    return dict(schema=P.SCHEMA, engine_sha256=sif, configs={f"{s}/{m}": P.score_arm(s, m, runs.get) for s in Q.SYSTEMS for m in Q.MODES})


def refs(node):
    if isinstance(node, dict):
        if "path" in node and "sha256" in node:
            yield node
        for v in node.values():
            yield from refs(v)
    elif isinstance(node, list):
        for v in node:
            yield from refs(v)


def put(d, name, obj):
    (d / name).write_text(obj if isinstance(obj, str) else json.dumps(P.D.G._jsonable(obj)))
    return dict(path=name, sha256=Q.sha256(d / name))


def base(d):
    (d / "x.sif").write_bytes(b"release")
    sif = Q.sha256(d / "x.sif")
    tree, s = "a" * 64, dict(sif_sha256=sif)
    man = Q.template()
    man["provenance"] = dict(sif="x.sif", sif_sha256=sif, copies={k: sif for k in ("r_drive", "euler", "expanse")}, build_manifest=put(
        d, "BUILD_MANIFEST.txt", f"GIT_SHA=9411601\nSRC_TREE_SHA256={tree}\nGMX5X_AA_V2_SHA256={'b' * 64}\nCUDA_ARCHES=70 75 80 86 89 90\nFAST_MATH=OFF\n"))
    man["build"] = put(d, "build.json", dict(src_tree_sha256=tree, targets={"aa_md_cli.cu": {a: dict(kernels=90, warnings=0, spills=0, spill_details=[]) for a in Q.ARCHES}}, total_spills=0, total_warnings=0))
    man["parity"] = put(d, "parity.json", parity(sif))
    for a in Q.SYSTEMS:  # real receipts of the old scorer, with the mode that the new scorer adds
        for cfg, dt, factor in (("2fs", 0.002, 1.0), ("hmr", 0.004, 3.0)):
            (d / f"g0_{a}_{cfg}.json").write_text(json.dumps(dict(json.loads(G0[a].read_text()), mode=dict(npme=1, dt=dt, hmr_factor=factor))))
    man["g0"] = [dict(system=a, config=b, site=c, **s, path=f"g0_{a}_{b}.json", sha256=Q.sha256(d / f"g0_{a}_{b}.json")) for a, b, c in Q.G0_NEED]
    shutil.copyfile(LIST, d / "list.json")
    man["lists"] = [dict(system=a, config="2fs", site="rtx4080", list="inner", **s, path="list.json", sha256=Q.sha256(d / "list.json")) for a in Q.SYSTEMS]
    man["split_step"] = [dict(mode=m, kind=k, site=x, **s, **put(d, f"split_{m}_{k}{'' if x == 'rtx4080' else '_' + x}.json", dict(verdict="PASS", kind=k, frames=x, mode=dict(npme=2, dt=0.004 if m == "m3b" else 0.002))))
                         for m, k, x in Q.SPLIT_NEED]
    store_timing(man, d, *timing(sif))
    for site, sm in Q.SITES.items():
        run = dict(rc=0, missed_pairs=0, overflow_flags=0, constraint_warnings=0)
        man["sites"][site] = put(d, f"site_{site}.json", dict(sif_sha256=sif, arch=sm, xid_events=0, parallel_lanes=3, runs=[dict(run, name=m, mode=m, lincs_order=A.LINCS[DT[m]][0], lincs_iter=A.LINCS[DT[m]][1]) for m in Q.MODES],
                                 resume=dict(stopped_rc=99, resumed_rc=0, checkpoint_step=40000, final_step=100000, target_step=100000)))
    man["site_timing"] = {"euler": put(d, "timing_euler.json", site_timing(sif))}  # none on expanse: allowed
    man["caveats"] = {"mode3_water_dynamics": "Mode 3 repartitions the water hydrogens: water moves more slowly than at 2 fs.",
                      "mode3_bond_angle_shift": "The 4 fs step shifts the mean Potential, Bond and Angle energy, in stock as in this engine."}
    return man


def store_timing(man, d, meta, legs, edit=None):
    ref = put(d, "legs.jsonl", "".join(json.dumps(x) + "\n" for x in legs))
    r = dict(A.score(meta, legs), legs_sha256=ref["sha256"])
    if edit:
        edit(r)
    man["timing"] = dict(receipt=put(d, "timing.json", r), legs=ref)


def edit_json(d, name, fn):
    r = json.loads((d / name).read_text())
    fn(r)
    (d / name).write_text(json.dumps(r))


def cases(sif):
    """name, change(manifest, folder), text expected in the failures (None: must still pass), record new hashes"""
    def j(name, fn):
        return lambda m, d: edit_json(d, name, fn)

    def t(us=US, meta_=None, leg=None, edit=None, **kw):
        def f(m, d):
            meta, legs = timing(sif, us, **kw)
            meta.update(meta_ or {})
            if leg:
                leg(legs)
            store_timing(m, d, meta, legs, edit)
        return f

    def nvt(r, row, **kw):
        r["configs"]["ddao/m3a"]["nvt"]["rows"][row].update(kw)
    yield "complete release", lambda m, d: None, None, True
    yield "speed below target still passes", t(us=dict(US, m1=160.0)), None, True
    yield ".sif replaced after recording", lambda m, d: (d / "x.sif").write_bytes(b"other"), "release .sif", False
    yield "Expanse holds another file", lambda m, d: m["provenance"]["copies"].update(expanse="c" * 64), "copy on expanse", True
    yield "fast math on", lambda m, d: (d / "BUILD_MANIFEST.txt").write_text((d / "BUILD_MANIFEST.txt").read_text().replace("OFF", "ON")), "fast math", True
    yield "sm_70 missing in the binary", lambda m, d: (d / "BUILD_MANIFEST.txt").write_text((d / "BUILD_MANIFEST.txt").read_text().replace("=70 75", "=75")), "six architectures", True
    yield "a spill on sm_80, totals say 0", j("build.json", lambda r: r["targets"]["aa_md_cli.cu"]["sm_80"].update(spills=1)), "sm_80", True
    yield "a warning on sm_90", j("build.json", lambda r: r["targets"]["aa_md_cli.cu"]["sm_90"].update(warnings=1)), "sm_90", True
    yield "sm_75 not compiled", j("build.json", lambda r: r["targets"]["aa_md_cli.cu"].pop("sm_75")), "sm_75", True
    yield "build report of other sources", j("build.json", lambda r: r.update(src_tree_sha256="d" * 64)), "released sources", True
    yield "G0 check false, verdict PASS", j("g0_ddao_2fs.json", lambda r: r["checks"]["F1_all"].update(ok=False)), "G0 ddao 2fs on rtx4080: 29", True
    yield "G0 check left out", j("g0_ddao_2fs.json", lambda r: r["checks"].pop("V1")), "28 of 28", True
    yield "G0 receipt edited later", j("g0_w7018_2fs.json", lambda r: r.update(note="x")), "not the file that was recorded", False
    yield "G0 of Mode 3 made with a 2 fs run", j("g0_ddao_hmr.json", lambda r: r.update(mode=dict(npme=1, dt=0.002, hmr_factor=1.0))), "G0 ddao hmr on rtx4080 tested this configuration", True
    yield "no G0 on the V100", lambda m, d: m.update(g0=[r for r in m["g0"] if r["site"] != "expanse"]), "G0 ddao 2fs on expanse", True
    yield "G0 from another .sif", lambda m, d: m["g0"][0].update(sif_sha256="e" * 64), "G0 ddao 2fs on rtx4080 used the release", True
    yield "a duplicated pair", j("list.json", lambda r: r["WW"].update(duplicated=1)), "WW.duplicated", True
    yield "lists of one system only", lambda m, d: m.update(lists=m["lists"][:1]), "list checks for both systems", True
    yield "a wider limit in the parity receipt", j("parity.json", lambda r: nvt(r, "Potential", limit=400.0)), "nvt Potential", True
    yield "numbers outside the limit, status PASS", j("parity.json", lambda r: nvt(r, "Potential", mean=r["configs"]["ddao/m3a"]["nvt"]["rows"]["Potential"]["ref"] - 265.0)), "nvt Potential", True
    yield "average without its error", j("parity.json", lambda r: r["configs"]["ddao/m3a"]["nvt"]["rows"]["Rg"].pop("se")), "nvt Rg", True
    yield "Mode 3 Bond compared with 2 fs stock", j("parity.json", lambda r: nvt(r, "Bond", ref_arm="s2")), "nvt Bond", True
    yield "Mode 3 Potential compared with 2 fs stock", j("parity.json", lambda r: nvt(r, "Potential", ref_arm="s2")), "nvt Potential", True
    yield "Mode 3 Pressure compared with 4 fs stock", j("parity.json", lambda r: nvt(r, "Pressure", ref_arm="s4")), "nvt Pressure", True
    yield "Bond and Angle caveat missing", lambda m, d: m["caveats"].pop("mode3_bond_angle_shift"), "caveat mode3_bond_angle_shift", True
    yield "parity row missing", j("parity.json", lambda r: r["configs"]["w7018/m3b"]["npt"]["rows"].pop("density")), "npt density missing", True
    yield "parity run blocked", j("parity.json", lambda r: r["configs"]["ddao/m1"]["nve"].update(blocked=["chunk 0: missed_pairs = 1"])), "nve blocked", True
    yield "one LINCS iteration at 4 fs", j("parity.json", lambda r: r["configs"]["ddao/m3b"]["settings"][0].update(lincs_iter=1)), "parity ddao m3b: LINCS 6/2", True
    yield "one LINCS iteration at 4 fs on Euler", j("site_euler.json", lambda r: r["runs"][2].update(lincs_iter=1)), "site euler: all modes", True
    yield "parity from another engine", j("parity.json", lambda r: r.update(engine_sha256="f" * 64)), "parity runs used the release", True
    def swap(m, d):  # the receipts of Mode 2 and Mode 3 mixed up, each with its right hash
        a, b = ([r for r in m["split_step"] if r["mode"] == x and r["kind"] == "follow"][0] for x in ("m2", "m3b"))
        for k in ("path", "sha256"):
            a[k], b[k] = b[k], a[k]
    yield "split-step receipts mixed up", swap, "split step m3b follow on rtx4080 tested", True
    yield "plain steps wrong on Expanse", j("split_m2_follow_expanse.json", lambda r: r.update(verdict="FAIL")), "split step m2 follow on expanse passes", True
    yield "no forward run on Euler", lambda m, d: m.update(split_step=[r for r in m["split_step"] if r["site"] != "euler"]), "split step m2 follow on euler present", True

    def copied(m, d):  # the receipt of the workstation entered for a cluster
        a, b = ([r for r in m["split_step"] if (r["mode"], r["kind"], r["site"]) == ("m2", "follow", x)][0] for x in ("rtx4080", "euler"))
        b.update(path=a["path"], sha256=a["sha256"])
    yield "receipt of another site", copied, "every split step entry has its own receipt", True
    yield "time reversal fails", j("split_m3b_reverse.json", lambda r: r.update(verdict="FAIL")), "split step m3b reverse on rtx4080 passes", True
    yield "a void timing run", t(leg=lambda g: g[20].update(ok=False, why="rc=3")), "no void timing run", True
    yield "timed with a thinner list than tested", t(leg=lambda g: [x["summary"].update(rlist_outer=1.25) for x in g if x["arm"] == "m1"]), "ddao m1 used the settings", True
    yield "a disturbed timing run that was repeated", t(leg=lambda g: g.insert(20, dict(g[20], ok=False, external=True, why="power state P5"))), None, True
    yield "a disturbed timing run without a repeat", t(leg=lambda g: g[20].update(ok=False, external=True, why="power state P5")), "is complete and reproduces", True
    yield "list check of another list", j("list.json", lambda r: r.update(mode="shd_half")), "the checked list is the one that the parity runs used", True
    yield "no timing on any cluster", lambda m, d: m.pop("site_timing"), None, True
    yield "cluster timing against another stock", j("timing_euler.json", lambda r: r.update(stock_sif_sha256="f" * 64)), "stock is the released V76.1b container", True
    yield "cluster timing with a void run", j("timing_euler.json", lambda r: r["legs"][9].update(ok=False, why="exit code 1")), "timing on euler: no void run", True
    yield "cluster timing lacks a run", j("timing_euler.json", lambda r: r["legs"].pop(9)), "timing on euler ddao: mirrored order", True
    yield "cluster timing with a thinner list", j("timing_euler.json", lambda r: r["legs"][9]["summary"].update(rlist_outer=1.25)), "timing on euler ddao m2 used the settings", True
    yield "cluster ratio typed in by hand", j("timing_euler.json", lambda r: r["configs"]["ddao/m2"].update(ratio=2.6)), "timing on euler ddao/m2 is complete and reproduces", True
    yield "one repeat only", t(reps=1), "at least 3 repeats", True
    yield "short profile", t(meta_=dict(profile="dev")), "certification profile", True
    yield "power limit 220 W in one run", t(leg=lambda g: g[9]["gpu"].update(power_limit_w=[220.0])), "power limit", True
    yield "ratio edited in the receipt", t(edit=lambda r: r["configs"]["ddao/m1"].update(ratio=2.4)), "timing ddao/m1 is complete", True
    yield "timing of a docker image", t(meta_=dict(engine=dict(kind="image", sha256=sif))), "timing ran the .sif", True
    yield "order not mirrored", t(leg=lambda g: g.sort(key=lambda x: (x["system"], x["rep"], x["arm"]))), "mirrored order", True
    yield "no 4 fs stock", t(arms=("s2", "m1", "m2", "m3a", "m3b")), "both stock arms", True
    yield "other stock build", t(meta_=dict(stock=dict(libgromacs="0" * 64))), "pinned build", True
    yield "Xid on Euler", j("site_euler.json", lambda r: r.update(xid_events=1)), "site euler: no Xid", True
    yield "Xid not watched on Euler", j("site_euler.json", lambda r: r.update(xid_events=None, xid_watch="not supported here")), "site euler: no Xid", True
    yield "Xid not watched on the WSL2 host", j("site_rtx4080.json", lambda r: r.update(xid_events=None, xid_watch="not supported here")), None, True
    yield "a mode that ran without its audit", j("site_euler.json", lambda r: r["runs"][1].update(audited=False)), "site euler: all modes", True
    yield "a crash among simultaneous runs", j("site_euler.json", lambda r: r["runs"].append(dict(r["runs"][0], name="lane0", audited=False, rc=134))), "site euler: all modes", True
    yield "simultaneous runs without an audit", j("site_euler.json", lambda r: r["runs"].append({k: v for k, v in dict(r["runs"][0], name="lane0", audited=False).items() if k != "missed_pairs"})), None, True
    yield "two lanes on Euler", j("site_euler.json", lambda r: r.update(parallel_lanes=2)), "three lanes", True
    yield "Expanse ran on another architecture", j("site_expanse.json", lambda r: r.update(arch="sm_80")), "site expanse is sm_70", True
    yield "missed pair on the V100", j("site_expanse.json", lambda r: r["runs"][2].update(missed_pairs=2)), "site expanse: all modes", True
    yield "Mode 2 not run on Euler", j("site_euler.json", lambda r: r["runs"].pop(1)), "site euler: all modes", True
    yield "resume stops early", j("site_rtx4080.json", lambda r: r["resume"].update(final_step=90000)), "site rtx4080: SIGTERM", True
    yield "resume restarts from step 0", j("site_rtx4080.json", lambda r: r["resume"].update(checkpoint_step=0)), "site rtx4080: SIGTERM", True
    yield "water caveat missing", lambda m, d: m.update(caveats={}), "caveat mode3_water_dynamics", True
    yield "damaged receipt", lambda m, d: (d / "site_euler.json").write_text("{"), "not readable as JSON", True


def open_rows(top):
    """The ruling of 2026-12-23 on DDAO averages that stay INCONCLUSIVE after the one extension: (right, all)"""
    sif, right, n = "ab" * 32, 0, 0
    good = json.loads(json.dumps(P.D.G._jsonable(parity(sif))))
    angle = "DDAO m2 Angle: engine 68.11, stock 68.92, difference -0.81 ± 0.37, interval -1.55 to -0.07, limit ±1.5"

    def case(what, want, key="ddao/m2", ens="nvt", row="Angle", say=angle, also=None, **kw):
        nonlocal right, n
        p = copy.deepcopy(good)
        if row:
            x = p["configs"][key][ens]["rows"][row]
            x.update({**dict(status="INCONCLUSIVE", mean=68.11, ref=68.92, delta=-0.81, se=0.37, n=200001, limit=1.5), **kw})
            for k in [k for k, v in kw.items() if v is None]:
                del x[k]
        if also:
            p["configs"][key][also[0]]["rows"][also[1]]["status"] = "FAIL"
        g = Q.Gate(dict(provenance=dict(sif_sha256=sif), parity=put(top, "open.json", p), caveats=dict(open_rows=say)), top)
        g.parity()
        n += 1
        hit = (not g.bad, len(g.open_rows)) == (want, int(bool(want and row)))
        right += hit
        if not hit:
            print("WRONG open row:", what, g.bad[:2], g.open_rows)
    case("all rows pass", True, row=None)
    case("open after the extension, named with its numbers", True)
    case("not named", False, say="")
    case("named without the interval", False, say="DDAO m2 Angle: difference -0.81 ± 0.37")
    case("named with other numbers", False, say=angle.replace("-0.81", "-0.31"))
    case("run not extended", False, n=100001)
    case("a FAIL stays a FAIL", False, status="FAIL")
    case("open, and another row of the mode is a FAIL", False, also=("nvt", "Bond"))
    case("called open although clearly outside", False, mean=66.0)
    case("W7018", False, key="w7018/m2", row="Potential", mean=0.0, ref=80.0, se=20.0, limit=83.6004)
    case("constant pressure", False, ens="npt", row="density")
    case("constant energy", False, ens="nve", row="N1_drift")
    case("not an average", False, row="T3_drift")
    case("wrong reference run", False, ref_arm="s4")
    case("no error estimate", False, se=None)
    case("other limit in the receipt", False, limit=3.0)
    return right, n


def main():
    top, wrong, n = Path(tempfile.mkdtemp(prefix="aa_v2_gate_")), 0, 0
    try:
        (top / "base").mkdir()
        man = base(top / "base")
        for name, change, want, reseal in cases(man["provenance"]["sif_sha256"]):
            n += 1
            d = top / f"c{n}"
            shutil.copytree(top / "base", d)
            m = copy.deepcopy(man)
            change(m, d)
            if reseal:
                for r in refs(m):
                    r["sha256"] = Q.sha256(d / r["path"])
            g = Q.Gate(m, d)
            ok = g.run()
            hit = (ok and not g.bad) if want is None else (not ok and any(want in x for x in g.bad))
            wrong += not hit
            if not hit:
                print(f"WRONG {name}: {g.bad[:4]}")
            shutil.rmtree(d)
        # command line: exit codes, and the empty template must not pass
        (top / "base/m.json").write_text(json.dumps(man))
        (top / "base/t.json").write_text(json.dumps(Q.template()))
        bare = json.loads(json.dumps(man))  # as somebody would type it: paths only
        for r in refs(bare):
            r["sha256"] = ""
        bare["provenance"]["sif_sha256"] = ""
        for r in [*bare["g0"], *bare["lists"], *bare["split_step"]]:
            r["sif_sha256"] = ""
        (top / "base/bare.json").write_text(json.dumps(bare))
        out, sys.stdout = sys.stdout, open("/dev/null", "w")
        try:
            rcs = [Q.main([str(top / "base/m.json"), "--write", str(top / "r.json")]), Q.main([str(top / "base/t.json")]), Q.main([str(top / "none.json")])]
            rcs += [Q.main([str(top / "base/bare.json")]), Q.main([str(top / "base/bare.json"), "--fill", str(top / "base/full.json")]), Q.main([str(top / "base/full.json")])]
        finally:
            sys.stdout = out
        n += 1
        if rcs != [0, 1, 2, 1, 0, 0] or json.loads((top / "r.json").read_text())["verdict"] != "PASS":
            wrong += 1
            print("WRONG exit codes", rcs)
        r, k = open_rows(top)
        n, wrong = n + k, wrong + k - r
    finally:
        shutil.rmtree(top)
    print(f"{n - wrong} of {n} cases right")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
