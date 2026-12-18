#!/usr/bin/env python3
"""[OPUS] Standalone scorer for the pre-registered Option A check OA-1 (notes/opus_p2_rf_validation_spec.md §1.2a,
ruling S2B1-RULE-02, NEON 2026-12-18 12:15 CST; stock_SIMD confirmed by NEON 12:31). No threshold is new; every
number below is copied from §1.2a and the §3 T1 table.

OA-1 (N = 0, step-0 EDR frame; hard stop before §1.4), for each system (pinned A, tail A):
  * every T1-V scalar (Vir-XX ... Vir-ZZ, 9) and every T1-P scalar (Pres-XX ... Pres-ZZ, 9, and Pressure):
        |V71 - double| <= max(3.0 * max(|stock_SIMD - double|, |stock_noSIMD - double|), 0.05)
  * every T1-E scalar (LJ (SR), Coulomb (SR), Bond, Angle, Proper/Improper Dih., Potential, Kinetic En.,
    Total Energy, Conserved En.: those present in the EDR): the same rule, with floor 0.002
  * 6-component virial RMS over (XX, YY, ZZ, XY, XZ, YZ):
        RMS(V71 - double) <= 2.5 * max(RMS(stock_SIMD - double), RMS(stock_noSIMD - double))

Arms:
  * double      : stock main 05a553da8a built with -DGMX_DOUBLE=ON, CPU-only, -nsteps 0 (new OA-1 run).
  * stock_noSIMD: the same source with -DGMX_SIMD=None, CPU-only, -nsteps 0 (new OA-1 run).
  * stock_SIMD  : the ADA-08 CPU -reprod arm (FP32 AVX2_256), test-c-static summary cpu_reprod[sys]["0"]["run"].
  * V71         : the §1.2 Test C runs, test-c summary series[sys]["0"]["runs"]["native1"/"native2"].
The CPU-only flags are -nb cpu -bonded cpu -update cpu -reprod with GMX_DISABLE_DYNAMICPRUNING=1.
Both V71 replicates are scored. Fixed before any data: the OA-1 verdict is PASS only if every criterion holds for
BOTH replicates on BOTH systems. Each replicate's verdict is also reported. §1.2 T1 used native1 only, so this is
stricter, not looser. All values come from the step-0 frame: a record's "initial" (asserted equal to "final" at
N = 0), or the t = 0 row of a gmx energy XVG.

Usage (stdlib + numpy; writes only --out, and refuses to overwrite it):
  python3 src/opus_p2_optiona_score.py oa1 \
      --testc results/astra_s2/v71-03/test-c/summary.json \
      --static results/astra_s2/v71-03/test-c-static/summary.json \
      --double-pinned <dir>/_energy_all.xvg  --double-tail <dir>/_energy_all.xvg \
      --nosimd-pinned <dir>/_energy_all.xvg  --nosimd-tail <dir>/_energy_all.xvg \
      --out <score.json>
  python3 src/opus_p2_optiona_score.py selftest
An OA arm input is either a gmx energy XVG with all terms (the t = 0 row is used), or a JSON that is a flat
{term: value} dict or a run record with "initial"/"final". Exit code: 0 PASS, 1 FAIL, 2 error.
OA-2 and OA-3 are not implemented here; they need x_rms from checkpoints.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path

VERSION = 1
ROOT = Path(__file__).resolve().parent.parent
EXPECT = {  # inputs locked by S2B1-RULE-02 (spec §1.2a)
    "testc": "e98bf023d07f46eba77434837348eda6ad4f29982b6d6dd6870ca346c7fb5bd2",
    "static": "63d2248924c3d5e7e7cf23c4584b4808c30d525dee9bae7cb8c75ae67d8da74a",
}
SYSTEMS = ("pinned", "tail")
COMPS9 = [p + q for p in "XYZ" for q in "XYZ"]
SYM6 = ("XX", "YY", "ZZ", "XY", "XZ", "YZ")
T1V = [f"Vir-{c}" for c in COMPS9]
T1P = [f"Pres-{c}" for c in COMPS9] + ["Pressure"]
T1E_ALL = ["LJ (SR)", "Coulomb (SR)", "Bond", "Angle", "Proper Dih.", "Improper Dih.", "Potential", "Kinetic En.",
           "Total Energy", "Conserved En."]
K_SCALAR = 3.0          # §1.2a OA-1
FLOOR_VP = 0.05         # Vir (kJ/mol) and Pres (bar) scalars
FLOOR_E = 0.002         # T1-E scalars (kJ/mol)
K_RMS6 = 2.5            # 6-component virial RMS


def die(msg: str):
    print("ERROR: " + msg, file=sys.stderr)
    sys.exit(2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p: Path) -> str:
    """Repo-relative path when inside the repo, else its last 3 components (receipts stay path-clean)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return "/".join(p.parts[-3:])


# ------------------------------------------------------------------------------------------------ inputs
def read_xvg(path: Path) -> dict:
    """Step-0 frame (time 0) of a gmx energy XVG: {legend: value}."""
    legends, rows = {}, []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("@"):
            parts = s.split(None, 3)
            if len(parts) == 4 and parts[1].startswith("s") and parts[1][1:].isdigit() and parts[2] == "legend":
                legends[int(parts[1][1:])] = parts[3].strip().strip('"')
            continue
        rows.append([float(t) for t in s.split()])
    if not rows or not legends:
        die(f"{rel(path)}: no data rows or legends")
    zero = [r for r in rows if abs(r[0]) < 1e-9]
    if len(zero) != 1:
        die(f"{rel(path)}: expected exactly one t = 0 row, found {len(zero)}")
    r = zero[0]
    if len(r) != len(legends) + 1 or sorted(legends) != list(range(len(legends))):
        die(f"{rel(path)}: {len(r) - 1} columns vs {len(legends)} legends")
    return {legends[i]: r[i + 1] for i in range(len(legends))}


def read_term_json(path: Path) -> dict:
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "initial" in d:
        if "final" in d and d["final"] != d["initial"]:
            die(f"{rel(path)}: record initial != final (not an N = 0 run)")
        d = d["initial"]
    if not isinstance(d, dict) or not all(isinstance(v, (int, float)) for v in d.values()):
        die(f"{rel(path)}: not a flat {{term: value}} dict")
    return {k: float(v) for k, v in d.items()}


def read_terms(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        die(f"missing input {rel(path)}")
    return read_xvg(path) if path.suffix == ".xvg" else read_term_json(path)


def step0(record: dict, what: str) -> dict:
    if record["initial"] != record["final"]:
        die(f"{what}: initial != final (not an N = 0 record)")
    return {k: float(v) for k, v in record["initial"].items()}


def locked_arms(testc: Path, static: Path, check_hash: bool = True) -> dict:
    """{sys: {"V71_native1", "V71_native2", "stock_SIMD"}} step-0 EDR dicts from the two locked summaries."""
    if check_hash:
        for key, p in (("testc", testc), ("static", static)):
            h = sha256(p)
            if h != EXPECT[key]:
                die(f"{rel(p)} sha256 {h[:12]} is not the locked {EXPECT[key][:12]}")
    sc, ss = json.loads(Path(testc).read_text()), json.loads(Path(static).read_text())
    out = {}
    for s in SYSTEMS:
        runs = sc["series"][s]["0"]["runs"]
        out[s] = {"V71_native1": step0(runs["native1"], f"test-c {s} native1"),
                  "V71_native2": step0(runs["native2"], f"test-c {s} native2"),
                  "stock_SIMD": step0(ss["cpu_reprod"][s]["0"]["run"], f"test-c-static {s} cpu_reprod")}
    return out


# ------------------------------------------------------------------------------------------------ OA-1
def oa1_system(v71: dict, dbl: dict, simd: dict, nosimd: dict) -> dict:
    """OA-1 for one system and one V71 replicate. Returns every number and the verdict."""
    t1e = [t for t in T1E_ALL if t in dbl]
    need = T1V + T1P + t1e
    for name, arm in (("V71", v71), ("double", dbl), ("stock_SIMD", simd), ("stock_noSIMD", nosimd)):
        miss = [t for t in need if t not in arm]
        if miss:
            die(f"arm {name} lacks EDR terms {miss}")
        if any(not math.isfinite(arm[t]) for t in need):
            die(f"arm {name} has a non-finite EDR term")
    if len(t1e) < 9:
        die(f"only {len(t1e)} T1-E terms present: {t1e}")
    scal, failed = {}, []
    for group, terms, floor in (("T1-V", T1V, FLOOR_VP), ("T1-P", T1P, FLOOR_VP), ("T1-E", t1e, FLOOR_E)):
        for t in terms:
            d_v71 = v71[t] - dbl[t]
            d_simd = simd[t] - dbl[t]
            d_nosimd = nosimd[t] - dbl[t]
            lim = max(K_SCALAR * max(abs(d_simd), abs(d_nosimd)), floor)
            ok = abs(d_v71) <= lim
            scal[t] = {"group": group, "V71_minus_double": d_v71, "stock_SIMD_minus_double": d_simd,
                       "stock_noSIMD_minus_double": d_nosimd, "limit": lim, "ratio": abs(d_v71) / lim, "ok": ok}
            if not ok:
                failed.append(t)

    def rms6(arm):
        return math.sqrt(sum((arm[f"Vir-{c}"] - dbl[f"Vir-{c}"]) ** 2 for c in SYM6) / 6.0)
    r_v71, r_simd, r_nosimd = rms6(v71), rms6(simd), rms6(nosimd)
    r_lim = K_RMS6 * max(r_simd, r_nosimd)
    r_ok = r_v71 <= r_lim
    if not r_ok:
        failed.append("Vir RMS6")
    return {"scalars": scal, "rms6": {"V71": r_v71, "stock_SIMD": r_simd, "stock_noSIMD": r_nosimd, "limit": r_lim,
                                      "ratio": r_v71 / r_lim if r_lim > 0 else math.inf, "ok": r_ok},
            "t1e_terms": t1e, "n_scalars": len(scal), "failed": failed, "verdict": "PASS" if not failed else "FAIL"}


def oa1(arms: dict) -> dict:
    """arms[sys] = {"V71_native1", "V71_native2", "stock_SIMD", "double", "stock_noSIMD"}."""
    res = {}
    for s in SYSTEMS:
        a = arms[s]
        res[s] = {rep: oa1_system(a[f"V71_{rep}"], a["double"], a["stock_SIMD"], a["stock_noSIMD"])
                  for rep in ("native1", "native2")}
    per_rep = {rep: "PASS" if all(res[s][rep]["verdict"] == "PASS" for s in SYSTEMS) else "FAIL"
               for rep in ("native1", "native2")}
    verdict = "PASS" if all(v == "PASS" for v in per_rep.values()) else "FAIL"
    worst = {s: {rep: max(max(v["ratio"] for v in res[s][rep]["scalars"].values()), res[s][rep]["rms6"]["ratio"])
                 for rep in ("native1", "native2")} for s in SYSTEMS}
    return {"verdict": verdict, "verdict_by_V71_replicate": per_rep, "worst_ratio": worst, "systems": res}


def cmd_oa1(a) -> int:
    out = Path(a.out)
    if out.exists():
        die(f"refusing to overwrite {rel(out)}")
    arms = locked_arms(Path(a.testc), Path(a.static))
    inputs = {}
    for s in SYSTEMS:
        for arm, p in (("double", getattr(a, f"double_{s}")), ("stock_noSIMD", getattr(a, f"nosimd_{s}"))):
            arms[s][arm] = read_terms(Path(p))
            inputs[f"{arm}/{s}"] = {"file": rel(Path(p)), "sha256": sha256(Path(p))}
    r = oa1(arms)
    report = {"tool": "opus_p2_optiona_score", "version": VERSION, "check": "OA-1", "spec": "§1.2a (S2B1-RULE-02)",
              "scorer_sha256": sha256(Path(__file__)),
              "locked_inputs": {"testc_summary": EXPECT["testc"], "static_summary": EXPECT["static"]},
              "oa_inputs": inputs,
              "rule": {"k_scalar": K_SCALAR, "floor_vir_pres": FLOOR_VP, "floor_energy": FLOOR_E, "k_rms6": K_RMS6,
                       "rms6_components": list(SYM6), "verdict": "AND over V71 native1/native2 and both systems"},
              **r}
    text = json.dumps(report, indent=1) + "\n"
    if "/home/" in text or "/tmp/" in text:
        die("report would contain an absolute path")
    out.write_text(text)
    print(f"OA-1 {r['verdict']}  (native1 {r['verdict_by_V71_replicate']['native1']}, "
          f"native2 {r['verdict_by_V71_replicate']['native2']})")
    for s in SYSTEMS:
        for rep in ("native1", "native2"):
            x = r["systems"][s][rep]
            print(f"  {s:6s} {rep}: {x['verdict']}  worst ratio {r['worst_ratio'][s][rep]:.3f}  "
                  f"RMS6 V71 {x['rms6']['V71']:.4f} vs limit {x['rms6']['limit']:.4f}  failed {x['failed']}")
    print(f"wrote {rel(out)} sha256 {sha256(out)}")
    return 0 if r["verdict"] == "PASS" else 1


# ------------------------------------------------------------------------------------------------ self-test
def synth(seed: int = 7) -> dict:
    """Synthetic step-0 EDR dicts: double plus independent perturbations for the other arms (all ok)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    base = {t: float(v) for t, v in zip(T1V + T1P + T1E_ALL, rng.normal(0.0, 1000.0, len(T1V + T1P + T1E_ALL)))}
    base["Coulomb (SR)"] = 0.0
    del base["Proper Dih."]                                   # System A has none
    arms = {}
    for s in SYSTEMS:
        dbl = dict(base)
        simd = {t: v + float(rng.normal(0, 0.05)) for t, v in dbl.items()}
        nosimd = {t: v + float(rng.normal(0, 0.05)) for t, v in dbl.items()}
        for d in (simd, nosimd):
            d["Coulomb (SR)"] = 0.0
        v1 = {t: dbl[t] + 0.5 * (simd[t] - dbl[t]) for t in dbl}
        v2 = {t: dbl[t] + 0.5 * (nosimd[t] - dbl[t]) for t in dbl}
        arms[s] = {"double": dbl, "stock_SIMD": simd, "stock_noSIMD": nosimd, "V71_native1": v1, "V71_native2": v2}
    return arms


def selftest() -> int:
    import copy
    results = []

    def case(name, arms, want, want_failed=None, sysn="pinned", rep="native1"):
        r = oa1(arms)
        got_failed = r["systems"][sysn][rep]["failed"]
        ok = r["verdict"] == want and (want_failed is None or got_failed == want_failed)
        results.append((name, ok, r["verdict"], got_failed))

    base = synth()
    case("clean synthetic arms", base, "PASS")
    a = copy.deepcopy(base)  # one Vir scalar just above 3x the larger stock deviation (and above the floor)
    d = a["pinned"]
    lim = max(3.0 * max(abs(d["stock_SIMD"]["Vir-ZZ"] - d["double"]["Vir-ZZ"]),
                        abs(d["stock_noSIMD"]["Vir-ZZ"] - d["double"]["Vir-ZZ"])), 0.05)
    d["V71_native1"]["Vir-ZZ"] = d["double"]["Vir-ZZ"] + 1.001 * lim
    case("Vir-ZZ at 1.001 x limit -> FAIL", a, "FAIL", ["Vir-ZZ"])
    d["V71_native1"]["Vir-ZZ"] = d["double"]["Vir-ZZ"] - 0.999 * lim
    case("Vir-ZZ at -0.999 x limit -> PASS", a, "PASS")
    a = copy.deepcopy(base)  # floor 0.05 on Pres when the stock arms (and V71 native1) agree with double exactly
    for arm in ("stock_SIMD", "stock_noSIMD", "V71_native1"):
        a["tail"][arm]["Pres-XY"] = a["tail"]["double"]["Pres-XY"]
    a["tail"]["V71_native2"]["Pres-XY"] = a["tail"]["double"]["Pres-XY"] + 0.049
    case("Pres-XY 0.049 on a 0.05 floor -> PASS", a, "PASS")
    a["tail"]["V71_native2"]["Pres-XY"] = a["tail"]["double"]["Pres-XY"] + 0.051
    case("Pres-XY 0.051 on a 0.05 floor (native2 only) -> FAIL", a, "FAIL", ["Pres-XY"], "tail", "native2")
    a = copy.deepcopy(base)  # Pressure belongs to T1-P
    for arm in ("stock_SIMD", "stock_noSIMD", "V71_native2"):
        a["pinned"][arm]["Pressure"] = a["pinned"]["double"]["Pressure"]
    a["pinned"]["V71_native1"]["Pressure"] = a["pinned"]["double"]["Pressure"] + 0.06
    case("Pressure is a T1-P scalar -> FAIL", a, "FAIL", ["Pressure"])
    a = copy.deepcopy(base)  # T1-E floor 0.002 (both stock arms and V71 native2 exactly on double)
    for arm in ("stock_SIMD", "stock_noSIMD", "V71_native2"):
        a["pinned"][arm]["Bond"] = a["pinned"]["double"]["Bond"]
    a["pinned"]["V71_native1"]["Bond"] = a["pinned"]["double"]["Bond"] + 0.0019
    case("Bond 0.0019 on a 0.002 floor -> PASS", a, "PASS")
    a["pinned"]["V71_native1"]["Bond"] = a["pinned"]["double"]["Bond"] + 0.0021
    case("Bond 0.0021 on a 0.002 floor -> FAIL", a, "FAIL", ["Bond"])
    a = copy.deepcopy(base)  # RMS6 alone: stock 0.1 on all 6, V71 0.26 (scalars <= 0.3 pass, RMS 0.26 > 0.25)
    for s in SYSTEMS:
        for c in COMPS9:
            t = f"Vir-{c}"
            dv = a[s]["double"][t]
            a[s]["stock_SIMD"][t] = dv + 0.1
            a[s]["stock_noSIMD"][t] = dv - 0.05
            a[s]["V71_native1"][t] = dv + 0.24
            a[s]["V71_native2"][t] = dv - 0.24
    case("RMS6 2.4x -> PASS", a, "PASS")
    for s in SYSTEMS:
        for c in COMPS9:
            a[s]["V71_native1"][f"Vir-{c}"] = a[s]["double"][f"Vir-{c}"] + 0.26
    case("RMS6 2.6x with every scalar inside 3x -> FAIL on RMS only", a, "FAIL", ["Vir RMS6"])
    # XVG reader: legends, the t = 0 row, and a JSON record
    with tempfile.TemporaryDirectory() as td:
        terms = list(base["pinned"]["double"])
        x = Path(td) / "_energy_all.xvg"
        lines = ['@    title "GROMACS Energies"'] + [f'@ s{i} legend "{t}"' for i, t in enumerate(terms)]
        lines.append("    0.000000  " + "  ".join(f"{base['pinned']['double'][t]:.12f}" for t in terms))
        x.write_text("\n".join(lines) + "\n")
        got = read_terms(x)
        ok = all(abs(got[t] - base["pinned"]["double"][t]) < 1e-9 * max(1.0, abs(got[t])) for t in terms)
        results.append(("XVG reader (t = 0 row, legends)", ok, "", []))
        j = Path(td) / "rec.json"
        j.write_text(json.dumps({"initial": base["pinned"]["double"], "final": base["pinned"]["double"]}))
        results.append(("JSON record reader", read_terms(j) == base["pinned"]["double"], "", []))
    n_ok = sum(1 for r in results if r[1])
    for name, ok, verdict, failed in results:
        print(f"{'ok  ' if ok else 'FAIL'} {name}  {verdict} {failed if failed else ''}")
    print(f"SELFTEST {'PASS' if n_ok == len(results) else 'FAIL'}: {n_ok}/{len(results)}")
    return 0 if n_ok == len(results) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("oa1")
    o.add_argument("--testc", default=str(ROOT / "results/astra_s2/v71-03/test-c/summary.json"))
    o.add_argument("--static", default=str(ROOT / "results/astra_s2/v71-03/test-c-static/summary.json"))
    for s in SYSTEMS:
        o.add_argument(f"--double-{s}", required=True)
        o.add_argument(f"--nosimd-{s}", required=True)
    o.add_argument("--out", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    return cmd_oa1(a) if a.cmd == "oa1" else selftest()


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
