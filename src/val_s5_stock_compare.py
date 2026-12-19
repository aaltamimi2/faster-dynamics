#!/usr/bin/env python3
"""LYRA VAL-S5-STOCK-COMPARE-01: read-only audit of the 20 stock GROMACS v2026.4 baselines and the paired
[2 ns, T_end] stock-vs-patched comparison (v713_p10 and v714_p10 are always kept separate).

Inputs, all read-only:
  * the 16 frozen Track 2 files, the VAL-S5b code pins, and VERA's stock harness and test (pins);
  * on R: sp2_bench20_stock20264_20261219/ (20 stock runs; PI exception of 2026-12-19 09:39 CST);
  * sp2_bench20_v713_20261218/ (4 v713_p10 passes) and sp2_bench20_v714_20261219/ (16 v714_p10 passes). Both
    must equal the VAL-S5-AUDIT-FINAL baseline.
Output: a NEW --out directory only (an existing one is refused, exit 2). No GPU, no network, no other writes.

Pre-registered in this docstring before the full data set was read. Only SURF1492's and SURF1204's stock
records and SURF1492's frame 0 had been seen.
* Means are gmx-energy-exact window averages: the first in-window frame's instantaneous value, plus the EDR sum of
  every later in-window frame (one sample per nstcalcenergy step), divided by 1 + sum(nsum). This is the
  definition VERA's pre-registered stock gate uses. Frame-grid means are recorded alongside.
* Matched window [2000 ps, T_end]: T_end is the stock run's final endpoint. Stock and patched frame times and
  steps must be identical on that grid.
* Gate recompute (GO section 4 tolerances, verbatim): every criterion of every stored evaluation is recomputed
  twice, from exact averages and from averages rounded to 6 significant digits as gmx energy prints them.
  - BLOCK: a pass/fail flip against VERA, unless the exact value lies within 1e-3 relative of the tolerance
    (rounding band: NIT).
  - BLOCK: a 6-digit value that differs from VERA's by more than 1e-9 relative.
* Descriptive only, never gated: deltas, relative %, block SE and z (from 0.5 ns interval means), the patched
  mirror of the same windows, t=0 energies across engines, and cross-host ns/day ratios.
* BLOCK conditions:
  - integrity: SUMS/readback/size disagreement, a symlink, an unlisted or missing file, a missing run, a
    receipt or file digest mismatch;
  - provenance: TPR digest != the patched TPR, stock build or version mismatch, any GMX5X string in a stock
    log or console;
  - numerics: fatal/LINCS/non-finite, an EDR grid that does not match T_end;
  - frozen: any change to the 16 frozen files, V71.3 or V71.4 against the final baseline;
  - privacy: a hit in LYRA's outputs, or a raw IP/UUID/PCI/home path in a non-code stock text file.
* NIT conditions: container hostname lines in raw logs (N-1 ruling), pattern hits inside code copies (.py),
  a t=0 box that is not bitwise equal across engines, a flag-check lock that is not the fastest valid variant.

Changes after the scratch dry run (disclosed; no tolerance or severity was changed):
* Bug fix: frozen-harness V71.3 receipts have no engine_label field. The label is now derived exactly as
  VAL-S5-AUDIT-FINAL derives it (frozen harness digest and GMX5X_PRUNE=10).
* Findings from the pre-registered 1e-9 value rule are aggregated per cause (R-1, R-2). They remain BLOCK, and
  every row is kept in gate_recompute.tsv.
* Added diagnostic, the evaluation-time reconstruction. The dry run showed that mdrun -cpi -append rewrites the
  checkpoint-step energy frame after an intermediate evaluation. Each evaluation is therefore also recomputed on
  the EDR as it stood then: VERA's archived evaluation-time xvg for that frame, with its sum rebuilt from the final
  EDR. New rule, registered before this diagnostic ran: a snapshot that differs outside the checkpoint-step frame
  is BLOCK.
* Summaries report Pressure and Coulomb (SR) as absolute deltas only (relative % is not meaningful there).
  Per-row relative % is kept in the TSV.
"""
import argparse
import json
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import val_s5_final_audit as A  # noqa: E402  LYRA's pinned VAL-S5 audit tool: parsers, pins, privacy scan

TOOL = "lyra_val_s5_stock_compare"
DISPATCH = "VAL-S5-STOCK-COMPARE-01"
ROOT = A.ROOT
STOCK = A.RLAB / "sp2_bench20_stock20264_20261219"
A_SHA = "3165beb3f35167dad1a8f239f1509e98dd7beb8c0ce81538c251032688bb55af"
PINNED_NOTES = {
    "inbox/lyra/20261219_1115_from_neon_val_s5_stock_compare_audit.md":
        "643112550bee0de4bc55c9d86bad73d89dcd411b97dc10ec35c7cfa2f67b86f3",
    "inbox/vera/20261219_0943_from_neon_val_s5_stock_base_go.md":
        "2328aee396115bc8d36936e50027071a7028aa9554824ff540dd7c7f604e6a9c",
    "results/val_rf_audit/val_s5_audit_final_20261219/summary.json":
        "2f2330bb87ea05622b03e0c2f38a46df8771425b1e3f66c39a1082352b616099"}
FINAL_BASE = "results/val_rf_audit/val_s5_audit_final_20261219/summary.json"
GO_SHA = PINNED_NOTES["inbox/vera/20261219_0943_from_neon_val_s5_stock_base_go.md"]
PLAN_SHA = "4b0f4c9c4394bbef3e6bdb21e753e6cfef48cefadcd3114dd4e9bbbdc9d45f2f"
VERA_CODE = {"val_s5_stock_base.py": "b0ad9e0d4826f343310a558d3743a4012568cb5f9bac3fd725ad55946b05ebd5",
             "val_s5_stock_base_test.py": "8f5bf2f988467b89ab97095ef1b45b51daca68da09e4a68a79150a4570fcd113",
             "val_sp2_bench20_v714.py": A.S5B_CODE["src/val_sp2_bench20_v714.py"]}
V713_RUNS = list(A.V713_DONE)
V714_RUNS = [r for r, _, _ in A.NEON_ORDER]

# ---- GO section 4 gate, verbatim (2328aee3...): halves, tolerances, extension
DT_PS = 0.02
T_START = 2000.0
T_ENDS = (10000.0, 15000.0, 20000.0)
REL_TERMS = ("Box-X", "Box-Y", "Box-Z", "Bond", "G96Angle|Angle", "Kinetic En.")
U_TERMS = ("Potential", "LJ (SR)")
TOL = {"nan_inf": 0, "lincs_warnings": 0, "fatal_errors": 0, "min_wall_s": 40.0, "T_abs": 1.0, "T_half": 0.5,
       "P_abs": 15.0, "P_half": 15.0}
TOL.update({f"rel_half:{t}": 0.0025 for t in REL_TERMS})
for _u in U_TERMS:
    TOL[f"slope:{_u}"] = 0.0015
    TOL[f"rel_half:{_u}"] = 0.003
CRIT = (["nan_inf", "lincs_warnings", "fatal_errors", "min_wall_s", "T_abs", "T_half", "P_abs", "P_half"]
        + [f"rel_half:{t}" for t in REL_TERMS] + [x for u in U_TERMS for x in (f"slope:{u}", f"rel_half:{u}")])
SLOPE_WIN_PS = 4000.0
ROUND_BAND = 1e-3
COMPARE = ("Temperature", "Pressure", "Box-X", "Box-Y", "Box-Z", "Volume", "Density", "Bond", "G96Angle|Angle",
           "LJ (SR)", "Coulomb (SR)", "Potential", "Kinetic En.", "Total Energy")
ABS_ONLY = ("Pressure", "Coulomb (SR)")
LOCKED_FLAGS = ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu", "-ntmpi", "1", "-ntomp", "8"]
PERF_RE = re.compile(r"(?m)^\s*Performance:\s+(-?[\d.]+)\s+(-?[\d.]+)")
VASTID_RE = re.compile(r"(?<![\w.])6\d{7}(?![\w.])")
CODE_SUFFIX = ".py"
TEXT_SUFFIXES = (".json", ".log", ".txt", ".tsv", ".xvg", ".py", ".md")

add, need, sha_file, sha_bytes = A.add, A.need, A.sha_file, A.sha_bytes


def f6(x):
    """The value gmx energy prints (%g, 6 significant digits)."""
    return float(f"{x:.6g}")


def fl(x, nd=None):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if nd is not None else x


# ============================================================================================== EDR with sums
def edr_full(b):
    """GROMACS EDR (enx file_version 5, single precision): names, units and per frame t, step, nsum, nsteps,
    instantaneous values and the exact sums since the previous frame. Must end exactly at EOF."""
    o = 0

    def i32():
        nonlocal o
        v = struct.unpack_from(">i", b, o)[0]
        o += 4
        return v

    def xstr():
        nonlocal o
        n = struct.unpack_from(">I", b, o)[0]
        o += 4
        s = b[o:o + n].decode("ascii", "replace")
        o += n + (-n) % 4
        return s

    if i32() != -55555:
        raise A.Trunc("edr names magic")
    ver = i32()
    nre = i32()
    names, units = [], []
    for _ in range(nre):
        names.append(xstr())
        units.append(xstr() if ver >= 2 else "kJ/mol")
    T, S, NS, NST, E, ES = [], [], [], [], [], []
    nonfinite = 0
    sizes = {0: 4, 1: 4, 2: 8, 3: 8}
    while o < len(b):
        first = struct.unpack_from(">f", b, o)[0]
        o += 4
        if first > -1e10:
            raise A.Trunc("edr old-format frame")
        if i32() != -7777777:
            raise A.Trunc("edr frame magic")
        fv = i32()
        t = struct.unpack_from(">d", b, o)[0]
        step = struct.unpack_from(">q", b, o + 8)[0]
        o += 16
        nsum = i32()
        nsteps = -1
        if fv >= 3:
            nsteps = struct.unpack_from(">q", b, o)[0]
            o += 8
        if fv >= 5:
            o += 8
        fnre = i32()
        i32()
        nblock = i32()
        blocks = []
        for _ in range(nblock):
            i32()
            nsub = i32()
            blocks.append([(i32(), i32()) for _ in range(nsub)])
        i32()
        i32()
        i32()
        if fnre != nre:
            raise A.Trunc("edr frame nre differs from header")
        k = 3 if nsum > 0 else 1
        a = np.frombuffer(b, dtype=">f4", count=nre * k, offset=o).reshape(nre, k).astype(np.float64)
        o += 4 * nre * k
        nonfinite += int((~np.isfinite(a)).sum())
        E.append(a[:, 0])
        ES.append(a[:, 2] if k == 3 else np.full(nre, np.nan))
        for subs in blocks:
            for nr, typ in subs:
                if typ not in sizes:
                    raise A.Trunc(f"edr block type {typ}")
                o += nr * sizes[typ]
        if o > len(b):
            raise A.Trunc("edr frame truncated")
        T.append(t)
        S.append(step)
        NS.append(nsum)
        NST.append(nsteps)
    return {"version": ver, "names": names, "units": units, "t": np.array(T), "step": np.array(S, dtype=np.int64),
            "nsum": np.array(NS, dtype=np.int64), "nsteps": np.array(NST, dtype=np.int64),
            "e": np.stack(E) if E else np.zeros((0, nre)), "esum": np.stack(ES) if ES else np.zeros((0, nre)),
            "nonfinite": nonfinite}


def col(ed, term):
    names = ed["names"]
    if term == "G96Angle|Angle":
        term = "G96Angle" if "G96Angle" in names else "Angle"
    return names.index(term)


def window(ed, t0, t1):
    t = ed["t"]
    return np.nonzero((t >= t0 - 1e-6) & (t <= t1 + 1e-6))[0]


def sums_ok(ed, idx):
    if len(idx) < 2 or np.any(np.diff(idx) != 1):
        return False
    r = idx[1:]
    return bool(np.all(ed["nsum"][r] > 0) and np.all(ed["step"][r] - ed["step"][r - 1] == ed["nsteps"][r]))


def exact_mean(ed, idx, j):
    """gmx energy 'Average' with exact sums over the window."""
    r = idx[1:]
    pts = 1 + int(ed["nsum"][r].sum())
    return (float(ed["e"][idx[0], j]) + float(ed["esum"][r, j].sum())) / pts, pts


def block_se(ed, idx, j):
    r = idx[1:]
    bm = ed["esum"][r, j] / ed["nsum"][r]
    return float(bm.std(ddof=1) / np.sqrt(len(bm))) if len(bm) > 1 else None


def rel_slope(ed, te, j):
    idx = window(ed, te - SLOPE_WIN_PS, te)
    x = ed["t"][idx] / 1000.0
    y = ed["e"][idx, j]
    return abs(float(np.polyfit(x, y, 1)[0])) / abs(float(y.mean())), len(idx)


def gate_values(ed, te, hyg, rounded):
    mid = (T_START + te) / 2.0
    h1, h2 = window(ed, T_START, mid), window(ed, mid, te)

    def m(term, idx):
        v = exact_mean(ed, idx, col(ed, term))[0]
        return f6(v) if rounded else v

    v = dict(hyg)
    t1, t2 = m("Temperature", h1), m("Temperature", h2)
    v["T_abs"], v["T_half"] = abs(t2 - 300.0), abs(t2 - t1)
    p1, p2 = m("Pressure", h1), m("Pressure", h2)
    v["P_abs"], v["P_half"] = abs(p2 - 1.0), abs(p2 - p1)
    for term in REL_TERMS + U_TERMS:
        a, b2 = m(term, h1), m(term, h2)
        v[f"rel_half:{term}"] = abs(b2 - a) / abs(b2)
    for u in U_TERMS:
        v[f"slope:{u}"] = rel_slope(ed, te, col(ed, u))[0]
    ok = {c: (v[c] >= TOL[c]) if c == "min_wall_s" else (v[c] <= TOL[c]) for c in CRIT}
    stats = {"h1": [float(T_START), mid, exact_mean(ed, h1, 0)[1], int(ed["step"][h1[-1]] - ed["step"][h1[0]] + 1)],
             "h2": [mid, float(te), exact_mean(ed, h2, 0)[1], int(ed["step"][h2[-1]] - ed["step"][h2[0]] + 1)],
             "sums_ok": sums_ok(ed, h1) and sums_ok(ed, h2)}
    return v, ok, stats


# ============================================================================================== reading R:
def ingest(root, rels, workers, keep):
    """Each file read once: sha256 and size; bytes kept when keep(rel); XTC/GRO parsed in the worker."""
    def one(rel):
        b = (root / rel).read_bytes()
        rec = {"sha": sha_bytes(b), "size": len(b)}
        if rel.endswith(".xtc") and keep(rel):
            try:
                rec["xtc"] = A.xtc_walk(b)
            except (A.Trunc, struct.error) as e:
                rec["xtc_error"] = str(e)
        elif rel.endswith(".gro") and keep(rel):
            rec["gro"] = A.parse_gro(b)
        elif keep(rel):
            rec["bytes"] = b
        return rel, rec
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(one, rels))


def snapshot(root):
    disk, links = A.tree(root)
    sums_text, sums_sha, _, part1 = A.read_snapshot(root / "SHA256SUMS.txt")
    rb_text, rb_sha, _, part2 = A.read_snapshot(root / "readback.tsv")
    sums, dup = A.parse_sums(sums_text)
    rb, rdup, bad = A.parse_readback(rb_text)
    return {"disk": disk, "links": links, "sums": sums, "rb": rb, "sums_sha": sums_sha, "rb_sha": rb_sha,
            "dup": dup + rdup, "bad_rb": bad, "partial": part1 or part2}


def keep_patched(rel):
    return rel.startswith("runs/") and rel.endswith(("/rep_prod.edr", "/rep_prod.log", "/receipt.json"))


def verify_v713(base, workers):
    a = "v713_untouched"
    sn = snapshot(A.V713)
    rels = sorted(sn["sums"])
    got = ingest(A.V713, rels, workers, keep_patched)
    listed = A.check_listed(a, rels, sn["sums"], sn["rb"], got, sn["disk"])
    tdig = A.tree_digest(sn["disk"])
    wtar = [k for k in sn["disk"] if k.startswith(A.WITNESS["dir"] + "/") and k.endswith(".tar.zst")]
    wsha = [sha_file(A.V713 / k) for k in wtar]
    newest = max(v[1] for v in sn["disk"].values())
    res = {"listed": listed, "sums_sha256": sn["sums_sha"], "readback_sha256": sn["rb_sha"], "tree_digest": tdig,
           "files_on_disk": len(sn["disk"]), "symlinks": len(sn["links"]), "sums_lines": len(sn["sums"]),
           "witness_tar_ok": wsha == [A.WITNESS["tar"]], "newest_mtime_utc": A.utc(newest),
           "equal_to_final_baseline": {"sums": sn["sums_sha"] == base["sums_sha256"],
                                       "readback": sn["rb_sha"] == base["readback_sha256"],
                                       "tree": tdig == base["tree_digest"],
                                       "files": len(sn["disk"]) == base["files_on_disk"]}}
    need(len(rels) == 106 and not sn["links"] and not sn["dup"] and not sn["partial"], "BLOCK", a,
         f"V71.3 root: {len(rels)} SUMS lines, {len(sn['links'])} symlinks, dup {sn['dup'][:3]}")
    need(all(res["equal_to_final_baseline"].values()) and res["witness_tar_ok"], "BLOCK", a,
         f"V71.3 root differs from the VAL-S5-AUDIT-FINAL baseline: {res['equal_to_final_baseline']}")
    need(datetime.fromtimestamp(newest, timezone.utc) <= A.V713_HOLD_UTC, "BLOCK", a, "V71.3 file newer than hold")
    return res, got, sn


def verify_v714(base, workers):
    a = "v714_untouched"
    sn = snapshot(A.V714)
    rels = sorted(sn["sums"])
    got = ingest(A.V714, rels, workers, keep_patched)
    listed = A.check_listed(a, rels, sn["sums"], sn["rb"], got, sn["disk"])
    unlisted = sorted(set(sn["disk"]) - set(rels))
    digests = {k: got[k]["sha"] for k in rels}
    bl = base["listed_digests"]
    res = {"listed": listed, "sums_sha256": sn["sums_sha"], "readback_sha256": sn["rb_sha"],
           "tree_digest": A.tree_digest(sn["disk"]), "files_on_disk": len(sn["disk"]), "symlinks": len(sn["links"]),
           "sums_lines": len(rels), "unlisted": unlisted,
           "equal_to_final_baseline": {"sums": sn["sums_sha"] == base["snapshot"]["sums_sha256"],
                                       "readback": sn["rb_sha"] == base["snapshot"]["readback_sha256"],
                                       "listed_digests_185": digests == bl and len(bl) == 185}}
    need(len(rels) == 185 and not sn["links"] and not sn["dup"] and not sn["partial"]
         and unlisted == ["SHA256SUMS.txt", "readback.tsv"], "BLOCK", a,
         f"V71.4 root: {len(rels)} SUMS lines, {len(sn['links'])} symlinks, unlisted {unlisted[:4]}")
    need(all(res["equal_to_final_baseline"].values()), "BLOCK", a,
         f"V71.4 root differs from the VAL-S5-AUDIT-FINAL baseline: {res['equal_to_final_baseline']}")
    return res, got, sn


# ============================================================================================== stock root
def keep_stock(rel):
    return not rel.endswith(".cpt")


def expected_stock_files(k, evals):
    f = {"receipt.json", "stabilization.json", "rep_prod.cpt", "rep_prod.edr", "rep_prod.gro", "rep_prod.log",
         "rep_prod.xtc"}
    for n in range(1, k + 1):
        f |= {f"rep_prod.seg{n}.console.txt", f"rep_prod.seg{n}.log"}
    for te in evals:
        f |= {f"energy_t{int(te)}_{x}" for x in ("full.txt", "full.xvg", "h1.txt", "h2.txt", "last4.txt")}
    return f


def audit_stock_root(workers):
    a = "stock_root"
    sn = snapshot(STOCK)
    rels = sorted(sn["sums"])
    got = ingest(STOCK, rels, workers, keep_stock)
    listed = A.check_listed(a, rels, sn["sums"], sn["rb"], got, sn["disk"])
    unlisted = sorted(set(sn["disk"]) - set(rels))
    need(len(rels) == 484 and not sn["links"] and not sn["dup"] and not sn["partial"] and sn["bad_rb"] == 0
         and unlisted == ["SHA256SUMS.txt", "readback.tsv"], "BLOCK", a,
         f"stock root: {len(rels)} SUMS lines, {len(sn['links'])} symlinks, unlisted {unlisted[:4]}")
    plan_rel = [r for r in rels if r.startswith("plan/plan_stock_base_20.")]
    plan = json.loads(got[plan_rel[0]]["bytes"]) if len(plan_rel) == 1 else {}
    need(len(plan_rel) == 1 and got[plan_rel[0]]["sha"] == PLAN_SHA, "BLOCK", a, "stock plan digest != pinned plan")
    code = {n: got.get(f"plan/{n}", {}).get("sha") for n in VERA_CODE}
    local = {n: sha_file(ROOT / "src" / n) for n in VERA_CODE}
    need(code == VERA_CODE and local == VERA_CODE, "BLOCK", a, "stock harness/test copies != pinned digests")
    auth = plan.get("authority", {})
    need(auth.get("go_sha256") == GO_SHA and "09:39" in str(auth.get("pi_override")), "BLOCK", a,
         "plan does not carry the signed GO / PI override")
    need(plan.get("harness_sha256") == VERA_CODE["val_sp2_bench20_v714.py"]
         and plan.get("stock", {}).get("gmx") == A.STOCK_BUILD["gmx"]
         and plan.get("stock", {}).get("lib") == A.STOCK_BUILD["lib"], "BLOCK", a, "plan pins differ")
    fc = json.loads(got["flagcheck/flagcheck.json"]["bytes"])
    valid = [v for v in fc["variants"] if v.get("valid") and v.get("rc") == 0]
    fastest = max(valid, key=lambda v: v["ns_day"]) if valid else {}
    need(fc["locked"]["id"] == fastest.get("id") and fc["locked"]["flags"] == LOCKED_FLAGS, "NIT", a,
         "flag-check lock is not the fastest valid variant")
    flag = {"locked": fc["locked"]["id"], "locked_ns_day": fc["locked"]["ns_day"],
            "variants": {v["id"]: {"valid": v.get("valid"), "rc": v.get("rc"), "ns_day": v.get("ns_day")}
                         for v in fc["variants"]},
            "fastest_valid": fastest.get("id"), "seconds_each": fc.get("seconds"),
            "tpr_is_1492": fc.get("tpr_sha256") == next((r["tpr_sha256"] for r in plan.get("runs", [])
                                                          if r["run_id"] == "SP2_SURF1492_v21"), None)}
    res = {"listed": listed, "sums_sha256": sn["sums_sha"], "readback_sha256": sn["rb_sha"],
           "files_on_disk": len(sn["disk"]), "symlinks": len(sn["links"]), "sums_lines": len(rels),
           "unlisted": unlisted, "bytes": sum(v[0] for v in sn["disk"].values()),
           "tree_digest": A.tree_digest(sn["disk"]), "plan_sha256": PLAN_SHA if plan else None,
           "vera_code_ok": code == VERA_CODE and local == VERA_CODE, "flagcheck": flag}
    return res, got, plan, sn


# ============================================================================================== per system
def stock_log_checks(a, text, label, segs_expected=None):
    lg = A.parse_log(text)
    gmx5x = len(re.findall(r"(?i)gmx5x", text))
    perf = [float(x) for x, _ in PERF_RE.findall(text)]
    r = {"version_ok": lg["version"] == A.STOCK_BUILD["version_line"],
         "executable_ok": bool(lg["executable"] and lg["executable"].endswith("build/v2026.4/bin/gmx")),
         "gmx5x_strings": gmx5x, "error_lines": len(lg["error_lines"]), "nan_tokens": lg["nan_tokens_anywhere"],
         "finished": lg["finished"], "started": text.count("Started mdrun on rank 0"),
         "appending": text.count("Restarting from checkpoint, appending to previous log file."),
         "stats_steps": lg["stats_steps"], "perf_ns_day": perf, "host_lines": len(lg["host_tokens"])}
    need(r["version_ok"] and r["executable_ok"], "BLOCK", a, f"{label}: not the stock v2026.4 build")
    need(gmx5x == 0, "BLOCK", a, f"{label}: {gmx5x} GMX5X string(s) in a stock log")
    need(r["error_lines"] == 0 and r["nan_tokens"] == 0, "BLOCK", a,
         f"{label}: error lines {lg['error_lines'][:3]}, NaN/Inf tokens {r['nan_tokens']}")
    need(r["finished"] == 1, "BLOCK", a, f"{label}: {r['finished']} 'Finished mdrun' lines")
    if segs_expected is not None:
        need(r["started"] == segs_expected and r["appending"] == segs_expected - 1, "BLOCK", a,
             f"{label}: {r['started']} starts / {r['appending']} appends for {segs_expected} segments")
    return r


def audit_system(rid, prow, sgot, pgot, proot_label, pinfo):
    a = f"stock:{rid}"
    d = f"runs/{rid}/"
    label = "v713_p10" if proot_label == "v713" else "v714_p10"
    if d + "receipt.json" not in sgot or d + "stabilization.json" not in sgot:
        add("BLOCK", a, "stock run directory missing receipt/stabilization")
        return None
    rec = json.loads(sgot[d + "receipt.json"]["bytes"])
    stab = json.loads(sgot[d + "stabilization.json"]["bytes"])
    segs = rec.get("segments", [])
    k = len(segs)
    evals = [e["t_end_ps"] for e in stab.get("evaluations", [])]
    te = float(rec.get("t_end_ns", 0)) * 1000.0
    out = {"run_id": rid, "rank": rec.get("rank"), "engine_label": label, "natoms": rec.get("natoms"),
           "t_end_ns": rec.get("t_end_ns"), "segments": k, "verdict_vera": rec.get("verdict"),
           "failed_at_final_vera": stab.get("failed_at_final"), "stratum": rec.get("stratum")}
    # ---- files: exact set, receipt digests == fresh == SUMS
    have = {k2[len(d):] for k2 in sgot if k2.startswith(d)}
    exp = expected_stock_files(k, evals)
    need(have == exp, "BLOCK", a, f"file set differs: missing {sorted(exp - have)[:4]} extra {sorted(have - exp)[:4]}")
    rf = rec.get("files", {})
    badd = [n for n, v in rf.items() if sgot.get(d + n, {}).get("sha") != v.get("sha256")
            or sgot.get(d + n, {}).get("size") != v.get("bytes")]
    need(not badd and set(rf) == exp - {"receipt.json", "stabilization.json"}, "BLOCK", a,
         f"receipt file digests differ from R: {badd[:4]}")
    # ---- receipt provenance
    st = rec.get("stock", {})
    need(rec.get("engine") == "stock" and rec.get("dispatch") == "VAL-S5-STOCK-BASE"
         and rec.get("plan_sha256") == PLAN_SHA and st.get("gmx") == A.STOCK_BUILD["gmx"]
         and st.get("lib") == A.STOCK_BUILD["lib"] and st.get("version_line") == A.STOCK_BUILD["version_line"]
         and st.get("patch_sha256") is None and str(st.get("source_commit", "")).startswith("6c69f72"),
         "BLOCK", a, "stock receipt provenance differs from the pinned stock v2026.4 build")
    tpr_p = pgot.get(d + "rep_prod.tpr", {}).get("sha")
    tpr_ok = (rec.get("tpr_sha256") == tpr_p == prow.get("tpr_sha256") and rec.get("tpr_source") == proot_label
              and prow.get("source") == proot_label and tpr_p is not None)
    need(tpr_ok, "BLOCK", a, "stock TPR digest != byte-identical patched rep_prod.tpr")
    out["tpr_identical_to_patched"] = tpr_ok
    pr = rec.get("patched_reference", {})
    need(pr.get("engine_label") == label == pinfo["label"] and pr.get("receipt_sha256") == pinfo["receipt_sha"],
         "BLOCK", a, "patched_reference does not match the patched receipt")
    need(rec.get("locked_variant", {}).get("flags") == LOCKED_FLAGS, "BLOCK", a, "locked stock flags differ")
    # ---- segments and extension rule
    seg_ok = k in (1, 2, 3) and te == 10000.0 + 5000.0 * (k - 1)
    for n, s in enumerate(segs, 1):
        nst = 500000 if n == 1 else 250000
        argv = ["-s", "rep_prod.tpr", "-deffnm", "rep_prod", "-nsteps", str(nst), "-resetstep", "10000"]
        argv += (["-cpi", "rep_prod.cpt", "-append"] if n > 1 else []) + LOCKED_FLAGS
        seg_ok &= (s.get("n") == n and s.get("rc") == 0 and s.get("finished") == 1 and not s.get("fatal")
                   and not s.get("problems") and s.get("terminated") is False and s.get("lincs_warnings") == 0
                   and s.get("cpi") is (n > 1) and s.get("nsteps_arg") == nst
                   and s.get("last_step") == s.get("expected_last_step") == 500000 + 250000 * (n - 1)
                   and s.get("argv_tail") == argv and s.get("update_gpu") is True
                   and s.get("libgromacs_mapped_ok") is True)
    need(seg_ok, "BLOCK", a, "segment records differ from the pre-registered schedule/argv")
    ev_ok = evals == list(T_ENDS[:k]) and all(not e["pass"] for e in stab["evaluations"][:-1])
    ev_ok &= stab["evaluations"][-1]["pass"] == (rec.get("verdict") == "STABILIZED")
    ev_ok &= rec.get("verdict") == stab.get("verdict") and (rec.get("verdict") == "STABILIZED" or k == 3)
    ev_ok &= stab.get("waivers", "").startswith("none")
    need(ev_ok, "BLOCK", a, "evaluation/extension sequence does not follow the 10 -> 15 -> 20 ns rule")
    wall = [float(s.get("wall_s", 0)) for s in segs]
    need(abs(sum(wall) - float(rec.get("total_wall_s", -1))) < 1e-6, "BLOCK", a, "total_wall_s != sum of segments")
    # ---- logs and consoles
    logs = {}
    for n in range(1, k + 1):
        logs[f"seg{n}"] = stock_log_checks(a, sgot[d + f"rep_prod.seg{n}.log"]["bytes"].decode("utf-8", "replace"),
                                           f"seg{n}.log", n)
    logs["final"] = stock_log_checks(a, sgot[d + "rep_prod.log"]["bytes"].decode("utf-8", "replace"),
                                     "rep_prod.log", k)
    need(sgot[d + "rep_prod.log"]["sha"] == sgot[d + f"rep_prod.seg{k}.log"]["sha"], "BLOCK", a,
         "final rep_prod.log != last segment log copy")
    need(logs["final"]["stats_steps"] == int(round(te / DT_PS)) + 1, "BLOCK", a,
         f"log averages over {logs['final']['stats_steps']} steps, expected {int(round(te / DT_PS)) + 1}")
    cons = []
    for n in range(1, k + 1):
        ct = sgot[d + f"rep_prod.seg{n}.console.txt"]["bytes"].decode("utf-8", "replace")
        cons.append({"gmx5x": len(re.findall(r"(?i)gmx5x", ct)), "errors": len(A.ERR_RE.findall(ct))})
    need(all(c["gmx5x"] == 0 and c["errors"] == 0 for c in cons), "BLOCK", a, f"console GMX5X/errors {cons}")
    seg1_perf = logs["seg1"]["perf_ns_day"]
    out["ns_day_stock_seg1"] = seg1_perf[0] if len(seg1_perf) == 1 else None
    need(out["ns_day_stock_seg1"] is not None and out["ns_day_stock_seg1"] > 0
         and abs(out["ns_day_stock_seg1"] - float(rec.get("ns_day_seg1_log", -1))) < 1e-6, "BLOCK", a,
         "stock seg1 ns/day missing or != receipt")
    out["negative_perf_lines_later_segments"] = sum(1 for n in range(2, k + 1)
                                                     for x in logs[f"seg{n}"]["perf_ns_day"] if x < 0)
    out["log_host_lines"] = sum(v["host_lines"] for v in logs.values())
    # ---- EDR, XTC, GRO
    try:
        ed = edr_full(sgot[d + "rep_prod.edr"]["bytes"])
    except (A.Trunc, struct.error, ValueError) as e:
        add("BLOCK", a, f"stock EDR unreadable: {e}")
        return None
    pe = pinfo["edr"]
    nfr = int(round(te / 500.0)) + 1
    grid = np.arange(nfr) * 500.0
    edr_ok = (len(ed["t"]) == nfr and np.array_equal(ed["t"], grid)
              and np.array_equal(ed["step"], np.rint(grid / DT_PS).astype(np.int64))
              and ed["nsum"][0] == 0 and np.all(ed["nsum"][1:] == 25) and np.all(ed["nsteps"][1:] == 25000)
              and ed["nonfinite"] == 0 and ed["names"] == pe["names"])
    need(edr_ok, "BLOCK", a, f"stock EDR grid/sums differ from T_end={te} ps (frames {len(ed['t'])}, "
                             f"nonfinite {ed['nonfinite']})")
    xt = sgot[d + "rep_prod.xtc"].get("xtc")
    exp_x = A.expected_steps(int(round(te / DT_PS)), 10000)
    need(xt is not None and [s for s, _, _ in xt] == exp_x, "BLOCK", a, "stock XTC frames != expected grid")
    gro = sgot[d + "rep_prod.gro"]["gro"]
    bx = float(ed["e"][-1, col(ed, "Box-X")])
    need(gro["natoms"] == rec.get("natoms") == prow.get("total_atoms") and gro["lines_ok"]
         and abs(gro["box"][0] - bx) < 2e-5, "BLOCK", a, "stock GRO natoms/box differ")
    out["frames"] = {"edr": len(ed["t"]), "xtc": len(xt or []), "gro_natoms": gro["natoms"]}
    # ---- matched window: stock vs patched on the identical grid
    ps = window(pe, T_START, te)
    ss = window(ed, T_START, te)
    match = (len(ps) == len(ss) and np.array_equal(pe["t"][ps], ed["t"][ss])
             and np.array_equal(pe["step"][ps], ed["step"][ss]) and sums_ok(ed, ss) and sums_ok(pe, ps)
             and pe["nonfinite"] == 0)
    need(match, "BLOCK", a, "stock and patched frames differ on the matched [2 ns, T_end] grid")
    out["window"] = {"t0_ps": T_START, "t1_ps": te, "frames": int(len(ss)),
                     "points": exact_mean(ed, ss, 0)[1], "points_patched": exact_mean(pe, ps, 0)[1]}
    terms = []
    for term in COMPARE:
        js, jp = col(ed, term), col(pe, term)
        ms, mp = exact_mean(ed, ss, js)[0], exact_mean(pe, ps, jp)[0]
        ses, sep = block_se(ed, ss, js), block_se(pe, ps, jp)
        dl = mp - ms
        se = (ses ** 2 + sep ** 2) ** 0.5 if ses is not None and sep is not None else None
        terms.append({"term": term if term != "G96Angle|Angle" else ed["names"][js], "unit": ed["units"][js],
                      "stock_mean": ms, "patched_mean": mp, "delta": dl,
                      "rel_pct": 100.0 * dl / abs(ms) if ms != 0 else None, "stock_se": ses, "patched_se": sep,
                      "z_descr": dl / se if se else None,
                      "stock_frame_mean": float(ed["e"][ss, js].mean()),
                      "patched_frame_mean": float(pe["e"][ps, jp].mean()),
                      "t0_stock": float(ed["e"][0, js]), "t0_patched": float(pe["e"][0, jp])})
    out["terms"] = terms
    box0 = [col(ed, x) for x in ("Box-X", "Box-Y", "Box-Z")]
    out["t0_box_bitwise_equal"] = bool(np.array_equal(ed["e"][0, box0], pe["e"][0, box0]))
    need(out["t0_box_bitwise_equal"], "NIT", a, "t=0 box differs between the stock and patched EDRs")
    t0rel = [abs(x["t0_patched"] - x["t0_stock"]) / abs(x["t0_stock"]) for x in terms if x["t0_stock"] != 0]
    out["t0_max_rel_diff"] = max(t0rel) if t0rel else None
    # ---- gate recompute, every stored evaluation
    hyg_base = {"nan_inf": int(ed["nonfinite"]) + sum(v["nan_tokens"] for v in logs.values()),
                "lincs_warnings": sum(len(re.findall(r"(?i)LINCS\s+WARNING", sgot[d + f"rep_prod.seg{n}.log"]
                                                     ["bytes"].decode("utf-8", "replace"))) for n in range(1, k + 1)),
                "fatal_errors": sum(len(re.findall(r"(?i)Fatal error", sgot[d + f"rep_prod.seg{n}.log"]["bytes"]
                                                   .decode("utf-8", "replace"))) for n in range(1, k + 1))}
    grows, ev_out, seams, ties = [], [], [], []
    avg6 = {"final_edr": {"final": [0, 0], "intermediate": [0, 0]},
            "eval_time": {"final": [0, 0], "intermediate": [0, 0]}}
    for ei, ev in enumerate(stab["evaluations"]):
        tev = float(ev["t_end_ps"])
        kind = "final" if tev == te else "intermediate"
        hyg = dict(hyg_base, min_wall_s=sum(wall[:ei + 1]))
        vx, okx, stx = gate_values(ed, tev, hyg, rounded=False)
        v6, ok6, _ = gate_values(ed, tev, hyg, rounded=True)
        # diagnostic (added after the dry run, disclosed): the EDR as it stood at VERA's evaluation
        view, vinfo = eval_time_view(ed, xvg_parse(sgot[d + f"energy_t{int(tev)}_full.xvg"]["bytes"]), tev)
        allowed = [[]] if kind == "final" else [[], [tev]]
        need(view is not None and vinfo["changed_frames_ps"] in allowed, "BLOCK", a,
             f"evaluation {tev}: VERA's evaluation-time xvg differs from the archived EDR outside the "
             f"checkpoint-step frame: {vinfo.get('changed_frames_ps')}")
        if kind == "intermediate" and view is not None:
            seams.append({"t_ps": tev, "frame_rewritten": vinfo["changed_frames_ps"] == [tev],
                          "changed_terms": len(vinfo["changed_terms"]), "max_rel_change": vinfo["max_rel_change"],
                          "rel_change_by_term": vinfo.get("rel_change_by_term", {}),
                          "unchanged": [t for t in ("Kinetic En.", "Temperature", "Box-X", "Volume", "Density")
                                        if t not in vinfo["changed_terms"]]})
        ve, oke, _ = gate_values(view, tev, hyg, rounded=False) if view is not None else (None, None, None)
        v6e, ok6e, _ = gate_values(view, tev, hyg, rounded=True) if view is not None else (None, None, None)
        vc = {c["id"]: c for c in ev["criteria"]}
        need(list(vc) == CRIT and all(vc[c]["tol"] == TOL[c] for c in CRIT), "BLOCK", a,
             f"evaluation {tev}: criterion ids/tolerances differ from GO section 4")
        need(stx["sums_ok"] and [stx["h1"][2], stx["h2"][2]] == [ev["stats"]["h1"]["points"],
                                                                  ev["stats"]["h2"]["points"]]
             and [stx["h1"][3], stx["h2"][3]] == [ev["stats"]["h1"]["nsteps"], ev["stats"]["h2"]["nsteps"]],
             "BLOCK", a, f"evaluation {tev}: half-window points/steps differ")
        flips = []

        def close(x, y):
            return x is not None and y is not None and abs(float(x) - float(y)) <= 1e-9 * max(1.0, abs(float(y)))
        for c in CRIT:
            vv = vc.get(c, {})
            vera_v, vera_ok = vv.get("value"), vv.get("ok")
            slope = c.startswith("slope:")
            mine6 = v6[c]
            vagree = close(vx[c] if slope else mine6, vera_v)             # pre-registered: archived final EDR
            ev_val = (ve[c] if slope else v6e[c]) if ve is not None else None
            eagree = close(ev_val, vera_v)                                   # diagnostic: evaluation-time EDR
            band = TOL[c] != 0 and abs(vx[c] - TOL[c]) <= ROUND_BAND * abs(TOL[c])
            if okx[c] != vera_ok:
                flips.append(c)
                add("NIT" if band else "BLOCK", a, f"t_end {tev}: {c} LYRA ok={okx[c]} vs VERA ok={vera_ok}"
                                                   + (" (rounding band)" if band else ""))
            if ok6[c] != vera_ok:
                add("BLOCK", a, f"t_end {tev}: {c} 6-digit recompute ok={ok6[c]} vs VERA ok={vera_ok}")
            grows.append([rid, label, int(tev), kind, c, TOL[c], vera_v, vx[c], mine6, ev_val, vera_ok, okx[c],
                          ok6[c], oke[c] if oke else None, vagree, eagree, band])
        passed = all(okx.values())
        need(passed == ev["pass"] or flips, "BLOCK", a, f"t_end {tev}: evaluation pass differs")
        ev_out.append({"t_end_ps": tev, "kind": kind, "vera_pass": ev["pass"], "lyra_pass_exact": passed,
                       "lyra_pass_eval_time": all(oke.values()) if oke else None,
                       "lyra_failed": [c for c in CRIT if not okx[c]], "vera_failed": ev.get("failed"),
                       "margin_to_tol": {c: vx[c] / TOL[c] for c in CRIT if TOL[c] and not c.startswith("min_")}})
        # VERA's recorded half averages (gmx energy, 6 significant digits): archived EDR and evaluation-time EDR
        mid = (T_START + tev) / 2.0
        for term, rec_t in ev.get("descriptive", {}).items():
            j = col(ed, term)
            for h, (lo, hi) in (("h1", (T_START, mid)), ("h2", (mid, tev))):
                vref = float(rec_t[h]["avg"])
                mf = exact_mean(ed, window(ed, lo, hi), j)[0]
                avg6["final_edr"][kind][1] += 1
                avg6["final_edr"][kind][0] += f6(mf) == vref
                if view is not None:
                    me = exact_mean(view, window(view, lo, hi), j)[0]
                    avg6["eval_time"][kind][1] += 1
                    avg6["eval_time"][kind][0] += f6(me) == vref
                    if f6(me) != vref:   # residual: distance of LYRA's exact value to the %g boundary it crossed
                        ties.append({"t_end_ps": tev, "term": term, "half": h, "lyra_exact": me, "vera_6digit": vref,
                                     "rel_dist_to_boundary": abs(me - (f6(me) + vref) / 2.0) / abs(me)})
    out["evaluations"] = ev_out
    out["vera_avg_6digit"] = avg6
    out["seams"] = seams
    out["near_ties"] = ties
    out["verdict_lyra"] = "STABILIZED" if ev_out[-1]["lyra_pass_exact"] else "NOT_STABILIZED"
    out["failed_at_final_lyra"] = ev_out[-1]["lyra_failed"]
    # ---- patched mirror of the same final windows (descriptive; not a gate on the patched engine)
    hyg0 = {"nan_inf": 0, "lincs_warnings": 0, "fatal_errors": 0, "min_wall_s": TOL["min_wall_s"]}
    pv, pok, _ = gate_values(pe, te, hyg0, rounded=False)
    out["patched_mirror"] = {"failed": [c for c in CRIT if not pok[c]],
                             "rel_half": {t: pv[f"rel_half:{t}"] for t in REL_TERMS + U_TERMS},
                             "stock_rel_half": {t: vx[f"rel_half:{t}"] for t in REL_TERMS + U_TERMS}}
    # ---- speed (cross-host RTX 4090 pairing, descriptive)
    out["ns_day_patched_log"] = pinfo["ns_day"]
    need(abs(pinfo["ns_day"] - float(pr.get("ns_day_log", -1))) < 1e-6, "BLOCK", a,
         "patched ns/day != stock receipt's patched_reference")
    out["ratio_patched_over_stock"] = pinfo["ns_day"] / out["ns_day_stock_seg1"]
    out["gpu"] = {"stock_name": rec.get("gpu", {}).get("name"), "patched_name": pinfo["gpu_name"],
                  "same_board": rec.get("gpu", {}).get("uuid_sha12") == pinfo["gpu_sha12"],
                  "stock_sha12_internal": rec.get("gpu", {}).get("uuid_sha12"), "patched_sha12_internal": pinfo["gpu_sha12"]}
    return out, grows


def patched_info(rid, got, root_label):
    """Label as VAL-S5-AUDIT-FINAL derived it: v714 receipts carry engine_label; frozen-harness V71.3 receipts have
    none, and are v713_p10 when written by the frozen harness with GMX5X_PRUNE=10."""
    d = f"runs/{rid}/"
    rec = json.loads(got[d + "receipt.json"]["bytes"])
    lg = A.parse_log(got[d + "rep_prod.log"]["bytes"].decode("utf-8", "replace"))
    if root_label == "v714":
        lab = rec.get("engine_label")
    else:
        lab = ("v713_p10" if rec.get("env", {}).get("GMX5X_PRUNE") == "10"
               and rec.get("harness_sha256") == A.FROZEN16.get("src/val_sp2_bench20.py") else None)
    gpu = rec.get("gpu", {})
    return {"label": lab, "receipt_sha": got[d + "receipt.json"]["sha"],
            "edr": edr_full(got[d + "rep_prod.edr"]["bytes"]), "ns_day": lg["ns_day"],
            "gpu_sha12": gpu.get("uuid_sha12"), "gpu_name": gpu.get("name"), "root": root_label}


def xvg_parse(b):
    leg, rows = [], []
    for line in b.decode("utf-8", "replace").splitlines():
        if line.startswith("@ s") and " legend " in line:
            leg.append(line.split('"')[1])
        elif line.strip() and not line.startswith(("#", "@")):
            rows.append([float(x) for x in line.split()])
    return leg, np.array(rows)


def eval_time_view(ed, xvg, te):
    """The EDR as it stood when VERA evaluated at te. Frames up to te must match VERA's evaluation-time xvg
    (gmx energy -dp, 12 decimals) within 1e-9 relative. Only the checkpoint-step frame at te may differ: mdrun
    -cpi -append truncates the EDR at the checkpoint and recomputes that step. That frame is restored from the
    xvg, and its sum is rebuilt as esum_final - e_final + e_eval."""
    leg, xv = xvg
    idx = window(ed, -1.0, te)
    cols = [ed["names"].index(n) for n in leg]
    vals = ed["e"][idx][:, cols]
    same_t = len(xv) == len(idx) and np.array_equal(xv[:, 0], ed["t"][idx])
    if not same_t:
        return None, {"times_equal": False}
    diff = np.abs(xv[:, 1:] - vals) > 1e-9 * np.maximum(1.0, np.abs(vals))
    changed = sorted({float(xv[i, 0]) for i in np.nonzero(diff.any(axis=1))[0]})
    view = {k: (v[idx].copy() if isinstance(v, np.ndarray) else v) for k, v in ed.items()}
    info = {"times_equal": True, "changed_frames_ps": changed, "changed_terms": [], "max_rel_change": 0.0}
    if changed == [float(te)]:
        e_eval = view["e"][-1].copy()
        e_eval[cols] = xv[-1, 1:]
        ch = np.nonzero(np.abs(e_eval - view["e"][-1]) > 1e-9 * np.maximum(1.0, np.abs(view["e"][-1])))[0]
        info["changed_terms"] = [ed["names"][j] for j in ch]
        info["rel_change_by_term"] = {ed["names"][j]: float(abs(e_eval[j] - view["e"][-1, j])
                                                            / max(1.0, abs(view["e"][-1, j]))) for j in ch}
        info["max_rel_change"] = float(max((abs(e_eval[j] - view["e"][-1, j]) / max(1.0, abs(view["e"][-1, j]))
                                            for j in ch), default=0.0))
        view["esum"][-1] = view["esum"][-1] - view["e"][-1] + e_eval
        view["e"][-1] = e_eval
    return view, info


# ============================================================================================== aggregates
def spread(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    a = np.array(xs)
    return {"n": len(xs), "min": float(a.min()), "median": float(np.median(a)), "max": float(a.max()),
            "geo_mean": float(np.exp(np.log(a).mean())) if np.all(a > 0) else None}


def term_summary(rows, label=None):
    res = {}
    for term in COMPARE:
        sel = [t for r in rows if label in (None, r["engine_label"]) for t in r["terms"]
               if t["term"] == term or (term == "G96Angle|Angle" and t["term"] in ("G96Angle", "Angle"))]
        # relative % is not meaningful where the mean sits near zero or near the 1 bar reference: absolute delta only
        rel = [] if term in ABS_ONLY else [t["rel_pct"] for t in sel if t["rel_pct"] is not None]
        dl = [t["delta"] for t in sel]
        z = [t["z_descr"] for t in sel if t["z_descr"] is not None]
        res[term] = {"n": len(sel), "delta_mean": float(np.mean(dl)) if dl else None,
                     "delta_sd_across_systems": float(np.std(dl, ddof=1)) if len(dl) > 1 else None,
                     "rel_pct_mean": float(np.mean(rel)) if rel else None,
                     "rel_pct_abs_median": float(np.median(np.abs(rel))) if rel else None,
                     "rel_pct_abs_max": float(np.max(np.abs(rel))) if rel else None,
                     "n_patched_higher": sum(1 for x in dl if x > 0), "n_patched_lower": sum(1 for x in dl if x < 0),
                     "abs_z_gt2": sum(1 for x in z if abs(x) > 2), "abs_z_max": float(np.max(np.abs(z))) if z else None}
    return res


def g(x, fmt="{:.6g}"):
    return "" if x is None else fmt.format(x) if isinstance(x, float) else str(x)


def write_out(out, name, text):
    with open(out / name, "x") as f:
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(json.dumps({"tool": TOOL, "error": "refusing to overwrite an existing --out"}))
        return 2
    S = {"tool": TOOL, "tool_sha256": sha_file(Path(__file__)), "dispatch": DISPATCH,
         "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    a_sha = sha_file(Path(A.__file__))
    need(a_sha == A_SHA, "BLOCK", "pins", "imported val_s5_final_audit.py != pinned 3165beb3")
    notes = {k: sha_file(ROOT / k) == v for k, v in PINNED_NOTES.items()}
    need(all(notes.values()), "BLOCK", "pins", f"pinned notes/baseline differ: {notes}")
    S["pins"] = {"val_s5_final_audit.py": a_sha, "notes_ok": notes, "stock_plan": PLAN_SHA, "vera_code": VERA_CODE,
                 "stock_build": A.STOCK_BUILD}
    S["frozen"] = A.audit_frozen()
    base = json.loads((ROOT / FINAL_BASE).read_text())
    S["v713_untouched"], g713, s713 = verify_v713(base["v713_archive"], args.workers)
    S["v714_untouched"], g714, s714 = verify_v714(base["v714_root"], args.workers)
    S["stock_root"], sgot, plan, ssn = audit_stock_root(args.workers)
    prows = {r["run_id"]: r for r in plan.get("runs", [])}
    need(sorted(prows) == sorted(V713_RUNS + V714_RUNS), "BLOCK", "stock_root", "plan runs != the 20 systems")
    run_dirs = sorted({k.split("/")[1] for k in sgot if k.startswith("runs/")})
    need(run_dirs == sorted(V713_RUNS + V714_RUNS), "BLOCK", "stock_root", f"run dirs {len(run_dirs)} != 20")
    rows, grows = [], []
    for rid in sorted(prows, key=lambda r: prows[r]["rank"]):
        root_label = "v713" if rid in V713_RUNS else "v714"
        pg = g713 if root_label == "v713" else g714
        try:
            pinfo = patched_info(rid, pg, root_label)
        except (A.Trunc, struct.error, ValueError, KeyError) as e:
            add("BLOCK", f"patched:{rid}", f"patched inputs unreadable: {e}")
            continue
        need(pinfo["label"] == ("v713_p10" if root_label == "v713" else "v714_p10"), "BLOCK", f"patched:{rid}",
             "patched engine label differs from its root")
        res = audit_system(rid, prows[rid], sgot, pg, root_label, pinfo)
        if res:
            rows.append(res[0])
            grows.extend(res[1])
    need(len(rows) == 20, "BLOCK", "systems", f"{len(rows)}/20 systems audited")
    # ---- VERA summary cross-check (verbatim statuses)
    vsum = json.loads(sgot["summary.json"]["bytes"])
    vt = [ln.split("\t") for ln in sgot["summary.tsv"]["bytes"].decode().splitlines()]
    hdr, vrows = vt[0], {c[1]: dict(zip(vt[0], c)) for c in vt[1:]}
    xs = []
    for r in rows:
        v = vrows.get(r["run_id"], {})
        xs.append(v.get("verdict") == r["verdict_vera"] and float(v.get("t_end_ns", -1)) == r["t_end_ns"]
                  and v.get("patched_engine") == r["engine_label"]
                  and abs(float(v.get("stock_ns_day_seg1", -1)) - r["ns_day_stock_seg1"]) < 1e-6
                  and abs(float(v.get("patched_over_stock", -1)) - r["ratio_patched_over_stock"]) < 1e-3
                  and v.get("failed_at_final", "") == ",".join(r["failed_at_final_vera"]))
    counts = {s: sum(1 for r in rows if r["verdict_vera"] == s) for s in ("STABILIZED", "NOT_STABILIZED")}
    need(all(xs) and len(xs) == 20 and vsum.get("counts") == counts and hdr[1] == "run_id", "BLOCK",
         "vera_summary", f"VERA summary.tsv/json disagree with receipts ({sum(xs)}/20 rows)")
    lyra_counts = {s: sum(1 for r in rows if r["verdict_lyra"] == s) for s in ("STABILIZED", "NOT_STABILIZED")}
    # grows: 0 rid 1 label 2 t_end 3 kind 4 crit 5 tol 6 vera_v 7 exact 8 6digit 9 evaltime 10 vera_ok 11 ok_exact
    #        12 ok_6digit 13 ok_evaltime 14 value_agree (archived EDR) 15 value_agree (evaluation-time) 16 band
    def cnt(sel):
        return sum(1 for x in grows if sel(x))
    a6 = {src: {kind: [sum(r["vera_avg_6digit"][src][kind][i] for r in rows) for i in (0, 1)]
                for kind in ("final", "intermediate")} for src in ("final_edr", "eval_time")}
    seams = [s for r in rows for s in r["seams"]]
    S["stabilization"] = {
        "vera_verbatim": counts, "lyra_recompute": lyra_counts,
        "agree_all_20": all(r["verdict_lyra"] == r["verdict_vera"] for r in rows),
        "evaluations": sum(len(r["evaluations"]) for r in rows),
        "criteria_rows": len(grows),
        "criteria_flag_agreement_exact": cnt(lambda x: x[10] == x[11]),
        "criteria_flag_agreement_6digit": cnt(lambda x: x[10] == x[12]),
        "criteria_flag_agreement_eval_time": cnt(lambda x: x[10] == x[13]),
        "rounding_band_rows": cnt(lambda x: x[16]),
        "value_agreement_archived_edr": {k: [cnt(lambda x, k=k: x[3] == k and x[14]), cnt(lambda x, k=k: x[3] == k)]
                                         for k in ("final", "intermediate")},
        "value_agreement_eval_time": {k: [cnt(lambda x, k=k: x[3] == k and x[15]), cnt(lambda x, k=k: x[3] == k)]
                                      for k in ("final", "intermediate")},
        "half_averages_6digit_match": a6,
        "seam_frames": {"count": len(seams), "rewritten": sum(1 for s in seams if s["frame_rewritten"]),
                        "max_rel_change": max((s["max_rel_change"] for s in seams), default=0.0),
                        "changed_terms_range": [min((s["changed_terms"] for s in seams), default=0),
                                                max((s["changed_terms"] for s in seams), default=0)],
                        "ke_T_box_density_unchanged": sum(1 for s in seams if len(s["unchanged"]) == 5),
                        "max_rel_change_by_term": {tm: max(s["rel_change_by_term"].get(tm, 0.0) for s in seams)
                                                   for tm in ("Potential", "LJ (SR)", "Bond", "Angle", "Kinetic En.",
                                                              "Temperature", "Pressure", "Box-X", "Density",
                                                              "Total Energy")} if seams else {},
                        "note": "relative change |e_eval - e_final| / max(1, |e_final|) of the checkpoint-step frame"},
        "near_ties": [dict(t, run_id=r["run_id"]) for r in rows for t in r["near_ties"]],
        "waivers": "none (GO section 4 verbatim; every NOT_STABILIZED retained)",
        "failed_criteria_at_final": {r["run_id"]: r["failed_at_final_vera"] for r in rows if r["failed_at_final_vera"]}}
    # pre-registered rule: a recomputed value that differs from VERA's by > 1e-9 relative is BLOCK (kept, aggregated)
    r1 = [x for x in grows if x[3] == "intermediate" and not x[14]]
    r2 = [x for x in grows if x[3] == "final" and not x[14]]
    if r1:
        add("BLOCK", "R-1 reproduction", f"{len(r1)} criterion values at intermediate evaluations of extended runs "
            f"differ from VERA's when recomputed from the archived final EDR (pre-registered 1e-9 rule); cause: "
            f"mdrun -cpi -append rewrote the checkpoint-step energy frame after VERA evaluated "
            f"({S['stabilization']['seam_frames']['rewritten']}/{len(seams)} seam frames, max |dE|/|E| "
            f"{S['stabilization']['seam_frames']['max_rel_change']:.2e}); {sum(1 for x in r1 if x[15])}/{len(r1)} "
            f"reproduce exactly from VERA's archived evaluation-time snapshot; pass/fail unaffected")
    if r2 or a6["final_edr"]["final"][0] != a6["final_edr"]["final"][1]:
        add("BLOCK", "R-2 reproduction", f"{len(r2)} criterion values at final evaluations (and "
            f"{a6['final_edr']['final'][1] - a6['final_edr']['final'][0]} half averages) differ only in the 6th "
            f"significant digit of a gmx energy average lying at a %g rounding boundary (LYRA's exact value within "
            f"{max((x['rel_dist_to_boundary'] for x in S['stabilization']['near_ties']), default=0.0):.1e} relative "
            f"of it; pre-registered 1e-9 rule); pass/fail unaffected")
    if a6["final_edr"]["intermediate"][0] != a6["final_edr"]["intermediate"][1]:
        add("BLOCK", "R-1 reproduction", f"{a6['final_edr']['intermediate'][1] - a6['final_edr']['intermediate'][0]} "
            f"half averages at intermediate evaluations differ from the archived EDR in the 6th digit; "
            f"{a6['eval_time']['intermediate'][0]}/{a6['eval_time']['intermediate'][1]} match the "
            f"evaluation-time reconstruction")
    S["paired_terms_summary"] = {"all_20": term_summary(rows), "v713_p10": term_summary(rows, "v713_p10"),
                                 "v714_p10": term_summary(rows, "v714_p10")}
    S["speed"] = {lab: {"ratio": spread([r["ratio_patched_over_stock"] for r in rows if lab in ("all", r["engine_label"])]),
                        "stock_ns_day_seg1": spread([r["ns_day_stock_seg1"] for r in rows if lab in ("all", r["engine_label"])]),
                        "patched_ns_day_log": spread([r["ns_day_patched_log"] for r in rows if lab in ("all", r["engine_label"])])}
                  for lab in ("all", "v713_p10", "v714_p10")}
    gp = {lab: {"stock_boards": len({r["gpu"]["stock_sha12_internal"] for r in rows if r["engine_label"] == lab}),
                "patched_boards": len({r["gpu"]["patched_sha12_internal"] for r in rows if r["engine_label"] == lab}),
                "same_board_pairs": sum(1 for r in rows if r["engine_label"] == lab and r["gpu"]["same_board"])}
          for lab in ("v713_p10", "v714_p10")}
    S["speed"]["host_disclosure"] = {
        "statement": "stock ran on RTX 4090 lease s5_v4; patched v713_p10 on RTX 4090 lease s5_v2 and v714_p10 on "
                     "RTX 4090 lease s5_v3: every ratio pairs two different hosts of the same GPU class "
                     "(descriptive same-GPU-class ratios, not same-host speedups)",
        "boards_by_label": gp, "distinct_boards_total": len({r["gpu"]["stock_sha12_internal"] for r in rows}
                                                            | {r["gpu"]["patched_sha12_internal"] for r in rows}),
        "gpu_names": sorted({r["gpu"]["stock_name"] for r in rows} | {r["gpu"]["patched_name"] for r in rows}),
        "stock_rate_source": "md.log Performance of segment 1 (10 ns, -resetstep 10000); later -cpi -append segments "
                             "print negative ns/day (GROMACS append + resetstep artifact) and are never used",
        "patched_rate_source": "md.log Performance of the full 350-750 ns production run"}
    t0rel = {}
    for r in rows:
        for t in r["terms"]:
            if t["term"] not in ABS_ONLY and t["t0_stock"] != 0:
                t0rel[t["term"]] = max(t0rel.get(t["term"], 0.0),
                                       abs(t["t0_patched"] - t["t0_stock"]) / abs(t["t0_stock"]))
    S["t0_cross_engine"] = {"box_bitwise_equal": sum(1 for r in rows if r["t0_box_bitwise_equal"]),
                            "max_rel_diff_by_term": t0rel,
                            "note": "same TPR (coordinates, velocities); FP32 force summation differs between engines"}
    S["negative_perf_lines_later_segments"] = sum(r["negative_perf_lines_later_segments"] for r in rows)
    # ---- privacy of the stock archive (counts only; N-1 for host lines)
    items = [(k, sgot[k]["bytes"].decode("utf-8", "replace")) for k in sorted(sgot)
             if k.endswith(TEXT_SUFFIXES) and "bytes" in sgot[k]]
    pv_code = A.privacy_scan([x for x in items if x[0].endswith(CODE_SUFFIX)])
    pv_data = A.privacy_scan([x for x in items if not x[0].endswith(CODE_SUFFIX)])
    S["stock_privacy"] = {"data": {k: v for k, v in pv_data.items() if k != "hits"},
                          "data_hit_files": [h[0] for h in pv_data["hits"]][:10],
                          "code_copies": {k: v for k, v in pv_code.items() if k != "hits"}}
    need(not any(pv_data[k] for k in ("ipv4_nonversion", "gpu_uuid_raw", "uuid_raw", "pci_bus_id", "home_path")),
         "BLOCK", "stock_privacy", f"raw private token class in stock data files: {pv_data['hits'][:5]}")
    need(not any(pv_code[k] for k in ("ipv4_nonversion", "gpu_uuid_raw", "uuid_raw", "pci_bus_id", "home_path")),
         "NIT", "stock_privacy", f"pattern hits inside code copies (synthetic fixtures?): {pv_code['hits'][:5]}")
    if pv_data["host_line_tokens"]:
        add("NIT", "stock_privacy", f"{pv_data['host_line_files']} raw GROMACS log/console file(s) keep the "
                                    "container hostname line (value never copied; N-1 ruling for private R:)")
    S["frozen_after"] = {"frozen16_ok": sum(sha_file(ROOT / k) == v for k, v in A.FROZEN16.items())}
    need(S["frozen_after"]["frozen16_ok"] == 16, "BLOCK", "frozen16", "a frozen file changed during the audit")
    # ---- outputs (internal board digests never leave the process)
    for r in rows:
        r["gpu"] = {k: v for k, v in r["gpu"].items() if not k.endswith("_internal")}
    hdr20 = ["rank", "run_id", "engine_label", "natoms", "T_end_ns", "window_frames", "stock_verdict_vera",
             "stock_failed_at_final_vera", "stock_verdict_lyra_recompute", "T_stock_K", "T_patched_K", "dT_K",
             "P_stock_bar", "P_patched_bar", "dP_bar", "BoxX_stock_nm", "BoxX_patched_nm", "dBoxX_pct",
             "Density_stock", "Density_patched", "dDensity_pct", "dBond_pct", "dAngle_pct", "dLJ_pct",
             "dCoulomb_kJmol", "dPotential_pct", "dKinetic_pct", "dTotal_pct", "ns_day_stock_seg1",
             "ns_day_patched_log", "patched_over_stock", "same_host"]
    lines20 = ["\t".join(hdr20)]
    lterms = ["\t".join(["run_id", "engine_label", "T_end_ns", "term", "unit", "stock_mean", "patched_mean", "delta",
                         "rel_pct", "stock_block_se", "patched_block_se", "z_descr", "stock_frame_mean",
                         "patched_frame_mean", "stock_rel_half_H2H1", "patched_rel_half_H2H1_mirror"])]
    for r in rows:
        tm = {t["term"] if t["term"] not in ("G96Angle", "Angle") else "Angle": t for t in r["terms"]}
        lines20.append("\t".join(g(x) for x in [
            r["rank"], r["run_id"], r["engine_label"], r["natoms"], r["t_end_ns"], r["window"]["frames"],
            r["verdict_vera"], ",".join(r["failed_at_final_vera"]) or "-", r["verdict_lyra"],
            tm["Temperature"]["stock_mean"], tm["Temperature"]["patched_mean"], tm["Temperature"]["delta"],
            tm["Pressure"]["stock_mean"], tm["Pressure"]["patched_mean"], tm["Pressure"]["delta"],
            tm["Box-X"]["stock_mean"], tm["Box-X"]["patched_mean"], tm["Box-X"]["rel_pct"],
            tm["Density"]["stock_mean"], tm["Density"]["patched_mean"], tm["Density"]["rel_pct"],
            tm["Bond"]["rel_pct"], tm["Angle"]["rel_pct"], tm["LJ (SR)"]["rel_pct"], tm["Coulomb (SR)"]["delta"],
            tm["Potential"]["rel_pct"], tm["Kinetic En."]["rel_pct"], tm["Total Energy"]["rel_pct"],
            r["ns_day_stock_seg1"], r["ns_day_patched_log"], r["ratio_patched_over_stock"],
            "no" if not r["gpu"]["same_board"] else "yes"]))
        for t in r["terms"]:
            key = "G96Angle|Angle" if t["term"] in ("G96Angle", "Angle") else t["term"]
            lterms.append("\t".join(g(x) for x in [
                r["run_id"], r["engine_label"], r["t_end_ns"], t["term"], t["unit"], t["stock_mean"],
                t["patched_mean"], t["delta"], t["rel_pct"], t["stock_se"], t["patched_se"], t["z_descr"],
                t["stock_frame_mean"], t["patched_frame_mean"],
                r["patched_mirror"]["stock_rel_half"].get(key), r["patched_mirror"]["rel_half"].get(key)]))
    lgate = ["\t".join(["run_id", "engine_label", "t_end_ps", "evaluation", "criterion", "tol", "vera_value",
                        "lyra_value_exact", "lyra_value_6digit", "lyra_value_eval_time", "vera_ok", "lyra_ok_exact",
                        "lyra_ok_6digit", "lyra_ok_eval_time", "value_agree_archived_edr", "value_agree_eval_time",
                        "rounding_band"])]
    lgate += ["\t".join(g(x) if isinstance(x, float) else str(x) for x in row) for row in grows]
    S["systems"] = rows
    S["notes"] = {
        "means": "gmx-energy-exact window averages (first frame instantaneous + EDR sums of every later frame); "
                 "frame-grid means recorded alongside",
        "uncertainty": "block SE from 0.5 ns interval means; z = delta / sqrt(se_s^2 + se_p^2) is descriptive only "
                       "(shared TPR start and ld-seed, early-window drift, no autocorrelation correction)",
        "mirror": "patched_mirror evaluates the stock gate's EDR criteria on the patched EDR over the same windows; "
                  "descriptive, never a gate on the patched engine",
        "labels": "v713_p10 (4 systems) and v714_p10 (16 systems) are never pooled in a label-specific summary; "
                  "'all_20' pools are descriptive"}
    sev = [f["sev"] for f in A.FIND]
    S["findings"] = A.FIND
    S["verdict"] = "BLOCK" if "BLOCK" in sev else "PASS_WITH_NITS" if "NIT" in sev else "PASS"
    S["seconds"] = round(time.time() - t0, 1)
    tool_text = Path(__file__).read_text()
    texts = {"paired_20.tsv": "\n".join(lines20) + "\n", "paired_20_terms.tsv": "\n".join(lterms) + "\n",
             "gate_recompute.tsv": "\n".join(lgate) + "\n"}

    def dump():
        return json.dumps(S, indent=1, sort_keys=True,
                          default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n"
    scan = list(texts.items()) + [("summary.json", dump()), ("tool", tool_text)]
    own = A.privacy_scan(scan)
    vast = sum(len(VASTID_RE.findall(t)) for _, t in scan)
    S["own_output_privacy"] = {k: own[k] for k in ("ipv4_nonversion", "gpu_uuid_raw", "uuid_raw", "pci_bus_id",
                                                   "home_path", "host_line_tokens")}
    S["own_output_privacy"]["vast_id_like"] = vast
    if any(S["own_output_privacy"].values()):
        add("BLOCK", "own_output_privacy", f"privacy hits in LYRA outputs {own['hits'][:5]} vast_id_like={vast}")
        S["verdict"] = "BLOCK"
    S["findings"] = A.FIND
    out.mkdir(parents=True)
    write_out(out, "summary.json", dump())
    for name, text in texts.items():
        write_out(out, name, text)
    write_out(out, "val_s5_stock_compare.py", tool_text)
    names = ["summary.json", "paired_20.tsv", "paired_20_terms.tsv", "gate_recompute.tsv", "val_s5_stock_compare.py"]
    write_out(out, "SHA256SUMS.txt", "".join(f"{sha_file(out / n)}  {n}\n" for n in names))
    sev = [f["sev"] for f in A.FIND]
    print(json.dumps({"tool": TOOL, "verdict": S["verdict"], "findings": {s: sev.count(s) for s in ("BLOCK", "NIT", "INFO")},
                      "systems": len(rows), "stabilization": S["stabilization"]["vera_verbatim"],
                      "lyra_recompute": lyra_counts, "seconds": S["seconds"]}))
    return 0 if S["verdict"] != "BLOCK" else 1


if __name__ == "__main__":
    sys.exit(main())
