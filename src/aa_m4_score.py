#!/usr/bin/env python3
"""aa_m4_score: LYRA's independent scorer for the AA-M4 paired timing (spec section 9 + AA-SPEC-ADDENDUM-3 A3.2).

Every leg is recomputed from its raw files: the stock md.log (reset line, "Wall t", input dt), the engine
run_summary.json (meas_steps, wall_s, dt and the physics fields) and the 1 Hz telemetry CSV. V1-V6 decide whether a
config's headline is of record; the headline is spec 9.4's median_engine / median_stock with the conservative
min_engine / max_stock. Timing is descriptive: the scorer exits 0 whether or not a headline is of record, and 3
(BLOCKED) when an input file or a required field is missing. It never writes over an existing receipt.

Input contract (the harness's m4_results.json, key "legs"; every leg record needs):
  id, config ("w7018/nvt" | "ddao/nvt"), arm ("engine" | "stock"), rep (1, 2, ...), order_index (unique int),
  verdict ("OK" | "FAILED" | "TIMEOUT" | "NOT_RUN_BUDGET"), and unless NOT_RUN_BUDGET also t0_utc, t1_utc (ISO 8601
  UTC), dir (relative to the outbox root), argv (list), env (dict), cadence (dict: nstcalcenergy, nstenergy, nstlog,
  nsttcouple, nstcomm, xtc_group, xtc_every) and nvml_before / nvml_after (dicts with enforced_w or limit_w). Stock
  legs add tpr_sha256 and <dir>/md.log[.gz] (or leg.log[.gz]). Engine legs add engine_bin (the shipped ELF that ran,
  relative to the outbox root, gzipped or raw), optionally engine_elf_sha256 (the harness's own check), and
  <dir>/run_summary.json. The telemetry is <root>/telemetry/gpu.csv[.gz].

Gate records (--gate-records config=FILE, JSON; paths as given or relative to the working directory; REL is
relative to the entry's run_root, the gating run's directory that holds bin/aa_md_cli[.gz]):
  {"receipts": {"G0":     [{"receipt": R, "run_root": D, "engine_json": REL}],
                "G0-T":   [{"receipt": R, "run_root": D, "spot_jsons": [REL, ...]}],
                "G1-NVE": [{"receipt": R, "run_root": D, "run_summary": REL}],  (also G1-NVT, G1-NPT)
                "G2":     [{"receipt": R}, ...]}}  (every G2-NVT, G2-NPT and G2-RDF receipt, every attempt)
  v1.0's "g2_extension_exhausted" flag is retired in v1.1 and ignored: exhaustion is read from each receipt (M10).

Conventions (fixed before any M4 result exists; recorded in every receipt)
  M1  ns/day = measured steps * dt [ps] / 1000 * 86400 / measured wall [s]. Stock: measured steps = -nsteps minus
      the md.log reset step (which must equal -resetstep); wall = md.log "Wall t"; dt = the md.log input dt. Engine:
      run_summary meas_steps, wall_s and dt (mode bench). A printed ns/day off by > 0.5% is flagged, never used.
  M2  V1: >= 3 scorable OK legs per arm in the config; the config's legs in order_index follow the planned ABBA
      pattern (odd rep: stock then engine; even rep: engine then stock); the config's leg windows increase with
      order_index and overlap no other leg's window (1 s tolerance). Configs may be blocked (all of one config, then
      the other).
  M3  V2: every OK leg's measured wall >= 30.0 s.
  M4  V3: the enforced power limit (enforced.power.limit, else power.limit) spans <= 0.5 W over every telemetry
      sample in the config's leg windows together with the legs' before/after samples.
  M5  V4: per leg window: samples >= max(22, 0.73 * window seconds), every gap (window edges included) <= 5 s, and
      nvml_before and nvml_after present with a power limit.
  M6  V5: the stock tpr_sha256 equals the AA-M0 nt legs' of that config; argv equals theirs after replacing the
      values of -nsteps, -resetstep and -s; env equals.
  M7  V6: every non-skipped engine leg's shipped ELF (engine_bin, gunzipped) has the SHA-256 given by --gated for
      the config, and the leg's recorded engine_elf_sha256 (if any) equals it; every OK engine leg's run_summary
      physics fields (water_mode, pme_mode, ewald_mode, plain_step, nstlist, prune_stride, rlist_outer, rlist_inner,
      rlist_outer_sw, natoms, ndof, dt; floats compared at float32) equal the --gated-summary run's, and a field
      absent from either summary fails; every leg of the config has the same cadence dict, with no null entry.
  M8  A config's headline is of record iff V1-V6 all PASS; otherwise "descriptive, conditions not met". Medians,
      minima and maxima use the scorable OK legs only; every leg stays in the table. Paired per-rep ratios, busy
      clocks, draw, temperature, throttle fractions and the stock arm vs AA-M0 are descriptive.
  M9  Claim status (spec 4 claim rule, 9.5): with --gate-records for a config, "claimable" iff the headline is of
      record and every required receipt (G0, G0-T, G1-NVE, G1-NVT; DDAO also G1-NPT and G2) has verdict PASS (G2:
      decided per part, M10) and, except G2, is linked to the config's timed ELF and timed
      configuration: the run_root's bin/aa_md_cli[.gz] ELF SHA-256 equals the timed ELF's; G0: sha256 of
      run_root/engine_json equals the receipt's engine_json_sha256; G0-T: >= 3 per-spot receipts, each intact
      (sha256 as the receipt lists) and citing (engine_json_sha256) one of run_root/spot_jsons; G0 and G0-T engine
      JSONs have water_mode, pme_mode, ewald_mode, rlist_outer, rlist_inner equal to the gated summary's; G1: sha256
      of run_root/run_summary equals the receipt's engine_summary.sha256, its M7 physics fields equal the gated
      summary's, and the receipt's addendum2.engine_bin.sha256_binary equals the timed ELF. Otherwise "not
      claimable" with every reason; without records, "not evaluated".
  M10 G2 (spec 4 and 7.1; v1.1, fixed 2026-12-20 before any M4 or G2-extension result existed): every "G2" receipt
      must have gate G2-NVT, G2-NPT or G2-RDF and attempt 1 or 2 (1 if absent), and DDAO needs all three parts. Per
      part the deciding receipt is its single receipt at the highest attempt: PASS counts; INCONCLUSIVE counts only
      at attempt 2 (the one extension is used, so the rule is exhausted); any other verdict does not count. An
      attempt-2 receipt counts only with exactly one attempt-1 receipt of that part listed too (7.1: every attempt
      is reported) whose rows are exactly the rows attempt 2 carries over, with equal statuses (attempt1.status).
      v1.0 accepted any PASS receipt listed under G2, so a lone G2-RDF PASS, or a G1 receipt, read as G2 PASS.
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_GS = _HERE / "aa_gate_score.py"
GATE_SCORE_SHA256 = "ab0942d1bf450ab304aae0f81a3826b2e69a9d9894df682b68633e34bf084319"


def _sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if _sha256_file(_GS) != GATE_SCORE_SHA256:
    raise SystemExit(f"aa_gate_score.py sha256 mismatch: this scorer is pinned to {GATE_SCORE_SHA256[:16]}...")
_gspec = importlib.util.spec_from_file_location("aa_gate_score", _GS)
G = importlib.util.module_from_spec(_gspec)
_gspec.loader.exec_module(G)

SCORER_VERSION = "aa_m4_score/1.1"
CONFIGS = ("w7018/nvt", "ddao/nvt")
VERDICTS = ("OK", "FAILED", "TIMEOUT", "NOT_RUN_BUDGET")
MIN_WALL_S = 30.0
POWER_TOL_W = 0.5
MIN_RATE = 0.73
MIN_SAMPLES = 22
MAX_GAP_S = 5.0
SEQ_TOL_S = 1.0
BUSY_UTIL = 50.0
PRINTED_TOL = 0.005
PHYS_FIELDS = ("water_mode", "pme_mode", "ewald_mode", "plain_step", "nstlist", "prune_stride", "rlist_outer",
               "rlist_inner", "rlist_outer_sw", "natoms", "ndof", "dt")
LINK_FIELDS_G0 = ("water_mode", "pme_mode", "ewald_mode", "rlist_outer", "rlist_inner")
CADENCE_KEYS = ("nstcalcenergy", "nstenergy", "nstlog", "nsttcouple", "nstcomm", "xtc_group", "xtc_every")
VALUE_FREE_FLAGS = ("-nsteps", "-resetstep", "-s")
THROTTLE_BITS = ((0x4, "sw_power_cap"), (0x8, "hw_slowdown"), (0x20, "sw_thermal_slowdown"),
                 (0x40, "hw_thermal_slowdown"), (0x80, "hw_power_brake_slowdown"))
REQ_ALL = ("id", "config", "arm", "rep", "order_index", "verdict")
REQ_RUN = ("t0_utc", "t1_utc", "dir", "argv", "env", "cadence", "nvml_before", "nvml_after")
REQ_ARM = {"stock": ("tpr_sha256",), "engine": ("engine_bin",)}
CLAIM_NEEDS = {"w7018/nvt": ("G0", "G0-T", "G1-NVE", "G1-NVT"),
               "ddao/nvt": ("G0", "G0-T", "G1-NVE", "G1-NVT", "G1-NPT", "G2")}
G2_PARTS = ("G2-NVT", "G2-NPT", "G2-RDF")
EXIT = {"OK": 0, "BLOCKED": 3}


def _conventions():
    doc = __doc__.split("Conventions", 1)[1]
    out, key = {}, None
    for line in doc.splitlines():
        m = re.match(r"^\s{2}(M\d+)\s+(.*)$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(2).strip()
        elif key and line.startswith("      "):
            out[key] += " " + line.strip()
    return out


CONVENTIONS = _conventions()


def meta(argv):
    return dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), gate_score_sha256=GATE_SCORE_SHA256,
                spec_sha256=G.SPEC_SHA256, conventions=CONVENTIONS, argv=list(argv),
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def _bytes_any(p):
    b = Path(p).read_bytes()
    return gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b


def _text_any(p):
    return _bytes_any(p).decode(errors="replace")


def _elf_sha(p, cache):
    k = str(Path(p).resolve())
    if k not in cache:
        cache[k] = hashlib.sha256(_bytes_any(p)).hexdigest()
    return cache[k]


def utc_epoch(s):
    d = datetime.fromisoformat(str(s).strip().replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def nvsmi_epoch(s):
    try:
        return datetime.strptime(str(s).strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def num(v):
    if isinstance(v, bool):
        return None
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def f32eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and np.float32(a) == np.float32(b)
    return a == b


def field_problems(obj, ref, fields, what):
    """Fields absent from obj or ref, and fields that differ (floats at float32)."""
    out = []
    lack = [f for f in fields if f not in obj]
    rlack = [f for f in fields if f not in ref]
    if lack:
        out.append(f"{what} lacks {lack}")
    if rlack:
        out.append(f"the gated summary lacks {rlack}")
    dif = [f for f in fields if f in obj and f in ref and not f32eq(obj[f], ref[f])]
    if dif:
        out.append(f"{what} differs from the gated configuration in {dif}")
    return out


def nvml_limit(d):
    if not isinstance(d, dict):
        return None
    for k in ("enforced_w", "limit_w", "enforced.power.limit", "power.limit"):
        if num(d.get(k)) is not None:
            return num(d.get(k))
    return None


def norm_argv(argv):
    out, skip = [], False
    for x in argv:
        if skip:
            out.append("<value>")
            skip = False
            continue
        out.append(str(x))
        skip = str(x) in VALUE_FREE_FLAGS
    return out


# ---------------------------------------------------------------------------------------------------------------
# Raw inputs
# ---------------------------------------------------------------------------------------------------------------
def load_telemetry(path):
    lines = _text_any(path).splitlines()
    head = [h.strip() for h in lines[0].split(",")] if lines else []
    rows, bad = [], 0
    for ln in lines[1:]:
        vals = [v.strip() for v in ln.split(",")]
        t = nvsmi_epoch(vals[0]) if head and head[0] == "timestamp" and len(vals) == len(head) else None
        if t is None:
            bad += 1
            continue
        r = dict(zip(head, vals))
        r["_t"] = t
        rows.append(r)
    rows.sort(key=lambda r: r["_t"])
    return head, rows, bad


def window_stats(rows, t0, t1):
    w = [r for r in rows if t0 <= r["_t"] <= t1]
    edges = [t0] + [r["_t"] for r in w] + [t1]
    key = "enforced.power.limit" if any(num(r.get("enforced.power.limit")) is not None for r in w) else "power.limit"
    lims = [num(r.get(key)) for r in w if num(r.get(key)) is not None]
    busy = [r for r in w if (num(r.get("utilization.gpu")) or 0.0) >= BUSY_UTIL]

    def med(rs, k):
        v = [num(r.get(k)) for r in rs if num(r.get(k)) is not None]
        return float(statistics.median(v)) if v else None

    thr = {}
    for bit, name in THROTTLE_BITS:
        n = 0
        for r in w:
            try:
                n += bool(int(str(r.get("clocks_throttle_reasons.active", "")).strip(), 16) & bit)
            except ValueError:
                pass
        thr[name] = n / len(w) if w else None
    temps = [num(r.get("temperature.gpu")) for r in w if num(r.get("temperature.gpu")) is not None]
    return dict(samples=len(w), window_s=t1 - t0, max_gap_s=max(b - a for a, b in zip(edges, edges[1:])),
                limit_key=key, limits=sorted(set(lims)), busy_samples=len(busy),
                busy_sm_mhz=med(busy, "clocks.sm"), busy_mem_mhz=med(busy, "clocks.mem"),
                busy_draw_w=med(busy, "power.draw"), temp_max_c=max(temps) if temps else None,
                throttle_fraction=thr)


def stock_log(path, argv):
    txt = _text_any(path)
    reset = re.findall(r"^step (\d+): resetting all time and cycle counters", txt, re.M)
    tline = re.findall(r"^\s*Time:\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*$", txt, re.M)
    perf = re.findall(r"^Performance:\s+([0-9.eE+-]+)", txt, re.M)
    dts = re.findall(r"^\s+dt\s+=\s+([0-9.eE+-]+)\s*$", txt, re.M)
    over = re.findall(r"Overriding nsteps with value passed on the command line: (\d+) steps", txt)
    ver = re.findall(r"^GROMACS version:\s+(\S+)", txt, re.M)
    pme = [ln.strip()[:120] for ln in txt.splitlines()
           if re.search(r"optimal pme grid|pme grid .* cost|PME tun", ln, re.I)]
    a = [str(x) for x in argv]
    probs = []
    try:
        nsteps, rstep = int(a[a.index("-nsteps") + 1]), int(a[a.index("-resetstep") + 1])
    except (ValueError, IndexError):
        return dict(problems=["argv lacks -nsteps or -resetstep"])
    if len(reset) != 1 or int(reset[0]) != rstep:
        probs.append(f"md.log reset lines {reset} != -resetstep {rstep}")
    if len(tline) != 1:
        probs.append(f"{len(tline)} 'Time:' lines")
    if not dts:
        probs.append("no input dt line")
    if over and int(over[0]) != nsteps:
        probs.append(f"md.log nsteps override {over[0]} != -nsteps {nsteps}")
    if not re.search(r"^Finished mdrun", txt, re.M):
        probs.append("no 'Finished mdrun' line")
    out = dict(log_sha256=hashlib.sha256(txt.encode()).hexdigest(), gromacs_version=ver[0] if ver else None,
               nsteps=nsteps, resetstep=rstep, pme_tuning_lines=pme, problems=probs)
    if probs:
        return out
    wall, dt = float(tline[0][1]), float(dts[0])
    meas = nsteps - int(reset[0])
    nsd = meas * dt / 1000.0 * 86400.0 / wall
    pr = float(perf[-1]) if perf else None
    out.update(measured_steps=meas, dt_ps=dt, measured_wall_s=wall, ns_day=nsd, ns_day_printed=pr,
               printed_flag=bool(pr is not None and abs(pr / nsd - 1.0) > PRINTED_TOL))
    return out


def engine_summary(path):
    sm = json.loads(Path(path).read_text())
    probs = []
    if sm.get("mode") != "bench":
        probs.append(f"run_summary mode {sm.get('mode')!r} != 'bench'")
    for k in ("meas_steps", "wall_s", "dt"):
        if num(sm.get(k)) is None:
            probs.append(f"run_summary lacks {k}")
    out = dict(summary_sha256=_sha256_file(path), physics={k: sm[k] for k in PHYS_FIELDS if k in sm},
               problems=probs)
    if probs:
        return out
    meas, wall, dt = int(sm["meas_steps"]), float(sm["wall_s"]), float(sm["dt"])
    nsd = meas * dt / 1000.0 * 86400.0 / wall
    pr = num(sm.get("ns_per_day"))
    out.update(measured_steps=meas, dt_ps=dt, measured_wall_s=wall, ns_day=nsd, ns_day_printed=pr,
               printed_flag=bool(pr is not None and abs(pr / nsd - 1.0) > PRINTED_TOL))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------
def _kv(items):
    out = {}
    for it in items or []:
        k, _, v = str(it).partition("=")
        if not v:
            raise SystemExit(f"expected config=value, got {it!r}")
        out[k] = v
    return out


def _stock_log_path(d):
    return next((d / n for n in ("md.log", "md.log.gz", "leg.log", "leg.log.gz") if (d / n).is_file()), None)


def score(a):
    root = Path(a.root)
    blocked = []
    res = json.loads(Path(a.results).read_text())
    legs = res.get("legs") if isinstance(res, dict) else None
    if not isinstance(legs, list) or not legs:
        blocked.append("m4_results.json has no 'legs' list")
        legs = []
    if any(not isinstance(L, dict) for L in legs):
        blocked.append("a leg record is not an object")
        legs = [L for L in legs if isinstance(L, dict)]
    for L in legs:
        miss = [k for k in REQ_ALL if k not in L]
        if not miss and L["verdict"] != "NOT_RUN_BUDGET":
            miss += [k for k in REQ_RUN + REQ_ARM.get(L["arm"], ()) if k not in L]
        if miss:
            blocked.append(f"leg {L.get('id', '?')}: missing {miss}")
        elif L["verdict"] not in VERDICTS or L["arm"] not in REQ_ARM or L["config"] not in CONFIGS:
            blocked.append(f"leg {L['id']}: verdict/arm/config out of vocabulary")
    if len({L.get("order_index") for L in legs}) != len(legs):
        blocked.append("order_index values are not unique")
    tel_p = next((root / "telemetry" / n for n in ("gpu.csv", "gpu.csv.gz") if (root / "telemetry" / n).is_file()),
                 None)
    if tel_p is None:
        blocked.append("no telemetry/gpu.csv[.gz]")
    gated, gsum, grec = _kv(a.gated), _kv(a.gated_summary), _kv(a.gate_records)
    m0 = json.loads(Path(a.m0_results).read_text())
    if not blocked:
        for L in legs:
            if L["verdict"] == "NOT_RUN_BUDGET":
                continue
            if L["arm"] == "engine" and not (root / L["engine_bin"]).is_file():
                blocked.append(f"leg {L['id']}: engine_bin {L['engine_bin']} not found")
            if L["verdict"] != "OK":
                continue
            d = root / L["dir"]
            if L["arm"] == "stock" and _stock_log_path(d) is None:
                blocked.append(f"leg {L['id']}: no md.log")
            elif L["arm"] == "engine" and not (d / "run_summary.json").is_file():
                blocked.append(f"leg {L['id']}: no run_summary.json")
    rec = dict(_meta=meta(a.argv), inputs=dict(results_sha256=_sha256_file(a.results),
                                               m0_results_sha256=_sha256_file(a.m0_results)), blocked=blocked)
    if blocked:
        rec["verdict"] = "BLOCKED"
        return rec
    head, tel, bad = load_telemetry(tel_p)
    cache = {}
    rec["inputs"].update(telemetry_sha256=_sha256_file(tel_p), telemetry_fields=head, telemetry_bad_rows=bad)
    rows = {}
    for L in sorted(legs, key=lambda x: x["order_index"]):
        r = {k: L[k] for k in REQ_ALL}
        if L["verdict"] != "NOT_RUN_BUDGET":
            t0, t1 = utc_epoch(L["t0_utc"]), utc_epoch(L["t1_utc"])
            r.update(t0=t0, t1=t1, telemetry=window_stats(tel, t0, t1), cadence=L["cadence"],
                     nvml_before_limit_w=nvml_limit(L["nvml_before"]), nvml_after_limit_w=nvml_limit(L["nvml_after"]))
            if L["arm"] == "engine":
                bp = root / L["engine_bin"]
                r["engine_bin"] = dict(path=L["engine_bin"], file_sha256=_sha256_file(bp),
                                       elf_sha256=_elf_sha(bp, cache),
                                       recorded_elf_sha256=L.get("engine_elf_sha256"))
        if L["verdict"] == "OK":
            d = root / L["dir"]
            if L["arm"] == "stock":
                r["stock"] = stock_log(_stock_log_path(d), L["argv"])
            else:
                r["engine"] = engine_summary(d / "run_summary.json")
            r["scorable"] = not (r.get("stock") or r.get("engine"))["problems"]
        rows[L["id"]] = r
    rec["legs"] = list(rows.values())
    m0_legs = m0.get("legs", [])
    m0_arms = (m0.get("summary") or {}).get("arms", {})
    timed = [r for r in rows.values() if "t0" in r]
    rec["configs"] = {}
    for cfg in CONFIGS:
        CL = sorted([L for L in legs if L["config"] == cfg], key=lambda x: x["order_index"])
        if not CL:
            continue
        R = [rows[L["id"]] for L in CL]
        cond = {}
        # V1
        ok = {arm: [r for r in R if r["arm"] == arm and r["verdict"] == "OK" and r.get("scorable")]
              for arm in ("stock", "engine")}
        reps = sorted({int(L["rep"]) for L in CL})
        exp = []
        for rp in range(1, max(reps) + 1):
            exp += [(rp, "stock"), (rp, "engine")] if rp % 2 == 1 else [(rp, "engine"), (rp, "stock")]
        got = [(int(L["rep"]), L["arm"]) for L in CL]
        mine = [r for r in R if "t0" in r]
        inc = all(b["t0"] >= a_["t1"] - SEQ_TOL_S for a_, b in zip(mine, mine[1:])) and all(
            r["t1"] > r["t0"] for r in mine)
        clash = sorted({r["id"] for r in mine for o in timed if o["id"] != r["id"]
                        and o["t0"] < r["t1"] - SEQ_TOL_S and r["t0"] < o["t1"] - SEQ_TOL_S})
        v1 = len(ok["stock"]) >= 3 and len(ok["engine"]) >= 3 and got == exp and inc and not clash
        cond["V1"] = dict(status="PASS" if v1 else "FAIL", ok_stock=len(ok["stock"]), ok_engine=len(ok["engine"]),
                          order=got, expected=exp, increasing=inc, overlapping=clash)
        # V2
        short = [r["id"] for r in ok["stock"] + ok["engine"]
                 if (r.get("stock") or r.get("engine"))["measured_wall_s"] < MIN_WALL_S]
        cond["V2"] = dict(status="FAIL" if short else "PASS", short_legs=short, min_wall_s=MIN_WALL_S)
        # V3
        lims = []
        for r in mine:
            lims += r["telemetry"]["limits"]
            lims += [v for v in (r["nvml_before_limit_w"], r["nvml_after_limit_w"]) if v is not None]
        v3 = bool(lims) and max(lims) - min(lims) <= POWER_TOL_W
        cond["V3"] = dict(status="PASS" if v3 else "FAIL", limits_w=sorted(set(lims)), tol_w=POWER_TOL_W)
        # V4
        thin = []
        for r in mine:
            ts = r["telemetry"]
            need = max(MIN_SAMPLES, math.ceil(MIN_RATE * ts["window_s"]))
            if ts["samples"] < need or ts["max_gap_s"] > MAX_GAP_S or r["nvml_before_limit_w"] is None \
                    or r["nvml_after_limit_w"] is None:
                thin.append(dict(id=r["id"], samples=ts["samples"], need=need, max_gap_s=ts["max_gap_s"],
                                 nvml_before=r["nvml_before_limit_w"], nvml_after=r["nvml_after_limit_w"]))
        cond["V4"] = dict(status="FAIL" if thin else "PASS", legs=thin)
        # V5
        sysname, ens = cfg.split("/")
        refs = [m for m in m0_legs if m.get("arm") == "nt" and m.get("system") == sysname and m.get("ens") == ens]
        v5p = [] if refs else ["no AA-M0 nt leg for this config"]
        for L in CL:
            if L["arm"] != "stock" or L["verdict"] == "NOT_RUN_BUDGET":
                continue
            for m in refs:
                if L["tpr_sha256"] != m.get("tpr_sha256"):
                    v5p.append(f"{L['id']}: tpr_sha256 differs from {m.get('id')}")
                if norm_argv(L["argv"]) != norm_argv(m.get("argv", [])):
                    v5p.append(f"{L['id']}: argv differs from {m.get('id')}")
                if dict(L["env"]) != dict(m.get("env", {})):
                    v5p.append(f"{L['id']}: env differs from {m.get('id')}")
        cond["V5"] = dict(status="FAIL" if v5p else "PASS", problems=sorted(set(v5p)),
                          m0_refs=[m.get("id") for m in refs])
        # V6
        v6p = []
        g_sha = gated.get(cfg)
        eb = [r for r in mine if r["arm"] == "engine"]
        elfs = sorted({r["engine_bin"]["elf_sha256"] for r in eb})
        if g_sha is None:
            v6p.append("no --gated ELF SHA-256 for this config")
        for r in eb:
            if g_sha is not None and r["engine_bin"]["elf_sha256"] != g_sha:
                v6p.append(f"{r['id']}: shipped ELF differs from the gated ELF")
            rs = r["engine_bin"]["recorded_elf_sha256"]
            if rs is not None and rs != r["engine_bin"]["elf_sha256"]:
                v6p.append(f"{r['id']}: recorded engine_elf_sha256 differs from the shipped file's ELF")
        gs = None
        if cfg not in gsum:
            v6p.append("no --gated-summary for this config")
        else:
            gs = json.loads(Path(gsum[cfg]).read_text())
            for r in ok["engine"]:
                v6p += [f"{r['id']}: {x}" for x in field_problems(r["engine"]["physics"], gs, PHYS_FIELDS,
                                                                  "run_summary")]
        cads = [json.dumps({k: L["cadence"].get(k) for k in CADENCE_KEYS}, sort_keys=True) for L in CL
                if L["verdict"] != "NOT_RUN_BUDGET"]
        if len(set(cads)) != 1:
            v6p.append("legs record different output cadences")
        nulls = [k for k in CADENCE_KEYS if cads and json.loads(cads[0])[k] is None]
        if nulls:
            v6p.append(f"cadence lacks {nulls}")
        cond["V6"] = dict(status="FAIL" if v6p else "PASS", problems=sorted(set(v6p)), engine_elfs=elfs,
                          gated=g_sha)
        of_record = all(c["status"] == "PASS" for c in cond.values())
        E = [r["engine"]["ns_day"] for r in ok["engine"]]
        S = [r["stock"]["ns_day"] for r in ok["stock"]]
        head_ = dict(n_engine=len(E), n_stock=len(S))
        if E and S:
            cap = ", ".join(f"{x:.1f}" for x in sorted(set(round(x, 1) for x in cond["V3"]["limits_w"])))
            head_.update(median_engine=float(statistics.median(E)), median_stock=float(statistics.median(S)),
                         min_engine=min(E), max_engine=max(E), min_stock=min(S), max_stock=max(S),
                         speedup=float(statistics.median(E) / statistics.median(S)), conservative=min(E) / max(S),
                         label=f"Track A, {cfg}, power cap {cap} W")
        paired = {}
        for rp in reps:
            e = [r for r in ok["engine"] if int(r["rep"]) == rp]
            s = [r for r in ok["stock"] if int(r["rep"]) == rp]
            if e and s:
                paired[str(rp)] = e[0]["engine"]["ns_day"] / s[0]["stock"]["ns_day"]
        pv = list(paired.values())
        desc = dict(paired_ratios=paired, paired_median=float(statistics.median(pv)) if pv else None,
                    paired_min=min(pv) if pv else None, paired_max=max(pv) if pv else None,
                    printed_flags=[r["id"] for r in ok["stock"] + ok["engine"]
                                   if (r.get("stock") or r.get("engine")).get("printed_flag")])
        ce = [r["telemetry"]["busy_sm_mhz"] for r in ok["engine"] if r["telemetry"]["busy_sm_mhz"] is not None]
        cs = [r["telemetry"]["busy_sm_mhz"] for r in ok["stock"] if r["telemetry"]["busy_sm_mhz"] is not None]
        if ce and cs:
            desc["busy_sm_clock_ratio_engine_over_stock"] = float(statistics.median(ce) / statistics.median(cs))
        m0nt = m0_arms.get(f"{cfg}/nt", {}).get("median_ns_day")
        if S and m0nt:
            desc["stock_vs_m0_nt"] = dict(m4_median=float(statistics.median(S)), m0_median=m0nt,
                                          ratio=float(statistics.median(S)) / m0nt, note="different cap: descriptive")
        claim = dict(status="not evaluated")
        if cfg in grec:
            claim = claim_status(cfg, grec[cfg], elfs[0] if len(elfs) == 1 else None, gs, of_record, cache)
        rec["configs"][cfg] = dict(conditions=cond, of_record=of_record,
                                   headline_status="of record" if of_record else "descriptive, conditions not met",
                                   headline=head_, descriptive=desc, claim=claim,
                                   comparator="AA-M0 9.2 fastest stock configuration (nt), same-boot replay; the "
                                              "ranking rests on AA-M0 (GRAPH-unset not re-run)")
    rec["verdict"] = "SCORED"
    return rec


def _link(k, e, timed_elf, gs, cache):
    """One required receipt: (info, reasons). M9; the G2 parts are decided together in _g2_reasons (M10)."""
    rp = e.get("receipt") if isinstance(e, dict) else None
    if not rp or not Path(rp).is_file():
        return dict(entry=e), [f"{k}: receipt file missing"]
    r = json.loads(Path(rp).read_text())
    v = r.get("verdict")
    info = dict(receipt=rp, sha256=_sha256_file(rp), verdict=v)
    if k == "G2":
        att = r.get("attempt", 1)
        info.update(gate=r.get("gate"), attempt=att)
        why = []
        if r.get("gate") not in G2_PARTS:
            why.append(f"G2: {Path(rp).name} is not a G2 part receipt (gate {r.get('gate')!r})")
        if type(att) is not int or att not in (1, 2):
            why.append(f"G2: {Path(rp).name} has attempt {att!r} (only 1 or 2)")
        return info, why
    why = [] if v == "PASS" else [f"{k} verdict {v}"]
    if not e.get("run_root"):
        return info, why + [f"{k}: the records entry has no run_root"]
    D = Path(e["run_root"])
    bp = next((D / "bin" / n for n in ("aa_md_cli.gz", "aa_md_cli") if (D / "bin" / n).is_file()), None)
    if bp is None:
        why.append(f"{k}: run_root has no bin/aa_md_cli[.gz]")
    else:
        info["run_elf_sha256"] = _elf_sha(bp, cache)
        if info["run_elf_sha256"] != timed_elf:
            why.append(f"{k}: the gating run's ELF differs from the timed ELF")
    ref = gs if isinstance(gs, dict) else {}
    if gs is None:
        why.append(f"{k}: no gated summary to compare the configuration with")
    if k == "G0":
        p = D / e["engine_json"] if e.get("engine_json") else None
        if p is None or not p.is_file():
            why.append(f"{k}: engine_json missing")
        else:
            if _sha256_file(p) != r.get("engine_json_sha256"):
                why.append(f"{k}: engine_json is not the file the receipt scored")
            why += [f"{k}: {x}" for x in field_problems(json.loads(_text_any(p)), ref, LINK_FIELDS_G0,
                                                         "engine JSON")]
    elif k == "G0-T":
        files = {}
        for rel in e.get("spot_jsons") or []:
            p = D / rel
            if p.is_file():
                files[_sha256_file(p)] = p
            else:
                why.append(f"{k}: spot JSON {rel} missing")
        spots = r.get("spots") or []
        if len(spots) < 3:
            why.append(f"{k}: the receipt lists {len(spots)} spots")
        for s in spots:
            sp = Path(str(s.get("path", "")))
            if not sp.is_file() or _sha256_file(sp) != s.get("sha256"):
                why.append(f"{k}: per-spot receipt {sp.name} missing or altered")
                continue
            ej = json.loads(sp.read_text()).get("engine_json_sha256")
            if ej not in files:
                why.append(f"{k}: per-spot receipt {sp.name} cites an engine JSON outside spot_jsons")
            else:
                why += [f"{k}: {x}" for x in field_problems(json.loads(_text_any(files[ej])), ref, LINK_FIELDS_G0,
                                                             f"spot JSON {files[ej].name}")]
    else:
        p = D / e["run_summary"] if e.get("run_summary") else None
        if p is None or not p.is_file():
            why.append(f"{k}: run_summary missing")
        else:
            if _sha256_file(p) != (r.get("engine_summary") or {}).get("sha256"):
                why.append(f"{k}: run_summary is not the file the receipt scored")
            why += [f"{k}: {x}" for x in field_problems(json.loads(p.read_text()), ref, PHYS_FIELDS, "run_summary")]
        b = ((r.get("addendum2") or {}).get("engine_bin") or {}).get("sha256_binary")
        if b != timed_elf:
            why.append(f"{k}: the receipt's engine binary differs from the timed ELF")
    return info, why


def _g2_reasons(infos):
    """M10: decide each G2 part from every listed receipt of it."""
    def st(x):
        return x.get("status") if isinstance(x, dict) else None

    why, by = [], {}
    for i in infos:
        if i.get("gate") in G2_PARTS and type(i.get("attempt")) is int and i["attempt"] in (1, 2):
            by.setdefault(i["gate"], []).append(i)
    for part in G2_PARTS:
        L = by.get(part, [])
        if not L:
            why.append(f"G2: no {part} receipt")
            continue
        top = max(i["attempt"] for i in L)
        dec = [i for i in L if i["attempt"] == top]
        if len(dec) != 1:
            why.append(f"G2: {part} has {len(dec)} receipts at attempt {top}")
            continue
        d = dec[0]
        if top == 2:
            a1 = [i for i in L if i["attempt"] == 1]
            if len(a1) != 1:
                why.append(f"G2: {part} attempt 2 needs exactly one listed attempt-1 receipt (7.1), found {len(a1)}")
                continue
            r2 = json.loads(Path(d["receipt"]).read_text()).get("rows") or {}
            r1 = json.loads(Path(a1[0]["receipt"]).read_text()).get("rows") or {}
            carried = {k: st(row.get("attempt1")) for k, row in r2.items() if isinstance(row, dict) and "attempt1" in row}
            bad = sorted(set(carried) ^ set(r1)) + sorted(k for k in set(carried) & set(r1) if st(r1[k]) != carried[k])
            if bad:
                why.append(f"G2: {part} attempt 2 does not extend the listed attempt-1 receipt (rows {bad})")
                continue
        v = d.get("verdict")
        if v == "PASS" or (v == "INCONCLUSIVE" and top == 2):
            continue
        why.append(f"G2: {part} INCONCLUSIVE at attempt 1; the extension rule is not exhausted (7.1)"
                   if v == "INCONCLUSIVE" else f"G2: {part} verdict {v}")
    return why


def claim_status(cfg, path, timed_elf, gs, of_record, cache):
    recs = json.loads(Path(path).read_text())
    why = [] if of_record else ["headline not of record"]
    if timed_elf is None:
        why.append("the config's engine legs do not share one ELF")
    got = {}
    R = recs.get("receipts") or {}
    for k in CLAIM_NEEDS[cfg]:
        ents = R.get(k)
        ents = [ents] if isinstance(ents, dict) else (ents or [])
        if not ents:
            why.append(f"no {k} receipt")
            continue
        for e in ents:
            info, w = _link(k, e, timed_elf, gs, cache)
            got.setdefault(k, []).append(info)
            why += w
        if k == "G2":
            why += _g2_reasons(got[k])
    res = dict(status="not claimable" if why else "claimable", reasons=why, receipts=got, timed_elf=timed_elf)
    if "g2_extension_exhausted" in recs:
        res["notes"] = ["g2_extension_exhausted is retired in v1.1 and ignored: exhaustion is read from each G2 "
                        "receipt's attempt (M10)"]
    return res


def cmd_score(a):
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rec = score(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=float))
    brief = {c: dict(of_record=v["of_record"], speedup=v["headline"].get("speedup"),
                     failing=[k for k, x in v["conditions"].items() if x["status"] != "PASS"],
                     claim=v["claim"]["status"]) for c, v in rec.get("configs", {}).items()}
    print(json.dumps(dict(verdict=rec["verdict"], blocked=rec["blocked"], configs=brief), indent=1))
    return EXIT["BLOCKED"] if rec["verdict"] == "BLOCKED" else EXIT["OK"]


# ---------------------------------------------------------------------------------------------------------------
# Selftest (fakes only; no engine or GROMACS run)
# ---------------------------------------------------------------------------------------------------------------
T_START = datetime(2026, 12, 20, 15, 0, 0, tzinfo=timezone.utc).timestamp()
DT32 = float(np.float32(0.002))
CAD = {"w7018/nvt": dict(nstcalcenergy=1000, nstenergy=5000, nstlog=50000, nsttcouple=100, nstcomm=100,
                         xtc_group="none", xtc_every=0),
       "ddao/nvt": dict(nstcalcenergy=1000, nstenergy=5000, nstlog=50000, nsttcouple=100, nstcomm=100,
                        xtc_group="DT2_SOLUTE", xtc_every=1000)}
_P = dict(water_mode="full", pme_mode="fft52", ewald_mode="lut1536", plain_step=True, nstlist=25, prune_stride=5,
          rlist_outer=1.4600000381469727, rlist_inner=1.2549999952316284, rlist_outer_sw=1.559999942779541, dt=DT32)
PHYS = {"w7018/nvt": dict(_P, natoms=21054, ndof=42105), "ddao/nvt": dict(_P, natoms=21089, ndof=42188)}
TPR = {"w7018/nvt": "a" * 64, "ddao/nvt": "b" * 64}
ELF = {"w7018/nvt": b"\x7fELF-fake-aa_md_cli-w7018-build-" + b"w" * 64,
       "ddao/nvt": b"\x7fELF-fake-aa_md_cli-ddao-build-" + b"d" * 64}


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _m0_argv(cfg, nsteps, rstep):
    s = cfg.split("/")[0]
    return ["gmx", "mdrun", "-s", f"/vm/work/{s}/nvt.tpr", "-deffnm", "leg", "-nsteps", str(nsteps), "-ntomp", "16",
            "-ntmpi", "1", "-pin", "on", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu", "-bonded",
            "gpu", "-notunepme", "-noconfout", "-resetstep", str(rstep)]


def _md_log(nsteps, rstep, wall, printed=None):
    nsd = (nsteps - rstep) * 0.002 / 1000.0 * 86400.0 / wall
    pr = nsd if printed is None else printed
    return "\n".join([
        "GROMACS version:     2026.4-fake", "Input Parameters:", "   dt                             = 0.002",
        "   nstcalcenergy                  = 1000",
        f"Overriding nsteps with value passed on the command line: {nsteps} steps, {nsteps * 0.002:g} ps",
        f"step {rstep}: resetting all time and cycle counters", "",
        "               Core t (s)   Wall t (s)        (%)",
        f"       Time:      {wall * 16:.3f}       {wall:.3f}     1600.0", "                 (ns/day)    (hour/ns)",
        f"Performance:     {pr:.3f}        {24.0 / pr:.3f}        0.160          131.876",
        "Finished mdrun on rank 0 Sun Dec 20 15:00:00 2026", ""])


def _fake(base, mut=None):
    """A fake M4 outbox: config-blocked ABBA (all W7018 reps, then all DDAO reps), 1 Hz telemetry at 220 W, one
    shipped gated ELF per config."""
    mut = mut or {}
    root = base / "outbox"
    (root / "telemetry").mkdir(parents=True)
    for cfg in CONFIGS:
        s = cfg.split("/")[0]
        (root / "bin" / s).mkdir(parents=True)
        elf = ELF[cfg] + (b"!" if s in mut.get("bin_other", ()) else b"")
        (root / "bin" / s / "aa_md_cli.gz").write_bytes(gzip.compress(elf))
    rates = {("w7018/nvt", "stock"): [1000.0, 1010.0, 995.0], ("w7018/nvt", "engine"): [2000.0, 2050.0, 1980.0],
             ("ddao/nvt", "stock"): [1000.0, 1100.0, 900.0], ("ddao/nvt", "engine"): [1400.0, 1500.0, 2100.0]}
    legs, t, k = [], T_START, 0
    for cfg in CONFIGS:
        s = cfg.split("/")[0]
        for rp in (1, 2, 3):
            for arm in (("stock", "engine") if rp % 2 == 1 else ("engine", "stock")):
                lid = f"{k:02d}_{s}_{arm}_r{rp}"
                L = dict(id=lid, config=cfg, arm=arm, rep=rp, order_index=k, verdict="OK", dir=f"legs/{lid}",
                         env={"GMX_CUDA_GRAPH": "1"} if arm == "stock" else {"GMX5X_AA_WATER_MODE": "full"},
                         cadence=dict(CAD[cfg]), nvml_before=dict(enforced_w=220.0, sm_mhz=210),
                         nvml_after=dict(enforced_w=220.0, sm_mhz=2700))
                d = root / L["dir"]
                d.mkdir(parents=True)
                rate = rates[(cfg, arm)][rp - 1]
                if arm == "stock":
                    wall = mut.get("stock_wall", {}).get(lid, 210000 * 0.002 / 1000.0 * 86400.0 / rate)
                    L.update(argv=_m0_argv(cfg, 250000, 40000), tpr_sha256=TPR[cfg])
                    (d / "md.log").write_text(_md_log(250000, 40000, wall, printed=mut.get("printed", {}).get(lid)))
                else:
                    meas = 400000
                    wall = meas * DT32 / 1000.0 * 86400.0 / rate
                    sm = dict(GMX5X_AA_TRACK="A", mode="bench", nsteps=401000, meas_steps=meas, wall_s=wall,
                              ns_per_day=rate, audit_enabled=False, **PHYS[cfg])
                    sm.update(mut.get("phys", {}).get(lid, {}))
                    for f in mut.get("phys_drop", {}).get(lid, ()):
                        sm.pop(f)
                    (d / "run_summary.json").write_text(json.dumps(sm))
                    L.update(argv=["{MD}", "--mode", "bench"], engine_bin=f"bin/{s}/aa_md_cli.gz",
                             engine_elf_sha256=hashlib.sha256(ELF[cfg]).hexdigest())
                t0 = t
                t1 = t0 + wall + 6.0
                L.update(t0_utc=_iso(t0), t1_utc=_iso(t1))
                if lid in mut.get("leg", {}):
                    mut["leg"][lid](L)
                legs.append(L)
                t = t1 + 3.0
                k += 1
    rows, tt = [], T_START - 5.0
    while tt <= t + 5.0:
        lim = 220.0
        for (lo, hi, w) in mut.get("cap", []):
            if lo <= tt <= hi:
                lim = w
        rows.append((tt, lim))
        tt += 1.0
    for (lo, hi) in mut.get("gaps", []):
        rows = [r for r in rows if not (lo <= r[0] <= hi)]
    hdr = "timestamp,power.draw,power.limit,enforced.power.limit,clocks.sm,clocks.gr,clocks.mem,temperature.gpu," \
          "clocks_throttle_reasons.active,utilization.gpu,pstate"
    lines = [hdr] + [f"{datetime.fromtimestamp(r[0], timezone.utc).strftime('%Y/%m/%d %H:%M:%S.%f')[:-3]},219.5,"
                     f"{r[1]:.2f},{r[1]:.2f},2700,2700,10501,61,0x0000000000000004,99,P2" for r in rows]
    (root / "telemetry" / "gpu.csv").write_text("\n".join(lines) + "\n")
    for (lid, f) in mut.get("drop_fields", []):
        for L in legs:
            if L["id"] == lid:
                L.pop(f, None)
    (root / "m4_results.json").write_text(json.dumps(dict(schema="vera.aa.m4_results/1", legs=legs)))
    m0 = dict(legs=[], summary=dict(arms={"w7018/nvt/nt": dict(median_ns_day=1082.705),
                                          "ddao/nvt/nt": dict(median_ns_day=1049.611)}))
    for cfg in CONFIGS:
        s = cfg.split("/")[0]
        for r_ in (1, 2):
            m0["legs"].append(dict(id=f"m0_{s}_nt_r{r_}", arm="nt", system=s, ens="nvt", tpr_sha256=TPR[cfg],
                                   argv=_m0_argv(cfg, 348000, 116000), env={"GMX_CUDA_GRAPH": "1"}))
    (base / "m0_results.json").write_text(json.dumps(m0))
    for cfg in CONFIGS:
        (base / f"gated_{cfg.split('/')[0]}.json").write_text(json.dumps(dict(mode="g1-nvt", **PHYS[cfg])))
    return root, {c: hashlib.sha256(ELF[c]).hexdigest() for c in CONFIGS}, legs


def _gate_run(base, cfg, mut=None):
    """A fake gating run directory and its receipts for one config; returns the records dict."""
    mut = mut or {}
    s = cfg.split("/")[0]
    D = base / f"gate_{s}" / f"gate_{s}"
    (D / "bin").mkdir(parents=True)
    elf = ELF[cfg] + (b"#rebuild" if mut.get("rebuild") else b"")
    (D / "bin" / "aa_md_cli.gz").write_bytes(gzip.compress(elf))
    rc = base / f"rcpt_{s}"
    rc.mkdir()
    link = {f: PHYS[cfg][f] for f in LINK_FIELDS_G0}
    (D / "g0").mkdir()
    g0j = dict(GMX5X_AA_TRACK="A", **dict(link, **mut.get("g0_fields", {})))
    (D / "g0" / "g0_step0.json").write_text(json.dumps(g0j))
    g0sha = _sha256_file(D / "g0" / "g0_step0.json")
    if mut.get("g0_tamper"):
        (D / "g0" / "g0_step0.json").write_text(json.dumps(dict(g0j, note="edited after scoring")))
    (rc / "g0.json").write_text(json.dumps(dict(verdict="PASS", engine_json_sha256=g0sha)))
    recs = {"G0": [dict(receipt=str(rc / "g0.json"), run_root=str(D), engine_json="g0/g0_step0.json")]}
    ens = ("nve", "nvt") + (("npt",) if s == "ddao" else ())
    for e in ens:
        (D / f"g1_{e}").mkdir()
        sm = dict(GMX5X_AA_TRACK="A", mode=f"g1-{e}", **PHYS[cfg])
        (D / f"g1_{e}" / "run_summary.json").write_text(json.dumps(sm))
        bsha = hashlib.sha256(elf).hexdigest() if not (mut.get("g1_bin_other") == e) else "e" * 64
        (rc / f"g1_{e}.json").write_text(json.dumps(dict(
            verdict="PASS", engine_summary=dict(sha256=_sha256_file(D / f"g1_{e}" / "run_summary.json")),
            addendum2=dict(engine_bin=dict(sha256_binary=bsha)))))
        recs[f"G1-{e.upper()}"] = [dict(receipt=str(rc / f"g1_{e}.json"), run_root=str(D),
                                        run_summary=f"g1_{e}/run_summary.json")]
    spots, sj = [], []
    for st in (99, 124, 249):
        sjd = dict(GMX5X_AA_TRACK="A", step=st, **dict(link, **(mut.get("spot_fields", {}) if st == 124 else {})))
        (D / "g1_nve" / f"spot_{st}.json").write_text(json.dumps(sjd))
        sj.append(f"g1_nve/spot_{st}.json")
        sp = rc / f"spot_{st}_g0t.json"
        sp.write_text(json.dumps(dict(verdict="PASS", step=st,
                                      engine_json_sha256=_sha256_file(D / "g1_nve" / f"spot_{st}.json"))))
        spots.append(dict(path=str(sp), sha256=_sha256_file(sp)))
    (rc / "g0t.json").write_text(json.dumps(dict(verdict="PASS", spots=spots, steps=[99, 124, 249])))
    recs["G0-T"] = [dict(receipt=str(rc / "g0t.json"), run_root=str(D), spot_jsons=sj)]
    if s == "ddao" and not mut.get("no_g2"):
        recs["G2"] = []
        for part in mut.get("g2_parts", G2_PARTS):
            tag = part.lower().replace("-", "_")
            v1 = mut.get("g2_verdicts", {}).get(part, "PASS")
            r1 = dict(gate=part, verdict=v1, rows={"X1": dict(status=v1)})
            if part != "G2-RDF":
                r1["attempt"] = 1
            (rc / f"{tag}_a1.json").write_text(json.dumps(r1))
            if part not in mut.get("g2_drop_attempt1", ()):
                recs["G2"].append(dict(receipt=str(rc / f"{tag}_a1.json")))
            if part in mut.get("g2_attempt2", {}):
                v2 = mut["g2_attempt2"][part]
                carried = "PASS" if part in mut.get("g2_mismatch_a1", ()) else v1
                (rc / f"{tag}_a2.json").write_text(json.dumps(dict(
                    gate=part, attempt=2, verdict=v2, rows={"X1": dict(status=v2, attempt1=dict(status=carried))})))
                recs["G2"].append(dict(receipt=str(rc / f"{tag}_a2.json")))
        if mut.get("g2_extra_g1"):
            recs["G2"].append(dict(receipt=str(rc / "g1_nve.json")))
    out = dict(receipts=recs)
    if mut.get("g2_exhausted"):
        out["g2_extension_exhausted"] = True
    return out


def cmd_selftest(a):
    out_dir = Path(a.out)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    res = {}

    def rec(name, ok, **info):
        res[name] = dict(ok=bool(ok), **info)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info, default=str)[:300]}")

    def run(tag, mut=None, records=None):
        base = out_dir / tag
        base.mkdir()
        root, gated, legs = _fake(base, mut)
        argv = ["score", "--root", str(root), "--results", str(root / "m4_results.json"), "--m0-results",
                str(base / "m0_results.json"), "--out", str(base / "receipt.json")]
        for cfg in CONFIGS:
            s = cfg.split("/")[0]
            argv += ["--gated", f"{cfg}={gated[cfg]}", "--gated-summary", f"{cfg}={base / f'gated_{s}.json'}"]
        for cfg, gm in (records or {}).items():
            p = base / f"records_{cfg.split('/')[0]}.json"
            p.write_text(json.dumps(_gate_run(base, cfg, gm)))
            argv += ["--gate-records", f"{cfg}={p}"]
        rc = main(argv)
        return rc, json.loads((base / "receipt.json").read_text()), legs

    def C(r, cfg):
        return r["configs"][cfg]

    def st(r, cfg, v):
        return C(r, cfg)["conditions"][v]["status"]

    W_, D_ = CONFIGS
    rc, r, legs = run("base")
    rec("M4S1_base_both_of_record", rc == 0 and C(r, W_)["of_record"] and C(r, D_)["of_record"],
        W={k: v["status"] for k, v in C(r, W_)["conditions"].items()},
        D={k: v["status"] for k, v in C(r, D_)["conditions"].items()})

    def rr(rate):  # the md.log prints Wall t to 3 decimals, as GROMACS does; the scorer recomputes from it
        return 0.42 * 86400.0 / round(0.42 * 86400.0 / rate, 3)
    Sw, Sd = [rr(x) for x in (1000.0, 1010.0, 995.0)], [rr(x) for x in (1000.0, 1100.0, 900.0)]
    W, D = C(r, W_), C(r, D_)
    rec("M4S2_headline_ratio_of_medians", abs(W["headline"]["speedup"] - 2000.0 / statistics.median(Sw)) < 1e-9
        and abs(W["headline"]["conservative"] - 1980.0 / max(Sw)) < 1e-9
        and abs(D["headline"]["speedup"] - 1500.0 / statistics.median(Sd)) < 1e-9, W=W["headline"]["speedup"],
        D=D["headline"]["speedup"])
    pr = D["descriptive"]["paired_ratios"]
    rec("M4S3_paired_median_is_descriptive_and_differs", abs(D["descriptive"]["paired_median"] - 1.4) < 1e-9
        and abs(D["headline"]["speedup"] - 1.5) < 1e-9 and abs(pr["3"] - 2100.0 / 900.0) < 1e-9,
        paired=pr, paired_median=D["descriptive"]["paired_median"], headline=D["headline"]["speedup"])
    rec("M4S4_recomputed_ns_day", all(abs(x[k]["ns_day"] - x[k]["ns_day_printed"]) / x[k]["ns_day"] < 1e-4
                                      for x in r["legs"] for k in ("stock", "engine") if k in x), n=len(r["legs"]))
    rec("M4S5_labels_cap_and_comparator", W["headline"]["label"] == "Track A, w7018/nvt, power cap 220.0 W"
        and "rests on AA-M0" in W["comparator"] and len(W["conditions"]["V6"]["engine_elfs"]) == 1
        and W["conditions"]["V6"]["engine_elfs"] != D["conditions"]["V6"]["engine_elfs"], label=W["headline"]["label"])

    def setv(field, value):
        def f(L):
            L[field] = value
        return f

    rc, r, _ = run("v1_engine_failed", dict(leg={"02_w7018_engine_r2": setv("verdict", "FAILED")}))
    rec("M4N1_failed_leg_V1_other_config_unaffected", st(r, W_, "V1") == "FAIL" and C(r, D_)["of_record"]
        and any(x["id"] == "02_w7018_engine_r2" for x in r["legs"]), V1=C(r, W_)["conditions"]["V1"])

    def nrb(L):
        L["verdict"] = "NOT_RUN_BUDGET"
        for k in REQ_RUN + ("tpr_sha256", "engine_bin", "engine_elf_sha256"):
            L.pop(k, None)
    rc, r, _ = run("v1_budget_skip", dict(leg={"10_ddao_stock_r3": nrb}))
    rec("M4N2_budget_skip_stays_in_table_V1", C(r, W_)["of_record"] and st(r, D_, "V1") == "FAIL"
        and C(r, D_)["conditions"]["V1"]["ok_stock"] == 2
        and any(x["id"] == "10_ddao_stock_r3" and x["verdict"] == "NOT_RUN_BUDGET" for x in r["legs"]), rc=rc)

    def swap(L):
        L["order_index"] = {2: 3, 3: 2}.get(L["order_index"], L["order_index"])
    rc, r, _ = run("v1_order", dict(leg={"02_w7018_engine_r2": swap, "03_w7018_stock_r2": swap}))
    rec("M4N3_order_not_ABBA_V1", st(r, W_, "V1") == "FAIL", order=C(r, W_)["conditions"]["V1"]["order"])

    def overlap(L):
        L["t0_utc"] = _iso(utc_epoch(L["t0_utc"]) - 20.0)
    rc, r, _ = run("v1_overlap", dict(leg={"04_w7018_stock_r3": overlap}))
    rec("M4N4_overlapping_windows_V1_own_config", st(r, W_, "V1") == "FAIL"
        and C(r, W_)["conditions"]["V1"]["overlapping"] == ["03_w7018_stock_r2", "04_w7018_stock_r3"]
        and C(r, D_)["of_record"], overlapping=C(r, W_)["conditions"]["V1"]["overlapping"])
    rc, r, _ = run("v2_short", dict(stock_wall={"00_w7018_stock_r1": 29.9}))
    rec("M4N5_short_leg_V2", st(r, W_, "V2") == "FAIL"
        and C(r, W_)["conditions"]["V2"]["short_legs"] == ["00_w7018_stock_r1"])
    base_legs = _fake(out_dir / "_probe", None)[2]
    d0 = next(L for L in base_legs if L["id"] == "08_ddao_engine_r2")
    lo = utc_epoch(d0["t0_utc"]) + 5.0
    rc, r, _ = run("v3_cap", dict(cap=[(lo, lo + 7.0, 285.0)]))
    rec("M4N6_cap_change_V3", st(r, D_, "V3") == "FAIL" and C(r, W_)["of_record"],
        limits=C(r, D_)["conditions"]["V3"]["limits_w"])
    rc, r, _ = run("v4_gap", dict(gaps=[(lo, lo + 7.5)]))
    rec("M4N7_telemetry_gap_V4", st(r, D_, "V4") == "FAIL", legs=C(r, D_)["conditions"]["V4"]["legs"])
    rc, r, _ = run("v4_nvml", dict(leg={"01_w7018_engine_r1": setv("nvml_after", {})}))
    rec("M4N8_missing_nvml_after_V4", st(r, W_, "V4") == "FAIL")

    def bonded_cpu(L):
        L["argv"] = [("cpu" if (i > 0 and L["argv"][i - 1] == "-bonded") else x) for i, x in enumerate(L["argv"])]
    rc, r, _ = run("v5_argv", dict(leg={"04_w7018_stock_r3": bonded_cpu}))
    rec("M4N9_stock_argv_V5", st(r, W_, "V5") == "FAIL", problems=C(r, W_)["conditions"]["V5"]["problems"])
    rc, r, _ = run("v5_tpr", dict(leg={"06_ddao_stock_r1": setv("tpr_sha256", "c" * 64)}))
    rec("M4N10_stock_tpr_V5", st(r, D_, "V5") == "FAIL" and C(r, W_)["of_record"])
    rc, r, _ = run("v6_bin_w7018", dict(bin_other=("w7018",)))
    rec("M4N11_w7018_binary_not_gated_V6_per_config", st(r, W_, "V6") == "FAIL" and st(r, D_, "V6") == "PASS",
        problems=C(r, W_)["conditions"]["V6"]["problems"][:2])
    rc, r, _ = run("v6_cross", dict(leg={"05_w7018_engine_r3": setv("engine_bin", "bin/ddao/aa_md_cli.gz")}))
    rec("M4N12_leg_ran_other_config_ELF_V6", st(r, W_, "V6") == "FAIL" and len(
        C(r, W_)["conditions"]["V6"]["engine_elfs"]) == 2, problems=C(r, W_)["conditions"]["V6"]["problems"])
    rc, r, _ = run("v6_recorded", dict(leg={"07_ddao_engine_r1": setv("engine_elf_sha256", "f" * 64)}))
    rec("M4N13_recorded_elf_sha_mismatch_V6", st(r, D_, "V6") == "FAIL" and C(r, W_)["of_record"])
    rc, r, _ = run("v6_phys", dict(phys={"01_w7018_engine_r1": dict(water_mode="half")}))
    rec("M4N14_water_mode_V6", st(r, W_, "V6") == "FAIL", problems=C(r, W_)["conditions"]["V6"]["problems"])
    rc, r, _ = run("v6_plain", dict(phys={"08_ddao_engine_r2": dict(plain_step=False)}))
    rec("M4N15_plain_step_V6_tightening_a", st(r, D_, "V6") == "FAIL"
        and any("plain_step" in p for p in C(r, D_)["conditions"]["V6"]["problems"]))
    rc, r, _ = run("v6_lacks", dict(phys_drop={"02_w7018_engine_r2": ("pme_mode",)}))
    rec("M4N16_absent_field_V6", st(r, W_, "V6") == "FAIL"
        and any("lacks ['pme_mode']" in p for p in C(r, W_)["conditions"]["V6"]["problems"]))

    def cad(L):
        L["cadence"] = dict(L["cadence"], nstenergy=1000)
    rc, r, _ = run("v6_cadence", dict(leg={"09_ddao_stock_r2": cad}))
    rec("M4N17_cadence_V6", st(r, D_, "V6") == "FAIL")
    rc, r, _ = run("printed", dict(printed={"00_w7018_stock_r1": 1010.0}))
    W = C(r, W_)
    rec("M4N18_printed_off_1pct_flag_only", W["of_record"] and W["descriptive"]["printed_flags"] == [
        "00_w7018_stock_r1"] and abs(W["headline"]["median_stock"] - rr(1000.0)) < 1e-9,
        flags=W["descriptive"]["printed_flags"])
    rc, r, _ = run("blocked", dict(drop_fields=[("03_w7018_stock_r2", "order_index")]))
    rc2, r2, _ = run("blocked_bin", dict(drop_fields=[("05_w7018_engine_r3", "engine_bin")]))
    rec("M4N19_missing_field_BLOCKED", rc == 3 and r["verdict"] == "BLOCKED" and rc2 == 3
        and any("engine_bin" in b for b in r2["blocked"]), blocked=r["blocked"] + r2["blocked"])

    rc, r, _ = run("claim_ok", records={W_: {}, D_: {}})
    rec("M4C1_claimable_both", all(C(r, c)["claim"]["status"] == "claimable" for c in CONFIGS),
        W=C(r, W_)["claim"]["reasons"], D=C(r, D_)["claim"]["reasons"])
    rc, r, _ = run("claim_half_g0", records={W_: dict(g0_fields=dict(water_mode="half")), D_: dict(no_g2=True)})
    rw, rd = C(r, W_)["claim"]["reasons"], C(r, D_)["claim"]["reasons"]
    rec("M4C2_half_mode_G0_and_missing_G2_not_claimable", C(r, W_)["claim"]["status"] == "not claimable"
        and any("G0: engine JSON differs" in w and "water_mode" in w for w in rw) and rd == ["no G2 receipt"],
        W=rw, D=rd)
    rc, r, _ = run("claim_rebuild", records={W_: dict(rebuild=True), D_: dict(g1_bin_other="nvt")})
    rw, rd = C(r, W_)["claim"]["reasons"], C(r, D_)["claim"]["reasons"]
    rec("M4C3_rebuilt_gating_ELF_and_G1_binary_not_claimable",
        sum("gating run's ELF differs" in w for w in rw) == 4 and any("G1-NVE: the receipt's engine binary" in w
                                                                      for w in rw)
        and rd == ["G1-NVT: the receipt's engine binary differs from the timed ELF"], W=rw[:3], D=rd)
    rc, r, _ = run("claim_spot_tamper", records={W_: dict(spot_fields=dict(ewald_mode="poly13")),
                                                 D_: dict(g0_tamper=True)})
    rw, rd = C(r, W_)["claim"]["reasons"], C(r, D_)["claim"]["reasons"]
    rec("M4C4_spot_mode_and_altered_engine_json_not_claimable",
        any("spot JSON spot_124.json differs" in w and "ewald_mode" in w for w in rw)
        and any("engine_json is not the file the receipt scored" in w for w in rd), W=rw, D=rd)
    rc, r, _ = run("claim_g2", records={D_: dict(g2_verdicts={"G2-NPT": "INCONCLUSIVE"},
                                                g2_attempt2={"G2-NPT": "INCONCLUSIVE"})})
    rc2, r2, _ = run("claim_g2_open", records={D_: dict(g2_verdicts={"G2-NPT": "INCONCLUSIVE"}, g2_exhausted=True)})
    rec("M4C5_G2_inconclusive_counts_only_at_attempt2", C(r, D_)["claim"]["status"] == "claimable"
        and C(r2, D_)["claim"]["reasons"] == [
            "G2: G2-NPT INCONCLUSIVE at attempt 1; the extension rule is not exhausted (7.1)"]
        and len(C(r2, D_)["claim"].get("notes", [])) == 1 and C(r, W_)["claim"]["status"] == "not evaluated",
        D=C(r2, D_)["claim"]["reasons"])
    rc, r, _ = run("claim_unrecorded", dict(stock_wall={"04_w7018_stock_r3": 29.0}), records={W_: {}})
    rec("M4C6_not_of_record_not_claimable", C(r, W_)["claim"]["reasons"] == ["headline not of record"])
    rc, r, _ = run("claim_g2_rdf_only", records={D_: dict(g2_parts=("G2-RDF",))})
    rec("M4C7_G2_partial_coverage_not_claimable", C(r, D_)["claim"]["reasons"] == [
        "G2: no G2-NVT receipt", "G2: no G2-NPT receipt"], D=C(r, D_)["claim"]["reasons"])
    rc, r, _ = run("claim_g2_g1", records={D_: dict(g2_parts=(), g2_extra_g1=True)})
    rd = C(r, D_)["claim"]["reasons"]
    rec("M4C8_non_G2_receipt_under_G2_not_claimable", rd == [
        "G2: g1_nve.json is not a G2 part receipt (gate None)", "G2: no G2-NVT receipt", "G2: no G2-NPT receipt",
        "G2: no G2-RDF receipt"], D=rd)
    rc, r, _ = run("claim_g2_ext", records={D_: dict(g2_verdicts={"G2-NVT": "INCONCLUSIVE"},
                                                    g2_attempt2={"G2-NVT": "PASS"})})
    rec("M4C9_G2_extension_to_PASS_claimable", C(r, D_)["claim"]["status"] == "claimable",
        D=C(r, D_)["claim"]["reasons"])
    rc, r, _ = run("claim_g2_unreported", records={D_: dict(g2_verdicts={"G2-NVT": "INCONCLUSIVE"},
                                                           g2_attempt2={"G2-NVT": "PASS"},
                                                           g2_drop_attempt1=("G2-NVT",))})
    rc2, r2, _ = run("claim_g2_mismatch", records={D_: dict(g2_verdicts={"G2-NVT": "INCONCLUSIVE"},
                                                          g2_attempt2={"G2-NVT": "PASS"},
                                                          g2_mismatch_a1=("G2-NVT",))})
    rec("M4C10_G2_attempt2_needs_its_reported_attempt1", C(r, D_)["claim"]["reasons"] == [
        "G2: G2-NVT attempt 2 needs exactly one listed attempt-1 receipt (7.1), found 0"]
        and C(r2, D_)["claim"]["reasons"] == [
            "G2: G2-NVT attempt 2 does not extend the listed attempt-1 receipt (rows ['X1'])"],
        D=C(r, D_)["claim"]["reasons"] + C(r2, D_)["claim"]["reasons"])
    rc, r, _ = run("claim_g2_incomplete", records={D_: dict(g2_verdicts={"G2-NPT": "INCOMPLETE", "G2-RDF": "FAIL"})})
    rec("M4C11_G2_incomplete_or_fail_not_claimable", C(r, D_)["claim"]["reasons"] == [
        "G2: G2-NPT verdict INCOMPLETE", "G2: G2-RDF verdict FAIL"], D=C(r, D_)["claim"]["reasons"])
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix in (".log", ".gz", ".csv"):
            p.unlink()
    n_fail = sum(1 for v in res.values() if not v["ok"])
    summary = dict(_meta=meta([]), results=res, n_pass=len(res) - n_fail, n_fail=n_fail)
    (out_dir / "selftest_m4.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), n_pass=len(res) - n_fail,
                          n_fail=n_fail)))
    return 0 if n_fail == 0 else 4


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("--root", required=True, help="the M4 outbox root (legs, telemetry/, bin/)")
    s.add_argument("--results", required=True, help="the harness's m4_results.json")
    s.add_argument("--m0-results", required=True, help="AA-M0 m0_results.json (V5 references)")
    s.add_argument("--gated", action="append", default=[], help="config=ELF SHA-256 of the config's gated binary")
    s.add_argument("--gated-summary", action="append", default=[], help="config=run_summary.json of the gated G1 run")
    s.add_argument("--gate-records", action="append", default=[], help="config=records JSON for the claim status")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_score)
    s = sp.add_parser("selftest")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_selftest)
    a = p.parse_args(argv)
    a.argv = list(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
