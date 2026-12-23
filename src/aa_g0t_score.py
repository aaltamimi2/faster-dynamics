#!/usr/bin/env python3
"""aa_g0t_score.py -- G0-T trajectory spot checks (docs/aa_verification_spec.md section 5.6), AA GPU kernel track.

LYRA, independent. At each engine spot frame (float32 trr with x, v, f; the engine JSON with the 12 slots and the
virials; the FP64 force dump) the frozen oracle recomputes forces, per-term energies and the non-constraint virial.
F1 (all / solute / water), F2, E_T (each GROMACS term and Potential) and V1 must satisfy the G0-CAL limits L(m) of the
system's calibration receipt. L3 comes from an `aa_gate_score.py g0-list --kind L3` receipt of the same frame.

- Metrics, limits and the oracle evaluation are aa_gate_score.py's own (oracle_raw, compare, cal["limits"]). This
  file adds only per-frame identity checks and the verdict. It pins aa_gate_score.py, which pins the oracle and spec.
- Written 2026-12-20 after the AA-M1 W7018 G0 step-0 verdict (PASS) and the L3 receipts of the M1 spot frames, and
  before any spot-frame force, energy or virial comparison was computed.

Subcommands
  spot       one spot frame -> receipt (verdict PASS / FAIL / INCOMPLETE / BLOCKED)
  aggregate  the spot receipts of one gated run -> run verdict (>= 3 distinct steps, one calibration, worst verdict)
  selftest   positive and negative controls on a stock step-0 frame with its G0-CAL receipt

Conventions (recorded in every receipt):
 T1 BLOCKED (identity): calibration valid; TPR dump and topology counts equal the calibration's; engine JSON is Track
    A; beta (float32), grid, box (float32, rectangular, equal to the trr box), natoms and ndof equal; the L3 receipt
    is kind L3 at radius rc on this frame (frame_x32_sha256) and step; the force dump has N x 3 values.
 T2 The engine force is the FP64 dump (<f8, N x 3), as in g0-engine; the trr's float32 f is compared descriptively.
 T3 As in g0-engine: slot 10 (self) to SLOT10_REL, slot 11 = 0 when uncharged, exactly-zero bonded/14 slots where the
    oracle term is 0, missed_pairs = 0 and overflow_flags = 0 are checks; a missing input is NOT-RUN.
 T4 Limits are cal["limits"][m]["limit"] (G0-CAL at the gating frame, section 5.6); none is computed here.
 T5 Verdicts: BLOCKED > FAIL > INCOMPLETE (a NOT-RUN row) > PASS. A run's verdict is the worst over its spot frames;
    fewer than 3 distinct steps is INCOMPLETE. Which list age each step has is declared by the engine run, not
    verified here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
GATE_SCORE_SHA256 = "1e6808e844208b13bb5109727d6ab873781227c7ad232e619c73b6717b955964"


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_GS = _HERE / "aa_gate_score.py"
if _sha256_file(_GS) != GATE_SCORE_SHA256:
    raise SystemExit(f"aa_gate_score.py sha256 mismatch: this scorer is pinned to {GATE_SCORE_SHA256[:16]}...")
_gspec = importlib.util.spec_from_file_location("aa_gate_score", _GS)
G = importlib.util.module_from_spec(_gspec)
_gspec.loader.exec_module(G)
O = G.O

SCORER_VERSION = "aa_g0t_score/2.0"
EXIT = {"PASS": 0, "BLOCKED": 3, "FAIL": 4, "INCOMPLETE": 5}
RANK = {"PASS": 0, "INCOMPLETE": 1, "FAIL": 2, "BLOCKED": 3}


def _conventions():
    body = __doc__.split("Conventions (recorded in every receipt):")[1]
    out, cur = {}, None
    for ln in body.splitlines():
        s = ln.strip()
        if ln.startswith(" T") and s[:2].startswith("T") and s.split()[0][1:].isdigit():
            cur = s.split()[0]
            out[cur] = s[len(cur):].strip()
        elif cur and s:
            out[cur] += " " + s
    return out


CONVENTIONS = _conventions()


def meta(argv=None):
    return dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), gate_score_sha256=GATE_SCORE_SHA256,
                oracle_sha256=G.ORACLE_SHA256, spec_sha256=G.SPEC_SHA256, conventions=CONVENTIONS,
                argv=list(argv) if argv is not None else sys.argv[1:],
                utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def write_receipt(path, rec):
    path = Path(path)
    G._refuse(path)
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(G._jsonable(rec), indent=1) + "\n")
    os.replace(tmp, path)


def g0t_metrics(counts):
    return [m for m in G.applicable_metrics(counts) if m.startswith(("F1_", "E:")) or m in ("F2", "V1")]


def score_spot(cal, S, tpr_sha, P, grid, x32, H32, step, ej, Fe, f_trr, l3, refused=()):
    """Section 5.6 rows of one spot frame. Pure: all inputs are in memory (the oracle result is cached by G)."""
    blocked, checks, desc = list(refused), {}, {}
    counts = G.system_counts(S)
    if not cal.get("calibration_valid"):
        blocked.append("G0-CAL invalid: " + "; ".join(cal.get("blocked_reasons", [])))
    if tpr_sha != cal["tpr_dump_sha256"]:
        blocked.append("TPR dump differs from the calibration's")
    if counts != cal["counts"]:
        blocked.append("topology counts differ from the calibration's")
    track = ej.get("GMX5X_AA_TRACK", ej.get("track", "UNLABELLED"))
    if str(track).upper() not in ("A", "TRACK_A"):
        blocked.append(f"engine JSON is labelled Track {track!r}: G0-T scores Track A only")
    Fe = np.asarray(Fe, dtype=np.float64)
    if Fe.shape != (S["natoms"], 3):
        blocked.append(f"engine force dump has shape {Fe.shape}, not ({S['natoms']}, 3)")
    ident = {}
    eb = ej.get("beta")
    ident["beta_float_equal"] = bool(eb is not None and np.float32(eb) == np.float32(P["beta"]))
    ident["grid_equal"] = [int(g) for g in ej.get("grid", [])] == [int(g) for g in grid]
    bx = ej.get("box")
    ident["box_float_equal"] = bool(bx is not None and len(bx) == 3
                                    and all(np.float32(bx[k]) == H32[k, k] for k in range(3))
                                    and not np.any(H32 - np.diag(np.diag(H32))))
    ident["natoms_equal"] = int(ej.get("n_solute", -1)) + 3 * int(ej.get("n_waters", -1)) == S["natoms"]
    ident["ndof_equal"] = int(ej.get("ndof", -1)) == O.ndof(S)
    if "step" in ej:
        ident["step_equal"] = int(ej["step"]) == int(step)
    blocked += [f"engine input identity: {k} is false" for k, v in ident.items() if not v]
    fsha = G.frame_sha(x32, H32)
    rc = float(P["rc"])
    if l3 is None:
        checks["L3"] = dict(status="NOT-RUN", why="no L3 receipt")
    else:
        if l3.get("kind") != "L3":
            blocked.append(f"L3 receipt is kind {l3.get('kind')!r}")
        if l3.get("frame_x32_sha256") != fsha:
            blocked.append("L3 receipt is not on this frame (frame_x32_sha256)")
        if abs(float(l3.get("radius", -1.0)) - rc) > 1e-9:
            blocked.append(f"L3 receipt radius {l3.get('radius')} != rc {rc}")
        if l3.get("step") is None or int(l3["step"]) != int(step):
            blocked.append(f"L3 receipt step {l3.get('step')} != frame step {step}")
        checks["L3"] = dict(ok=l3.get("verdict") == "PASS", count=l3.get("count"),
                            missing_inter=l3.get("missing_inter"), missing_intra_ee=l3.get("missing_intra_ee"))
    if blocked and Fe.shape != (S["natoms"], 3):
        return dict(step=int(step), frame_x32_sha256=fsha, input_identity=ident, checks=checks, metrics={},
                    descriptive=desc, blocked_reasons=blocked, failing=[], not_run=[], verdict="BLOCKED")
    oraw, R, _ = G.oracle_raw(S, x32, H32, None, P, dict(ok=False))
    eraw = dict(F=Fe)
    sl = G.engine_slots(ej)
    miss = [s for s in O.NOVA_SLOTS if s not in sl]
    if not miss:
        eraw["E"] = G.slots_to_gmx(sl)
    if "virial_force" in ej and "virial_pme" in ej:
        eraw["vir_nc"] = G._vir6_to_33(ej["virial_force"]) + G._vir6_to_33(ej["virial_pme"])
    solute = np.array(S["moltype"]) != "SOL"
    em = G.compare(eraw, oraw, solute, H32.astype(np.float64))
    lim = cal["limits"]
    for m in g0t_metrics(counts):
        L = lim.get(m, {})
        if "limit" not in L:
            checks[m] = dict(status="NOT-RUN", why=f"limit {L.get('status', 'absent')}: {L.get('why', '')}")
        elif m not in em:
            checks[m] = dict(status="NOT-RUN", limit=L["limit"],
                             why="engine JSON lacks slots" if m.startswith("E:") else "engine JSON lacks virials")
        else:
            checks[m] = dict(value=em[m], limit=L["limit"], ok=bool(em[m] <= L["limit"]))
    if not miss:
        es = R["E"]["Coul_Self"]
        d = abs(sl["Coul_Self"] - es)
        checks["slot10_self"] = dict(engine=sl["Coul_Self"], oracle=es, rel=d / abs(es),
                                     ok=bool(d <= G.SLOT10_REL * abs(es)))
        q = float(np.sum(S["q"]))
        if abs(q) <= G.UNCHARGED_Q:
            checks["slot11_zero"] = dict(engine=sl["Coul_Bg"], net_charge=q, ok=sl["Coul_Bg"] == 0.0)
        for s in G.BONDED_SLOTS:
            if R["E"][s] == 0.0:
                checks[f"structural_zero_{s}"] = dict(engine=sl[s], ok=sl[s] == 0.0)
    else:
        checks["slots"] = dict(status="NOT-RUN", why=f"engine JSON lacks slots {miss}")
    for k in ("missed_pairs", "overflow_flags"):
        if k in ej:
            v = int(ej[k])
            c = dict(value=v, ok=v == 0)
            if k == "overflow_flags":
                c["bits"] = [nm for b, nm in G.ENGINE_FLAGS.items() if v >> b & 1]
            checks[k] = c
        else:
            checks[k] = dict(status="NOT-RUN", why=f"engine JSON lacks {k}")
    if f_trr is not None:
        f32 = np.asarray(f_trr)
        desc["trr_f_minus_f64_max_abs"] = float(np.abs(f32.astype(np.float64) - Fe).max())
        desc["trr_f_equals_float32_of_f64"] = bool(np.array_equal(f32.astype(np.float32), Fe.astype(np.float32)))
    failing = [k for k, c in checks.items() if c.get("ok") is False]
    not_run = [k for k, c in checks.items() if c.get("status") == "NOT-RUN"]
    verdict = "BLOCKED" if blocked else "FAIL" if failing else "INCOMPLETE" if not_run else "PASS"
    return dict(step=int(step), frame_x32_sha256=fsha, input_identity=ident, metrics=em, checks=checks,
                descriptive=desc, blocked_reasons=blocked, failing=failing, not_run=not_run, verdict=verdict)


def aggregate(recs):
    """Run verdict from spot receipts (T5)."""
    blocked = []
    cals = {r.get("cal_sha256") for r in recs}
    if len(cals) != 1:
        blocked.append(f"spot receipts use {len(cals)} calibrations")
    steps = sorted({int(r["step"]) for r in recs})
    worst = max((r["verdict"] for r in recs), key=RANK.get, default="INCOMPLETE")
    if blocked:
        worst = "BLOCKED"
    elif len(steps) < 3 and RANK[worst] < RANK["INCOMPLETE"]:
        worst = "INCOMPLETE"
    return dict(steps=steps, n_frames=len(recs), frame_verdicts={str(r["step"]): r["verdict"] for r in recs},
                blocked_reasons=blocked, verdict=worst,
                note=None if len(steps) >= 3 else "section 5.6 needs >= 3 spot steps")


def cmd_spot(a):
    G._refuse(a.out)
    cal = json.loads(Path(a.cal).read_text())
    S = G.load_system(a.top, cal.get("water_only", False))
    tp = G.parse_tpr_dump(a.tpr_dump)
    P, grid = G.params_from_tpr(tp)
    frs = G.read_trr_any(a.trr)
    fr = frs[a.frame]
    x32, H32 = fr["x"].astype(np.float32), fr["box"].astype(np.float32)
    refused = []
    if getattr(a, "grid", None):  # AA-V2: another mesh than the .tpr's (rule R4 of aa_gate_score)
        refused, grid = G.mesh_rule(a.grid, grid, H32), [int(g) for g in a.grid]
        P["grid"] = grid
    raw = np.fromfile(a.forces, dtype="<f8")
    Fe = raw.reshape(-1, 3) if raw.size % 3 == 0 else raw.reshape(-1, 1)
    ej = G._load_json_lenient(a.json)
    l3 = json.loads(Path(a.l3).read_text()) if a.l3 else None
    res = score_spot(cal, S, G.sha256_file(a.tpr_dump), P, grid, x32, H32, int(fr["step"]), ej, Fe, fr.get("f"), l3,
                     refused)
    rec = dict(_meta=meta(a.argv), gate="G0-T", system=cal["system"], track="A", cal_sha256=G.sha256_file(a.cal),
               trr=str(a.trr), trr_sha256=G.sha256_file(a.trr), trr_frame=a.frame,
               engine_json_sha256=G.sha256_file(a.json), engine_forces_sha256=G.sha256_file(a.forces),
               l3_receipt=a.l3, l3_sha256=G.sha256_file(a.l3) if a.l3 else None, **res)
    write_receipt(a.out, rec)
    print(json.dumps(G._jsonable(dict(system=rec["system"], step=rec["step"], verdict=rec["verdict"],
                                      blocked=rec["blocked_reasons"], failing=rec["failing"],
                                      not_run=rec["not_run"])), indent=1))
    return EXIT[rec["verdict"]]


def cmd_aggregate(a):
    G._refuse(a.out)
    recs = [json.loads(Path(p).read_text()) for p in a.spot]
    res = aggregate(recs)
    rec = dict(_meta=meta(a.argv), gate="G0-T run", label=a.label,
               spots=[dict(path=p, sha256=G.sha256_file(p)) for p in a.spot], **res)
    write_receipt(a.out, rec)
    print(json.dumps(G._jsonable(dict(label=a.label, steps=res["steps"], verdict=res["verdict"],
                                      frame_verdicts=res["frame_verdicts"])), indent=1))
    return EXIT[res["verdict"]]


def cmd_selftest(a):
    """Controls on a stock step-0 frame (x, f) with its G0-CAL receipt: synthetic engine JSONs are built from the
    oracle's own slots and virial, so every limit can be exceeded on purpose."""
    out_dir = Path(a.out)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists: refusing to overwrite")
    out_dir.mkdir(parents=True)
    results = []

    def rec(name, ok, **info):
        results.append(dict(name=name, ok=bool(ok), info=info))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(G._jsonable(info))[:400]}")

    cal = json.loads(Path(a.cal).read_text())
    S = G.load_system(a.top, cal.get("water_only", False))
    tp = G.parse_tpr_dump(a.tpr_dump)
    P, grid = G.params_from_tpr(tp)
    tsha = G.sha256_file(a.tpr_dump)
    frs = G.read_trr_any(a.trr)
    x32, H32 = frs[0]["x"].astype(np.float32), frs[0]["box"].astype(np.float32)
    f_stock = frs[0]["f"].astype(np.float64)
    oraw, R, _ = G.oracle_raw(S, x32, H32, None, P, dict(ok=False))
    Fo = np.asarray(oraw["F"], float)
    lim = {m: v["limit"] for m, v in cal["limits"].items() if "limit" in v}
    inv = {v: k for k, v in G.NOVA_JSON_TO_SLOT.items()}
    v6 = [float(oraw["vir_nc"][p, q]) for p, q in O.VIR6]
    n_sol = int(np.sum(np.array(S["moltype"]) != "SOL"))
    fsha = G.frame_sha(x32, H32)
    rc = float(P["rc"])
    rng = np.random.default_rng(20261220)

    def ej_of(**kw):
        e = dict(GMX5X_AA_TRACK="A", beta=float(np.float32(P["beta"])), grid=[int(g) for g in grid],
                 box=[float(H32[k, k]) for k in range(3)], n_solute=n_sol, n_waters=(S["natoms"] - n_sol) // 3,
                 ndof=O.ndof(S), missed_pairs=0, overflow_flags=0,
                 energy={inv[s]: 0.0 if s == "Coul_Bg" and abs(float(np.sum(S["q"]))) <= G.UNCHARGED_Q
                         else float(R["E"][s]) for s in O.NOVA_SLOTS},
                 virial_force=list(v6), virial_pme=[0.0] * 6)
        e.update(kw)
        return e

    def l3_of(**kw):
        r = dict(kind="L3", verdict="PASS", radius=rc, step=0, frame_x32_sha256=fsha, count=1, missing_inter=0,
                 missing_intra_ee=0)
        r.update(kw)
        return r

    def forces(f1):
        d = rng.standard_normal(Fo.shape)
        return Fo + d * (f1 * np.sqrt((Fo ** 2).sum()) / np.sqrt((d ** 2).sum()))

    def run(ej, Fe, l3, x=x32, H=H32, f_trr=None):
        return score_spot(cal, S, tsha, P, grid, x, H, 0, ej, Fe, f_trr, l3)

    good_F = forces(0.1 * lim["F1_all"])
    r = run(ej_of(), good_F, l3_of(), f_trr=good_F.astype(np.float32))
    rec("P1_synthetic_positive", r["verdict"] == "PASS" and r["metrics"]["F1_all"] < 0.2 * lim["F1_all"],
        F1=r["metrics"]["F1_all"], checks=len(r["checks"]))
    r = run(ej_of(), f_stock, l3_of())
    rec("P2_stock_forces_positive", r["verdict"] == "PASS"
        and abs(r["metrics"]["F1_all"] - cal["runs"][cal["gating_frame_run"]]["e_s"]["F1_all"]) < 1e-12,
        F1=r["metrics"]["F1_all"])
    r = run(ej_of(), forces(3.0 * lim["F1_all"]), l3_of())
    rec("N1_forces_FAIL", r["verdict"] == "FAIL" and "F1_all" in r["failing"], failing=r["failing"])
    e = ej_of()
    e["energy"][inv["Coul_SR"]] += 3.0 * lim["E:Coulomb (SR)"]
    r = run(e, good_F, l3_of())
    rec("N2_energy_FAIL", r["verdict"] == "FAIL" and "E:Coulomb (SR)" in r["failing"], failing=r["failing"])
    e = ej_of()
    e["energy"][inv["PME_Recip"]] += 0.5 * lim["E:Coul. recip."]
    r = run(e, good_F, l3_of())
    rec("P3_energy_inside_limit", r["verdict"] == "PASS", value=r["metrics"]["E:Coul. recip."])
    vf = list(v6)
    vf[3] += 3.0 * lim["V1"]
    r = run(ej_of(virial_force=vf), good_F, l3_of())
    rec("N3_virial_FAIL", r["verdict"] == "FAIL" and r["failing"] == ["V1"], failing=r["failing"])
    zero_slots = [s for s in G.BONDED_SLOTS if R["E"][s] == 0.0]
    if zero_slots:
        e = ej_of()
        e["energy"][inv[zero_slots[0]]] = 1e-9
        r = run(e, good_F, l3_of())
        rec("N4_structural_zero_FAIL", r["verdict"] == "FAIL" and f"structural_zero_{zero_slots[0]}" in r["failing"],
            failing=r["failing"])
    r = run(ej_of(box=[float(np.nextafter(H32[0, 0], np.float32(9.0)))] + [float(H32[k, k]) for k in (1, 2)]),
            good_F, l3_of())
    rec("N5_box_identity_BLOCKED", r["verdict"] == "BLOCKED" and any("box_float_equal" in b
                                                                     for b in r["blocked_reasons"]))
    r = run(ej_of(), good_F, l3_of(frame_x32_sha256="0" * 64))
    rec("N6_l3_other_frame_BLOCKED", r["verdict"] == "BLOCKED", blocked=r["blocked_reasons"])
    r = run(ej_of(), good_F, l3_of(verdict="FAIL", missing_inter=2))
    rec("N7_l3_fail_FAIL", r["verdict"] == "FAIL" and r["failing"] == ["L3"], failing=r["failing"])
    r = run(ej_of(), good_F, l3_of(step=99))
    rec("N8_l3_step_BLOCKED", r["verdict"] == "BLOCKED", blocked=r["blocked_reasons"])
    e = ej_of()
    e.pop("virial_force")
    r = run(e, good_F, l3_of())
    rec("N9_missing_virial_INCOMPLETE", r["verdict"] == "INCOMPLETE" and r["not_run"] == ["V1"], not_run=r["not_run"])
    r = run(ej_of(), good_F, None)
    rec("N10_missing_l3_INCOMPLETE", r["verdict"] == "INCOMPLETE" and r["not_run"] == ["L3"])
    r = run(ej_of(GMX5X_AA_TRACK="B"), good_F, l3_of())
    rec("N11_track_b_BLOCKED", r["verdict"] == "BLOCKED")
    r = run(ej_of(overflow_flags=16), good_F, l3_of())
    rec("N12_stale_flag_FAIL", r["verdict"] == "FAIL" and r["checks"]["overflow_flags"]["bits"] == ["kFlagListStale"])
    r = run(ej_of(missed_pairs=1), good_F, l3_of())
    rec("N13_missed_pairs_FAIL", r["verdict"] == "FAIL" and r["failing"] == ["missed_pairs"])
    xs = x32.copy()
    xs[0, 0] = np.nextafter(xs[0, 0], np.float32(99.0))
    r = run(ej_of(), good_F, l3_of(), x=xs)
    rec("N14_l3_on_unperturbed_frame_BLOCKED", r["verdict"] == "BLOCKED"
        and any("not on this frame" in b for b in r["blocked_reasons"]))
    e = ej_of()
    e["energy"].pop(inv["Coul_Excl"])
    r = run(e, good_F, l3_of())
    rec("N15_missing_slot_INCOMPLETE", r["verdict"] == "INCOMPLETE" and "slots" in r["not_run"]
        and all(m.startswith("E:") or m == "slots" for m in r["not_run"]), not_run=r["not_run"])
    # end-to-end through the file interface
    G._write_trr_frames(out_dir / "spot.trr", H32, [(x32, frs[0]["v"].astype(np.float32), good_F.astype(np.float32))])
    good_F.astype("<f8").tofile(out_dir / "spot_forces.f64")
    (out_dir / "spot.json").write_text(json.dumps(ej_of()))
    (out_dir / "l3.json").write_text(json.dumps(l3_of()))
    rc_ = cmd_spot(argparse.Namespace(cal=a.cal, top=a.top, tpr_dump=a.tpr_dump, trr=str(out_dir / "spot.trr"),
                                      frame=0, json=str(out_dir / "spot.json"),
                                      forces=str(out_dir / "spot_forces.f64"), l3=str(out_dir / "l3.json"),
                                      out=str(out_dir / "spot_receipt.json"), argv=[]))
    sr = json.loads((out_dir / "spot_receipt.json").read_text())
    rec("E1_spot_file_interface", rc_ == 0 and sr["verdict"] == "PASS"
        and sr["descriptive"]["trr_f_equals_float32_of_f64"] is True and sr["_meta"]["conventions"].keys() >= {
            "T1", "T2", "T3", "T4", "T5"}, conventions=sorted(sr["_meta"]["conventions"]))
    base = dict(cal_sha256="c", verdict="PASS")
    rec("A1_aggregate_three_steps_PASS", aggregate([dict(base, step=s) for s in (99, 124, 250)])["verdict"] == "PASS")
    rec("A2_aggregate_two_steps_INCOMPLETE",
        aggregate([dict(base, step=s) for s in (99, 124, 124)])["verdict"] == "INCOMPLETE")
    rec("A3_aggregate_worst_verdict", aggregate([dict(base, step=99), dict(base, step=124, verdict="FAIL"),
                                                 dict(base, step=250)])["verdict"] == "FAIL")
    rec("A4_aggregate_mixed_cal_BLOCKED", aggregate([dict(base, step=99), dict(base, step=124, cal_sha256="d"),
                                                     dict(base, step=250)])["verdict"] == "BLOCKED")
    n_pass = sum(r_["ok"] for r_ in results)
    summary = dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), gate_score_sha256=GATE_SCORE_SHA256,
                   n_pass=n_pass, n_fail=len(results) - n_pass)
    (out_dir / "selftest.json").write_text(json.dumps(G._jsonable(dict(summary=summary, results=results)), indent=1))
    print(json.dumps(summary))
    return 0 if n_pass == len(results) else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("spot")
    s.add_argument("--cal", required=True)
    s.add_argument("--top", required=True)
    s.add_argument("--tpr-dump", required=True)
    s.add_argument("--trr", required=True, help="engine spot trr (float32 x, v, f)")
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--json", required=True, help="engine spot JSON (12 slots, virials)")
    s.add_argument("--forces", required=True, help="<f8 (N,3) engine forces in canonical atom order")
    s.add_argument("--l3", help="g0-list --kind L3 receipt of this frame")
    s.add_argument("--grid", type=int, nargs=3, default=None, help="PME mesh of the engine if it differs from the .tpr")
    s.add_argument("--out", required=True)
    s = sp.add_parser("aggregate")
    s.add_argument("--spot", action="append", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--out", required=True)
    s = sp.add_parser("selftest")
    s.add_argument("--cal", required=True, help="a valid G0-CAL receipt")
    s.add_argument("--top", required=True)
    s.add_argument("--tpr-dump", required=True)
    s.add_argument("--trr", required=True, help="the calibration's gating stock trr (frame 0 with f)")
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    a.argv = argv
    return dict(spot=cmd_spot, aggregate=cmd_aggregate, selftest=cmd_selftest)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
