#!/usr/bin/env python3
"""Generate section 22 publication tables (CSV + Markdown) under release/tables/.

Tables:
  - table1_scope.{csv,md}
  - table2_performance.{csv,md}
  - table3_correctness.{csv,md}
  - table4_scale.{csv,md}
  - table_si_all_runs.{csv,md}

Renders UNSUPPORTED, MISSING, FAILED, PLANNED, BLOCKED, OOM, INVALID, INCONCLUSIVE,
and CONTEXT as distinct text. Never converts UNSUPPORTED to numeric 0.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import sys
from typing import Any

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import STABLE_RELEASE, atomic_write_text, load_matrix  # noqa: E402


def _fmt(val: Any, digits: int = 3, empty: str = "MISSING") -> str:
    if val is None or val == "":
        return empty
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def _write_csv_and_md(out_dir: Path, stem: str, title: str, cols: list[str], rows: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    atomic_write_text(out_dir / f"{stem}.csv", buf.getvalue())

    md = [f"# {title}\n"]
    md.append("| " + " | ".join(cols) + " |")
    md.append("| " + " | ".join("---" for _ in cols) + " |")
    for r in rows:
        md.append("| " + " | ".join(str(r.get(c, "")).replace("|", "\\|") for c in cols) + " |")
    atomic_write_text(out_dir / f"{stem}.md", "\n".join(md) + "\n")


def build_table1_scope(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for fid, f in matrix["fixtures"].items():
        scope = f.get("scope", "")
        if fid == "A":
            model, chg, constr, elec, elig, reason = "Martini 3 CG", "0.0%", "LINCS 8/2 (top) + VS3OUT", "RF (er=15, erf=inf)", "SUPPORTED", "P4 primary, P8 sensitivity"
        elif fid in ("B", "M", "Y") or (fid.startswith("W") and fid[1:].isdigit() and int(fid[1:]) <= 131072):
            model, chg, constr, elec, elig, reason = "Martini 3 CG", "0.0%", "none", "RF (er=15, erf=inf)", "SUPPORTED", "P10 primary (B also P4)"
        elif fid.startswith("W") and fid[1:].isdigit() and int(fid[1:]) > 131072:
            model, chg, constr, elec, elig, reason = "Martini 3 CG", "0.0%", "none", "RF (er=15, erf=inf)", "UNSUPPORTED", "N > kMaxListAtoms (131,072)"
        elif fid == "C":
            model, chg, constr, elec, elig, reason = "Martini 3 CG", "1.278%", "none", "PME (er=15)", "UNSUPPORTED (V71.3)", "Charged; historical C03 SM89 replay only"
        elif fid == "WAT":
            model, chg, constr, elec, elig, reason = "AMBER99SB-ILDN/TIP3P", "100% partial", "SETTLE rigid", "PME (rc=0.9)", "UNSUPPORTED", "All-atom + PME + SETTLE; stock control"
        elif fid.startswith("NV-"):
            model, chg, constr, elec, elig, reason = "External (NVIDIA blog)", "CONTEXT", "CONTEXT", "CONTEXT", "CONTEXT", "Read-only external reference; not executed"
        else:
            model, chg, constr, elec, elig, reason = "All-atom (external)", "partial", "see TPR dump", "PME", "UNSUPPORTED", "All-atom + PME; stock scaling & refusal"
        n_val = f.get("expected_particles")
        n_str = str(n_val) if n_val is not None else (f"~{f['approx_particles']}" if f.get("approx_particles") else "CONTEXT")
        rows.append({
            "fixture_id": fid,
            "model": model,
            "particles": n_str,
            "charge_pct": chg,
            "constraints": constr,
            "electrostatics": elec,
            "dt_fs": _fmt(f.get("dt_fs"), 1, empty="CONTEXT" if fid.startswith("NV-") else "FROM_TPR"),
            "output_xtc": f.get("xtc") or ("System" if fid == "A" else ("NONWATER" if fid in ("B", "C") else "CONTEXT" if fid.startswith("NV-") else "see MDP/TPR")),
            "native_eligibility": elig,
            "reason": reason,
            "provenance": "external_reference" if fid.startswith("NV-") else ("external_benchmark" if "zenodo" in scope or fid in ("RN", "MEM", "GLU", "ST", "RIB", "PEP") else "campaign"),
        })
    return rows


def build_table2_performance(speed_cells: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for c in speed_cells:
        if c.get("completed_valid") == 12 and c.get("decision") in ("QUALIFIED", "TIMING ONLY"):
            gain_str = f"{c['gain']:.3f}x [{c['low95']:.3f}, {c['high95']:.3f}]"
            whole_str = f"{c['whole_gain']:.3f}x [{c['whole_low95']:.3f}, {c['whole_high95']:.3f}]"
        else:
            gain_str = c.get("decision", "INCOMPLETE")
            whole_str = c.get("decision", "INCOMPLETE")
        rows.append({
            "system": c["system"],
            "host": c["host"],
            "gpu_form": c["gpu"],
            "gpu_count": c["gpu_count"],
            "s_version": c.get("release", STABLE_RELEASE),
            "smax_ns_day": _fmt(c.get("Smax_ns_per_day"), 2, empty=c.get("Smax_status") or "MISSING"),
            "s_ns_day": _fmt(c.get("S_ns_per_day_median"), 2),
            "p_ns_day": _fmt(c.get("P_ns_per_day_median"), 2),
            "paired_gain_95ci": gain_str,
            "whole_process_gain_95ci": whole_str,
            "p_j_per_ns": _fmt(c.get("P_J_per_ns_median"), 3),
            "p_usd_per_us": _fmt(c.get("P_usd_per_us"), 3),
            "attempts_valid": f"{c.get('attempts', 0)} / {c.get('completed_valid', 0)}",
            "science": c.get("science", "PENDING"),
            "gate_status": c.get("decision", "INCOMPLETE"),
        })
    return rows


def build_table3_correctness(g4_data: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not g4_data or not g4_data.get("systems"):
        return []
    rows = []
    for sys_id, payload in sorted(g4_data["systems"].items()):
        for ep_key, ep in sorted(payload.get("primary_endpoints", {}).items()):
            ci = ep.get("ci90")
            mg = ep.get("margin")
            rows.append({
                "system": sys_id,
                "endpoint": ep_key,
                "units": ep.get("units", ""),
                "n": ep.get("n", 0),
                "s_mean": _fmt(ep.get("s_mean"), 5),
                "p_mean": _fmt(ep.get("p_mean"), 5),
                "paired_effect_90ci": f"{ep['effect']:.5f} [{ci[0]:.5f}, {ci[1]:.5f}]" if ci else "MISSING",
                "margin": f"[{mg[0]}, {mg[1]}]" if mg else "",
                "worst_seed_effect": _fmt(ep.get("worst_seed_effect"), 5),
                "min_ess": _fmt(ep.get("min_trace_ess"), 1),
                "verdict": ep.get("verdict", "INCONCLUSIVE"),
            })
    return rows


def build_table4_scale(scale_data: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not scale_data:
        return []
    rows = []
    for r in scale_data:
        st = r.get("state", "MISSING")
        rate = _fmt(r.get("ns_per_day_median", r.get("Qg_ns_per_day")), 2, empty=st)
        rows.append({
            "system": r["system"],
            "mode": r.get("mode", "one trajectory"),
            "arm": r.get("arm", "S"),
            "gpus": r["active_gpus"],
            "state": st,
            "rate_ns_day": rate,
            "speedup": _fmt(r.get("speedup"), 3, empty=st if st in ("OOM", "UNSUPPORTED", "MISSING") else "-"),
            "efficiency": _fmt(r.get("efficiency"), 3, empty="-"),
            "whole_node_usd_per_us": _fmt(r.get("whole_node_usd_per_us"), 3, empty="-"),
            "provenance": r.get("provenance", "campaign"),
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, default=REPO_ROOT / "release")
    ap.add_argument("--speed-json", type=Path, default=None)
    ap.add_argument("--g4-json", type=Path, default=None)
    ap.add_argument("--scale-json", type=Path, default=None)
    args = ap.parse_args()

    matrix = load_matrix()
    tdir = args.release / "tables"

    t1 = build_table1_scope(matrix)
    _write_csv_and_md(
        tdir, "table1_scope", "Table 1 — Scope & Native Eligibility",
        ["fixture_id", "model", "particles", "charge_pct", "constraints", "electrostatics", "dt_fs", "output_xtc", "native_eligibility", "reason", "provenance"],
        t1,
    )

    speed_cells = []
    sp = args.speed_json or (args.release / "speed_summary.json")
    if sp.is_file():
        speed_cells = json.loads(sp.read_text(encoding="utf-8")).get("cells", [])
    t2 = build_table2_performance(speed_cells)
    _write_csv_and_md(
        tdir, "table2_performance", "Table 2 — Paired Performance (6 blocks, S vs P)",
        ["system", "host", "gpu_form", "gpu_count", "s_version", "smax_ns_day", "s_ns_day", "p_ns_day", "paired_gain_95ci", "whole_process_gain_95ci", "p_j_per_ns", "p_usd_per_us", "attempts_valid", "science", "gate_status"],
        t2,
    )

    g4_data = json.loads(args.g4_json.read_text(encoding="utf-8")) if (args.g4_json and args.g4_json.is_file()) else None
    t3 = build_table3_correctness(g4_data)
    _write_csv_and_md(
        tdir, "table3_correctness", "Table 3 — G4 Multi-Seed Equivalence (90% Paired t CI)",
        ["system", "endpoint", "units", "n", "s_mean", "p_mean", "paired_effect_90ci", "margin", "worst_seed_effect", "min_ess", "verdict"],
        t3,
    )

    scale_raw = json.loads(args.scale_json.read_text(encoding="utf-8")) if (args.scale_json and args.scale_json.is_file()) else None
    if isinstance(scale_raw, dict):
        scale_data = list(scale_raw.get("h4a", [])) + list(scale_raw.get("h4b", []))
    else:
        scale_data = scale_raw
    t4 = build_table4_scale(scale_data)
    _write_csv_and_md(
        tdir, "table4_scale", "Table 4 — H4 Scaling & Replica Throughput",
        ["system", "mode", "arm", "gpus", "state", "rate_ns_day", "speedup", "efficiency", "whole_node_usd_per_us", "provenance"],
        t4,
    )

    ledger_csv = args.release / "ledger.csv"
    if ledger_csv.is_file():
        with open(ledger_csv, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            lrows = list(reader)
            lcols = list(reader.fieldnames or [])
        _write_csv_and_md(tdir, "table_si_all_runs", "Table SI — All Scheduled & Attempted Runs", lcols, lrows)

    print(f"TABLES written to {tdir} (t1={len(t1)}, t2={len(t2)}, t3={len(t3)}, t4={len(t4)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
