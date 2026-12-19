#!/usr/bin/env python3
"""Wrap docs/validation/figure-kit.zip (add_results.py) and emit §23 Figures 2–5.

NEVER modifies docs/validation/figure-kit.zip; extracts into a temporary directory.
Outputs deterministic vector PDF + SVG (178 mm double-column / 86 mm single-column,
embedded fonts, final type >= 8 pt, lines >= 0.5 pt, grayscale-safe palette) and a
distinct CSV plotting table beside every figure.

When an input has 0 eligible rows (e.g. empty runs/), emits a header-only CSV and
explicit `status: "EMPTY_NO_DATA"` in figure_manifest.json without fabricating plots.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from typing import Any
import zipfile

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ANALYSIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ANALYSIS_DIR.parent
SRC_DIR = REPO_ROOT / "src"
for p in (str(SRC_DIR), str(ANALYSIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nova_common import FIGURE_KIT_PATH, atomic_write_text, sha256_file, verify_pinned_docs, write_json  # noqa: E402
from score_speed import step_invariant_config_signature  # noqa: E402

plt.rcParams.update({
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "nova-pub-v1",
    "font.size": 8.5,
    "font.family": "DejaVu Sans",
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 8.0,
})

MM_TO_IN = 1.0 / 25.4
DOUBLE_COL_IN = 178.0 * MM_TO_IN
SINGLE_COL_IN = 86.0 * MM_TO_IN

# Grayscale-safe editorial palette (paired with distinct markers/hatches)
C_TEAL = "#006D69"
C_TERRA = "#A6411F"
C_SLATE = "#254760"
C_OCHRE = "#A67C00"
C_CHARCOAL = "#2E2E2E"
C_STONE = "#7A8288"
C_SHADE = "#EAE7E1"

HOST_MARKERS: dict[str, str] = {"R1": "o", "R2": "s", "H1": "^", "K1": "D", "G1": "v", "R3": "P", "H4": "*"}
STAGE_STYLES: tuple[tuple[str, str, str], ...] = (
    ("list_rebuild", "#254760", ""),
    ("prune", "#006D69", "//"),
    ("force", "#A67C00", ""),
    ("coupling", "#6B5B95", "\\\\"),
    ("transfers", "#A6411F", ""),
    ("idle", "#B8BEC2", ".."),
    ("io", "#2E2E2E", "xx"),
)


def _save_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({c: r.get(c, "") for c in cols})
    atomic_write_text(path, buf.getvalue())
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path), "rows": len(rows)}


def _save_vec(fig: plt.Figure, out_dir: Path, stem: str) -> dict[str, dict[str, Any]]:
    produced: dict[str, dict[str, Any]] = {}
    pdf = out_dir / f"{stem}.pdf"
    svg = out_dir / f"{stem}.svg"
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(svg)
    plt.close(fig)
    for dst in (pdf, svg):
        produced[dst.name] = {"bytes": dst.stat().st_size, "sha256": sha256_file(dst)}
    return produced


def contiguous_valid_segments(xs: list[float], ys: list[float | None]) -> list[tuple[list[float], list[float]]]:
    """Split (xs, ys) into maximal contiguous runs where y is finite; never bridge missing/OOM points."""
    if len(xs) != len(ys):
        raise ValueError("xs and ys must have equal length")
    segs: list[tuple[list[float], list[float]]] = []
    cur_x: list[float] = []
    cur_y: list[float] = []
    for x, y in zip(xs, ys):
        if y is not None and math.isfinite(float(y)):
            cur_x.append(float(x))
            cur_y.append(float(y))
        elif cur_x:
            segs.append((cur_x, cur_y))
            cur_x, cur_y = [], []
    if cur_x:
        segs.append((cur_x, cur_y))
    return segs


def compute_pareto_frontier_2d_min(
    points: list[dict[str, Any]],
    *,
    x_key: str = "p_j_per_ns",
    y_key: str = "p_usd_per_us",
    group_key: str = "endpoint_group",
) -> dict[str, list[dict[str, Any]]]:
    """Compute lower-left 2D Pareto frontier strictly among PASS rows sharing identical endpoints.

    Excludes FAIL, SCREEN, INCONCLUSIVE, PENDING, and non-positive/non-finite points.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in points:
        if str(p.get("science") or "").upper() != "PASS":
            continue
        xv, yv = p.get(x_key), p.get(y_key)
        if xv is None or yv is None:
            continue
        xf, yf = float(xv), float(yv)
        if not (math.isfinite(xf) and math.isfinite(yf) and xf > 0 and yf > 0):
            continue
        grp = str(p.get(group_key) or p.get("system") or "")
        grouped[grp].append(p)

    frontiers: dict[str, list[dict[str, Any]]] = {}
    for grp, pts in sorted(grouped.items()):
        pts_sorted = sorted(pts, key=lambda r: (float(r[x_key]), float(r[y_key])))
        best_y = float("inf")
        front: list[dict[str, Any]] = []
        for p in pts_sorted:
            yf = float(p[y_key])
            if yf < best_y - 1e-12:
                front.append(p)
                best_y = yf
        frontiers[grp] = front
    return frontiers


def _load_archived_evidence() -> list[dict[str, Any]]:
    with zipfile.ZipFile(FIGURE_KIT_PATH, "r") as zf:
        ev = json.loads(zf.read("figure-kit/evidence.json").decode("utf-8"))
    out: list[dict[str, Any]] = []
    for r in ev.get("runs", []):
        pairs = [float(x) for x in r.get("pair", [])]
        if pairs:
            out.append({
                "label": str(r.get("name", "")),
                "median_ratio": float(st.median(pairs)),
                "min_ratio": min(pairs),
                "max_ratio": max(pairs),
                "median_s_ns_day": float(st.median(r["stock"])) if r.get("stock") else None,
                "median_p_ns_day": float(st.median(r["candidate"])) if r.get("candidate") else None,
            })
    return out


def _prepare_kit_csv_rate_normalized(
    speed_csv: Path,
    dst_csv: Path,
    kit_plan_path: Path,
    ledger_csv: Path | None = None,
) -> list[str]:
    """Copy speed_csv for immutable figure-kit/add_results.py.

    Raw release/speed-input.csv is NEVER modified. If a completed 12-row (host, system) cell
    uses the PI short-stock protocol (different measured_steps or reset_step across S and P
    or between Block 1 10-ns energy+speed and Blocks 2-6 speed runs while release, gpu_uuid_hash,
    tpr_sha256, dt_fs, and step-invariant runtime config all match), project each row's wall time
    cleanly onto the cell's common P step count so add_results.py's pair[S]/pair[P] ratio equals
    the exact paired throughput ratio (rate_P / rate_S).
    """
    plan = json.loads(kit_plan_path.read_text(encoding="utf-8"))
    plan_by_id = {r["id"]: r for r in plan["schedule"] if r["track"] == "speed"}
    with open(speed_csv, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]

    receipt_by_id: dict[str, str] = {}
    lpath = ledger_csv if ledger_csv is not None else (speed_csv.parent / "ledger.csv")
    if lpath.is_file():
        with open(lpath, newline="", encoding="utf-8-sig") as lfh:
            for lr in csv.DictReader(lfh):
                if str(lr.get("state")) in ("VALID", "PASS", "OK") and lr.get("receipt_path"):
                    receipt_by_id[lr["id"]] = lr["receipt_path"]

    by_cell: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        p = plan_by_id.get(r["id"])
        if p:
            by_cell.setdefault((p["host"], p["system"]), []).append(r)

    normalized_cells: list[str] = []
    for (host, sys_id), grp in sorted(by_cell.items()):
        if sum(1 for r in grp if r.get("state") == "VALID") != 12:
            continue
        if len({r["measured_steps"] for r in grp}) == 1 and len({r["reset_step"] for r in grp}) == 1:
            continue
        # Only normalize if core pairing invariants (release, gpu_uuid_hash, tpr_sha256, dt_fs) match
        if any(len({r[k] for r in grp}) != 1 for k in ("release", "gpu_uuid_hash", "tpr_sha256", "dt_fs")):
            continue
        # If an arm's config_sha256 differs only because Block 1 ran 10 ns (-nsteps/-resetstep)
        # while Blocks 2-6 ran ~41 s with 100% identical binary/lib/flags/env, verify via raw receipts
        # before aligning config_sha256 in the temporary kit input copy.
        lbase = lpath.resolve().parent.parent if lpath.is_file() else None
        for is_s_arm in (True, False):
            arm_rows = [r for r in grp if (plan_by_id[r["id"]]["arm"] == "S") == is_s_arm]
            if len({r["config_sha256"] for r in arm_rows}) > 1:
                sigs = {
                    step_invariant_config_signature(receipt_by_id.get(r["id"]), base_dir=lbase)
                    for r in arm_rows
                }
                if None not in sigs and len(sigs) == 1:
                    steady = [r["config_sha256"] for r in arm_rows if int(plan_by_id[r["id"]]["block"]) >= 2]
                    canonical_cfg = steady[0] if steady else arm_rows[0]["config_sha256"]
                    for r in arm_rows:
                        r["config_sha256"] = canonical_cfg
        p_rows = [r for r in grp if plan_by_id[r["id"]]["arm"] != "S"]
        common_msteps = int(p_rows[0]["measured_steps"])
        common_rstep = int(p_rows[0]["reset_step"])
        common_tot = common_msteps + common_rstep
        for r in grp:
            rm = int(r["measured_steps"])
            rr = int(r["reset_step"])
            ms = float(r["measured_s"])
            ps = float(r["process_s"])
            eq_ms = ms * (common_msteps / rm)
            eq_ps = ps * (common_tot / (rm + rr))
            if eq_ps < eq_ms:
                eq_ps = eq_ms
            r["measured_steps"] = str(common_msteps)
            r["reset_step"] = str(common_rstep)
            r["measured_s"] = f"{eq_ms:.6f}"
            r["process_s"] = f"{eq_ps:.6f}"
        normalized_cells.append(f"{host}:{sys_id}")

    with open(dst_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return normalized_cells


def run_figure_kit_add_results(speed_csv: Path, out_dir: Path, *, stem: str = "measured") -> dict[str, Any]:
    """Execute figure-kit/add_results.py in an isolated temp dir without touching figure-kit.zip."""
    verify_pinned_docs()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with zipfile.ZipFile(FIGURE_KIT_PATH, "r") as zf:
            zf.extractall(tmp)
        kit_dir = tmp / "figure-kit"
        local_csv = kit_dir / "input_copy.csv"
        normalized_cells = _prepare_kit_csv_rate_normalized(speed_csv, local_csv, kit_dir / "benchmark-matrix.json")
        out_base = kit_dir / stem
        mpl_dir = tmp / "mplconfig"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        (mpl_dir / "matplotlibrc").write_text("svg.hashsalt : nova-pub-v1\n", encoding="utf-8")
        sub_env = dict(os.environ)
        sub_env["SOURCE_DATE_EPOCH"] = "0"
        sub_env["MPLCONFIGDIR"] = str(mpl_dir)
        proc = subprocess.run(
            [sys.executable, "-B", "add_results.py", "--input", str(local_csv), "--output", str(out_base)],
            cwd=str(kit_dir),
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"figure-kit add_results.py failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")
        produced: dict[str, dict[str, Any]] = {}
        for ext in (".csv", ".pdf", ".svg"):
            src = kit_dir / f"{stem}{ext}"
            if src.is_file():
                dst = out_dir / f"{stem}{ext}"
                shutil.copyfile(src, dst)
                produced[dst.name] = {"bytes": dst.stat().st_size, "sha256": sha256_file(dst)}
        complete_cells = 0
        total_cells = 0
        if (out_dir / f"{stem}.csv").is_file():
            with open(out_dir / f"{stem}.csv", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    total_cells += 1
                    if int(row["completed"]) == 12:
                        complete_cells += 1
    return {
        "stdout": proc.stdout.strip(),
        "complete_cells": complete_cells,
        "total_cells": total_cells,
        "rate_normalized_short_stock_cells": normalized_cells,
        "produced": produced,
    }


def plot_g4_margin_forest(g4_json: Path | None, out_dir: Path) -> dict[str, Any]:
    """§23 Figure 2 (right panel): signed G4 effects scaled by practical margin (±1 shaded)."""
    cols = ["system", "endpoint", "kind", "effect", "ci90_lo", "ci90_hi", "margin_lo", "margin_hi", "scaled_effect", "scaled_lo", "scaled_hi", "verdict"]
    rows: list[dict[str, Any]] = []
    if g4_json is not None and g4_json.is_file():
        data = json.loads(g4_json.read_text(encoding="utf-8"))
        for sys_id, payload in sorted(data.get("systems", {}).items()):
            for ep_key, ep in sorted(payload.get("primary_endpoints", {}).items()):
                ci, mg = ep.get("ci90"), ep.get("margin")
                if not ci or not mg:
                    continue
                center = 1.0 if ep.get("kind") == "ratio" else 0.0
                half = max(abs(mg[1] - center), abs(center - mg[0]))
                if half <= 0:
                    continue
                rows.append({
                    "system": sys_id, "endpoint": ep_key, "kind": ep.get("kind", "diff"),
                    "effect": ep["effect"], "ci90_lo": ci[0], "ci90_hi": ci[1],
                    "margin_lo": mg[0], "margin_hi": mg[1],
                    "scaled_effect": (ep["effect"] - center) / half,
                    "scaled_lo": (ci[0] - center) / half,
                    "scaled_hi": (ci[1] - center) / half,
                    "verdict": ep.get("verdict", "INCONCLUSIVE"),
                })
    csv_info = _save_csv(out_dir / "fig2_g4_margins_data.csv", cols, rows)
    if not rows:
        return {"status": "EMPTY_NO_DATA", "data_csv": csv_info, "files": {}}

    height_in = max(2.6, 0.25 * len(rows) + 0.95)
    fig, ax = plt.subplots(figsize=(DOUBLE_COL_IN, height_in))
    ax.axvspan(-1.0, 1.0, color=C_SHADE, zorder=0)
    ax.axvline(0.0, color=C_CHARCOAL, ls="--", lw=0.6, zorder=1)
    colors = {"PASS": C_TEAL, "FAIL": C_TERRA, "INCONCLUSIVE": C_STONE}
    for i, r in enumerate(rows):
        c = colors.get(r["verdict"], C_STONE)
        filled = r["verdict"] == "PASS"
        ax.errorbar(
            r["scaled_effect"], i,
            xerr=[[r["scaled_effect"] - r["scaled_lo"]], [r["scaled_hi"] - r["scaled_effect"]]],
            fmt="o", markersize=4.2, capsize=2.0, lw=0.9, color=c,
            mfc=c if filled else "white", zorder=3,
        )
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['system']} · {r['endpoint']}" for r in rows], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Paired effect (P vs S) scaled by practical margin (90% CI)")
    ax.set_title("a   G4 multi-seed equivalence summary (shaded = ±1 locked margin)", loc="left")
    ax.spines[["right", "top"]].set_visible(False)
    fig.tight_layout()
    return {"status": "RENDERED", "data_csv": csv_info, "files": _save_vec(fig, out_dir, "fig2_g4_margins")}


def plot_fig3_mechanism(speed_json: Path | None, ablation_json: Path | None, out_dir: Path) -> dict[str, Any]:
    """§23 Figure 3: (a) archived vs new release timing facets; (b) µs/step or critical-path breakdown."""
    cols = ["panel", "series", "host", "system", "arm", "provenance", "ratio", "low95", "high95", "us_per_step", "stages_json"]
    top_rows: list[dict[str, Any]] = []
    bot_rows: list[dict[str, Any]] = []

    complete_cells: list[dict[str, Any]] = []
    if speed_json is not None and speed_json.is_file():
        for c in json.loads(speed_json.read_text(encoding="utf-8")).get("cells", []):
            if c.get("completed_valid") == 12 and c.get("decision") in ("QUALIFIED", "TIMING ONLY"):
                complete_cells.append(c)

    if complete_cells:
        for ar in _load_archived_evidence():
            sys_guess = ar["label"].split("/")[0].strip().split()[0]
            top_rows.append({
                "panel": "a", "series": f"{ar['label']} (archived)", "host": "archived",
                "system": sys_guess, "arm": ar["label"], "provenance": "archived_retrospective",
                "ratio": ar["median_ratio"], "low95": ar["min_ratio"], "high95": ar["max_ratio"],
                "us_per_step": "", "stages_json": "",
            })
        for c in sorted(complete_cells, key=lambda x: (x["system"], x["host"])):
            top_rows.append({
                "panel": "a", "series": f"{c['system']} / {c['host']} ({c['decision']})", "host": c["host"],
                "system": c["system"], "arm": "P vs S", "provenance": f"prospective_{c.get('release', '2026.4')}",
                "ratio": c["gain"], "low95": c["low95"], "high95": c["high95"],
                "us_per_step": "", "stages_json": "",
            })

    if ablation_json is not None and ablation_json.is_file():
        ab = json.loads(ablation_json.read_text(encoding="utf-8"))
        entries = ab.get("entries", ab) if isinstance(ab, dict) else ab
        for e in entries:
            bot_rows.append({
                "panel": "b", "series": f"{e['system']} · {e['arm']}", "host": e.get("host", "R3"),
                "system": e["system"], "arm": e["arm"], "provenance": "prospective_ablation",
                "ratio": "", "low95": "", "high95": "",
                "us_per_step": float(e["us_per_step"]),
                "stages_json": json.dumps(e["stages_us"], sort_keys=True) if e.get("stages_us") else "",
                "_stages": e.get("stages_us") or {},
            })
    elif complete_cells:
        # Derive Smax / S / P-graph elapsed µs/step bars from completed speed cells
        for c in sorted(complete_cells, key=lambda x: (x["system"], x["host"])):
            dt_fs = float(c.get("dt_fs", 20.0))
            if c.get("Smax_ns_per_day"):
                bot_rows.append({"panel": "b", "series": f"{c['system']} ({c['host']}) · Smax", "host": c["host"], "system": c["system"], "arm": "Smax", "provenance": "prospective_speed", "ratio": "", "low95": "", "high95": "", "us_per_step": 86400.0 * dt_fs / float(c["Smax_ns_per_day"]), "stages_json": "", "_stages": {}})
            bot_rows.append({"panel": "b", "series": f"{c['system']} ({c['host']}) · S", "host": c["host"], "system": c["system"], "arm": "S", "provenance": "prospective_speed", "ratio": "", "low95": "", "high95": "", "us_per_step": float(c["S_us_per_step_median"]), "stages_json": "", "_stages": {}})
            bot_rows.append({"panel": "b", "series": f"{c['system']} ({c['host']}) · P-graph", "host": c["host"], "system": c["system"], "arm": "P-graph", "provenance": "prospective_speed", "ratio": "", "low95": "", "high95": "", "us_per_step": float(c["P_us_per_step_median"]), "stages_json": "", "_stages": {}})

    all_rows = top_rows + [{k: v for k, v in r.items() if not k.startswith("_")} for r in bot_rows]
    csv_info = _save_csv(out_dir / "fig3_mechanism_data.csv", cols, all_rows)
    if not top_rows and not bot_rows:
        return {"status": "EMPTY_NO_DATA", "data_csv": csv_info, "files": {}}

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(DOUBLE_COL_IN, max(118.0, 18.0 + 7.5 * (len(top_rows) + len(bot_rows))) * MM_TO_IN), gridspec_kw={"height_ratios": [max(2, len(top_rows)), max(2, len(bot_rows))]})
    # Panel a
    ax_a.axvline(1.0, color=C_STONE, ls="--", lw=0.6)
    ax_a.grid(axis="x", lw=0.5, color="#E1E5E7")
    for i, r in enumerate(top_rows):
        is_arch = r["provenance"] == "archived_retrospective"
        c = C_STONE if is_arch else (C_TEAL if "QUALIFIED" in r["series"] else C_TERRA)
        ax_a.errorbar(
            r["ratio"], i,
            xerr=[[max(0.0, r["ratio"] - r["low95"])], [max(0.0, r["high95"] - r["ratio"])]],
            fmt="s" if is_arch else "o", markersize=4.5, capsize=2.0, lw=0.9,
            color=c, mfc="white" if (is_arch or "TIMING" in r["series"]) else c,
        )
    if not top_rows:
        ax_a.text(0.5, 0.5, "No completed prospective speed cells yet", transform=ax_a.transAxes, ha="center", va="center", fontsize=8.5, color=C_STONE)
    ax_a.set_yticks(range(len(top_rows)))
    ax_a.set_yticklabels([r["series"] for r in top_rows], fontsize=8.0)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Paired speed ratio P / S (×); archived shows min–max, prospective shows 95% CI")
    ax_a.set_title("a   Archived retrospective vs. prospective 2026.4 timing", loc="left")
    ax_a.spines[["right", "top"]].set_visible(False)

    # Panel b
    ax_b.grid(axis="x", lw=0.5, color="#E1E5E7")
    arm_colors = {"Smax": C_SLATE, "S": "#4F6D85", "T": C_STONE, "P-direct": C_OCHRE, "P-graph": C_TEAL}
    any_stages = any(bool(r.get("_stages")) for r in bot_rows)
    used_stages: set[str] = set()
    for i, r in enumerate(bot_rows):
        stages = r.get("_stages") or {}
        if stages:
            left = 0.0
            for sname, scol, shatch in STAGE_STYLES:
                val = float(stages.get(sname, 0.0))
                if val > 0:
                    lbl = sname.replace("_", " ") if sname not in used_stages else None
                    used_stages.add(sname)
                    ax_b.barh(i, val, left=left, height=0.62, color=scol, edgecolor=C_CHARCOAL, lw=0.5, hatch=shatch, label=lbl)
                    left += val
        else:
            ax_b.barh(i, r["us_per_step"], height=0.62, color=arm_colors.get(r["arm"], C_SLATE), edgecolor=C_CHARCOAL, lw=0.5)
    ax_b.set_yticks(range(len(bot_rows)))
    ax_b.set_yticklabels([r["series"] for r in bot_rows], fontsize=8.0)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Nonoverlapping critical-path time (µs/step)" if any_stages else "Elapsed time per step (µs/step; no overlapping kernel sum)")
    ax_b.set_title("b   Per-step latency across Smax, S, T, P-direct, and P-graph", loc="left")
    ax_b.spines[["right", "top"]].set_visible(False)
    if any_stages:
        ax_b.legend(loc="lower right", frameon=False, ncol=3, fontsize=8.0)
    fig.tight_layout()
    return {"status": "RENDERED", "data_csv": csv_info, "files": _save_vec(fig, out_dir, "fig3_mechanism")}


def plot_fig4_tradeoffs(speed_json: Path | None, out_dir: Path) -> dict[str, Any]:
    """§23 Figure 4: (a) paired gain vs N; (b) $/µs vs J/ns with PASS-only Pareto frontier."""
    cols = ["host", "system", "endpoint_group", "dt_fs", "n_particles", "science", "decision", "gain", "low95", "high95", "p_j_per_ns", "p_usd_per_us", "on_pareto_frontier"]
    rows: list[dict[str, Any]] = []
    if speed_json is not None and speed_json.is_file():
        for c in json.loads(speed_json.read_text(encoding="utf-8")).get("cells", []):
            if c.get("completed_valid") == 12 and c.get("decision") in ("QUALIFIED", "TIMING ONLY"):
                rows.append({
                    "host": c["host"],
                    "system": c["system"],
                    "endpoint_group": str(c.get("endpoint_group") or c["system"]),
                    "dt_fs": float(c.get("dt_fs", 20.0)),
                    "n_particles": int(c["expected_particles"]) if c.get("expected_particles") else None,
                    "science": str(c.get("science", "SCREEN")).upper(),
                    "decision": str(c["decision"]),
                    "gain": float(c["gain"]),
                    "low95": float(c["low95"]),
                    "high95": float(c["high95"]),
                    "p_j_per_ns": c.get("P_J_per_ns_median"),
                    "p_usd_per_us": c.get("P_usd_per_us"),
                    "on_pareto_frontier": False,
                })

    frontiers = compute_pareto_frontier_2d_min(rows)
    pareto_keys = {(p["host"], p["system"], p["endpoint_group"]) for pts in frontiers.values() for p in pts}
    for r in rows:
        r["on_pareto_frontier"] = (r["host"], r["system"], r["endpoint_group"]) in pareto_keys

    csv_info = _save_csv(out_dir / "fig4_tradeoffs_data.csv", cols, rows)
    if not rows:
        return {"status": "EMPTY_NO_DATA", "data_csv": csv_info, "files": {}, "pareto_groups": {}}

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE_COL_IN, 82.0 * MM_TO_IN))
    # Panel a: paired gain vs N
    ax_a.axhline(1.0, color=C_STONE, ls="--", lw=0.6)
    ax_a.axhline(5.0, color=C_STONE, ls=":", lw=0.6)
    ax_a.set_xscale("log")
    ax_a.grid(True, which="major", lw=0.5, color="#E1E5E7")
    for r in rows:
        if not r["n_particles"]:
            continue
        mk = HOST_MARKERS.get(r["host"], "o")
        if r["science"] == "FAIL":
            ax_a.plot(r["n_particles"], r["gain"], "x", color=C_TERRA, ms=7.0, mew=1.8, zorder=4)
            ax_a.text(r["n_particles"] * 1.06, r["gain"], f"FAIL ({r['host']})", fontsize=8.0, color=C_TERRA, va="center")
        elif r["decision"] == "QUALIFIED":
            ax_a.errorbar(r["n_particles"], r["gain"], yerr=[[r["gain"] - r["low95"]], [r["high95"] - r["gain"]]], fmt=mk, color=C_TEAL, mfc=C_TEAL, ms=4.8, capsize=2.0, lw=0.9, zorder=3)
        else:
            ax_a.errorbar(r["n_particles"], r["gain"], yerr=[[r["gain"] - r["low95"]], [r["high95"] - r["gain"]]], fmt=mk, color=C_SLATE, mfc="white", ms=4.8, capsize=2.0, lw=0.9, zorder=2)
    ax_a.set_xlabel("Particle count N (beads, fixed 20 fs Martini 3 CG)")
    ax_a.set_ylabel("Paired speed gain P / S (×, 95% CI)")
    ax_a.set_title("a   Gain vs. system size", loc="left")
    ax_a.spines[["right", "top"]].set_visible(False)

    # Panel b: $/µs vs J/ns + PASS-only Pareto frontier per endpoint_group
    ax_b.grid(True, which="major", lw=0.5, color="#E1E5E7")
    for r in rows:
        if r["p_j_per_ns"] is None or r["p_usd_per_us"] is None:
            continue
        x, y = float(r["p_j_per_ns"]), float(r["p_usd_per_us"])
        mk = HOST_MARKERS.get(r["host"], "o")
        if r["science"] == "FAIL":
            ax_b.plot(x, y, "x", color=C_TERRA, ms=7.0, mew=1.8, zorder=4)
            ax_b.text(x, y, " FAIL", fontsize=8.0, color=C_TERRA, va="bottom")
        elif r["science"] == "PASS":
            ax_b.plot(x, y, mk, color=C_TEAL, mfc=C_TEAL, ms=5.0, zorder=3)
        else:
            ax_b.plot(x, y, mk, color=C_SLATE, mfc="white", ms=4.8, zorder=2)
    linestyles = ("-", "--", "-.", ":")
    for gi, (grp, pts) in enumerate(sorted(frontiers.items())):
        if len(pts) >= 2:
            ax_b.plot(
                [float(p["p_j_per_ns"]) for p in pts],
                [float(p["p_usd_per_us"]) for p in pts],
                ls=linestyles[gi % len(linestyles)], color=C_TEAL, lw=1.1,
                label=f"Pareto ({grp}, PASS)", zorder=1,
            )
    ax_b.set_xlabel("Gross GPU energy (J/ns)")
    ax_b.set_ylabel("Rental cost ($/µs)")
    ax_b.set_title("b   Cost vs. energy (Pareto = PASS only)", loc="left")
    ax_b.spines[["right", "top"]].set_visible(False)
    if ax_b.get_legend_handles_labels()[0]:
        ax_b.legend(loc="upper right", frameon=False, fontsize=8.0)
    leg = [
        Line2D([0], [0], marker="o", color=C_TEAL, mfc=C_TEAL, ls="", ms=5, label="QUALIFIED / PASS"),
        Line2D([0], [0], marker="o", color=C_SLATE, mfc="white", ls="", ms=5, label="TIMING ONLY / SCREEN"),
        Line2D([0], [0], marker="x", color=C_TERRA, ls="", ms=6.5, mew=1.8, label="FAIL (excluded from Pareto)"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    return {
        "status": "RENDERED",
        "data_csv": csv_info,
        "files": _save_vec(fig, out_dir, "fig4_tradeoffs"),
        "pareto_groups": {g: [(p["host"], p["system"]) for p in pts] for g, pts in frontiers.items()},
    }


def plot_fig5_scaling(scale_json: Path | None, out_dir: Path) -> dict[str, Any]:
    """§23 Figure 5: discrete 1/2/4 ticks separating H4a strong scaling from H4b replica throughput."""
    cols = ["panel", "system", "mode", "arm", "active_gpus", "state", "rate_ns_day", "rate_min", "rate_max", "speedup", "efficiency", "ref_gpu_count", "ref_is_alt", "whole_node_usd_per_us"]
    h4a_rows: list[dict[str, Any]] = []
    h4b_raw: list[dict[str, Any]] = []
    if scale_json is not None and scale_json.is_file():
        raw = json.loads(scale_json.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            h4a_rows = list(raw.get("h4a", []))
            h4b_raw = list(raw.get("h4b", []))
        elif isinstance(raw, list):
            for r in raw:
                if r.get("mode") == "replicas":
                    h4b_raw.append(r)
                else:
                    h4a_rows.append(r)

    # Aggregate H4b replica blocks by (system, arm, active_gpus)
    h4b_agg: dict[tuple[str, str, int], dict[str, Any]] = {}
    h4b_groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in h4b_raw:
        h4b_groups[(r["system"], r.get("arm", "S"), int(r["active_gpus"]))].append(r)
    for (sys_id, arm, g), items in sorted(h4b_groups.items()):
        valids = [x for x in items if x.get("state") == "VALID" and x.get("Qg_ns_per_day") is not None]
        if valids:
            rates = [float(x["Qg_ns_per_day"]) for x in valids]
            effs = [float(x["efficiency"]) for x in valids if x.get("efficiency") is not None]
            costs = [float(x["whole_node_usd_per_us"]) for x in valids if x.get("whole_node_usd_per_us") is not None]
            h4b_agg[(sys_id, arm, g)] = {
                "system": sys_id, "arm": arm, "active_gpus": g, "state": "VALID",
                "rate_ns_day": float(st.median(rates)), "rate_min": min(rates), "rate_max": max(rates),
                "efficiency": float(st.median(effs)) if effs else None,
                "whole_node_usd_per_us": float(st.median(costs)) if costs else None,
            }
        else:
            h4b_agg[(sys_id, arm, g)] = {
                "system": sys_id, "arm": arm, "active_gpus": g, "state": str(items[-1].get("state", "INCOMPLETE")),
                "rate_ns_day": None, "rate_min": None, "rate_max": None, "efficiency": None, "whole_node_usd_per_us": None,
            }

    csv_rows: list[dict[str, Any]] = []
    for r in sorted(h4a_rows, key=lambda x: (x["system"], int(x["active_gpus"]))):
        csv_rows.append({
            "panel": "a/b", "system": r["system"], "mode": "one trajectory", "arm": r.get("arm", "S"),
            "active_gpus": int(r["active_gpus"]), "state": r.get("state", "MISSING"),
            "rate_ns_day": r.get("ns_per_day_median", ""), "rate_min": "", "rate_max": "",
            "speedup": r.get("speedup", ""), "efficiency": r.get("efficiency", ""),
            "ref_gpu_count": r.get("ref_gpu_count", ""), "ref_is_alt": r.get("ref_is_alt", ""),
            "whole_node_usd_per_us": r.get("whole_node_usd_per_us", ""),
        })
    for r in h4b_agg.values():
        csv_rows.append({
            "panel": "c/d", "system": r["system"], "mode": "replicas", "arm": r["arm"],
            "active_gpus": r["active_gpus"], "state": r["state"],
            "rate_ns_day": r["rate_ns_day"] if r["rate_ns_day"] is not None else "",
            "rate_min": r["rate_min"] if r["rate_min"] is not None else "",
            "rate_max": r["rate_max"] if r["rate_max"] is not None else "",
            "speedup": "", "efficiency": r["efficiency"] if r["efficiency"] is not None else "",
            "ref_gpu_count": 1, "ref_is_alt": False,
            "whole_node_usd_per_us": r["whole_node_usd_per_us"] if r["whole_node_usd_per_us"] is not None else "",
        })
    csv_info = _save_csv(out_dir / "fig5_scaling_data.csv", cols, csv_rows)
    has_any_valid = any(r.get("state") == "VALID" for r in h4a_rows) or any(r["state"] == "VALID" for r in h4b_agg.values())
    if not has_any_valid:
        return {"status": "EMPTY_NO_DATA", "data_csv": csv_info, "files": {}}

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE_COL_IN, 108.0 * MM_TO_IN))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    pos_map = {1: 0, 2: 1, 4: 2}
    g_ticks = [1, 2, 4]
    x_pos = [0, 1, 2]
    palette = (C_SLATE, C_TEAL, C_OCHRE, C_TERRA)
    markers = ("o", "s", "^", "D")

    # Panels a & b: H4a strong scaling (never connect across missing/OOM!)
    ax_a.plot(x_pos, [1, 2, 4], "--", color=C_STONE, lw=0.7, label="Ideal")
    ax_b.axhline(1.0, ls="--", color=C_STONE, lw=0.7, label="Ideal")
    h4a_by_sys: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in h4a_rows:
        h4a_by_sys[r["system"]][int(r["active_gpus"])] = r
    for si, (sys_id, gmap) in enumerate(sorted(h4a_by_sys.items())):
        col = palette[si % len(palette)]
        mk = markers[si % len(markers)]
        ys_sp = [gmap[g].get("speedup") if (g in gmap and gmap[g].get("state") == "VALID") else None for g in g_ticks]
        ys_ef = [gmap[g].get("efficiency") if (g in gmap and gmap[g].get("state") == "VALID") else None for g in g_ticks]
        ref_alt = any(gmap[g].get("ref_is_alt") for g in gmap)
        lbl = f"{sys_id} (ref=g{next((gmap[g].get('ref_gpu_count') for g in gmap if gmap[g].get('ref_gpu_count')), 1)})" if ref_alt else sys_id
        first_seg = True
        for sx, sy in contiguous_valid_segments(x_pos, ys_sp):
            ax_a.plot(sx, sy, marker=mk, color=col, lw=1.1, ms=5.0, label=lbl if first_seg else None)
            first_seg = False
        for sx, sy in contiguous_valid_segments(x_pos, ys_ef):
            ax_b.plot(sx, sy, marker=mk, color=col, lw=1.1, ms=5.0)
        for g in g_ticks:
            if g in gmap and gmap[g].get("state") == "OOM":
                ax_a.text(pos_map[g], 0.15 + 0.18 * si, f"{sys_id}:OOM", fontsize=8.0, color=C_TERRA, ha="center")
            elif g in gmap and gmap[g].get("state") == "VALID" and gmap[g].get("whole_node_usd_per_us") is not None and ys_ef[pos_map[g]] is not None:
                ax_b.text(pos_map[g], float(ys_ef[pos_map[g]]) + 0.03, f"${float(gmap[g]['whole_node_usd_per_us']):.0f}", fontsize=8.0, color=col, ha="center")

    # Panels c & d: H4b replica throughput (never connect across missing/incomplete!)
    ax_d.axhline(1.0, ls="--", color=C_STONE, lw=0.7)
    series_keys = sorted({(k[0], k[1]) for k in h4b_agg})
    for ki, (sys_id, arm) in enumerate(series_keys):
        col = C_TEAL if arm.startswith("P") else C_SLATE
        mk = markers[ki % len(markers)]
        ls = "-" if arm.startswith("P") else "--"
        ys_q = [h4b_agg[(sys_id, arm, g)]["rate_ns_day"] if (sys_id, arm, g) in h4b_agg else None for g in g_ticks]
        ys_e = [h4b_agg[(sys_id, arm, g)]["efficiency"] if (sys_id, arm, g) in h4b_agg else None for g in g_ticks]
        first_seg = True
        for sx, sy in contiguous_valid_segments(x_pos, ys_q):
            ax_c.plot(sx, sy, marker=mk, color=col, ls=ls, lw=1.1, ms=5.0, label=f"{sys_id} {arm}" if first_seg else None)
            first_seg = False
        # Spread bars (min-max across blocks)
        for g in g_ticks:
            rec = h4b_agg.get((sys_id, arm, g))
            if rec and rec["rate_ns_day"] is not None:
                lo = rec["rate_ns_day"] - rec["rate_min"]
                hi = rec["rate_max"] - rec["rate_ns_day"]
                if lo > 0 or hi > 0:
                    ax_c.errorbar(pos_map[g], rec["rate_ns_day"], yerr=[[lo], [hi]], fmt="none", color=col, capsize=2.0, lw=0.8)
        for sx, sy in contiguous_valid_segments(x_pos, ys_e):
            ax_d.plot(sx, sy, marker=mk, color=col, ls=ls, lw=1.1, ms=5.0)
        for g in g_ticks:
            rec = h4b_agg.get((sys_id, arm, g))
            if rec and rec["efficiency"] is not None and rec["whole_node_usd_per_us"] is not None:
                ax_d.text(pos_map[g], rec["efficiency"] + 0.03, f"${rec['whole_node_usd_per_us']:.1f}", fontsize=8.0, color=col, ha="center")

    for ax in (ax_a, ax_b, ax_c, ax_d):
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["1", "2", "4"])
        ax.set_xlim(-0.35, 2.35)
        ax.set_xlabel("Active GPUs g (H4 node)")
        ax.grid(axis="y", lw=0.5, color="#E1E5E7")
        ax.spines[["right", "top"]].set_visible(False)

    ax_a.set_ylabel("Speedup Qg / Qref (×)")
    ax_a.set_title("a   H4a strong scaling (one trajectory, S)", loc="left")
    if ax_a.get_legend_handles_labels()[0]:
        ax_a.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax_b.set_ylabel("Efficiency Qg / (g Qref)")
    ax_b.set_title("b   H4a efficiency & node $/µs", loc="left")
    ax_c.set_ylabel("Aggregate Qg (ns/day)")
    ax_c.set_title("c   H4b replica throughput (independent jobs)", loc="left")
    if ax_c.get_legend_handles_labels()[0]:
        ax_c.legend(loc="upper left", frameon=False, fontsize=8.0)
    ax_d.set_ylabel("Efficiency Qg / (g Q1)")
    ax_d.set_title("d   H4b efficiency & whole-node $/µs", loc="left")
    fig.tight_layout()
    return {"status": "RENDERED", "data_csv": csv_info, "files": _save_vec(fig, out_dir, "fig5_scaling")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, default=REPO_ROOT / "release")
    ap.add_argument("--speed-csv", type=Path, default=None)
    ap.add_argument("--speed-json", type=Path, default=None)
    ap.add_argument("--g4-json", type=Path, default=None)
    ap.add_argument("--ablation-json", type=Path, default=None)
    ap.add_argument("--scale-json", type=Path, default=None)
    ap.add_argument("--stem", default="measured")
    args = ap.parse_args()

    fdir = args.release / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    speed_csv = args.speed_csv or (args.release / "speed-input.csv")
    if not speed_csv.is_file():
        raise SystemExit(f"Missing speed-input.csv: {speed_csv} (run analysis/ingest.py first)")
    speed_json = args.speed_json or (args.release / "speed_summary.json")
    g4_json = args.g4_json or (args.release / "g4_score.json")
    ablation_json = args.ablation_json or (args.release / "ablation_summary.json")
    scale_json = args.scale_json or (args.release / "scale_summary.json")

    kit_res = run_figure_kit_add_results(speed_csv, fdir, stem=args.stem)
    fig2 = plot_g4_margin_forest(g4_json if g4_json.is_file() else None, fdir)
    fig3 = plot_fig3_mechanism(speed_json if speed_json.is_file() else None, ablation_json if ablation_json.is_file() else None, fdir)
    fig4 = plot_fig4_tradeoffs(speed_json if speed_json.is_file() else None, fdir)
    fig5 = plot_fig5_scaling(scale_json if scale_json.is_file() else None, fdir)

    manifest = {
        "schema": "nova.figure_manifest.1",
        "figure_kit_zip_sha256": sha256_file(FIGURE_KIT_PATH),
        "speed_input_sha256": sha256_file(speed_csv),
        "add_results": kit_res,
        "figures": {
            "fig1_systems_atlas": {"status": "DEFERRED_AWAITING_50NS_FRAMES", "note": "Render from actual ~50 ns stock frames per §23 once generated."},
            "fig2_g4_margins": fig2,
            "fig3_mechanism": fig3,
            "fig4_tradeoffs": fig4,
            "fig5_scaling": fig5,
        },
    }
    write_json(fdir / "figure_manifest.json", manifest)
    print(
        f"FIGURES complete_cells={kit_res['complete_cells']}/{kit_res['total_cells']} "
        f"fig2={fig2['status']} fig3={fig3['status']} fig4={fig4['status']} fig5={fig5['status']} -> {fdir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
