#!/usr/bin/env python3
"""Remote-host execution harness, command/tuning builders, log/NVML parsers, and R: sync.

IMPORTANT SAFETY INVARIANTS:
  - Contains ZERO `vastai` create/start/stop/reboot/destroy/ssh/copy calls.
  - Refuses local GPU execution (requires --execute-on-approved-host AND fails closed
    under WSL unless NOVA_ALLOW_LOCAL_MOCK=1 is explicitly set for dry testing).
  - Never prints or writes raw GPU UUIDs, PCI bus IDs, IPs, or container/host IDs.
  - Implements WSL 9p/drvfs-safe atomic R: archival (.part -> os.replace, shutil.copyfile,
    never copy2/chmod/chown) plus independent SHA-256 readback, and refuses to write
    into any frozen R: directory.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import statistics as st
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Callable

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nova_common import (  # noqa: E402
    PROFILE_INTERVALS,
    REQUIRED_RECEIPT_FIELDS,
    STABLE_RELEASE,
    atomic_write_text,
    config_sha256,
    hash_identifier,
    load_matrix,
    sanitize_record,
    scan_text_for_privacy,
    sha256_file,
)
from nova_plan import check_authorization  # noqa: E402

GMX5X_ENV_KEYS: tuple[str, ...] = (
    "GMX5X_NATIVE",
    "GMX5X_FULL",
    "GMX5X_CI",
    "GMX5X_CELLS",
    "GMX5X_PRUNE",
    "GMX5X_EWALD_SPLITJ",
)
STOCK_TOGGLE_ENV_KEYS: tuple[str, ...] = (
    "GMX_CUDA_GRAPH",
    "GMX_DISABLE_DYNAMICPRUNING",
    "GMX_ENABLE_DIRECT_GPU_COMM",
    "GMX_FORCE_GPU_AWARE_MPI",
)

FROZEN_R_DIRS: frozenset[str] = frozenset({
    "final_20261217",
    "final_20261217_closeout",
    "sysC_20261217",
    "p2_rf_20261218",
    "p2_rf_v713_20261218",
    "s3_rf_a_20261218",
    "inputs_sp2_bench20_20261218",
    "val_rf_20261218",
    "sp2_bench20_v713_20261218",
})
TRACK3_R_DIRNAME = "pub_val_20261218"
TRACK3_R_CAP_BYTES = 25_000_000_000  # 25.0 GB decimal (matches VAST_LEASE_PUB.json r_archive_cap_gb)


@dataclass(frozen=True)
class LaunchSpec:
    arm: str
    argv: tuple[str, ...]
    env_set: dict[str, str]
    env_unset: tuple[str, ...]
    offload_rank: int  # Higher = more complete GPU offload (for Smax identification)
    label: str

    def config_payload(self, *, release: str, build_hash: str, libgromacs_hash: str, gpu_count: int = 1) -> dict[str, Any]:
        """Path- and timestamp-free dict hashed into config_sha256 for add_results.py."""
        norm_argv = []
        skip_next = False
        for tok in self.argv[1:]:
            if skip_next:
                skip_next = False
                continue
            if tok in ("-s", "-deffnm", "-cpi", "-cpo", "-n", "-g", "-e", "-x", "-c"):
                skip_next = True
                continue
            norm_argv.append(tok)
        return {
            "arm": self.arm,
            "label": self.label,
            "release": release,
            "build_hash": build_hash,
            "libgromacs_hash": libgromacs_hash,
            "gpu_count": gpu_count,
            "argv_flags": norm_argv,
            "env_set": dict(sorted(self.env_set.items())),
            "env_unset": list(sorted(self.env_unset)),
        }


def _base_mdrun(gmx_bin: str, tpr_path: str, ntmpi: int, ntomp: int, nsteps: int | None, resetstep: int | None, pin_offset: int | None = None) -> list[str]:
    argv = [gmx_bin, "mdrun", "-s", tpr_path, "-deffnm", "md", "-ntmpi", str(ntmpi), "-ntomp", str(ntomp), "-pin", "on"]
    if pin_offset is not None:
        argv += ["-pinoffset", str(pin_offset)]
    if nsteps is not None:
        argv += ["-nsteps", str(nsteps)]
    if resetstep is not None and resetstep > 0:
        argv += ["-resetstep", str(resetstep)]
    return argv


def build_stock_tuning_grid(
    gmx_bin: str,
    tpr_path: str,
    *,
    is_pme: bool,
    nsteps: int,
    resetstep: int = 5000,
    screen_threads: tuple[int, ...] = (4, 8),
    include_finalist_threads: tuple[int, ...] = (),
    allow_two_ranks_one_gpu: bool = True,
) -> list[LaunchSpec]:
    """Generate the section 17 & 26 stock GROMACS 2026.4 tuning candidates.

    Never passes PME flags to neutral RF inputs. Unsets presence-based env switches
    rather than assigning 0.
    """
    unset_all = GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS
    threads = tuple(dict.fromkeys((*screen_threads, *include_finalist_threads)))
    specs: list[LaunchSpec] = []

    def add(label: str, flags: list[str], offload_rank: int, ntmpi: int, ntomp: int, cuda_graph: bool = False) -> None:
        env_set = {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp)}
        if cuda_graph:
            env_set["GMX_CUDA_GRAPH"] = "1"
        argv = _base_mdrun(gmx_bin, tpr_path, ntmpi, ntomp, nsteps, resetstep) + flags
        env_unset = tuple(k for k in unset_all if k not in env_set)
        specs.append(LaunchSpec("S", tuple(argv), env_set, env_unset, offload_rank, f"{label}_r{ntmpi}_t{ntomp}"))

    for t in threads:
        # Pure default single-rank pilot (section 26)
        add("default", [], 1, 1, t)
        add("auto", ["-nb", "gpu", "-bonded", "auto", "-update", "auto"], 2, 1, t)
        if is_pme:
            add("max_gpu_pme", ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-tunepme"], 5, 1, t)
            add("max_gpu_pme_graph", ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-tunepme"], 6, 1, t, cuda_graph=True)
            add("max_gpu_pme_notune", ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-notunepme"], 5, 1, t)
            add("hybrid_cpu_upd_pme_gpu", ["-nb", "gpu", "-bonded", "gpu", "-update", "cpu", "-pme", "gpu", "-pmefft", "gpu", "-tunepme"], 4, 1, t)
            add("hybrid_cpu_pme", ["-nb", "gpu", "-bonded", "gpu", "-update", "cpu", "-pme", "cpu", "-tunepme"], 3, 1, t)
            add("hybrid_cpu_bonded_pme_gpu", ["-nb", "gpu", "-bonded", "cpu", "-update", "cpu", "-pme", "gpu", "-pmefft", "gpu", "-tunepme"], 3, 1, t)
        else:
            add("max_gpu", ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu"], 5, 1, t)
            add("max_gpu_graph", ["-nb", "gpu", "-bonded", "gpu", "-update", "gpu"], 6, 1, t, cuda_graph=True)
            add("hybrid_cpu_upd", ["-nb", "gpu", "-bonded", "gpu", "-update", "cpu"], 4, 1, t)
            add("hybrid_cpu_bonded", ["-nb", "gpu", "-bonded", "cpu", "-update", "cpu"], 3, 1, t)

    if allow_two_ranks_one_gpu:
        for t in (2, 4):
            if t in threads or (2 * t) in threads:
                flags = ["-nb", "gpu", "-bonded", "auto", "-update", "auto", "-gpu_id", "0"]
                if is_pme:
                    flags += ["-pme", "gpu", "-pmefft", "gpu", "-npme", "0"]
                add("mps_2rank_auto", flags, 2, 2, t)
    return specs


def build_l_control_from_s(s_spec: LaunchSpec, s_uses_dynamic_pruning: bool) -> LaunchSpec:
    """Construct paired pruning control L by toggling ONLY GMX_DISABLE_DYNAMICPRUNING vs S."""
    env_set = dict(s_spec.env_set)
    env_unset = set(s_spec.env_unset)
    if s_uses_dynamic_pruning:
        env_set["GMX_DISABLE_DYNAMICPRUNING"] = "1"
        env_unset.discard("GMX_DISABLE_DYNAMICPRUNING")
        tag = "L_static"
    else:
        env_set.pop("GMX_DISABLE_DYNAMICPRUNING", None)
        env_unset.add("GMX_DISABLE_DYNAMICPRUNING")
        tag = "L_dynamic"
    return LaunchSpec("L", s_spec.argv, env_set, tuple(sorted(env_unset)), s_spec.offload_rank, f"{tag}_from_{s_spec.label}")


def build_native_p_spec(
    gmx_bin: str,
    tpr_path: str,
    *,
    arm: str,
    profile: str,
    ntomp: int,
    nsteps: int | None,
    resetstep: int | None = None,
    pin_offset: int | None = None,
) -> LaunchSpec:
    """Build LaunchSpec for V71.3 native arm (P4, P8, P10, P4-direct, P10-direct) per section 09."""
    if profile not in PROFILE_INTERVALS:
        raise ValueError(f"Unsupported native RF profile {profile!r}")
    m = re.fullmatch(r"P(\d+)(?:-(direct))?", arm)
    if not m:
        raise ValueError(f"Invalid native arm {arm!r}")
    prune = int(m.group(1))
    mode = "direct" if m.group(2) == "direct" else "graph"
    if prune not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 17, 20, 25):
        raise ValueError(f"Unsupported GMX5X_PRUNE={prune}")
    cells = PROFILE_INTERVALS[profile]["cells"]
    env_set = {
        "GMX5X_NATIVE": mode,
        "GMX5X_FULL": "1",
        "GMX5X_CI": "4",
        "GMX5X_CELLS": str(cells),
        "GMX5X_PRUNE": str(prune),
        "GMX_MAXBACKUP": "0",
        "OMP_NUM_THREADS": str(ntomp),
    }
    env_unset = tuple(k for k in (GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS) if k not in env_set)
    argv = _base_mdrun(gmx_bin, tpr_path, 1, ntomp, nsteps, resetstep, pin_offset=pin_offset) + [
        "-nb", "gpu", "-bonded", "auto", "-update", "cpu"
    ]
    return LaunchSpec(arm, tuple(argv), env_set, env_unset, offload_rank=10, label=f"{arm}_{mode}_c{cells}_p{prune}_t{ntomp}")


def build_c03_spec(
    gmx_bin: str,
    tpr_path: str,
    *,
    host: str,
    ntomp: int,
    nsteps: int,
    resetstep: int = 20000,
) -> LaunchSpec:
    """Build LaunchSpec for historical C03 sparse-Ewald replay (R3 SM89 ONLY, section 16)."""
    if host != "R3":
        raise ValueError(f"C03 historical replay is restricted to host R3 (SM89), got {host!r}")
    if nsteps < 1_000_000:
        raise ValueError(f"C03 requires >= 1,000,000 steps per section 16, got {nsteps}")
    if resetstep < 20000:
        raise ValueError(f"C03 requires resetstep >= 20,000, got {resetstep}")
    env_set = {
        "GMX5X_NATIVE": "graph",
        "GMX5X_FULL": "1",
        "GMX5X_CI": "4",
        "GMX5X_CELLS": "2",
        "GMX5X_PRUNE": "10",
        "GMX5X_EWALD_SPLITJ": "16",
        "GMX_MAXBACKUP": "0",
        "OMP_NUM_THREADS": str(ntomp),
    }
    env_unset = tuple(k for k in (GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS) if k not in env_set)
    # Never append on C03; always pass -noappend in a fresh disposable dir.
    argv = _base_mdrun(gmx_bin, tpr_path, 1, ntomp, nsteps, resetstep) + [
        "-nb", "gpu", "-bonded", "gpu", "-pme", "cpu", "-notunepme", "-update", "cpu", "-noappend"
    ]
    return LaunchSpec("C03", tuple(argv), env_set, env_unset, offload_rank=9, label=f"C03_p10_j16_t{ntomp}")


def build_h4a_strong_spec(
    gmx_bin: str,
    tpr_path: str,
    *,
    active_gpus: int,
    ntomp_per_rank: int,
    is_pme: bool,
    nsteps: int,
    resetstep: int = 5000,
    npme: str = "auto",
    gpu_pme: bool = True,
    direct_comm: bool | None = None,
    update_mode: str = "auto",
    gpu_indices: tuple[int, ...] | None = None,
) -> LaunchSpec:
    """Build single-node thread-MPI strong-scaling stock launch spec for H4a (section 19)."""
    if active_gpus not in (1, 2, 4):
        raise ValueError(f"H4a active_gpus must be 1, 2, or 4; got {active_gpus}")
    idxs = tuple(range(active_gpus)) if gpu_indices is None else gpu_indices
    if len(idxs) != active_gpus:
        raise ValueError("gpu_indices length must equal active_gpus")
    env_set = {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp_per_rank)}
    if direct_comm is True:
        env_set["GMX_ENABLE_DIRECT_GPU_COMM"] = "1"
    env_unset = tuple(k for k in (GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS) if k not in env_set)
    argv = _base_mdrun(gmx_bin, tpr_path, active_gpus, ntomp_per_rank, nsteps, resetstep) + [
        "-nb", "gpu", "-update", update_mode, "-gpu_id", "".join(str(i) for i in idxs)
    ]
    if is_pme:
        argv += ["-pme", "gpu" if gpu_pme else "cpu"]
        if gpu_pme:
            argv += ["-pmefft", "gpu"]
        if active_gpus > 1 and npme != "auto":
            argv += ["-npme", str(npme)]
    return LaunchSpec("S", tuple(argv), env_set, env_unset, offload_rank=4, label=f"H4a_{active_gpus}g_t{ntomp_per_rank}_npme{npme}")


def build_h4b_replica_specs(
    gmx_bin: str,
    tpr_paths: list[str],
    *,
    arm: str,
    profile: str,
    seed_vector: list[int],
    cores_per_replica: int,
    nsteps: int,
    resetstep: int = 5000,
    s_template: LaunchSpec | None = None,
) -> list[dict[str, Any]]:
    """Build g isolated simultaneous replica specs with disjoint CPU sets (NO -multidir on P)."""
    g = len(seed_vector)
    if g not in (1, 2, 4) or len(tpr_paths) != g:
        raise ValueError(f"Expected g in {{1,2,4}} matching tpr_paths and seed_vector (g={g}, tprs={len(tpr_paths)})")
    if len(set(seed_vector)) != g:
        raise ValueError("seed_vector entries must be distinct")
    plans = []
    for i in range(g):
        offset = i * cores_per_replica
        if arm.startswith("P"):
            spec = build_native_p_spec(
                gmx_bin, tpr_paths[i], arm=arm, profile=profile, ntomp=cores_per_replica,
                nsteps=nsteps, resetstep=resetstep, pin_offset=offset,
            )
            if "-multidir" in spec.argv:
                raise AssertionError("-multidir is forbidden on native P")
        else:
            if s_template is not None:
                argv = _base_mdrun(gmx_bin, tpr_paths[i], 1, cores_per_replica, nsteps, resetstep, pin_offset=offset)
                # Copy offload flags from s_template after stripping -ntmpi/-ntomp/-pin/-pinoffset/-s/-deffnm/-nsteps/-resetstep
                skip = {"-s", "-deffnm", "-ntmpi", "-ntomp", "-pin", "-pinoffset", "-nsteps", "-resetstep"}
                it = iter(s_template.argv[2:])
                for tok in it:
                    if tok in skip:
                        next(it, None)
                        continue
                    argv.append(tok)
                env_set = dict(s_template.env_set)
                env_set["OMP_NUM_THREADS"] = str(cores_per_replica)
                spec = LaunchSpec("S", tuple(argv), env_set, s_template.env_unset, s_template.offload_rank, f"H4b_{s_template.label}_r{i}")
            else:
                argv = _base_mdrun(gmx_bin, tpr_paths[i], 1, cores_per_replica, nsteps, resetstep, pin_offset=offset) + [
                    "-nb", "gpu", "-bonded", "auto", "-update", "auto"
                ]
                spec = LaunchSpec("S", tuple(argv), {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(cores_per_replica)}, GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS, 2, f"H4b_S_auto_r{i}")
        plans.append({
            "replica_index": i,
            "gpu_index": i,
            "seed": seed_vector[i],
            "cpu_offset": offset,
            "cpu_range": f"{offset}-{offset + cores_per_replica - 1}",
            "spec": spec,
        })
    return plans


def select_stock_winner(pilots: list[dict[str, Any]], *, min_screen_s: float = 5.0, min_confirm_s: float = 15.0) -> dict[str, Any]:
    """Select fastest valid stock winner S and maximum-offload Smax per section 17.

    Each pilot entry expects: label, phase ('screen'|'confirm'), valid (bool),
    gpu_nb_confirmed (bool), offload_rank (int), measured_s (float), ns_per_day (float),
    reason (str, optional).
    Retains all rejected/loser records verbatim.
    """
    valid_screen: dict[str, list[dict[str, Any]]] = {}
    valid_confirm: dict[str, list[dict[str, Any]]] = {}
    rejected: list[dict[str, Any]] = []
    for p in pilots:
        phase = p.get("phase", "screen")
        min_s = min_confirm_s if phase == "confirm" else min_screen_s
        if not p.get("valid") or not p.get("gpu_nb_confirmed") or float(p.get("measured_s", 0.0)) < min_s:
            rejected.append(p)
            continue
        bucket = valid_confirm if phase == "confirm" else valid_screen
        bucket.setdefault(p["label"], []).append(p)

    # Smax = highest offload_rank among all valid pilots (preferring confirm median, else screen median).
    all_valid_labels = set(valid_screen) | set(valid_confirm)
    if not all_valid_labels:
        return {"ok": False, "reason": "no_valid_gpu_stock_pilots", "S": None, "Smax": None, "rejected_count": len(rejected)}

    def med_rate(label: str, phase_map: dict[str, list[dict[str, Any]]]) -> float:
        return float(st.median([float(x["ns_per_day"]) for x in phase_map[label]]))

    def rank_of(label: str) -> int:
        src = valid_confirm.get(label) or valid_screen[label]
        return max(int(x["offload_rank"]) for x in src)

    max_rank = max(rank_of(lbl) for lbl in all_valid_labels)
    smax_cands = [lbl for lbl in all_valid_labels if rank_of(lbl) == max_rank]
    smax_label = max(smax_cands, key=lambda l: med_rate(l, valid_confirm if l in valid_confirm else valid_screen))
    smax_rate = med_rate(smax_label, valid_confirm if smax_label in valid_confirm else valid_screen)

    # Require confirmation replicates (>= 3 each on top finalists; >= 6 if top two within 2%).
    confirm_medians = {
        lbl: (med_rate(lbl, valid_confirm), len(recs))
        for lbl, recs in valid_confirm.items()
        if len(recs) >= 3
    }
    if not confirm_medians:
        # Return screen finalists that still need confirmation.
        screen_ranked = sorted(
            ((lbl, med_rate(lbl, valid_screen)) for lbl in valid_screen),
            key=lambda x: x[1],
            reverse=True,
        )
        return {
            "ok": False,
            "reason": "needs_confirmation_runs",
            "finalists_to_confirm": [x[0] for x in screen_ranked[:2]],
            "S": None,
            "Smax": {"label": smax_label, "offload_rank": max_rank, "median_ns_per_day": smax_rate, "confirmed": smax_label in valid_confirm},
            "rejected_count": len(rejected),
        }

    ranked = sorted(confirm_medians.items(), key=lambda x: x[1][0], reverse=True)
    top_lbl, (top_med, top_n) = ranked[0]
    runner_up = None
    needs_tiebreak = False
    if len(ranked) >= 2:
        ru_lbl, (ru_med, ru_n) = ranked[1]
        runner_up = {"label": ru_lbl, "median_ns_per_day": ru_med, "n_confirm": ru_n, "rel_gap": (top_med - ru_med) / top_med}
        if (top_med - ru_med) / top_med < 0.02 and (top_n < 6 or ru_n < 6):
            needs_tiebreak = True

    return {
        "ok": not needs_tiebreak,
        "reason": "tiebreak_requires_6_confirmations_each" if needs_tiebreak else "winner_locked",
        "S": {"label": top_lbl, "offload_rank": rank_of(top_lbl), "median_ns_per_day": top_med, "n_confirm": top_n},
        "Smax": {"label": smax_label, "offload_rank": max_rank, "median_ns_per_day": smax_rate, "distinct_from_S": smax_label != top_lbl},
        "runner_up": runner_up,
        "rejected_count": len(rejected),
    }


def _parse_kv_pairs(s: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in re.finditer(r"([A-Za-z0-9_]+)=([^\s]+)", s):
        k, v = m.group(1), m.group(2)
        if re.fullmatch(r"-?\d+", v):
            out[k] = int(v)
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def parse_mdrun_log(text: str, *, dt_fs: float | None = None, measured_steps: int | None = None) -> dict[str, Any]:
    """Parse a GROMACS mdrun log for release, offload placement, native markers, and speed."""
    ver_m = re.search(r"GROMACS version:\s*(.+)", text)
    version = ver_m.group(1).strip() if ver_m else None
    simd_m = re.search(r"SIMD instructions:\s*(.+)", text)
    simd = simd_m.group(1).strip() if simd_m else None

    tasks: dict[str, str] = {}
    for pat, key in (
        (r"nonbonded interactions on\s+(GPU|CPU)", "nb"),
        (r"Using GPU\s+\d+\s+for\s+non-bonded", "nb_alt"),
        (r"bonded interactions.*?\bon\s+(GPU|CPU)", "bonded"),
        (r"Update(?: and constraints)?.*?\bon\s+(GPU|CPU)", "update"),
        (r"PME(?:\s+mesh)?.*?\bon\s+(GPU|CPU)", "pme"),
    ):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            tasks[key] = "GPU" if "GPU" in m.group(0).upper() and (m.lastindex is None or m.group(1).upper() == "GPU") else "CPU"
    # Also parse canonical GROMACS summary line: "Mapping of GPU IDs to the N GPU tasks..."
    gpu_selected = bool(
        re.search(r"Mapping of GPU IDs|1 GPU selected|(\d+)\s+GPUs?\s+selected", text, re.IGNORECASE)
        or tasks.get("nb") == "GPU"
        or tasks.get("nb_alt") == "GPU"
    )
    cuda_graph_stock = bool(re.search(r"CUDA graph(?:s)?\s+(?:will be used|enabled|active)|Using CUDA graph", text, re.IGNORECASE))
    if re.search(r"disabl(?:ed|ing)\s+dynamic\s+pair.?list\s+pruning|dynamic pruning disabled", text, re.IGNORECASE):
        pairlist = "static"
    elif re.search(r"dynamic\s+pair.?list\s+pruning|pruning.*GPU", text, re.IGNORECASE):
        pairlist = "dynamic"
    else:
        pairlist = "unknown"

    active_m = re.search(r"GMX5X_NATIVE active\s+(.+)", text)
    complete_m = re.search(r"GMX5X_NATIVE complete\s+(.+)", text)
    ewald_m = re.search(r"GMX5X_EWALD active\s+(.+)", text)
    start_refused = re.findall(r"GMX5X_START_REFUSED.*", text)
    restart_refused = re.findall(r"GMX5X_RESTART_REFUSED.*", text)
    fatals = re.findall(r"Fatal error:.*", text)
    lincs_warnings = len(re.findall(r"LINCS WARNING|relative constraint deviation", text))
    finished = bool(re.search(r"Finished mdrun on rank 0", text))

    native_active = _parse_kv_pairs(active_m.group(1)) if active_m else None
    native_complete = _parse_kv_pairs(complete_m.group(1)) if complete_m else None
    ewald_active = _parse_kv_pairs(ewald_m.group(1)) if ewald_m else None

    reset_m = re.search(r"resetting all time and cycle counters.*?step\s+(\d+)|resetstep\s*=?\s*(\d+)", text, re.IGNORECASE)
    reset_step = int(reset_m.group(1) or reset_m.group(2)) if reset_m else 0

    wall_m = re.search(r"Time:\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", text)
    core_s = float(wall_m.group(1)) if wall_m else None
    wall_s = float(wall_m.group(2)) if wall_m else None

    perf_m = re.search(r"Performance:\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", text)
    ns_per_day = float(perf_m.group(1)) if perf_m else None

    steps_m = re.search(r"(\d+)\s+steps\s+were\s+performed|Statistics over\s+(\d+)\s+steps", text, re.IGNORECASE)
    steps_done = int(steps_m.group(1) or steps_m.group(2)) if steps_m else None

    if start_refused or restart_refused:
        actual_path = "refused"
    elif native_active and ewald_active:
        actual_path = "c03_sparse_ewald"
    elif native_active:
        mode = str(native_active.get("mode", ""))
        replays = int((native_complete or {}).get("replays", 0))
        if mode == "graph":
            actual_path = "native_graph" if (replays > 0 or (native_complete and native_complete.get("steps", 0) == 0)) else "native_graph_zero_replays"
        elif mode == "direct":
            actual_path = "native_direct"
        else:
            actual_path = "native_unknown"
    elif gpu_selected and tasks.get("nb") != "CPU":
        actual_path = "stock_gpu"
    elif finished:
        actual_path = "stock_cpu_fallback"
    else:
        actual_path = "unknown"

    recomputed = None
    rel_diff = None
    eff_steps = measured_steps if measured_steps is not None else (
        max(0, steps_done - reset_step) if steps_done is not None else None
    )
    if dt_fs and wall_s and wall_s > 0 and eff_steps is not None and eff_steps > 0:
        recomputed = eff_steps * dt_fs * 0.0864 / wall_s
        if ns_per_day and recomputed > 0:
            rel_diff = abs(ns_per_day - recomputed) / recomputed

    return {
        "version": version,
        "simd": simd,
        "gpu_selected": gpu_selected,
        "tasks": tasks,
        "cuda_graph_stock": cuda_graph_stock,
        "pairlist": pairlist,
        "native_active": native_active,
        "native_complete": native_complete,
        "ewald_active": ewald_active,
        "start_refused": start_refused,
        "restart_refused": restart_refused,
        "fatals": fatals,
        "lincs_warnings": lincs_warnings,
        "finished": finished,
        "reset_step_log": reset_step,
        "steps_log": steps_done,
        "core_s": core_s,
        "wall_s": wall_s,
        "ns_per_day_log": ns_per_day,
        "ns_per_day_recomputed": recomputed,
        "rate_rel_diff": rel_diff,
        "actual_path": actual_path,
    }


def integrate_nvml_csv(text: str) -> dict[str, Any]:
    """Integrate timestamped NVML CSV (ts_s, gpu_uuid_hash_or_raw, power_w, mem_mib, util, sm_clk, temp, throttle).

    Sums trapezoidal power*dt across all rented boards. Missing counters remain None.
    Raw GPU UUIDs are hashed immediately and never returned.
    """
    per_gpu: dict[str, list[tuple[float, float | None, float | None, str | None]]] = {}
    peak_mib: float | None = None
    throttled = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.lower().startswith("timestamp"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            t_s = float(parts[0])
        except ValueError:
            continue
        gid = parts[1]
        if gid.startswith("GPU-") or gid.startswith("MIG-"):
            gid = hash_identifier(gid, "gpu-uuid")
        pw = None if parts[2] in ("", "N/A", "[N/A]", "null") else float(parts[2])
        mem = None if parts[3] in ("", "N/A", "[N/A]", "null") else float(parts[3])
        thr = parts[7] if len(parts) >= 8 and parts[7] not in ("", "N/A", "[N/A]", "0x0000000000000000", "None") else None
        if thr is not None:
            throttled = True
        if mem is not None:
            peak_mib = mem if peak_mib is None else max(peak_mib, mem)
        per_gpu.setdefault(gid, []).append((t_s, pw, mem, thr))

    total_j: float | None = None
    any_missing_power = False
    for gid, rows in per_gpu.items():
        rows.sort(key=lambda x: x[0])
        for i in range(1, len(rows)):
            t0, p0, _, _ = rows[i - 1]
            t1, p1, _, _ = rows[i]
            dt = t1 - t0
            if dt <= 0:
                continue
            if p0 is None or p1 is None:
                any_missing_power = True
                continue
            e = 0.5 * (p0 + p1) * dt
            total_j = e if total_j is None else (total_j + e)

    return {
        "gpu_count_observed": len(per_gpu),
        "gpu_uuid_hashes": sorted(per_gpu.keys()),
        "gpu_J": round(total_j, 4) if (total_j is not None and not any_missing_power) else None,
        "gpu_J_partial": round(total_j, 4) if (total_j is not None and any_missing_power) else None,
        "peak_MiB": round(peak_mib, 2) if peak_mib is not None else None,
        "throttling_observed": throttled,
        "samples_total": sum(len(v) for v in per_gpu.values()),
    }


def build_receipt(
    *,
    unit: dict[str, Any],
    attempt: int,
    fixture_id: str,
    gpu_uuid_hash: str,
    build_hash: str,
    libgromacs_hash: str,
    mdp_hash: str,
    tpr_hash: str,
    start_hash: str,
    argv: list[str],
    env_diff: dict[str, str | None],
    path_actual: str,
    reset_step: int,
    measured_steps: int,
    dt_fs: float,
    measured_s: float | None,
    process_s: float | None,
    gpu_J: float | None,
    peak_MiB: float | None,
    edr_records: int | None,
    xtc_frames: int | None,
    result: str,
    reason: str,
    artifacts: dict[str, str],
    release: str = STABLE_RELEASE,
    config_hash: str | None = None,
    host_id_hash: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and privacy-verify a receipt containing all 27 required matrix fields."""
    if gpu_uuid_hash.startswith("GPU-") or gpu_uuid_hash.startswith("MIG-"):
        gpu_uuid_hash = hash_identifier(gpu_uuid_hash, "gpu-uuid")
    rec: dict[str, Any] = {
        "schema": "nova.receipt.1",
        "id": unit["id"],
        "attempt": int(attempt),
        "system": unit["system"],
        "fixture_id": fixture_id,
        "host": unit["host"],
        "host_id_hash": host_id_hash,
        "track": unit["track"],
        "arm": unit["arm"],
        "block": unit["block"],
        "within_block": unit["within_block"],
        "by_day": unit["by_day"],
        "release": release,
        "gpu_uuid_hash": gpu_uuid_hash,
        "build_hash": build_hash,
        "libgromacs_hash": libgromacs_hash,
        "config_sha256": config_hash,
        "mdp_hash": mdp_hash,
        "tpr_hash": tpr_hash,
        "start_hash": start_hash,
        "seed": unit.get("seed", unit.get("seed_vector")),
        "argv": list(argv),
        "env_diff": dict(env_diff),
        "path_actual": path_actual,
        "reset_step": int(reset_step),
        "measured_steps": int(measured_steps),
        "dt_fs": float(dt_fs),
        "measured_s": measured_s,
        "process_s": process_s,
        "gpu_J": gpu_J,
        "peak_MiB": peak_MiB,
        "edr_records": edr_records,
        "xtc_frames": xtc_frames,
        "result": result,
        "reason": reason,
        "artifacts": dict(artifacts),
        "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    if measured_s and measured_s > 0 and measured_steps >= 0:
        rec["ns_per_day_recomputed"] = measured_steps * dt_fs * 0.0864 / measured_s
        rec["us_per_step"] = 1e6 * measured_s / measured_steps if measured_steps > 0 else None
    if extra:
        rec.update(extra)
    missing = [k for k in REQUIRED_RECEIPT_FIELDS if k not in rec]
    if missing:
        raise ValueError(f"Receipt missing required fields: {missing}")
    clean = sanitize_record(rec)
    leaks = scan_text_for_privacy(json.dumps(clean))
    if leaks:
        raise RuntimeError(f"Refusing to emit receipt with privacy leak(s): {leaks[:3]}")
    return clean


def _is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text(errors="replace").lower()
    except OSError:
        return False


def assert_execution_allowed(*, execute_on_approved_host: bool) -> None:
    """Fail-closed guard preventing accidental local WSL or dry-run mdrun execution."""
    if not execute_on_approved_host:
        raise PermissionError("Refusing to execute mdrun in --host-only/dry-run mode (pass --execute-on-approved-host).")
    if _is_wsl() and os.environ.get("NOVA_ALLOW_LOCAL_MOCK") != "1":
        raise PermissionError("Refusing GPU binary execution on local WSL host.")


def execute_spec_barrier(
    specs: list[dict[str, Any]],
    work_dirs: list[Path],
    *,
    execute_on_approved_host: bool = False,
) -> list[dict[str, Any]]:
    """Run 1 or more isolated specs synchronized on a threading.Barrier (for H4b or single launch).

    Refuses execution unless execute_on_approved_host=True and (not WSL or NOVA_ALLOW_LOCAL_MOCK=1).
    """
    assert_execution_allowed(execute_on_approved_host=execute_on_approved_host)
    if len(specs) != len(work_dirs):
        raise ValueError("specs and work_dirs must have equal length")

    barrier = threading.Barrier(len(specs))
    results: list[dict[str, Any]] = [{} for _ in specs]

    def worker(idx: int) -> None:
        item = specs[idx]
        spec: LaunchSpec = item["spec"]
        wdir = work_dirs[idx]
        wdir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        for k in spec.env_unset:
            env.pop(k, None)
        env.update(spec.env_set)
        if "gpu_index" in item:
            env["CUDA_VISIBLE_DEVICES"] = str(item["gpu_index"])
        barrier.wait()
        t0 = time.monotonic()
        utc0 = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(wdir / "stdout.txt", "wb") as fo, open(wdir / "stderr.txt", "wb") as fe:
            proc = subprocess.run(list(spec.argv), cwd=str(wdir), env=env, stdout=fo, stderr=fe, check=False)
        t1 = time.monotonic()
        utc1 = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        results[idx] = {
            "replica_index": idx,
            "returncode": proc.returncode,
            "t_start_mono": t0,
            "t_end_mono": t1,
            "process_s": t1 - t0,
            "utc_start": utc0,
            "utc_end": utc1,
        }

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(len(specs))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results


def _default_r_mount_checker(r_base: Path) -> bool:
    return subprocess.run(["mountpoint", "-q", "/mnt/r"], check=False).returncode == 0 and r_base.is_dir()


def sync_to_r_archive(
    source_dir: Path,
    bundle_name: str,
    *,
    r_base: Path = Path("/mnt/r/gmx5x-lab"),
    subdir: str = TRACK3_R_DIRNAME,
    cap_bytes: int = TRACK3_R_CAP_BYTES,
    mount_checker: Callable[[], bool] | None = None,
    dry_run: bool = True,
    authorize_r_write: bool = False,
) -> dict[str, Any]:
    """Pack source_dir into a compressed tarball and atomically copy to R: with SHA-256 readback.

    Uses .part -> os.replace and shutil.copyfile (never copy2/chmod/chown) for WSL 9p/drvfs safety.
    Enforces decimal 25_000_000_000 B cap (25.0 GB), verifies `mountpoint -q /mnt/r` via
    mount_checker (injectable for unit tests only), and refuses any frozen R: directory.
    """
    if subdir in FROZEN_R_DIRS:
        raise PermissionError(f"Refusing to write to frozen R: directory: {subdir}")
    if not bundle_name or "/" in bundle_name or ".." in bundle_name:
        raise ValueError(f"Invalid bundle_name: {bundle_name!r}")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source_dir missing: {source_dir}")
    dest_dir = r_base / subdir
    tar_name = bundle_name if bundle_name.endswith(".tar.gz") else f"{bundle_name}.tar.gz"
    dest_file = dest_dir / tar_name
    rsync_cmd = [
        "rsync", "--no-perms", "--no-owner", "--no-group", "--no-times",
        "--partial", "--inplace", "<LOCAL_TAR>", str(dest_file),
    ]
    if dry_run or not authorize_r_write:
        return {
            "dry_run": True,
            "source_dir": str(source_dir),
            "dest_file": str(dest_file),
            "cap_bytes": cap_bytes,
            "rsync_template": rsync_cmd,
            "written": False,
        }
    checker = mount_checker if mount_checker is not None else (lambda: _default_r_mount_checker(r_base))
    if not checker():
        raise RuntimeError("/mnt/r mountpoint check failed (`mountpoint -q /mnt/r`) or /mnt/r/gmx5x-lab is absent")

    # Stage compressed tarball locally beside source_dir via .part
    local_tmp = source_dir.parent / f".{tar_name}.stage.{os.getpid()}"
    try:
        with tarfile.open(local_tmp, "w:gz", compresslevel=6) as tf:
            for item in sorted(source_dir.rglob("*")):
                tf.add(item, arcname=str(item.relative_to(source_dir)))
        tar_bytes = local_tmp.stat().st_size
        src_sha = sha256_file(local_tmp)

        dest_dir.mkdir(parents=True, exist_ok=True)
        existing_bytes = sum(f.stat().st_size for f in dest_dir.iterdir() if f.is_file() and f.name != tar_name)
        if existing_bytes + tar_bytes > cap_bytes:
            raise RuntimeError(
                f"Track 3 R: cap exceeded: existing={existing_bytes} + new={tar_bytes} > cap={cap_bytes}"
            )
        dest_part = dest_dir / f".{tar_name}.part.{os.getpid()}"
        try:
            shutil.copyfile(local_tmp, dest_part)
            os.replace(dest_part, dest_file)
        finally:
            if dest_part.exists():
                dest_part.unlink(missing_ok=True)

        # Independent SHA-256 readback from destination
        readback_sha = sha256_file(dest_file)
        if readback_sha != src_sha:
            raise RuntimeError(f"R: readback SHA-256 mismatch: {readback_sha} != {src_sha}")

        # Append readback line atomically to SHA256SUMS.txt
        sums_path = dest_dir / "SHA256SUMS.txt"
        prev = sums_path.read_text(encoding="utf-8") if sums_path.is_file() else ""
        lines = [ln for ln in prev.splitlines() if not ln.endswith(f"  {tar_name}")]
        lines.append(f"{readback_sha}  {tar_name}")
        atomic_write_text(sums_path, "\n".join(sorted(lines)) + "\n")
    finally:
        if local_tmp.exists():
            local_tmp.unlink(missing_ok=True)

    return {
        "dry_run": False,
        "written": True,
        "dest_file": str(dest_file),
        "bytes": tar_bytes,
        "sha256_source": src_sha,
        "sha256_readback": readback_sha,
        "readback_ok": True,
    }


def g0_g3_battery_specs() -> dict[str, Any]:
    """Declarative specification of the unexpanded G0-G3 validation batteries (sections 10-12)."""
    return {
        "G0": {
            "scope": "Once per binary and device before production.",
            "families": [
                "matched_optout_control (unset GMX5X_NATIVE on P vs T and S + regression suite)",
                "optin_active_and_replays (GMX5X_NATIVE=graph/direct, replays>0 for graph, no CPU fallback)",
                "single_invalid_field (20 MDP mutants + triclinic GRO + +/-q pair + 17 LJ types)",
                "execution_layout (NVE, ntmpi>1, -multidir, -update gpu, W131073; sentinel hashes unchanged)",
            ],
            "required_refusal_marker": "GMX5X_START_REFUSED before init_mdoutf",
        },
        "G1": {
            "scope": "Full seam battery on R1; regression + threshold sizes on every additional architecture.",
            "historical_seam_fixture": {
                "id": "W32768_SEAM_4100",
                "cpt_sha256": "355f22a628df03b50d26d963c94be19babcc57a56f0526024eb0e2626e6792ef",
                "tpr_sha256": "7f87ae204cd96ad710ae1d95c901d492d116119f6b512d16fa931d4c02b64a5e",
                "hard_stop": "0 missing, spurious active, duplicated, or wrongly shifted directed pairs at rebuild",
            },
            "boundary_sizes": [32767, 32768, 32769, 131071, 131072, 131073],
            "control_sizes": [8192, 16384, 65536],
            "aged_list_audit": "sample every phase over two cycles and around coupling vs rebuild-every-step reference",
        },
        "G2": {
            "scope": "Primary inputs A, B, W32768, M, Y at step 0 + held-out stock full-precision states (5, 20, 50 ns).",
            "extraction": "-nsteps 0 -pforce 0 (or untimed instrumented binary force dump); never rounded XTC.",
            "option_a_double_steps": [0, 1, 2, 5, 10, 25, 100],
        },
        "G3": {
            "scope": "Run on A, B, and W32768 before production.",
            "sequences": {
                "continuous": {"nsteps": 100000},
                "split_aligned": {"nsteps": 200000, "split_at": 100000, "mode": "append"},
                "split_offstride": {"nsteps": 200000, "split_at": 51253, "mode": "append"},
                "separate_parts": {"nsteps": 200000, "split_at": 51253, "mode": "noappend"},
                "sigterm_and_backup": {"signal": "SIGTERM", "during": "graph_replay"},
                "hostile_inputs": ["truncated_edr", "wrong_tpr", "mixed_parts", "altered_cpt", "missing_output"],
            },
        },
    }


def plan_unit_command(
    unit: dict[str, Any],
    matrix: dict[str, Any],
    *,
    gmx_bins: dict[str, str],
    tpr_path: str,
    ntomp: int = 8,
    nsteps: int | None = None,
    resetstep: int | None = None,
) -> LaunchSpec:
    """Produce a LaunchSpec for a single scheduled unit (dry-run planning or remote dispatch)."""
    arm = unit["arm"]
    sys_id = unit["system"]
    profile = matrix["fixtures"][sys_id].get("profile") or "B"
    dt_fs = unit.get("dt_fs") or matrix["fixtures"][sys_id].get("dt_fs") or 20
    if nsteps is None and unit["ns_per_process"] is not None:
        nsteps = int(round(float(unit["ns_per_process"]) * 1_000_000.0 / float(dt_fs)))
    if arm == "C03":
        return build_c03_spec(gmx_bins["C03"], tpr_path, host=unit["host"], ntomp=ntomp, nsteps=nsteps or 1_000_000, resetstep=resetstep or 20000)
    if arm.startswith("P"):
        return build_native_p_spec(gmx_bins["P"], tpr_path, arm=arm, profile=profile, ntomp=ntomp, nsteps=nsteps, resetstep=resetstep)
    if arm == "T":
        argv = _base_mdrun(gmx_bins["T"], tpr_path, 1, ntomp, nsteps, resetstep) + ["-nb", "gpu", "-bonded", "gpu", "-update", "cpu"]
        return LaunchSpec("T", tuple(argv), {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp)}, GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS, 4, f"T_base_t{ntomp}")
    if arm in ("S", "L", "S-NPT", "S-NVE", "S-NVE-half"):
        is_pme = sys_id in ("C", "WAT", "RN", "MEM", "GLU", "ST", "RIB", "PEP")
        if unit["track"] == "strong":
            return build_h4a_strong_spec(gmx_bins["S"], tpr_path, active_gpus=unit["active_gpus"], ntomp_per_rank=ntomp, is_pme=is_pme, nsteps=nsteps or 50000, resetstep=resetstep or 5000)
        flags = ["-nb", "gpu", "-bonded", "auto", "-update", "auto"]
        if is_pme:
            flags += ["-pme", "gpu", "-pmefft", "gpu"]
        env_set = {"GMX_MAXBACKUP": "0", "OMP_NUM_THREADS": str(ntomp)}
        if arm == "L":
            env_set["GMX_DISABLE_DYNAMICPRUNING"] = "1"
        env_unset = tuple(k for k in (GMX5X_ENV_KEYS + STOCK_TOGGLE_ENV_KEYS) if k not in env_set)
        argv = _base_mdrun(gmx_bins["S"], tpr_path, 1, ntomp, nsteps, resetstep) + flags
        return LaunchSpec(arm, tuple(argv), env_set, env_unset, 2, f"{arm}_placeholder_until_tuned_t{ntomp}")
    raise ValueError(f"Unsupported arm {arm!r} in unit {unit['id']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan-unit", help="Render dry-run command & config hash for one scheduled unit.")
    p_plan.add_argument("--unit-id", required=True)
    p_plan.add_argument("--tpr", default="/scratch/pub/placeholder.tpr")
    p_plan.add_argument("--ntomp", type=int, default=8)
    p_plan.add_argument("--nsteps", type=int, default=None)
    p_plan.add_argument("--resetstep", type=int, default=None)

    p_tune = sub.add_parser("tuning-grid", help="Print section 17/26 tuning candidates for S.")
    p_tune.add_argument("--pme", action="store_true")
    p_tune.add_argument("--nsteps", type=int, default=25000)

    sub.add_parser("gates", help="Print declarative G0-G3 battery spec.")

    p_log = sub.add_parser("parse-log", help="Parse a mdrun log file.")
    p_log.add_argument("--log", type=Path, required=True)
    p_log.add_argument("--dt-fs", type=float, default=20.0)

    p_auth = sub.add_parser("check-auth", help="Fail-closed lease authorization check.")
    p_auth.add_argument("--gpus", type=int, default=0)
    p_auth.add_argument("--usd", type=float, default=0.0)
    p_auth.add_argument("--label", default="")

    p_sync = sub.add_parser("sync-r", help="Atomically pack and sync a directory to R: with SHA-256 readback.")
    p_sync.add_argument("--src", type=Path, required=True)
    p_sync.add_argument("--bundle", required=True)
    p_sync.add_argument("--authorize-r-write", action="store_true")
    p_sync.add_argument("--execute", action="store_true")

    args = ap.parse_args()
    matrix = load_matrix()

    if args.cmd == "plan-unit":
        matches = [r for r in matrix["schedule"] if r["id"] == args.unit_id]
        if not matches:
            raise SystemExit(f"Unknown unit ID: {args.unit_id}")
        u = matches[0]
        bins = {k: f"/scratch/pub/install_{k}/bin/gmx" for k in ("S", "T", "P", "C03")}
        spec = plan_unit_command(u, matrix, gmx_bins=bins, tpr_path=args.tpr, ntomp=args.ntomp, nsteps=args.nsteps, resetstep=args.resetstep)
        print(json.dumps({
            "unit_id": u["id"],
            "arm": spec.arm,
            "argv": list(spec.argv),
            "env_set": spec.env_set,
            "env_unset": list(spec.env_unset),
            "config_sha256_example": config_sha256(spec.config_payload(release=STABLE_RELEASE, build_hash="0" * 64, libgromacs_hash="0" * 64)),
        }, indent=2))
        return 0
    if args.cmd == "tuning-grid":
        grid = build_stock_tuning_grid("/scratch/pub/install_S/bin/gmx", "/scratch/pub/in.tpr", is_pme=args.pme, nsteps=args.nsteps)
        print(json.dumps([{"label": g.label, "offload_rank": g.offload_rank, "argv": list(g.argv), "env_set": g.env_set} for g in grid], indent=2))
        return 0
    if args.cmd == "gates":
        print(json.dumps(g0_g3_battery_specs(), indent=2))
        return 0
    if args.cmd == "parse-log":
        print(json.dumps(parse_mdrun_log(args.log.read_text(encoding="utf-8", errors="replace"), dt_fs=args.dt_fs), indent=2))
        return 0
    if args.cmd == "check-auth":
        res = check_authorization(requested_gpus=args.gpus, estimated_usd=args.usd, label=args.label)
        print(json.dumps(res, indent=2))
        return 0 if res["authorized"] else 1
    if args.cmd == "sync-r":
        res = sync_to_r_archive(args.src, args.bundle, dry_run=not args.execute, authorize_r_write=args.authorize_r_write)
        print(json.dumps(res, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
