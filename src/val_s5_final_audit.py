#!/usr/bin/env python3
"""LYRA VAL-S5 / VAL-S5b audit (VAL-S5-AUDIT-INCR-01, reusable for the final delta): read-only, $0.

No GPU, no MD, no network, no vastai/ssh/git, no GROMACS binary. Reads:
  * the 16 frozen Track 2 files and the VAL-S5b code/plan (local repo),
  * /mnt/r/gmx5x-lab/sp2_bench20_v713_20261218/ (frozen V71.3 archive),
  * /mnt/r/gmx5x-lab/sp2_bench20_v714_20261219/ (live VAL-S5b root: live-safe, see below),
  * /mnt/r/gmx5x-lab/p2_rf_v714_o1_20261219/ (V71.4 O1 build archive; the tarball is streamed, never extracted).
Writes only into a NEW --out directory (refuses an existing one): summary.json, runs.tsv,
harness_frozen_to_v714.diff, a copy of this tool, SHA256SUMS.txt. Prints one JSON line (verdict and counts) on stdout.

  python3 -B src/val_s5_final_audit.py --mode incr  --out results/val_rf_audit/val_s5_audit_incr01_20261219
  python3 -B src/val_s5_final_audit.py --mode final --out results/val_rf_audit/<new dir> \
      --baseline results/val_rf_audit/val_s5_audit_incr01_20261219/summary.json

Live safety: the v714 SHA256SUMS.txt and readback.tsv are each read ONCE (complete lines only). Only files those
snapshots list under plan/, phaseA/, failed/ and the selected runs/<id>/ are opened, so runs that land while this
runs are never touched (--mode incr selects the 4 former V71.3-RowOverflow systems; --mode final selects all 16 and
requires all of them; --runs overrides). Every file is read once: the SHA-256 and the XTC/EDR/log/GRO parse use the
same bytes.

Verdict: BLOCK if any BLOCK finding, PASS_WITH_NITS if any NIT, else PASS. Thermo screens are LYRA sanity screens
(stated bounds, descriptive), not pre-registered protocol gates. Private values (container host names, GPU UUIDs, IPs)
are never written: only counts and 12-hex SHA-256 prefixes of host tokens.
"""
import argparse
import ast
import difflib
import hashlib
import ipaddress
import json
import os
import re
import struct
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
TOOL = "lyra_val_s5_final_audit"
ROOT = Path(__file__).resolve().parents[1]
RLAB = Path("/mnt/r/gmx5x-lab")
V713 = RLAB / "sp2_bench20_v713_20261218"
V714 = RLAB / "sp2_bench20_v714_20261219"
ARCH = RLAB / "p2_rf_v714_o1_20261219"

FROZEN16 = {
    "notes/val_rf_protocol_20261218.md": "1853c91a5a403792877a929625dbc0a3bcbc5f1699e4c4c9168c448b48dd3b51",
    "src/val_audit.py": "1ba473980d043750a3fa3c9b12aefd557e1b5e592698e673cfacf10df6a0c3ca",
    "src/val_fixtures.py": "2e16f7e69c54532f5d4e7fe70a6211d28568fd7b86f29287bb21e44cde820b1b",
    "src/val_audit_seam.py": "63c872cb631b15a75388b1007a5ab503508ef442d526ba980512d0d6eeea3231",
    "src/val_audit_timing_kb.py": "f41cf40578aacd73444ef75684ab058a020a40cab95c7d432b3b1f30ce1718e2",
    ".work/val/fixtures/manifest.json": "1cf6912a18d8798bf570cd55c7772dac94e9319a847b8bb98e5066354fac4b5a",
    ".work/val/fixtures/SHA256SUMS.txt": "7fc7954b967aa47cbb799d4fb8b41f888a4988b068e2295557021fcc3c581a1c",
    "results/val_rf_audit/phase_screen_20261218.json":
        "816527908d97980bfc8a7a6d6b7fe0658c345b8183d6991b2022e90bee46dd0a",
    "results/val_rf_audit/cpu_null_rehearsal_20261218/summary.json":
        "77212ad70285381438113fd835fbff54062010a673b05ad4a6f9910cb42010fe",
    "src/val_runner.py": "34cbba54839d493f2ead454804fc28525187872e4ad732e420552fd36eb53ec7",
    "src/val_runner_test.py": "1237492a7d658ff0639c3302dd3f7b8f8488587ab0efa597a058a2838f1fba65",
    "results/val_rf/plan/s1_v713.json": "06c8d7d743251a00faeafd6d85da304834de962341dbc0e081c4c71d1241fb5d",
    "notes/neon_val_rf_addendum_1_20261218.md": "dd8f2a941adc764803b5d0efe186c7c82fe6ad20f4d4d3a342ec84d7d09f1205",
    ".work/val/run/optz_draft/not_run_ledger.draft.json":
        "8482cb4989979fbcdf69cb403a98928db39f53dbf76300d5a08449efc3c6e6d1",
    "src/val_sp2_bench20.py": "3c0daadff1ffbe82c83689d8d4edcb64a67d86c5a2166327de1bf617c75e8c14",
    ".work/val/sp2_bench20/plan.json": "d083ca164db67fbc1e750c91d6b6ff08b9f7ac5879b27c280bedec3a6e68a76d",
}
# NEON VAL-S5-AUDIT-INCR-01 section 3 (prefixes as dispatched; full digests from VERA's 04:28 gate + the R: copies)
S5B_CODE = {"src/val_sp2_bench20_v714.py": "63a4609d72ebb246f63e83e550e569b2bb2459e007b240dee6f4f8549b33fdd8",
            ".work/val/sp2_bench20/plan_v714_16.json":
                "a8e232b325a11cdf4f59a7c9775ce57eb4928592ef63277c521b93fb4656761e",
            "src/val_s5b_dedicated.py": "113e316e462a0ddcd1e6f9945385faab651c7df0501a2bec32616b54100c1a54"}
S5B_PREFIX = {"src/val_sp2_bench20_v714.py": "63a4609d", ".work/val/sp2_bench20/plan_v714_16.json": "a8e232b3",
              "src/val_s5b_dedicated.py": "113e316e"}
V714_PINS = {"archive": "c69648842e49ff2f25761a7669aedf2f2e5d4d9cdf8204db57e6127b68cbbc7f", "archive_bytes": 19231436,
             "gmx": "26f313b66c277d3a55c720ee07b2744dbeaab4be1178e4a5db175c30af25bcc5",
             "lib": "7f20d1b7ef1ed6e6c3d5e4c1d89f216b9adf1edd08674dc04f3523a1945fc122",
             "patch": "253249e93db1810c8692bd7171981f2e14032f0e73eed72965e99e765a2dcc26",
             "sums": "a129e50a377d35870ce8bd7e8d8fd16ed31f7ef5ab111df14f7cac55849724bd",
             "verification": "7f8b2471b4b4b7e648b7bc5d2b85f23eb692071cf08fbfa9ad6ff05907a9589d",
             "archive_receipt": "d33ea123a6e4e3f5352b355943b09bb5d67e8f38d56bd10989adb788aa01347a",
             "version_line": "2028.0-dev-20261201-05a553d-dirty-unknown", "top_files": 510,
             "origin": "R:p2_rf_v714_o1_20261219/01_v714_01.tar.zst"}
V713_BUILD = {"gmx": "26f313b66c277d3a55c720ee07b2744dbeaab4be1178e4a5db175c30af25bcc5",
              "lib": "92daff961bef624d7f1d8e033881133dc6d53ab5f7e15a4a19064f5ea9d6abd5",
              "patch": "bcbe3416bb76c370110caa9ee150eb266e9bd6abe0895e97ba2f5d4517e0ea7e",
              "version_line": "2028.0-dev-20261201-05a553d-dirty-unknown",
              "origin": "R:p2_rf_v713_20261218/01_v713_01.tar.zst"}
STOCK_BUILD = {"gmx": "c6ddafe49423e417288b21ab6882da57c03816a6d77a60e6b1565ba56923d173",
               "lib": "889cf3ba0b9b1e7cdf99d17e2a62455221e6bf5de30560e397f494e40e9fd5f8",
               "version_line": "2026.4-dev-20261002-6c69f72-unknown",
               "origin": "R:final_20261217/01_binaries_01.tar.zst"}
NEON_ORDER = [("SP2_SURF2138_v21", 9, 350), ("SP2_SURF1363_v21", 17, 750), ("SP2_SURF1553_v21", 13, 750),
              ("SP2_SURF1307_v21", 2, 750), ("SP2_SURF1204_v21", 3, 750), ("SP2_SURF1208_v21", 4, 750),
              ("SP2_SURF2179_v21", 6, 750), ("SP2_SURF1499_v21", 7, 350), ("SP2_SURF1205_v21", 11, 750),
              ("SP2_SURF1209_v21", 12, 750), ("SP2_SURF1474_v21", 14, 750), ("SP2_SURF1184_v21", 15, 750),
              ("SP2_SURF1369_v21", 16, 750), ("SP2_SURF2194_v21", 18, 350), ("SP2_SURF2158_v21", 19, 500),
              ("SP2_SURF2203_v21", 20, 750)]
INCR_RUNS = ["SP2_SURF2138_v21", "SP2_SURF1363_v21", "SP2_SURF1553_v21", "SP2_SURF1307_v21"]
V713_DONE = ["SP2_SURF1492_v21", "SP2_SURF1257_v21", "SP2_SURF1314_v21", "SP2_SURF2130_v21"]
# V71.3 RowOverflow records: dir, record file, abort step (VERA 02:09/02:54/03:21 + NEON 03:23), reported sha16
V713_FAIL = {"SP2_SURF2138_v21": ("failed/20261219T073305Z_smoke_SP2_SURF2138_v21", "smoke.json", 50, None),
             "SP2_SURF1307_v21": ("failed/20261219T080616Z_run_SP2_SURF1307_v21", "receipt.json", 17840000, None),
             "SP2_SURF1363_v21": ("failed/20261219T084904Z_run_SP2_SURF1363_v21", "receipt.json", 2670400,
                                  "26a9d2ca"),
             "SP2_SURF1553_v21": ("failed/20261219T091618Z_run_SP2_SURF1553_v21", "receipt.json", 15652800,
                                  "bfa9866d")}
V713_OTHER_FAILED = ["failed/20261219T070637Z_prep_SP2_SURF1492_v21", "failed/20261219T073305Z_phaseA_all"]
WITNESS = {"dir": "witness_surf1307_cpt", "tar": "c228b44116255fcad5233b1810f79a0c85cc90aab7d8b2ae4d072e74747de911",
           "step": 14902200}
V713_HOLD_UTC = datetime(2026, 12, 19, 9, 23, tzinfo=timezone.utc)   # NEON 03:23 CST hold
NEON_FIELDS = ("run_id", "unit_id", "rank", "new_seed", "total_ns", "nsteps_full", "prod_tpr_sha256",
               "prod_mdp_sha256", "veldraw_mdp_sha256", "rep_prod_mdp_sha256", "system_top_sha256", "surf_itp_sha256",
               "index_ndx_sha256", "expected_frames", "t0_box_nm", "L_eq_nm", "total_atoms")
RUN_FILES = ("receipt.json", "rep_prod.cpt", "rep_prod.edr", "rep_prod.gro", "rep_prod.log", "rep_prod.mdp",
             "rep_prod.tpr", "rep_prod.xtc", "veldraw.mdp")
ENV_EXPECT = {"GMX5X_CELLS": "2", "GMX5X_CI": "4", "GMX5X_FULL": "1", "GMX5X_NATIVE": "graph", "GMX5X_PRUNE": "10",
              "OMP_NUM_THREADS": "8", "GMX_MAXBACKUP": "0", "CUDA_VISIBLE_DEVICES": "GPU-[uuid]"}
FLAGS_EXPECT = ["-ntmpi", "1", "-ntomp", "8", "-pin", "off", "-nb", "gpu", "-bonded", "gpu", "-update", "cpu"]
NATIVE_EXPECT = {"mode": "graph", "ci": "4", "cells": "2", "full": "1", "prune": "10", "nstlist": "50",
                 "q_all_zero": "1", "mask": "atom"}
# LYRA sanity screens (descriptive): (NIT bound, BLOCK bound)
T_TOL, P_TOL, BOXREL_TOL, ISO_TOL = (1.0, 5.0), (10.0, 50.0), (0.015, 0.05), (1e-3, 1e-2)

# privacy patterns (written so that this file does not match itself)
IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
GPU_UUID_RE = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}")
UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
PCI_RE = re.compile(r"\b[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b")
HOME_RE = re.compile("/" + "home/[A-Za-z0-9_.-]+|/" + "Users/[A-Za-z0-9_.-]+|[A-Za-z]:\\\\" + "Users\\\\")
HOST_LINE_RE = re.compile("Hardware detected on " + r"host (\S+)")
TEXT_SUFFIXES = (".json", ".log", ".txt", ".tsv", ".py", ".mdp", ".md", ".diff")

FIND = []   # findings: {"sev": BLOCK|NIT|INFO, "area": ..., "msg": ...}


def add(sev, area, msg):
    FIND.append({"sev": sev, "area": area, "msg": msg})


def need(cond, sev, area, msg):
    if not cond:
        add(sev, area, msg)
    return bool(cond)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================================== parsers (independent)
class Trunc(Exception):
    pass


def xtc_walk(b):
    """[(step, time_ps, natoms)] from the XDR frame headers; must end exactly at EOF (magic 1995, or 2023 = wide)."""
    out, o, n = [], 0, len(b)
    while o < n:
        if o + 56 > n:
            raise Trunc(f"xtc header truncated at {o}")
        magic, nat, step = struct.unpack_from(">iii", b, o)
        if magic not in (1995, 2023):
            raise Trunc(f"xtc bad magic {magic} at {o}")
        t = struct.unpack_from(">f", b, o + 12)[0]
        nat2 = struct.unpack_from(">i", b, o + 52)[0]
        if nat2 != nat:
            raise Trunc("xtc natoms mismatch")
        o += 56
        if nat <= 9:
            o += 12 * nat
        else:
            o += 32
            if magic == 2023:
                nb = struct.unpack_from(">q", b, o)[0]
                o += 8
            else:
                nb = struct.unpack_from(">i", b, o)[0]
                o += 4
            o += nb + (-nb) % 4
        if o > n:
            raise Trunc("xtc frame truncated")
        out.append((step, t, nat))
    return out


def edr_walk(b):
    """GROMACS EDR (enx file_version >= 4, single precision): names/units + per-frame step, time, nsum and the
    instantaneous value of every term. Must end exactly at EOF."""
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
        raise Trunc("edr names magic")
    ver = i32()
    nre = i32()
    names, units = [], []
    for _ in range(nre):
        names.append(xstr())
        units.append(xstr() if ver >= 2 else "kJ/mol")
    steps, times, nsums, rows, nonfinite = [], [], [], [], 0
    sizes = {0: 4, 1: 4, 2: 8, 3: 8}
    while o < len(b):
        first = struct.unpack_from(">f", b, o)[0]
        o += 4
        if first > -1e10:
            raise Trunc("edr old-format frame")
        if i32() != -7777777:
            raise Trunc(f"edr frame magic at {o}")
        fv = i32()
        t = struct.unpack_from(">d", b, o)[0]
        step = struct.unpack_from(">q", b, o + 8)[0]
        o += 16
        nsum = i32()
        if fv >= 3:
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
        k = 3 if nsum > 0 else 1
        if fnre:
            if fnre != nre:
                raise Trunc("edr nre changed")
            a = np.frombuffer(b, dtype=">f4", count=fnre * k, offset=o).reshape(fnre, k).astype(np.float64)
            o += 4 * fnre * k
            nonfinite += int((~np.isfinite(a)).sum())
            rows.append(a[:, 0])
        for subs in blocks:
            for nr, typ in subs:
                if typ not in sizes:
                    raise Trunc(f"edr block type {typ}")
                o += nr * sizes[typ]
        if o > len(b):
            raise Trunc("edr frame truncated")
        steps.append(step)
        times.append(t)
        nsums.append(nsum)
    return {"version": ver, "names": names, "units": units, "steps": steps, "times": times, "nsum": nsums,
            "values": np.stack(rows) if rows else np.zeros((0, nre)), "nonfinite": nonfinite}


def parse_mdp(text):
    out = {}
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip().lower().replace("_", "-")] = v.strip()
    return out


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


LOG_STEP_RE = re.compile(r"(?m)^\s*Step\s+Time\s*\n\s*(\d+)\s+([\d.eE+-]+)")
UNSAFE_RE = re.compile(r"gmx5x\s+unsafe\s+epoch\s+ending\s+before\s+(\d+)\s+list\s+flags\s+(\d+)\s+force/LINCS\s+flags\s+"
                       r"(\d+)(?:\s+pressure\s+warnings\s+\d+)?(?:\s+RNG\s+misses\s+\d+)?")
ERR_RE = re.compile(r"(?i)LINCS\s+WARNING|constraint\s+warning|fatal error|non[- ]finite|segmentation fault|"
                    r"pressure scaling more than 1%|native path failed|GMX5X_[A-Z0-9_]*(?:REFUSED|ERROR)|list\s+flags|"
                    r"unsafe\s+epoch|row\s*overflow|Changing nstlist")
NANINF_RE = re.compile(r"(?i)(?<![\w.])[-+]?(?:nan|inf|infinity)(?![\w.])")
EPSRF_INF_RE = re.compile(r"(?m)^\s*epsilon-rf\s*=\s*inf\s*$")   # inputrec echo of epsilon-rf = 0 (conducting)


def parse_log(text):
    head = text[:20000]
    ver = re.search(r"GROMACS - gmx mdrun, (\S+)", head)
    exe = re.search(r"(?m)^Executable:\s+(\S+)", head)
    pre = re.search(r"(?m)^Data prefix:\s+(\S+)", head)
    blocks = re.findall(r"Energies \(kJ/mol\)\n(.*?)\n\n", text, re.S)
    nan_energy = sum(len(NANINF_RE.findall(bk)) for bk in blocks)
    stats = re.search(r"Statistics over (\d+) steps using (\d+) frames", text)
    perf = re.findall(r"(?m)^\s*Performance:\s+([\d.]+)\s+([\d.]+)", text)
    return {"version": ver.group(1) if ver else None, "executable": exe.group(1) if exe else None,
            "data_prefix": pre.group(1) if pre else None,
            "steps": [int(s) for s, _ in LOG_STEP_RE.findall(text)],
            "native_active": [kv(x) for x in re.findall(r"GMX5X_NATIVE active[^\n]*", text)],
            "native_complete": [kv(x) for x in re.findall(r"GMX5X_NATIVE complete[^\n]*", text)],
            "restart": re.findall(r"GMX5X_RESTART step=[^\n]*", text),
            "finished": text.count("Finished mdrun on rank 0"),
            "unsafe": [" ".join(m.group(0).split()) for m in UNSAFE_RE.finditer(text)],
            "error_lines": sorted({" ".join(m.group(0).split())[:80] for m in ERR_RE.finditer(text)}),
            "nan_energy_tokens": nan_energy, "energy_blocks": len(blocks),
            "nan_tokens_anywhere": len(NANINF_RE.findall(EPSRF_INF_RE.sub("", text))),
            "stats_steps": int(stats.group(1)) if stats else None, "stats_frames": int(stats.group(2)) if stats else None,
            "ns_day": float(perf[-1][0]) if perf else None,
            "host_tokens": [m.group(1).rstrip(":") for m in HOST_LINE_RE.finditer(head)]}


def parse_gro(b):
    lines = b.decode("ascii", "replace").rstrip("\n").split("\n")
    return {"natoms": int(lines[1].strip()), "box": [float(x) for x in lines[-1].split()[:3]],
            "lines_ok": len(lines) == int(lines[1].strip()) + 3}


def thermo(ed, ref_t, ref_p, L_eq, t0_box, natoms):
    names = ed["names"]
    v = ed["values"]
    out = {"nframes": int(v.shape[0]), "nonfinite_values": int(ed["nonfinite"])}

    def col(n):
        return v[:, names.index(n)] if n in names else None

    t_ns = np.asarray(ed["times"]) / 1000.0
    sl = slice(1, None)   # frame 0 is the t = 0 instantaneous state
    for key, nm in (("T", "Temperature"), ("P", "Pressure"), ("box_x", "Box-X"), ("box_y", "Box-Y"), ("box_z", "Box-Z"),
                    ("volume", "Volume"), ("density", "Density")):
        c = col(nm)
        if c is not None and c[sl].size:
            out[key] = {"mean": round(float(np.mean(c[sl])), 5), "sd": round(float(np.std(c[sl], ddof=1)), 5),
                        "min": round(float(np.min(c[sl])), 5), "max": round(float(np.max(c[sl])), 5),
                        "first": round(float(c[0]), 5), "last": round(float(c[-1]), 5)}
            half = c[sl][c[sl].size // 2:]
            out[key]["mean_2nd_half"] = round(float(np.mean(half)), 5)
    ce = col("Conserved En.")
    if ce is not None and ce.size > 2:
        slope = float(np.polyfit(t_ns, ce, 1)[0])
        out["conserved_drift_kJmol_per_ns_per_atom"] = round(slope / natoms, 6)
    out["terms"] = len(names)
    probs = []
    if out["nonfinite_values"]:
        probs.append(("BLOCK", f"{out['nonfinite_values']} non-finite EDR values"))
    if "T" in out:
        d = abs(out["T"]["mean"] - ref_t)
        if d > T_TOL[0]:
            probs.append(("BLOCK" if d > T_TOL[1] else "NIT", f"|<T> - ref_t| = {d:.3f} K"))
    else:
        probs.append(("BLOCK", "no Temperature term"))
    if "P" in out:
        d = abs(out["P"]["mean"] - ref_p)
        if d > P_TOL[0]:
            probs.append(("BLOCK" if d > P_TOL[1] else "NIT", f"|<P> - ref_p| = {d:.2f} bar"))
    else:
        probs.append(("BLOCK", "no Pressure term"))
    if all(k in out for k in ("box_x", "box_y", "box_z")):
        bx, by, bz = col("Box-X"), col("Box-Y"), col("Box-Z")
        iso = float(max(np.max(np.abs(bx - by)), np.max(np.abs(bx - bz))))
        out["iso_max_dev_nm"] = round(iso, 7)
        if iso > ISO_TOL[0]:
            probs.append(("BLOCK" if iso > ISO_TOL[1] else "NIT", f"isotropic box deviation {iso:.2e} nm"))
        rel = abs(out["box_x"]["mean"] / L_eq - 1.0)
        out["box_mean_rel_to_L_eq"] = round(out["box_x"]["mean"] / L_eq - 1.0, 6)
        if rel > BOXREL_TOL[0]:
            probs.append(("BLOCK" if rel > BOXREL_TOL[1] else "NIT", f"<Box-X>/L_eq - 1 = {rel:.4f}"))
        ext = max(abs(out["box_x"]["min"] / L_eq - 1), abs(out["box_x"]["max"] / L_eq - 1))
        out["box_extreme_rel_to_L_eq"] = round(ext, 6)
        if ext > BOXREL_TOL[1]:
            probs.append(("BLOCK", f"Box-X excursion {ext:.4f} of L_eq"))
        out["box0_minus_t0_box_nm"] = round(out["box_x"]["first"] - t0_box, 6)
        if abs(out["box0_minus_t0_box_nm"]) > 0.002:
            probs.append(("NIT", f"EDR frame-0 Box-X differs from t0_box_nm by {out['box0_minus_t0_box_nm']} nm"))
    else:
        probs.append(("BLOCK", "no Box-X/Y/Z terms"))
    return out, probs


def expected_steps(nsteps, every):
    s = list(range(0, nsteps + 1, every))
    if s[-1] != nsteps:
        s.append(nsteps)
    return s


# ============================================================================================== R: tree helpers
def read_snapshot(p):
    """Bytes once; only complete lines (a concurrently appended partial last line is ignored)."""
    b = p.read_bytes()
    text = b.decode("utf-8", "replace")
    cut = text.rfind("\n") + 1
    return text[:cut], sha_bytes(b), len(b), cut != len(text)


def parse_sums(text):
    d, dup = {}, []
    for line in text.splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        if name in d:
            dup.append(name)
        d[name] = h
    return d, dup


def parse_readback(text):
    d, dup, bad = {}, [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        c = line.split("\t")
        if len(c) < 5:
            bad += 1
            continue
        if c[0] in d:
            dup.append(c[0])
        d[c[0]] = {"size": int(c[1]), "sha": c[2], "sha_rb": c[3], "status": c[4], "time": c[5] if len(c) > 5 else ""}
    return d, dup, bad


def tree(root):
    files, links = {}, []
    for dp, dns, fns in os.walk(root, followlinks=False):
        for nm in dns + fns:
            p = Path(dp) / nm
            if p.is_symlink():
                links.append(str(p.relative_to(root)))
        for nm in fns:
            p = Path(dp) / nm
            if not p.is_symlink():
                st = p.stat()
                files[str(p.relative_to(root))] = (st.st_size, st.st_mtime)
    return files, links


def ingest(root, rels, workers=4):
    """Read each file once: sha256, size, and the parse a kind needs (bytes kept only for small text/EDR/GRO)."""
    def one(rel):
        p = root / rel
        b = p.read_bytes()
        rec = {"sha": sha_bytes(b), "size": len(b)}
        if rel.endswith(".xtc"):
            try:
                rec["xtc"] = xtc_walk(b)
            except (Trunc, struct.error) as e:
                rec["xtc_error"] = str(e)
        elif rel.endswith(".edr"):
            try:
                rec["edr"] = edr_walk(b)
            except (Trunc, struct.error, ValueError) as e:
                rec["edr_error"] = str(e)
        elif rel.endswith((".json", ".log", ".txt", ".tsv", ".py", ".mdp", ".gro", ".md")):
            rec["bytes"] = b
        return rel, rec
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(one, rels))


def check_listed(area, rels, sums, rb, got, disk):
    """fresh SHA-256 == SHA256SUMS line == readback sha == readback sha_rb, status OK, sizes equal."""
    bad = []
    for rel in rels:
        g = got[rel]
        r = rb.get(rel)
        ok = (sums.get(rel) == g["sha"] and r is not None and r["sha"] == g["sha"] and r["sha_rb"] == g["sha"]
              and r["status"] == "OK" and r["size"] == g["size"] and disk.get(rel, (None,))[0] == g["size"])
        if not ok:
            bad.append(rel)
    need(not bad, "BLOCK", area, f"{len(bad)} file(s) fail fresh-SHA/SUMS/readback agreement: {bad[:5]}")
    return {"checked": len(rels), "ok": len(rels) - len(bad), "bad": bad[:20]}


# ============================================================================================== privacy
def privacy_scan(items):
    """items: [(label, text)]. Counts only; never returns a matched value or a digest of one."""
    res = {"ipv4_nonversion": 0, "ipv4_versionlike": 0, "gpu_uuid_raw": 0, "uuid_raw": 0, "pci_bus_id": 0,
           "home_path": 0, "host_line_tokens": 0, "host_line_files": 0, "hits": []}
    distinct = set()
    for label, text in items:
        for m in IPV4_RE.finditer(text):
            try:
                ipaddress.ip_address(m.group(0))
            except ValueError:
                continue
            line = text[text.rfind("\n", 0, m.start()) + 1:text.find("\n", m.end())]
            if re.search(r"(?i)version|cuda|cufft|driver|compiler|library|runtime|nvcc|gcc|clang|ccache|sycl|"
                         r"hwloc|mpi|fft|blas|lapack|tng|zlib|python|numpy", line):
                res["ipv4_versionlike"] += 1
            else:
                res["ipv4_nonversion"] += 1
                res["hits"].append([label, "ipv4"])
        for key, rx in (("gpu_uuid_raw", GPU_UUID_RE), ("uuid_raw", UUID_RE), ("pci_bus_id", PCI_RE),
                        ("home_path", HOME_RE)):
            n = len(rx.findall(text))
            if n:
                res[key] += n
                res["hits"].append([label, key])
        toks = [m.group(1).rstrip(":") for m in HOST_LINE_RE.finditer(text)]
        res["host_line_tokens"] += len(toks)
        res["host_line_files"] += bool(toks)
        distinct.update(toks)
    res["host_tokens_distinct"] = len(distinct)   # count only: values and digests of values are never written
    res["hits"] = res["hits"][:30]
    return res


# ============================================================================================== audits
def audit_frozen():
    got = {k: sha_file(ROOT / k) for k in FROZEN16}
    bad = [k for k, v in FROZEN16.items() if got[k] != v]
    need(not bad, "BLOCK", "frozen16", f"frozen file(s) changed: {bad}")
    code = {k: sha_file(ROOT / k) for k in S5B_CODE}
    badc = [k for k, v in S5B_CODE.items() if code[k] != v or not v.startswith(S5B_PREFIX[k])]
    need(not badc, "BLOCK", "s5b_code", f"VAL-S5b code/plan pin mismatch: {badc}")
    test = ROOT / "src/val_s5b_v714_test.py"
    return {"frozen16_ok": len(FROZEN16) - len(bad), "frozen16_total": len(FROZEN16), "changed": bad,
            "s5b_code": {k: {"sha256": code[k], "ok": k not in badc} for k in S5B_CODE},
            "s5b_test_sha256": sha_file(test) if test.exists() else None}


def audit_run(area, root, rid, engine, row, got, mdp_expect=True):
    """One completed production run (V71.3 pass or V71.4): receipt, files, independent frames, log, thermo."""
    d = f"runs/{rid}"
    r = json.loads(got[f"{d}/receipt.json"]["bytes"])
    out = {"run_id": rid, "engine": engine, "total_ns": row["total_ns"], "receipt_sha256": got[f"{d}/receipt.json"]["sha"]}
    a = f"{area}:{rid}"
    label = r.get("engine_label") if engine == "v714" else ("v713_p10" if r.get("env", {}).get("GMX5X_PRUNE") == "10"
                                                            else None)
    out["engine_label"] = label
    need(r.get("ok") is True and r.get("reasons") == [], "BLOCK", a, f"receipt ok={r.get('ok')} reasons={r.get('reasons')}")
    for k, want in (("run_id", rid), ("rank", row["rank"]), ("unit_id", row["unit_id"]),
                    ("total_ns", row["total_ns"]), ("nsteps", row["nsteps_full"]), ("new_seed", row["new_seed"]),
                    ("orig_seed", row["orig_seed"]), ("natoms", row["total_atoms"]),
                    ("nonwater_atoms", row["nonwater_atoms"]), ("interrupted_segments", 0)):
        need(r.get(k) == want, "BLOCK", a, f"receipt {k}={r.get(k)!r} != {want!r}")
    if engine == "v714":
        need(r.get("schema") == "vera.val.s5b/1" and r.get("stage") == "VAL-S5b", "BLOCK", a, "schema/stage")
        need(r.get("harness_sha256") == S5B_CODE["src/val_sp2_bench20_v714.py"], "BLOCK", a, "harness pin")
        need(r.get("plan_sha256") == S5B_CODE[".work/val/sp2_bench20/plan_v714_16.json"], "BLOCK", a, "plan pin")
        need(r.get("engine") == "v714" and label == "v714_p10", "BLOCK", a, f"engine label {r.get('engine')}/{label}")
        pv = r.get("provenance") or {}
        need(pv.get("step0_bitwise") is False and pv.get("engine") == "v714" and pv.get("engine_label") == "v714_p10"
             and "v713" in str(pv.get("never_merge_with")), "BLOCK", a, "provenance step0_bitwise/engine/never_merge")
        pa = pv.get("archive") or {}
        need(pa.get("sha256") == V714_PINS["archive"] and pa.get("verification_sha256") == V714_PINS["verification"]
             and pa.get("sums_sha256") == V714_PINS["sums"] and pa.get("archive_receipt_sha256") ==
             V714_PINS["archive_receipt"] and pa.get("bytes") == V714_PINS["archive_bytes"], "BLOCK", a,
             "provenance.archive pins")
        b = (r.get("builds") or {}).get("v714") or {}
        need(b.get("gmx_sha256") == V714_PINS["gmx"] and b.get("lib_sha256") == V714_PINS["lib"]
             and b.get("patch_sha256") == V714_PINS["patch"] and b.get("origin") == V714_PINS["origin"],
             "BLOCK", a, "builds.v714 pins")
        need("v713" not in (r.get("builds") or {}), "BLOCK", a, "v713 build present in a v714 receipt")
    else:
        need(r.get("schema") == "vera.val.s5/1" and r.get("stage") == "VAL-S5", "BLOCK", a, "schema/stage")
        need(r.get("harness_sha256") == FROZEN16["src/val_sp2_bench20.py"], "BLOCK", a, "harness pin")
        need("engine" not in r and "v714" not in (r.get("builds") or {}), "BLOCK", a, "v714 marker in a V71.3 receipt")
        b = (r.get("builds") or {}).get("v713") or {}
        need(b.get("gmx_sha256") == V713_BUILD["gmx"] and b.get("lib_sha256") == V713_BUILD["lib"]
             and b.get("patch_sha256") == V713_BUILD["patch"] and b.get("origin") == V713_BUILD["origin"],
             "BLOCK", a, "builds.v713 pins")
    s = (r.get("builds") or {}).get("v2026.4") or {}
    need(s.get("gmx_sha256") == STOCK_BUILD["gmx"] and s.get("lib_sha256") == STOCK_BUILD["lib"], "BLOCK", a,
         "builds.v2026.4 (prep only) pins")
    need(r.get("env") == ENV_EXPECT and r.get("flags") == FLAGS_EXPECT, "BLOCK", a, "env/flags")
    segs = r.get("segments") or []
    need(len(segs) == 1 and all(sg.get("rc") == 0 and sg.get("argv", [""])[0] == f"{engine}/bin/gmx"
                                and sg.get("argv", ["", ""])[1] == "mdrun" and not sg.get("cpi") for sg in segs),
         "BLOCK", a, "segments: one rc-0 engine mdrun segment expected")
    c = r.get("checks") or {}
    need(c.get("fatal") == [] and c.get("gmx5x_errors") == [] and c.get("lincs_warnings") == 0
         and c.get("row_overflow") is False and c.get("unsafe_epoch") == [] and c.get("finished") == 1
         and c.get("one_rank") is True and c.get("gpu_selected") is True and c.get("nstlist_changes") == []
         and c.get("restart") == [], "BLOCK", a, "receipt checks not clean")
    need((r.get("gpu") or {}).get("sm") == 89, "BLOCK", a, "gpu sm != 89")
    out["gpu"] = {"name": (r.get("gpu") or {}).get("name"), "uuid_sha12": (r.get("gpu") or {}).get("uuid_sha12")}
    # files: receipt digests == fresh R: digests
    rf = r.get("files") or {}
    badf = [f for f in RUN_FILES[1:] if (rf.get(f) or {}).get("sha256") != got[f"{d}/{f}"]["sha"]
            or (rf.get(f) or {}).get("bytes") != got[f"{d}/{f}"]["size"]]
    need(not badf, "BLOCK", a, f"receipt file digests differ from R: bytes: {badf}")
    need(got[f"{d}/rep_prod.mdp"]["sha"] == row["rep_prod_mdp_sha256"]
         and got[f"{d}/veldraw.mdp"]["sha"] == row["veldraw_mdp_sha256"], "BLOCK", a, "MDP digests != plan pins")
    need((r.get("prep") or {}).get("files", {}).get("rep_prod.tpr") == got[f"{d}/rep_prod.tpr"]["sha"], "BLOCK", a,
         "prep rep_prod.tpr digest != landed TPR")
    # MDPs (independent schedule)
    m = parse_mdp(got[f"{d}/rep_prod.mdp"]["bytes"].decode())
    vd = parse_mdp(got[f"{d}/veldraw.mdp"]["bytes"].decode())
    nsteps = int(m["nsteps"])
    need(nsteps == row["nsteps_full"] and int(m["ld-seed"]) == row["new_seed"] and m.get("continuation") == "yes"
         and m.get("gen-vel") == "no", "BLOCK", a, "rep_prod.mdp nsteps/seed/continuation")
    need(vd.get("nsteps") == "0" and vd.get("gen-vel") == "yes" and vd.get("gen-seed") == str(row["new_seed"]),
         "BLOCK", a, "veldraw.mdp is not the 0-step velocity draw")
    exp = {"edr": expected_steps(nsteps, int(m["nstenergy"])), "log": expected_steps(nsteps, int(m["nstlog"])),
           "xtc": expected_steps(nsteps, int(m["nstxout-compressed"]))}
    pe = row["expected_frames"]
    need(all(len(exp[k]) == pe[k] for k in exp), "BLOCK", a, f"MDP cadence != plan expected_frames {pe}")
    # independent frames
    xg = got[f"{d}/rep_prod.xtc"]
    eg = got[f"{d}/rep_prod.edr"]
    lg = parse_log(got[f"{d}/rep_prod.log"]["bytes"].decode("utf-8", "replace"))
    fr = {}
    if "xtc" in xg:
        xs = [s for s, _, _ in xg["xtc"]]
        nat = sorted({n for _, _, n in xg["xtc"]})
        dt = float(m["dt"])
        ulp = max((abs(t - s * dt) / float(np.spacing(np.float32(max(s * dt, 1.0)))) for s, t, _ in xg["xtc"]),
                  default=0.0)
        fr["xtc"] = {"count": len(xs), "exact": xs == exp["xtc"], "atoms": nat, "max_time_err_f32_ulp": round(ulp, 3)}
        need(xs == exp["xtc"] and nat == [row["nonwater_atoms"]] and ulp <= 2.0, "BLOCK", a,
             f"XTC frames not exact: n={len(xs)} atoms={nat} time_ulp={ulp:.2f}")
    else:
        add("BLOCK", a, f"XTC walk failed: {xg.get('xtc_error')}")
    ed = eg.get("edr")
    if ed:
        fr["edr"] = {"count": len(ed["steps"]), "exact": ed["steps"] == exp["edr"], "version": ed["version"]}
        need(ed["steps"] == exp["edr"], "BLOCK", a, f"EDR frames not exact: n={len(ed['steps'])}")
    else:
        add("BLOCK", a, f"EDR walk failed: {eg.get('edr_error')}")
    fr["log"] = {"count": len(lg["steps"]), "exact": lg["steps"] == exp["log"]}
    need(lg["steps"] == exp["log"], "BLOCK", a, f"log energy frames not exact: n={len(lg['steps'])}")
    rcf = r.get("frames") or {}
    need(all(rcf.get(k, {}).get("status") == "exact" and rcf.get(k, {}).get("count") == fr.get(k, {}).get("count")
             for k in ("edr", "log", "xtc")), "BLOCK", a, "receipt frame counts != independent counts")
    out["frames"] = fr
    # log content
    build = V714_PINS if engine == "v714" else V713_BUILD
    need(lg["version"] == build["version_line"], "BLOCK", a, f"log version {lg['version']}")
    need(bool(lg["executable"]) and lg["executable"].endswith(f"/build/{engine}/bin/gmx")
         and bool(lg["data_prefix"]) and lg["data_prefix"].endswith(f"/build/{engine}"), "BLOCK", a,
         "log Executable/Data prefix is not the engine build")
    na = lg["native_active"]
    need(len(na) == 1 and all(na[0].get(k) == v for k, v in NATIVE_EXPECT.items()) and na[0].get("n") ==
         str(row["total_atoms"]) and na == (c.get("native_active") or [None])[:1], "BLOCK", a,
         "GMX5X_NATIVE active line")
    nc = lg["native_complete"]
    need(len(nc) == 1 and nc[0].get("steps") == str(nsteps + 1), "BLOCK", a, "GMX5X_NATIVE complete line/step count")
    need(lg["finished"] == 1 and not lg["unsafe"] and not lg["restart"], "BLOCK", a, "log finish/unsafe/restart")
    need(not lg["error_lines"], "BLOCK", a, f"log error-class lines: {lg['error_lines'][:3]}")
    need(lg["nan_energy_tokens"] == 0 and lg["nan_tokens_anywhere"] == 0, "BLOCK", a, "NaN/Inf tokens in log")
    need(lg["stats_steps"] == nsteps + 1, "BLOCK", a, f"averages over {lg['stats_steps']} steps")
    out["log"] = {"version": lg["version"], "exe_build": f"build/{engine}", "native_active": na[0] if na else None,
                  "native_complete_steps": nc[0].get("steps") if nc else None, "finished": lg["finished"],
                  "unsafe_lines": len(lg["unsafe"]), "error_lines": len(lg["error_lines"]),
                  "nan_tokens": lg["nan_tokens_anywhere"], "energy_blocks": lg["energy_blocks"],
                  "stats_steps": lg["stats_steps"], "stats_frames": lg["stats_frames"], "ns_day_log": lg["ns_day"],
                  "host_line_tokens": len(lg["host_tokens"])}
    # final GRO
    g = parse_gro(got[f"{d}/rep_prod.gro"]["bytes"])
    need(g["natoms"] == row["total_atoms"] and g["lines_ok"], "BLOCK", a, "final GRO natoms/lines")
    out["gro_box"] = g["box"]
    # thermo
    if ed:
        th, probs = thermo(ed, float(m["ref-t"]), float(m["ref-p"]), row["L_eq_nm"], row["t0_box_nm"],
                           row["total_atoms"])
        for sev, msg in probs:
            add(sev, a, f"thermo: {msg}")
        if "box_x" in th:
            dg = max(abs(g["box"][i] - th[k]["last"]) for i, k in enumerate(("box_x", "box_y", "box_z")))
            th["gro_minus_last_edr_box_nm"] = round(dg, 6)
            need(dg <= 2e-5 + 1e-5, "NIT", a, f"final GRO box vs last EDR box differs by {dg:.2e} nm")
        th["ref_t"], th["ref_p"], th["L_eq_nm"], th["t0_box_nm"] = float(m["ref-t"]), float(m["ref-p"]), \
            row["L_eq_nm"], row["t0_box_nm"]
        th["tcoupl"], th["pcoupl"], th["pcoupltype"] = m.get("tcoupl"), m.get("pcoupl"), m.get("pcoupltype")
        out["thermo"] = th
    out["ns_day_log"], out["ns_day_wall"], out["wall_s"] = r.get("ns_day_log"), r.get("ns_day_wall"), r.get("wall_s")
    out["finished_utc"] = r.get("finished_utc")
    out["digests16"] = {f: got[f"{d}/{f}"]["sha"][:16] for f in RUN_FILES}
    return out


def audit_v713(args):
    area = "v713_archive"
    t0 = time.time()
    sums_t, sums_sha, _, _ = read_snapshot(V713 / "SHA256SUMS.txt")
    rb_t, rb_sha, _, _ = read_snapshot(V713 / "readback.tsv")
    sums, dup = parse_sums(sums_t)
    rb, rdup, rbad = parse_readback(rb_t)
    disk, links = tree(V713)
    wdir = WITNESS["dir"]
    wsums_t = (V713 / wdir / "SHA256SUMS.txt").read_text()
    wsums, _ = parse_sums(wsums_t)
    rels = sorted(sums)
    got = ingest(V713, rels + [f"{wdir}/{n}" for n in wsums], workers=args.workers)
    res = {"sums_lines": len(sums), "sums_sha256": sums_sha, "readback_rows": len(rb), "readback_sha256": rb_sha,
           "dup_sums": dup, "dup_readback": rdup, "bad_readback_rows": rbad, "symlinks": len(links)}
    res["listed"] = check_listed(area, rels, sums, rb, got, disk)
    need(len(sums) == 106 and len(rb) == 106 and set(sums) == set(rb) and not dup and not rdup and not rbad, "BLOCK",
         area, f"SUMS/readback not 106/106 one-to-one ({len(sums)}/{len(rb)})")
    need(not links, "BLOCK", area, f"{len(links)} symlink(s)")
    extra = sorted(set(disk) - set(sums) - {"SHA256SUMS.txt", "readback.tsv", f"{wdir}/SHA256SUMS.txt"}
                   - {f"{wdir}/{n}" for n in wsums})
    need(not extra, "BLOCK", area, f"unlisted file(s): {extra[:5]}")
    need(not (set(sums) - set(disk)), "BLOCK", area, "listed file(s) missing on disk")
    wbad = [n for n, h in wsums.items() if got[f"{wdir}/{n}"]["sha"] != h]
    need(len(wsums) == 2 and not wbad and wsums.get("witness_surf1307_cpt.tar.zst") == WITNESS["tar"], "BLOCK", area,
         f"witness SHA256SUMS {len(wsums)} lines, bad {wbad}")
    newest = max(mt for _, mt in disk.values())
    res["newest_mtime_utc"] = utc(newest)
    need(datetime.fromtimestamp(newest, timezone.utc) <= V713_HOLD_UTC, "BLOCK", area,
         f"a file changed after the 03:23 CST hold (newest {utc(newest)})")
    res["files_on_disk"] = len(disk)
    if args.baseline_v713:
        b = args.baseline_v713
        need(b.get("sums_sha256") == sums_sha and b.get("readback_sha256") == rb_sha and
             b.get("tree_digest") == tree_digest(disk), "BLOCK", area, "V71.3 archive differs from the baseline audit")
    res["tree_digest"] = tree_digest(disk)
    # 4 completed V71.3 runs
    parent = {r["run_id"]: r for r in json.loads((ROOT / ".work/val/sp2_bench20/plan.json").read_text())["runs"]}
    res["runs"] = [audit_run("v713_run", V713, rid, "v713", parent[rid], got) for rid in V713_DONE]
    # failure records retained verbatim
    fails = {}
    for rid, (fd, rec_name, step, sha8) in V713_FAIL.items():
        a = f"v713_failure:{rid}"
        names = sorted(n for n in sums if n.startswith(fd + "/"))
        need(names and all(n in got for n in names), "BLOCK", a, "failure record files missing from SUMS")
        rec = json.loads(got[f"{fd}/{rec_name}"]["bytes"])
        c = rec.get("checks") or {}
        texts = {n.split("/")[-1]: got[n]["bytes"].decode("utf-8", "replace") for n in names
                 if n.endswith((".log", ".txt"))}
        verb = {k: [" ".join(m.group(0).split()) for m in UNSAFE_RE.finditer(t)] for k, t in texts.items()}
        steps_seen = sorted({int(m.group(1)) for t in texts.values() for m in UNSAFE_RE.finditer(t)})
        flags_seen = sorted({int(m.group(2)) for t in texts.values() for m in UNSAFE_RE.finditer(t)})
        tails_ok = all(re.search(r"-{20,}\s*$", t) is not None for t in texts.values())
        ok = (rec.get("ok") is False and "row_overflow" in (rec.get("reasons") or []) and c.get("row_overflow") is True
              and steps_seen == [step] and flags_seen == [4] and all(verb.values()) and tails_ok
              and any("gmx5x native path failed" in t for t in texts.values()))
        if sha8:
            ok = ok and got[f"{fd}/{rec_name}"]["sha"].startswith(sha8)
        need(ok, "BLOCK", a, f"RowOverflow record not verbatim/complete (steps {steps_seen}, flags {flags_seen})")
        fails[rid] = {"dir": fd, "files": [n.split("/")[-1] for n in names], "record_sha256": got[f"{fd}/{rec_name}"]["sha"],
                      "abort_step": steps_seen, "list_flags": flags_seen, "verbatim_lines_per_file":
                      {k: len(v) for k, v in verb.items()}, "first_line": (next(iter(verb.values())) or [""])[0],
                      "reasons": rec.get("reasons"), "fatal_block_tail_intact": tails_ok,
                      "receipt_files16": {k: (v or {}).get("sha256", "")[:16] for k, v in (rec.get("files") or {}).items()}}
    for fd in V713_OTHER_FAILED:
        need(any(n.startswith(fd + "/") for n in sums), "BLOCK", "v713_failure", f"{fd} missing")
    res["failures"] = fails
    res["other_failed_retained"] = {fd: sorted(n.split("/")[-1] for n in sums if n.startswith(fd + "/"))
                                    for fd in V713_OTHER_FAILED}
    # witness tar: stream (never extracted), member digests vs the manifest
    man = json.loads(got[f"{wdir}/witness_surf1307_manifest.json"]["bytes"])
    mem = stream_tar_members(V713 / wdir / "witness_surf1307_cpt.tar.zst")
    want = {m["name"]: m["sha256"] for m in man.get("members", [])}
    have = {Path(k).name: v["sha256"] for k, v in mem.items() if v["type"] == "file"}
    need(want and all(have.get(k) == v for k, v in want.items()) and man.get("checkpoint", {}).get("step") ==
         WITNESS["step"], "BLOCK", "v713_witness", "witness members/step differ from manifest")
    fr = fails.get("SP2_SURF1307_v21", {}).get("receipt_files16", {})
    need(have.get("rep_prod.tpr", "")[:16] == fr.get("rep_prod.tpr") and have.get("rep_prod.cpt", "")[:16] ==
         fr.get("rep_prod.cpt"), "BLOCK", "v713_witness", "witness TPR/CPT != failed 1307 receipt digests")
    res["witness"] = {"members": {k: v[:16] for k, v in have.items()}, "manifest_step": man.get("checkpoint",
                      {}).get("step"), "absent_by_manifest": man.get("absent")}
    pv = privacy_scan([(k, v["bytes"].decode("utf-8", "replace")) for k, v in got.items()
                       if "bytes" in v and k.endswith(TEXT_SUFFIXES)] + [("SHA256SUMS.txt", sums_t), ("readback.tsv", rb_t)])
    res["privacy"] = pv
    need(pv["ipv4_nonversion"] == 0 and pv["gpu_uuid_raw"] == 0 and pv["uuid_raw"] == 0 and pv["pci_bus_id"] == 0
         and pv["home_path"] == 0, "NIT", "privacy_v713", f"privacy hits in the frozen archive {pv['hits'][:5]}")
    res["seconds"] = round(time.time() - t0, 1)
    return res, got


def tree_digest(disk):
    s = "".join(f"{k}\t{v[0]}\n" for k, v in sorted(disk.items()))
    return sha_bytes(s.encode())


def stream_tar_members(path):
    """Decompress with the zstd CLI into a pipe and hash members in memory; nothing is written to disk."""
    p = subprocess.Popen(["zstd", "-dc", "--", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out = {}
    with tarfile.open(fileobj=p.stdout, mode="r|") as tf:
        for m in tf:
            rec = {"type": "file" if m.isfile() else "symlink" if m.issym() else "dir" if m.isdir() else "other",
                   "size": m.size}
            if m.isfile():
                h = hashlib.sha256()
                f = tf.extractfile(m)
                for blk in iter(lambda: f.read(1 << 22), b""):
                    h.update(blk)
                rec["sha256"] = h.hexdigest()
            elif m.issym():
                rec["target"] = m.linkname
            out[m.name] = rec
    p.stdout.close()
    need(p.wait() == 0, "BLOCK", "tar_stream", f"zstd failed on {path.name}")
    return out


def audit_code_and_plan():
    res = {}
    parent = json.loads((ROOT / ".work/val/sp2_bench20/plan.json").read_text())
    plan = json.loads((ROOT / ".work/val/sp2_bench20/plan_v714_16.json").read_text())
    pr = {r["run_id"]: r for r in parent["runs"]}
    runs = plan["runs"]
    ids = [r["run_id"] for r in runs]
    a = "s5b_plan"
    need(len(runs) == 16 and len(set(ids)) == 16, "BLOCK", a, "plan is not 16 unique runs")
    need(not (set(ids) & set(V713_DONE)) and set(ids) | set(V713_DONE) == set(pr) and len(pr) == 20, "BLOCK", a,
         "partition is not 16 + 4 = 20 with 0 overlap")
    need([(r["run_id"], r["rank"], r["total_ns"]) for r in runs] == NEON_ORDER, "BLOCK", a,
         "execution order/rank/ns != NEON section 3")
    neq = [(r["run_id"], k) for r in runs for k in NEON_FIELDS if r.get(k) != pr[r["run_id"]].get(k)]
    other = [(r["run_id"], k) for r in runs for k in set(r) | set(pr[r["run_id"]])
             if k != "cpi_check" and r.get(k) != pr[r["run_id"]].get(k)]
    need(not neq and not other, "BLOCK", a, f"field mismatch vs frozen parent: {(neq + other)[:5]}")
    cpi = [r["run_id"] for r in runs if r.get("cpi_check")]
    need(cpi == ["SP2_SURF2138_v21"] and plan["spec"].get("cpi_rank") == 9, "BLOCK", a, f"cpi runs {cpi}")
    ns_v714 = sum(r["total_ns"] for r in runs)
    ns_v713 = sum(pr[x]["total_ns"] for x in V713_DONE)
    need(ns_v714 == 10550 and ns_v713 == 1800 and ns_v714 + ns_v713 == 12350 == sum(r["total_ns"] for r in pr.values())
         and plan["totals"]["total_ns"] == 10550 and plan["totals"]["runs"] == 16, "BLOCK", a, "ns accounting")
    need(plan.get("engine") == "v714" and plan.get("engine_label") == "v714_p10" and
         (plan.get("provenance") or {}).get("step0_bitwise") is False, "BLOCK", a, "engine/label/step0_bitwise")
    pa = (plan.get("provenance") or {}).get("archive") or {}
    need(pa.get("sha256") == V714_PINS["archive"] and pa.get("verification_sha256") == V714_PINS["verification"] and
         pa.get("sums_sha256") == V714_PINS["sums"] and pa.get("archive_receipt_sha256") == V714_PINS["archive_receipt"],
         "BLOCK", a, "plan provenance.archive pins")
    bv = plan["builds"].get("v714") or {}
    need(bv.get("gmx") == V714_PINS["gmx"] and bv.get("lib") == V714_PINS["lib"] and bv.get("patch_sha256") ==
         V714_PINS["patch"] and bv.get("origin") == V714_PINS["origin"] and bv.get("version_line") ==
         V714_PINS["version_line"] and "v713" not in plan["builds"], "BLOCK", a, "plan builds.v714 pins")
    need(plan["builds"].get("v2026.4") == parent["builds"].get("v2026.4"), "BLOCK", a, "builds.v2026.4 changed")
    need(plan["spec"].get("r_dest") == str(V714) and plan["spec"].get("remote_root") == "/workspace/sp2b20_v714",
         "BLOCK", a, "r_dest/remote_root")
    spec_changed = sorted(k for k in set(plan["spec"]) | set(parent["spec"]) if plan["spec"].get(k) != parent["spec"].get(k))
    need(set(spec_changed) <= {"cpi_rank", "r_dest", "remote_root"}, "NIT", a, f"spec keys changed: {spec_changed}")
    top_changed = sorted(k for k in set(plan) | set(parent) if k != "runs" and plan.get(k) != parent.get(k))
    res["plan"] = {"runs": 16, "order_ok": True, "fields_checked": len(NEON_FIELDS), "other_fields_equal": not other,
                   "cpi_runs": cpi, "ns": {"v713_done": ns_v713, "v714": ns_v714, "total": ns_v713 + ns_v714},
                   "spec_changed": spec_changed, "top_level_changed": top_changed,
                   "amendment": plan.get("amendment"), "stock_build_role": "prep/dump/check + 0-step veldraw only"}
    # harness diff vs frozen
    fz = (ROOT / "src/val_sp2_bench20.py").read_text().splitlines(keepends=True)
    hv = (ROOT / "src/val_sp2_bench20_v714.py").read_text().splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(fz, hv, "a/src/val_sp2_bench20.py", "b/src/val_sp2_bench20_v714.py", n=2))
    adds = [x for x in diff.splitlines() if x.startswith("+") and not x.startswith("+++")]
    dels = [x for x in diff.splitlines() if x.startswith("-") and not x.startswith("---")]
    res["harness_diff"] = {"hunks": diff.count("\n@@") + diff.startswith("@@"), "added": len(adds), "removed": len(dels),
                           "sha256": sha_bytes(diff.encode())}
    # zero stock MD: every 'mdrun' argv builder and who calls it (AST, both new files)
    res["mdrun_builders"] = mdrun_builders(ROOT / "src/val_sp2_bench20_v714.py")
    res["old_name_needles"] = old_name_strings()
    return res, diff


def mdrun_builders(path):
    tree_ = ast.parse(path.read_text())
    fns = {}
    for n in ast.walk(tree_):
        if isinstance(n, ast.FunctionDef):
            body = n.body[1:] if ast.get_docstring(n) is not None else n.body   # code only, not the docstring
            src = "\n".join(ast.unparse(x) for x in body)
            if '"mdrun"' in src or "'mdrun'" in src:
                fns[n.name] = {"uses_stock_flags": "STOCK_CPU_FLAGS" in src, "uses_engine_flags": "V713_FLAGS" in src,
                               "passes_nsteps": "-nsteps" in src}
    calls = {}
    for n in ast.walk(tree_):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fns:
            calls.setdefault(n.func.id, []).append(ast.unparse(n.args[0]) if n.args else "")
    zs = fns.get("argv_zero_step", {})
    need(set(fns) == {"argv_zero_step", "argv_v713"} and zs.get("uses_stock_flags") and not zs.get("passes_nsteps"),
         "BLOCK", "zero_stock_md", f"unexpected mdrun builders {sorted(fns)}")
    need(all(c in ("stock", "self.stock") for c in calls.get("argv_zero_step", [])) and
         all("stock" not in c.lower() for c in calls.get("argv_v713", [])), "BLOCK", "zero_stock_md",
         f"mdrun builder call sites {calls}")
    return {"builders": fns, "call_first_args": calls}


def old_name_strings():
    out = {}
    for f in ("src/val_sp2_bench20_v714.py", "src/val_s5b_dedicated.py"):
        t = ast.parse((ROOT / f).read_text())
        hits = []
        for fn in ast.walk(t):
            if isinstance(fn, ast.FunctionDef):
                for n in ast.walk(fn):
                    if isinstance(n, ast.Constant) and isinstance(n.value, str) and "val_sp2_bench20.py" in n.value:
                        hits.append(fn.name)
        out[f] = sorted(set(hits))
    return out


def audit_archive():
    a = "v714_archive"
    sums, _ = parse_sums((ARCH / "SHA256SUMS.txt").read_text())
    files, links = tree(ARCH)
    got = {n: sha_file(ARCH / n) for n in sums}
    need(sha_file(ARCH / "SHA256SUMS.txt") == V714_PINS["sums"] and all(got[n] == h for n, h in sums.items())
         and len(sums) == 3 and not links and set(files) == set(sums) | {"SHA256SUMS.txt"}, "BLOCK", a,
         "archive SUMS/tree")
    need(got.get("01_v714_01.tar.zst") == V714_PINS["archive"] and files["01_v714_01.tar.zst"][0] ==
         V714_PINS["archive_bytes"] and got.get("verification.json") == V714_PINS["verification"] and
         got.get("archive_receipt.json") == V714_PINS["archive_receipt"], "BLOCK", a, "archive member pins")
    ver = json.loads((ARCH / "verification.json").read_text())
    s0 = find_key(ver, "step0_bitwise")
    need(s0 == [False], "BLOCK", a, f"verification.json step0_bitwise values {s0}")
    mem = stream_tar_members(ARCH / "01_v714_01.tar.zst")
    gmx = mem.get("build/v714/bin/gmx", {})
    lib = mem.get("build/v714/lib/libgromacs.so.13.0.0", {})
    pat = [k for k, v in mem.items() if k.endswith("gmx5x-v71.4-rf.patch") and v.get("sha256") == V714_PINS["patch"]]
    top = [k for k, v in mem.items() if k.startswith("build/v714/share/gromacs/top/") and v["type"] == "file"]
    need(gmx.get("sha256") == V714_PINS["gmx"] and lib.get("sha256") == V714_PINS["lib"] and len(pat) == 1 and
         len(top) == V714_PINS["top_files"], "BLOCK", a, "tar member pins (gmx/lib/patch/top count)")
    return {"sums_ok": True, "files": sorted(files), "step0_bitwise": s0,
            "members": {"total": len(mem), "symlinks": {k: v.get("target") for k, v in mem.items()
                                                         if v["type"] == "symlink"},
                        "gmx": gmx.get("sha256", "")[:16], "lib": lib.get("sha256", "")[:16],
                        "patch": pat, "top_files": len(top)}}


def find_key(o, key):
    out = []
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                out.append(v)
            out += find_key(v, key)
    elif isinstance(o, list):
        for v in o:
            out += find_key(v, key)
    return out


def audit_v714(args, v713_got):
    area = "v714_root"
    t0 = time.time()
    sums_t, sums_sha, sums_len, sums_partial = read_snapshot(V714 / "SHA256SUMS.txt")
    rb_t, rb_sha, rb_len, rb_partial = read_snapshot(V714 / "readback.tsv")
    sums, dup = parse_sums(sums_t)
    rb, rdup, rbad = parse_readback(rb_t)
    disk, links = tree(V714)
    plan = json.loads((ROOT / ".work/val/sp2_bench20/plan_v714_16.json").read_text())
    prow = {r["run_id"]: r for r in plan["runs"]}
    complete = [rid for rid, _, _ in NEON_ORDER if all(f"runs/{rid}/{f}" in sums for f in RUN_FILES)]
    started = sorted({k.split("/")[1] for k in disk if k.startswith("runs/")})
    if args.runs:
        sel = args.runs
    elif args.mode == "incr":
        sel = INCR_RUNS
    else:
        sel = [rid for rid, _, _ in NEON_ORDER]
    missing = [rid for rid in sel if rid not in complete]
    need(not missing, "BLOCK", area, f"selected run(s) not landed in the SUMS snapshot: {missing}")
    sel = [rid for rid in sel if rid in complete]
    known = {"SHA256SUMS.txt", "readback.tsv"}
    rels = sorted(n for n in sums if n.startswith(("plan/", "phaseA/", "failed/", "v713_witness_surf1553_cpt/"))
                  or any(n.startswith(f"runs/{rid}/") for rid in sel))
    got = ingest(V714, rels, workers=args.workers)
    res = {"snapshot": {"sums_lines": len(sums), "sums_sha256": sums_sha, "sums_bytes": sums_len,
                        "sums_partial_tail_ignored": sums_partial, "readback_rows": len(rb), "readback_sha256": rb_sha,
                        "readback_partial_tail_ignored": rb_partial},
           "landed_complete": complete, "dirs_present": started, "selected": sel, "symlinks": len(links)}
    need(not dup and not rdup and not rbad and set(sums) == set(rb), "BLOCK", area,
         f"SUMS/readback not one-to-one ({len(sums)}/{len(rb)}, dups {dup[:3]} {rdup[:3]})")
    need(not links, "BLOCK", area, f"{len(links)} symlink(s)")
    res["listed"] = check_listed(area, rels, sums, rb, got, disk)
    res["listed_digests"] = {rel: got[rel]["sha"] for rel in rels}
    res["ns_landed"] = sum(prow[rid]["total_ns"] for rid in complete)
    res["ns_audited"] = sum(prow[rid]["total_ns"] for rid in sel)
    if args.baseline_v714:   # files audited earlier must still carry the same digest (no rewrite + re-listing)
        changed = [k for k, h in args.baseline_v714.get("listed_digests", {}).items() if sums.get(k) != h]
        need(not changed, "BLOCK", area, f"{len(changed)} earlier-audited file(s) changed since the baseline: "
             f"{changed[:5]}")
        res["baseline_files_rechecked"] = len(args.baseline_v714.get("listed_digests", {}))
    allowed = re.compile(r"^(plan/[^/]+|phaseA/[^/]+|failed/[^/]+/[^/]+|v713_witness_surf1553_cpt/[^/]+|"
                         r"runs/(SP2_SURF\d+_v21)/(" + "|".join(re.escape(f) for f in RUN_FILES) + "))$")
    odd = [n for n in sums if not allowed.match(n) or (n.startswith("runs/") and n.split("/")[1] not in prow)]
    need(not odd, "BLOCK", area, f"unexpected SUMS entries: {odd[:5]}")
    audited_dirs = ("plan/", "phaseA/", "failed/") + tuple(f"runs/{rid}/" for rid in sel)
    unlisted = sorted(k for k in disk if k.startswith(audited_dirs) and k not in sums and k not in known)
    need(not unlisted, "BLOCK", area, f"unlisted file(s) in audited dirs: {unlisted[:5]}")
    inflight = sorted(set(started) - set(complete))
    res["in_flight_dirs_not_read"] = inflight
    res["failed_entries"] = sorted(n for n in sums if n.startswith("failed/"))
    res["v713_witness_surf1553_present"] = any(n.startswith("v713_witness_surf1553_cpt/") for n in sums)
    if args.mode == "final":
        need(not res["failed_entries"], "BLOCK", area, f"failure records present: {res['failed_entries'][:4]}")
    # plan copies
    pc = {"plan/plan.json": FROZEN16[".work/val/sp2_bench20/plan.json"],
          "plan/plan_v714_16.a8e232b325a1.json": S5B_CODE[".work/val/sp2_bench20/plan_v714_16.json"],
          "plan/val_sp2_bench20_v714.py": S5B_CODE["src/val_sp2_bench20_v714.py"],
          "plan/val_s5b_dedicated.py": S5B_CODE["src/val_s5b_dedicated.py"],
          "plan/v714_verification.json": V714_PINS["verification"],
          "plan/v714_archive_receipt.json": V714_PINS["archive_receipt"]}
    need(sorted(n for n in sums if n.startswith("plan/")) == sorted(pc) and all(got[k]["sha"] == v for k, v in pc.items()),
         "BLOCK", area, "plan/ copies differ from the pinned local files")
    # Phase A
    a = "v714_phaseA"
    pa = json.loads(got["phaseA/phaseA.json"]["bytes"])
    need(pa.get("ok") is True and pa.get("smoke_ok") == 16 and pa.get("smoke_total") == 16 and pa.get("cpi_ok") is True
         and pa.get("cpi_reasons") == [] and sorted(pa.get("native_active", {})) == sorted(prow), "BLOCK", a,
         "phaseA.json")
    smk, prep = {}, {}
    for rid in prow:
        s = json.loads(got[f"phaseA/smoke_{rid}.json"]["bytes"])
        p = json.loads(got[f"phaseA/prep_{rid}.json"]["bytes"])
        c = s.get("checks") or {}
        ok = (s.get("ok") is True and s.get("rc") == 0 and s.get("reasons") == [] and s.get("engine") == "v714" and
              s.get("engine_label") == "v714_p10" and s.get("split_cap_implied") == 192 and s.get("steps") == 100 and
              s.get("kind") == "smoke" and c.get("row_overflow") is False and c.get("unsafe_epoch") == [] and
              c.get("gmx5x_errors") == [] and c.get("fatal") == [] and c.get("lincs_warnings") == 0 and
              all((s.get("frames") or {}).get(k, {}).get("status") == "exact" for k in ("edr", "log", "xtc")) and
              all(sg.get("argv", [""])[0] == "v714/bin/gmx" for sg in s.get("segments") or [None]) and
              (s.get("native_active") or [{}])[0].get("n") == str(prow[rid]["total_atoms"]) and
              s.get("native_active_line", [""])[0] == pa.get("native_active", {}).get(rid))
        need(ok, "BLOCK", a, f"smoke {rid}")
        pok = (p.get("ok") is True and [x.get("step") for x in p.get("steps", [])] ==
               ["editconf", "grompp_veldraw", "zero_step", "grompp_rep"] and all(x.get("rc") == 0 for x in p["steps"]))
        need(pok, "BLOCK", a, f"prep {rid}")
        smk[rid] = {"ok": ok, "split_cap_implied": s.get("split_cap_implied"),
                    "inner": (s.get("native_active") or [{}])[0].get("inner"),
                    "p_loss": (s.get("native_active") or [{}])[0].get("p_loss")}
        prep[rid] = p.get("files") or {}
    res["phaseA"] = {"smoke_ok": sum(v["ok"] for v in smk.values()), "smokes": smk}
    cp = json.loads(got["phaseA/cpi_check.json"]["bytes"])
    segs = cp.get("segments") or []
    cpl = parse_log(got["phaseA/cpi_check.log"]["bytes"].decode("utf-8", "replace"))
    ok = (cp.get("ok") is True and cp.get("kind") == "cpi_append" and cp.get("split") == [50, 50] and cp.get("rank") == 9
          and cp.get("run_id") == "SP2_SURF2138_v21" and (cp.get("checks") or {}).get("restart_steps") == [50] and
          all(x.get("append") == "1" for x in (cp.get("checks") or {}).get("restart", [])) and len(segs) == 2 and
          all(sg.get("rc") == 0 and sg.get("argv", [""])[0] == "v714/bin/gmx" for sg in segs) and
          "-cpi" in segs[1].get("argv", []) and "-append" in segs[1].get("argv", []) and
          "-cpi" not in segs[0].get("argv", []) and (cp.get("provenance") or {}).get("step0_bitwise") is False and
          (cp.get("checks") or {}).get("row_overflow") is False and not cpl["unsafe"] and not cpl["error_lines"] and
          cpl["nan_tokens_anywhere"] == 0 and cpl["version"] == V714_PINS["version_line"] and
          bool(cpl["executable"]) and cpl["executable"].endswith("/build/v714/bin/gmx"))
    need(ok, "BLOCK", "v714_cpi", "cpi_check (rank 9, 50+50 -cpi -append) not clean")
    res["cpi_check"] = {"ok": ok, "split": cp.get("split"), "restart_steps": (cp.get("checks") or {}).get("restart_steps"),
                        "seg2_has_cpi_append": len(segs) == 2 and "-append" in segs[1].get("argv", []),
                        "step0_bitwise": (cp.get("provenance") or {}).get("step0_bitwise"),
                        "log_finished": cpl["finished"], "log_restart_lines": len(cpl["restart"])}
    # input identity V71.3 <-> V71.4 (same stock grompp inputs, same seeds): prep file digests for all 16
    v713prep = {}
    for rid in prow:
        k = f"phaseA/prep_{rid}.json"
        if k in v713_got:
            v713prep[rid] = json.loads(v713_got[k]["bytes"]).get("files") or {}
    same = {rid: prep[rid] == v713prep.get(rid) for rid in prow}
    need(all(same.values()), "NIT", "input_identity", f"prep digests differ V71.3 vs V71.4: "
         f"{[k for k, v in same.items() if not v]}")
    res["input_identity_prep_16"] = sum(same.values())
    # runs
    res["runs"] = [audit_run("v714_run", V714, rid, "v714", prow[rid], got) for rid in sel]
    ident = {}
    for rid, (fd, rec_name, _, _) in V713_FAIL.items():
        if rid in sel and rec_name == "receipt.json":
            fr = json.loads(v713_got[f"{fd}/receipt.json"]["bytes"]).get("files") or {}
            ident[rid] = {f: (fr.get(f) or {}).get("sha256") == got[f"runs/{rid}/{f}"]["sha"]
                          for f in ("rep_prod.tpr", "rep_prod.mdp", "veldraw.mdp")}
            need(all(ident[rid].values()), "NIT", "input_identity", f"{rid}: V71.3 failed-receipt inputs differ")
    res["input_identity_vs_v713_failed_receipts"] = ident
    # privacy over every landed text file read
    items = [(k, v["bytes"].decode("utf-8", "replace")) for k, v in got.items() if "bytes" in v and k.endswith(
        TEXT_SUFFIXES)] + [("SHA256SUMS.txt", sums_t), ("readback.tsv", rb_t)]
    pv = privacy_scan(items)
    res["privacy"] = pv
    need(pv["ipv4_nonversion"] == 0 and pv["gpu_uuid_raw"] == 0 and pv["uuid_raw"] == 0 and pv["pci_bus_id"] == 0
         and pv["home_path"] == 0, "BLOCK", "privacy_v714", f"privacy hits {pv['hits'][:5]}")
    if pv["host_line_tokens"]:
        add("NIT", "privacy_v714", f"{pv['host_line_tokens']} raw GROMACS log line(s) 'Hardware detected on host' "
            f"keep the container hostname verbatim (value never copied; same as every V71.3/VAL-P1 raw log)")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def write_out(out, name, text):
    p = out / name
    with open(p, "x") as f:   # exclusive create: never overwrite
        f.write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("incr", "final"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", help="override the selected v714 runs")
    ap.add_argument("--baseline", help="summary.json of an earlier run of this tool (V71.3 archive must be identical)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(json.dumps({"tool": TOOL, "error": f"refusing to overwrite existing {args.out}"}))
        return 2
    args.baseline_v713 = args.baseline_v714 = None
    if args.baseline:
        base = json.loads((ROOT / args.baseline).read_text())
        args.baseline_v713, args.baseline_v714 = base["v713_archive"], base["v714_root"]
    S = {"tool": TOOL, "tool_sha256": sha_file(Path(__file__)), "mode": args.mode,
         "dispatch": "VAL-S5-AUDIT-INCR-01" if args.mode == "incr" else "VAL-S5-AUDIT-FINAL",
         "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "screens": {"T_K": T_TOL, "P_bar": P_TOL, "box_rel_L_eq": BOXREL_TOL, "iso_nm": ISO_TOL,
                     "note": "LYRA sanity screens (NIT, BLOCK) - descriptive, not protocol gates"}}
    S["frozen"] = audit_frozen()
    S["code_plan"], diff = audit_code_and_plan()
    S["v714_archive"] = audit_archive()
    S["v713_archive"], v713_got = audit_v713(args)
    S["v714_root"] = audit_v714(args, v713_got)
    S["frozen_after"] = {"frozen16_ok": sum(sha_file(ROOT / k) == v for k, v in FROZEN16.items())}
    need(S["frozen_after"]["frozen16_ok"] == 16, "BLOCK", "frozen16", "a frozen file changed during the audit")
    sev = [f["sev"] for f in FIND]
    S["findings"] = FIND
    S["verdict"] = "BLOCK" if "BLOCK" in sev else "PASS_WITH_NITS" if "NIT" in sev else "PASS"
    S["seconds"] = round(time.time() - t0, 1)
    rows = ["root\trun_id\tlabel\tns\tframes_edr\tframes_log\tframes_xtc\tT_mean\tP_mean\tbox_mean_nm\tL_eq_nm\t"
            "box_rel\tnonfinite\tdrift_kJ/mol/ns/atom\tns_day_log\twall_s\treceipt_sha16"]
    for rootname, key in (("v713", "v713_archive"), ("v714", "v714_root")):
        for r in S[key]["runs"]:
            th = r.get("thermo", {})
            rows.append("\t".join(str(x) for x in (
                rootname, r["run_id"], r["engine_label"], r["total_ns"],
                r["frames"].get("edr", {}).get("count"), r["frames"].get("log", {}).get("count"),
                r["frames"].get("xtc", {}).get("count"), th.get("T", {}).get("mean"), th.get("P", {}).get("mean"),
                th.get("box_x", {}).get("mean"), th.get("L_eq_nm"), th.get("box_mean_rel_to_L_eq"),
                th.get("nonfinite_values"), th.get("conserved_drift_kJmol_per_ns_per_atom"), r.get("ns_day_log"),
                r.get("wall_s"), r["receipt_sha256"][:16])))
    out.mkdir(parents=True)
    summ = json.dumps(S, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    own = privacy_scan([("summary.json", summ), ("runs.tsv", "\n".join(rows)), ("diff", diff),
                        ("tool", Path(__file__).read_text())])
    S["own_output_privacy"] = {k: own[k] for k in ("ipv4_nonversion", "gpu_uuid_raw", "uuid_raw", "pci_bus_id",
                                                   "home_path", "host_line_tokens")}
    if any(S["own_output_privacy"].values()):
        add("BLOCK", "own_output_privacy", f"privacy hits in LYRA outputs {own['hits'][:5]}")
        S["findings"] = FIND
        S["verdict"] = "BLOCK"
    summ = json.dumps(S, indent=1, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_out(out, "summary.json", summ + "\n")
    write_out(out, "runs.tsv", "\n".join(rows) + "\n")
    write_out(out, "harness_frozen_to_v714.diff", diff)
    write_out(out, "val_s5_final_audit.py", Path(__file__).read_text())   # the exact tool (== tool_sha256)
    names = ("summary.json", "runs.tsv", "harness_frozen_to_v714.diff", "val_s5_final_audit.py")
    write_out(out, "SHA256SUMS.txt", "".join(f"{sha_file(out / n)}  {n}\n" for n in names))
    sev = [f["sev"] for f in FIND]
    print(json.dumps({"tool": TOOL, "verdict": S["verdict"], "mode": args.mode,
                      "findings": {s: sev.count(s) for s in ("BLOCK", "NIT", "INFO")},
                      "v713_runs": len(S["v713_archive"]["runs"]), "v714_runs": len(S["v714_root"]["runs"]),
                      "seconds": S["seconds"]}))
    return 0 if S["verdict"] != "BLOCK" else 1


if __name__ == "__main__":
    sys.exit(main())
