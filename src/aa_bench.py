#!/usr/bin/env python3
"""VERA (0.3) AA-M0 stock baseline harness: local input/plan builder + VM-side worker, probe and deadman.

Local (offline, $0):
  python3 src/aa_bench.py inputs     # bundle extract -> .work/aa_inputs/{ddao,w7018}/ (pinned, deterministic)
  python3 src/aa_bench.py plan       # -> .work/aa_run/plan_m0.json (every input pinned by SHA-256)
VM (staged by src/aa_remote.py; stdlib only):
  python3 -B aa_bench.py worker  --root /workspace/aa --deadline-utc T --vcpu N
  python3 -B aa_bench.py probe   --root /workspace/aa
  python3 -B aa_bench.py deadman --root /workspace/aa --grace-min 12 --horizon-utc T

Rules this harness enforces (charter + VERA live-launch lessons):
  * stock = the lab's pinned sm_89 v2026.4 prebuilt (same binary as VAL-S6 M6R), identity-checked before any MD;
  * every grompp runs with -maxwarn 0 and fails closed; every TPR is dumped and checked against the plan;
  * -bonded gpu only on systems that have GPU bonded work (W7018 is SETTLE water: -bonded cpu, VAL-S6 M6 lesson);
  * a 500-step smoke of every (system, ensemble, arm) runs before any timed leg;
  * every MD leg checks the stock deadline (the $0.35 sub-cap converted to wall time at launch) before it starts;
  * outputs go to outbox/ with a SHA-256 manifest; nothing large is kept locally.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

TOOL = "vera_aa_bench"
SCHEMA = "vera.aa.bench/1"
ROOT = Path(__file__).resolve().parents[1]
LOCAL_INPUTS = ROOT / ".work" / "aa_inputs"
LOCAL_RUN = ROOT / ".work" / "aa_run"
PLAN_PATH = LOCAL_RUN / "plan_m0.json"
R_LAB = Path(os.environ.get("AA_ARCHIVE_LAB", str(ROOT / "archive")))
BUNDLE = R_LAB / "inputs_aa_swarmcg_surf74_q0_20261220"
BUNDLE_SUMS_SHA = "e72c98dc9d577d3a2e10b9a1adf460757380b53cdb68c1394b7b49b66d4538cf"  # OPUS 1949 note, re-hashed
TARBALL = ("aa_inputs/SURF74__q0__pH4p8.tar.gz", "3571f869c59137cdcd3b16f0427bd216e778d344647ab6397fe610ba0691f8d6")
WORKER_NEEDLE = "aa_bench.py worker"
DEADMAN_NEEDLE = "aa_bench.py deadman"
LABEL_PREFIX = "gmx5x_aa_"

STOCK = {  # final_20261217 prebuilt sm_89 volume (VAL-S6 BUILDS["stock"], live-proven 2026-12-19)
    "label": "GROMACS v2026.4 (stock, lab-pinned sm_89 prebuilt)",
    "dir": "build/v2026.4", "so": "11",
    "gmx_sha256": "c6ddafe49423e417288b21ab6882da57c03816a6d77a60e6b1565ba56923d173",
    "lib_sha256": "889cf3ba0b9b1e7cdf99d17e2a62455221e6bf5de30560e397f494e40e9fd5f8",
    "version_line": "2026.4-dev-20261002-6c69f72-unknown",
    "archive": ["final_20261217/01_binaries_01.tar.zst",
                "bb5218f5d137af74b2396ddc96034b882255d646ac96649c5176571f3efee134", 58504053],
    "parts": ["bin", "lib"],
    "data": ["final_20261217/07_upstream_02.tar.zst",
             "faede7761b91a6c3c14c7abd225553374f53e53782aa1c24187474998962bef5", 39451459, "upstream/v2026.4/share/top"],
    "min_data_files": 400,
}
VERSION_REQUIRE = (r"(?m)^GPU support:\s+CUDA\s*$", r"(?m)^CUDA targets:\s+89-real\s*$",  # lab sysC md.log banner
                   r"(?m)^SIMD instructions:\s+AVX2_256\s*$", r"(?m)^Precision:\s+mixed\s*$",
                   r"(?m)^GPU FFT library:\s+cuFFT\s*$")
APT = ["zstd", "libfftw3-single3", "libgomp1", "python3", "ca-certificates"]
NSYS_PACKAGES = ["cuda-nsight-systems-12-8", "nsight-systems-cli"]

GPU_FLAGS = ["-ntmpi", "1", "-pin", "on", "-nb", "gpu", "-pme", "gpu", "-pmefft", "gpu", "-update", "gpu"]
CPU_REF_FLAGS = ["-ntmpi", "1", "-nb", "cpu", "-pme", "cpu", "-bonded", "cpu", "-update", "cpu"]
EM_FLAGS = ["-ntmpi", "1", "-nb", "gpu", "-pme", "cpu"]  # GPU PME needs a dynamical integrator
ARMS = {  # stock arms: env + extra mdrun flags (fastest-stock search, charter section 3)
    "g0": {"env": {}, "extra": [], "desc": "GPU-resident, GMX_CUDA_GRAPH unset"},
    "g1": {"env": {"GMX_CUDA_GRAPH": "1"}, "extra": [], "desc": "GPU-resident, GMX_CUDA_GRAPH=1"},
    "nt": {"env": "best", "extra": ["-notunepme"], "desc": "faster of g0/g1 with -notunepme (TPR Hamiltonian exactly)"},
}
ENS_MDP = {"em": "em.mdp", "npt": "npt.mdp", "nvt": "md.mdp"}
STRIP_PREFIXES = ("GMX", "OMP_", "KMP_", "GOMP_")
STRIP_KEYS = frozenset({"LD_PRELOAD", "LD_AUDIT", "CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS",
                        "CUDA_VISIBLE_DEVICES", "CUDA_MPS_PIPE_DIRECTORY", "NVIDIA_TF32_OVERRIDE"})
OUT_REL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.@+-]{0,63}(/[A-Za-z0-9][A-Za-z0-9_.@+-]{0,63}){0,5}$")
PRIVATE_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b|GPU-[0-9a-f]{8}-[0-9a-f-]{27}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                        r"[0-9a-f]{4}-[0-9a-f]{12}", re.I)

# md.log / console parsing (2026.4 footer: ns/day, hour/ns, ms/step, Matom*steps/s; lab sysC md.log 2026-12-18)
PERF_RE = re.compile(r"(?m)^Performance:\s+([\d.]+)\s+([\d.]+)(?:\s+([\d.]+))?(?:\s+([\d.]+))?\s*$")
TIME_RE = re.compile(r"(?m)^\s*Time:\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$")
NSTLIST_RE = re.compile(r"Changing nstlist from (\d+) to (\d+), rlist from ([\d.]+) to ([\d.]+)")
LIST_RE = re.compile(r"(?m)^\s*(outer|inner) list: updated every\s+(\d+) steps, buffer ([\d.]+) nm, rlist ([\d.]+) nm")
DUAL_RE = re.compile(r"(?m)^Using a (dual )?(\d+x\d+) pair-list setup[^\n]*")
PME_TUNE_RE = re.compile(r"(?m)^\s*optimal pme grid (\d+) (\d+) (\d+), coulomb cutoff ([\d.]+)")
PME_TIMED_RE = re.compile(r"(?m)^\s*step\s+(\d+): timed with pme grid[^\n]*")
# upstream printGrid: "%-11s%10s pme grid %d %d %d, coulomb cutoff %.3f" with pre "step %4d: ", desc "timed with"
PME_TIMED_GRID_RE = re.compile(r"(?m)^\s*step\s+(\d+): timed with pme grid (\d+) (\d+) (\d+), coulomb cutoff ([\d.]+)")
PME_FINAL_RE = re.compile(r"(?m)^\s+final\s+([\d.]+) nm\s+([\d.]+) nm\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+) nm\s+([\d.]+) nm")
RESET_RE = re.compile(r"(?mi)^.*resetting all time and cycle counters.*$")
GRAPH_RE = re.compile(r"(?mi)^.*cuda graph.*$")
GRAPH_ON_RE = re.compile(r"GMX_CUDA_GRAPH environment variable is detected\.\s+The experimental CUDA Graphs feature "
                         r"will be used")  # runner.cpp (upstream main), printed whenever the env reaches mdrun
FATAL_RE = re.compile(r"(?m)^(?:Fatal error:|Inconsistency in user input:|Software inconsistency error:)[^\n]*|"
                      r"an illegal memory access was encountered|Segmentation fault")
LINCS_RE = re.compile(r"(?i)LINCS\s+WARNING|SETTLE\s+warning|constraint error")
FINISHED_RE = re.compile(r"(?m)^Finished mdrun on rank 0")
WARNING_HEAD_RE = re.compile(r"(?m)^WARNING\s+\d+\s+\[")
NOTE_HEAD_RE = re.compile(r"(?m)^NOTE\s+\d+\s+\[")
EM_DONE_RE = re.compile(r"(?i)(Steepest Descents)\s+(converged to|did not converge to)[^\n]*")
GPU_LINE_RE = re.compile(r"(?m)^\s*#\d+: NVIDIA[^\n]*")
CYCLE_HEAD = "R E A L   C Y C L E   A N D   T I M E   A C C O U N T I N G"

KERNEL_RULES = [  # nsys kernel-name categories (cupot-bench classify_kernels.py + GROMACS 2026 names)
    ("pme_spread", r"pme_spline_and_spread|pme_spread"), ("pme_fft", r"fft|vkfft|cufft|transpose"),
    ("pme_solve", r"pme_solve"), ("pme_gather", r"pme_gather"),
    ("nb_buffer_ops", r"x_to_nbat|nbat_f_to_f|add_nbat|bufferOps|BufferOps"),
    ("nonbonded", r"nbnxn|nbnxm|nbat|SciSort|prune"), ("bonded", r"bonded_kernel|exec_kernel_gpu|listed"),
    ("update_constraints", r"lincs|settle|leapfrog|leapFrog|scaleCoordinates|update")]


class BenchError(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise BenchError(why)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def redact(text):
    return PRIVATE_RE.sub("<redacted>", text or "")


HOST_RE = re.compile(r"(?m)^(\s*Host:\s+)\S+|^(Hardware detected on host )\S+?(:?)$")
TEXT_SUFFIXES = (".log", ".txt", ".mdp", ".tsv", ".jsonl", ".out")


def privacy_filter(text):
    """md.log/console text for the archive: container hostname and IPv4/UUID tokens replaced."""
    text = HOST_RE.sub(lambda m: (m.group(1) + "<host>") if m.group(1) else (m.group(2) + "<host>" + m.group(3)),
                       text)
    return redact(text)


def clean_env(base, extra=None):
    env = {k: v for k, v in base.items() if not k.startswith(STRIP_PREFIXES) and k not in STRIP_KEYS}
    env.update(LC_ALL="C", GMX_MAXBACKUP="0", PYTHONDONTWRITEBYTECODE="1")
    for k, v in (extra or {}).items():
        need(k.startswith("GMX_") and not k.startswith("GMX5X"), f"stock env override {k} refused")
        env[k] = str(v)
    return env


def pid_is(pid, needle):
    """True only for a live process whose NUL-separated cmdline contains needle (pid 0 / pid files are never trusted)."""
    if not isinstance(pid, int) or pid <= 1:
        return False
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return False
    return needle in cmd


# =============================================================================================== mdp / gro / top
def mdp_lines(text):
    out = []
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if line and "=" in line:
            k, v = line.split("=", 1)
            out.append((k.strip().lower().replace("_", "-"), v.strip()))
    return out


def mdp_dict(text):
    return dict(mdp_lines(text))


OUTPUT_KEYS = frozenset({"nstxout", "nstvout", "nstfout", "nstcalcenergy", "nstenergy", "nstlog", "nstxout-compressed",
                         "compressed-x-grps", "compressed-x-precision", "nsteps"})  # nsteps: run length, not physics


def mdp_output_variant(text, changes, drop=(), extra_allowed=()):
    """Edit only output-control keys of an mdp (plus the named extra_allowed keys); fail closed on anything else."""
    allowed = set(OUTPUT_KEYS) | {k.lower().replace("_", "-") for k in extra_allowed}
    keys = {k.lower().replace("_", "-") for k in changes} | {k.lower().replace("_", "-") for k in drop}
    need(keys <= allowed, f"mdp variant touches non-output keys {sorted(keys - allowed)}")
    seen, out = set(), []
    for raw in text.splitlines():
        body = raw.split(";", 1)[0]
        key = body.split("=", 1)[0].strip().lower().replace("_", "-") if "=" in body else None
        if key in keys and key in {k.lower().replace("_", "-") for k in drop}:
            continue
        if key in {k.lower().replace("_", "-") for k in changes}:
            name = body.split("=", 1)[0].rstrip()
            val = changes[[k for k in changes if k.lower().replace("_", "-") == key][0]]
            out.append(f"{name} = {val}")
            seen.add(key)
            continue
        out.append(raw)
    for k, v in changes.items():
        if k.lower().replace("_", "-") not in seen:
            out.append(f"{k} = {v}")
    return "\n".join(out) + "\n"


def physics_equal(a_text, b_text, ignore=()):
    """True iff two mdps agree on every key except output-control keys (+ ignore); order/whitespace-insensitive."""
    out_keys = set(OUTPUT_KEYS) | {k.lower().replace("_", "-") for k in ignore}
    a = {k: v for k, v in mdp_dict(a_text).items() if k not in out_keys}
    b = {k: v for k, v in mdp_dict(b_text).items() if k not in out_keys}
    return a == b, sorted(set(a.items()) ^ set(b.items()))


def gro_without_first(text, n_drop):
    """Drop the first n_drop atoms of a .gro and renumber residues/atoms from 1 (fixed-format columns)."""
    lines = text.splitlines()
    natoms = int(lines[1].split()[0])
    atoms, box = lines[2:2 + natoms], lines[2 + natoms]
    need(len(atoms) == natoms, "truncated gro")
    keep = atoms[n_drop:]
    out, res_map = [], {}
    for i, a in enumerate(keep):
        old_res = int(a[0:5])
        new_res = res_map.setdefault(old_res, len(res_map) + 1)
        out.append(f"{new_res % 100000:5d}{a[5:10]}{a[10:15]}{(i + 1) % 100000:5d}{a[20:]}")
    title = "W7018: SURF74__q0__pH4p8 TIP3P waters, solute (35 atoms) removed by aa_bench.py inputs"
    return "\n".join([title, f"{len(keep):5d}", *out, box]) + "\n", len(res_map)


W7018_TOP = """[ defaults ]
1        2         yes       0.5     0.833333

#include "atomtypes.itp"
#include "tip3p-AA.itp"

[ system ]
W7018 (SURF74__q0__pH4p8 bundle waters, solute removed)

[ molecules ]
SOL              7018
"""


def w7018_mdp(text):
    """Bundle npt/md mdp -> water-only: no solute index group exists, so the compressed-x output is switched off."""
    return mdp_output_variant(text, {"nstxout-compressed": "0"}, drop=("compressed-x-grps", "compressed-x-precision"))


# =============================================================================================== local: inputs, plan
def bundle_sums():
    """The bundle manifest: the staged local copy when present (pinned digest), else the R: original (read-only)."""
    local = LOCAL_INPUTS / "BUNDLE_SHA256SUMS.txt"
    text = local.read_bytes() if local.is_file() else (BUNDLE / "SHA256SUMS.txt").read_bytes()
    need(sha256_bytes(text) == BUNDLE_SUMS_SHA, "bundle SHA256SUMS.txt is not the pinned manifest")
    out = {}
    for line in text.decode().splitlines():
        if line.strip():
            h, rel = line.split(None, 1)
            out[rel.strip().lstrip("*")] = h
    return out


def cmd_inputs(a):
    """Deterministic local staging: verify the bundle tarball, extract it safely, build W7018 (no network, no MD)."""
    import tarfile
    sums = bundle_sums()
    tar_rel = TARBALL[0]
    tar_local = LOCAL_INPUTS / Path(tar_rel).name
    if not tar_local.exists():
        LOCAL_INPUTS.mkdir(parents=True, exist_ok=True)
        part = tar_local.with_name(tar_local.name + ".part")
        shutil.copyfile(BUNDLE / tar_rel, part)
        os.replace(part, tar_local)
    need(sums[tar_rel] == TARBALL[1] and sha256_file(tar_local) == TARBALL[1],
         "AA tarball digest differs from the pinned bundle manifest")
    ddao = LOCAL_INPUTS / "ddao"
    ddao.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_local) as t:
        members = t.getmembers()
        for m in members:
            need(m.isfile() and "/" not in m.name and not m.name.startswith("."), f"unsafe member {m.name}")
        t.extractall(ddao, filter="data")
    for name in ("SURF74__q0__pH4p8-AA.top", "SURF74__q0__pH4p8-AA.itp", "atomtypes.itp", "npt.mdp", "md.mdp"):
        need(sha256_file(ddao / name) == sums[f"aa_inputs/{name}"], f"{name} differs from the bundle copy")
    w = LOCAL_INPUTS / "w7018"
    w.mkdir(parents=True, exist_ok=True)
    gro, nres = gro_without_first((ddao / "pre_em.gro").read_text(), 35)
    need(nres == 7018, f"W7018 has {nres} residues")
    (w / "w7018.gro").write_text(gro)
    (w / "w7018.top").write_text(W7018_TOP)
    for name in ("atomtypes.itp", "tip3p-AA.itp", "em.mdp"):
        shutil.copyfile(ddao / name, w / name)
    for name in ("npt.mdp", "md.mdp"):
        new = w7018_mdp((ddao / name).read_text())
        same, diff = physics_equal((ddao / name).read_text(), new)
        need(same, f"W7018 {name} changed physics: {diff}")
        (w / name).write_text(new)
    manifest = {f"{d.name}/{p.name}": sha256_file(p) for d in (ddao, w) for p in sorted(d.iterdir()) if p.is_file()}
    write_json(LOCAL_INPUTS / "inputs_manifest.json", {"schema": SCHEMA, "utc": utc_now(), "files": manifest})
    print(json.dumps({"ddao_files": sum(k.startswith("ddao/") for k in manifest),
                      "w7018_files": sum(k.startswith("w7018/") for k in manifest)}))
    return 0


SYSTEMS = {
    "ddao": {"dir": "ddao", "gro": "pre_em.gro", "top": "SURF74__q0__pH4p8-AA.top", "ndx": "grompp.ndx",
             "natoms": 21089, "nsolute": 35, "nwaters": 7018, "bonded_gpu": True, "xtc_natoms": 35,
             "desc": "AA DDAO SURF74__q0__pH4p8 (35 GAFF2 + 7,018 TIP3P), bundle inputs verbatim"},
    "w7018": {"dir": "w7018", "gro": "w7018.gro", "top": "w7018.top", "ndx": None,
              "natoms": 21054, "nsolute": 0, "nwaters": 7018, "bonded_gpu": False, "xtc_natoms": 0,
              "desc": "M1 water-only box: DDAO's 7,018 waters, same physics lines; -bonded cpu (no bonded terms)"},
}
TPR_EXPECT = {  # gmx dump -s inputrec fields (pr_inputrec names, checked on the bundle's md.log) for every TPR
    "common": {"coulombtype": "PME", "rcoulomb": 1.2, "vdw-type": "Cut-off", "vdw-modifier": "Force-switch",
               "rvdw-switch": 1.0, "rvdw": 1.2, "fourier-nx": 52, "fourier-ny": 52, "fourier-nz": 52, "pme-order": 4,
               "ewald-rtol": 1e-05, "epsilon-r": 1.0, "DispCorr": "No", "cutoff-scheme": "Verlet"},
    "npt": {"integrator": "md", "dt": 0.002, "tcoupl": "V-rescale", "pcoupl": "C-rescale", "pcoupltype": "Isotropic",
            "tau-p": 5.0, "compressibility[0][0]": 4.5e-05, "ref-p[0][0]": 1.0, "ref-t": 300.0, "tau-t": 1.0,
            "constraint-algorithm": "Lincs", "comm-mode": "Linear"},
    "nvt": {"integrator": "md", "dt": 0.002, "tcoupl": "V-rescale", "pcoupl": "No", "ref-t": 300.0, "tau-t": 1.0,
            "constraint-algorithm": "Lincs", "comm-mode": "Linear"},
    "nve": {"integrator": "md", "dt": 0.002, "tcoupl": "No", "pcoupl": "No", "constraint-algorithm": "Lincs",
            "comm-mode": "Linear", "continuation": "true"},
    "em": {"integrator": "steep"},
}
RESOLVED_KEYS = ("nstlist", "rlist", "nsttcouple", "nstpcouple", "nstcalcenergy", "nstenergy", "nstcomm", "ld-seed",
                 "verlet-buffer-tolerance", "nstxout-compressed", "continuation", "nrdf", "nstglobalcomm")


def cmd_plan(a):
    man = read_json(LOCAL_INPUTS / "inputs_manifest.json")["files"]
    files = {}
    for key, sys_ in SYSTEMS.items():
        d = LOCAL_INPUTS / sys_["dir"]
        names = [sys_["gro"], sys_["top"], "atomtypes.itp", "em.mdp", "npt.mdp", "md.mdp"]
        names += ["SURF74__q0__pH4p8-AA.itp", "tip3p-AA.itp", "sodium-AA.itp", "chloride-AA.itp"] if key == "ddao" \
            else ["tip3p-AA.itp"]
        if sys_["ndx"]:
            names.append(sys_["ndx"])
        for n in names:
            rel = f"{sys_['dir']}/{n}"
            need(rel in man and sha256_file(d / n) == man[rel], f"{rel} is not the staged, pinned input")
            files[f"in/{rel}"] = man[rel]
    plan = {
        "schema": SCHEMA, "tool": TOOL, "dispatch": "AA-M0", "created_utc": utc_now(),
        "tool_sha256": sha256_file(Path(__file__)), "stock": STOCK, "version_require": list(VERSION_REQUIRE),
        "apt": APT, "nsys_packages": NSYS_PACKAGES, "inputs": files, "systems": SYSTEMS, "tpr_expect": TPR_EXPECT,
        "flags": {"gpu": GPU_FLAGS, "cpu_ref": CPU_REF_FLAGS, "em": EM_FLAGS}, "arms": ARMS,
        "ntomp_candidates": [6, 8, 12, 16],  # filtered to <= vCPU on the VM; 6 = physical cores of a 6C/12T host
        # probe legs: reset_s (see below) at the probe system's equilibration rate, then count_s of counted wall
        "probe": {"system": "ddao", "ens": "npt", "arm": "g0", "count_s": 10.0, "tie_frac": 0.02},
        "smoke_nsteps": 500,
        "equil_nsteps": 50000,
        # formal legs: the counted window (after -resetstep) is >= 30 s wall so the M0 stock legs already meet the
        # charter M4 bar (>= 3 repeats, >= 30 s wall/leg) and are reused for every same-host paired comparison
        "formal": [{"system": "ddao", "ens": "npt", "reps": 3}, {"system": "ddao", "ens": "nvt", "reps": 3},
                   {"system": "w7018", "ens": "nvt", "reps": 2}],
        "formal_arms": ["g0", "g1"], "conditional_arms": ["nt"], "conditional_reps": 2,
        # every -resetstep is reset_s of wall at the measured rate, never a fixed count: 2026 PME tuning (GPU PME, no
        # PME ranks) starts only after c_startupTimeDelay = 5 s wall AND 5 nstlist intervals, then times each setup
        # for 2 intervals in 2 stages, and a counter reset while tuning is active is fatal (resethandler.cpp). Live
        # 2026-12-20: the fixed 30000-step probe reset hit active tuning on an RTX 4080S (5.1k steps/s).
        # count_target_s 40: one nsteps for all formal legs is sized at the DDAO probe rate; W7018 runs ~1.2x faster,
        # so its counted window is still >= 30 s wall (charter M4).
        "count_target_s": 40.0, "reset_s": 20.0, "min_nsteps": 150000, "max_nsteps": 2000000,
        "nsteps_round": 1000, "startup_s": 7.0,
        # nsys: capture only the post-reset window (2026 resethandler.cpp -> resetGpuProfiler -> cudaProfilerStart when
        # NSYS_PROFILING_SESSION_ID is set; gpu_utils.cu): the formal reset (past PME tuning), then window_steps
        "nsys": {"enabled": True, "window_steps": 10000,
                 "targets": [["ddao", "npt"], ["ddao", "nvt"], ["w7018", "nvt"]], "window": [0.0, 1.0]},
        # G0 references (LYRA 0016): output-only variant of the exact NVT TPR (ld-seed pinned to the base TPR's),
        # -nsteps 1 so frame 1 gives x(dt), v(dt/2) after SETTLE/LINCS (G0-U); GPU-a/GPU-b repeat + CPU-a/CPU-b ntomp
        "step0": {"enabled": True, "systems": ["ddao", "w7018"], "mdrun_nsteps": 1,
                  "changes": {"nsteps": "1", "nstxout": "1", "nstvout": "1", "nstfout": "1", "nstcalcenergy": "1",
                              "nstenergy": "1", "nstlog": "1"}},
        # G1 envelope (LYRA 0016 section 3): md.mdp with tcoupl = no only (comm-mode stays Linear), 100 ps from the
        # same equilibrated start as the NVT TPR, energies every 100 steps
        "nve": {"enabled": True, "systems": ["ddao", "w7018"], "nsteps": 50000,
                "changes": {"tcoupl": "no", "nsteps": "50000", "nstcalcenergy": "100", "nstenergy": "100",
                            # LYRA 0027: full-system frames every 1 ps (100 frames) for the G2 O-O RDF reference
                            "nstxout-compressed": "500", "compressed-x-grps": "System",
                            "compressed-x-precision": "1000"},
                # LYRA 0034: a physics reference keeps the TPR rc/grid (stock PME tuning would change the Hamiltonian)
                "mdrun_flags": ["-notunepme"]},
        "reserve_s": 240.0,
    }
    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    write_json(PLAN_PATH, plan)
    print(json.dumps({"plan": str(PLAN_PATH.relative_to(ROOT)), "sha256": sha256_file(PLAN_PATH),
                      "inputs": len(files), "est": estimate(plan)}))
    return 0


def steps_for(seconds, rate_steps_s, q):
    """Steps covering `seconds` of wall at rate_steps_s, rounded up to a multiple of q."""
    return int(math.ceil(float(seconds) * float(rate_steps_s) / q) * q)


def reset_steps(plan, rate_steps_s):
    """-resetstep of a stock leg: reset_s of wall at the measured rate (past the 5 s tuning delay + the tuning scan)."""
    return steps_for(plan["reset_s"], rate_steps_s, int(plan["nsteps_round"]))


def probe_steps(plan, rate_steps_s):
    """(nsteps, resetstep) of a layout probe leg, at the probe system's equilibration rate."""
    reset = reset_steps(plan, rate_steps_s)
    return reset + steps_for(plan["probe"]["count_s"], rate_steps_s, int(plan["nsteps_round"])), reset


def formal_steps(plan, rate_steps_s):
    """(nsteps, resetstep) of a formal leg: reset_s of wall at the measured rate (covers stock PME tuning), then a
    counted window of count_target_s wall (rounded up to nsteps_round, clamped)."""
    q = int(plan["nsteps_round"])
    reset = reset_steps(plan, rate_steps_s)
    counted = steps_for(plan["count_target_s"], rate_steps_s, q)
    n = int(min(plan["max_nsteps"], max(plan["min_nsteps"], reset + counted)))
    need(n - reset >= q, f"formal sizing: reset {reset} leaves no counted window in nsteps {n}")
    return n, reset


def estimate(plan, rate_steps_s=8700.0):
    """Planning estimate of stock wall time (s) at ~115 us/step (OPUS 1949 section 6 anchor for an RTX 4090)."""
    n, _ = formal_steps(plan, rate_steps_s)
    leg = n / rate_steps_s + plan["startup_s"]
    n_formal = sum(f["reps"] for f in plan["formal"]) * len(plan["formal_arms"])
    n_cond = sum(min(f["reps"], plan["conditional_reps"]) for f in plan["formal"]) * len(plan["conditional_arms"])
    probe = len(plan["ntomp_candidates"]) * (probe_steps(plan, rate_steps_s)[0] / rate_steps_s + plan["startup_s"])
    smoke = len(plan["formal"]) * len(plan["formal_arms"]) * (plan["startup_s"] + 1.0)
    prep = len(plan["systems"]) * (plan["equil_nsteps"] / rate_steps_s + plan["startup_s"] + 60.0 + 25.0)
    nsys_steps = reset_steps(plan, rate_steps_s) + int(plan["nsys"]["window_steps"])
    nsys = len(plan["nsys"]["targets"]) * (1.3 * nsys_steps / rate_steps_s + 45.0) + 120.0
    step0 = len(plan["step0"]["systems"]) * (4 * 15.0 + 20.0)
    nve = len(plan["nve"]["systems"]) * (plan["nve"]["nsteps"] / rate_steps_s + plan["startup_s"] + 25.0)
    base = n_formal * leg + probe + smoke + prep + nsys + step0 + nve
    return {"formal_nsteps": n, "formal_leg_s": round(leg, 1), "formal_legs": n_formal, "conditional_legs": n_cond,
            "worker_s_without_nt": round(base), "worker_s_with_nt": round(base + n_cond * leg)}


# =============================================================================================== log parsing
def parse_mdlog(text):
    perf = PERF_RE.findall(text)
    tm = TIME_RE.findall(text)
    timed = [int(s) for s in PME_TIMED_RE.findall(text)]
    out = {
        "ns_day": float(perf[-1][0]) if perf else None, "hour_ns": float(perf[-1][1]) if perf else None,
        "ms_step": float(perf[-1][2]) if perf and perf[-1][2] else None,
        "core_s": float(tm[-1][0]) if tm else None, "wall_s": float(tm[-1][1]) if tm else None,
        "nstlist_change": [list(m) for m in NSTLIST_RE.findall(text)][-1:] or None,
        "lists": [{"which": w, "every": int(e), "buffer": float(b), "rlist": float(r)} for w, e, b, r in
                  LIST_RE.findall(text)],
        "pairlist_setup": DUAL_RE.search(text)[0] if DUAL_RE.search(text) else None,
        "pme_tune_optimal": [list(m) for m in PME_TUNE_RE.findall(text)] or None,
        "pme_tune_final": [list(m) for m in PME_FINAL_RE.findall(text)] or None,
        "pme_tune_timed": len(timed), "pme_tune_last_step": max(timed) if timed else None,
        "pme_tune_timed_setups": [[int(st), int(x), int(y), int(z), float(c)]
                                  for st, x, y, z, c in PME_TIMED_GRID_RE.findall(text)] or None,
        "reset_lines": RESET_RE.findall(text)[-2:],
        "graph_lines": [x.strip()[:200] for x in GRAPH_RE.findall(text)][:6],
        "graph_env_seen": bool(GRAPH_ON_RE.search(text)),
        "gpu_lines": [redact(x.strip())[:160] for x in GPU_LINE_RE.findall(text)][:2],
        "fatal": [redact(x)[:200] for x in FATAL_RE.findall(text)][:4],
        "constraint_warnings": len(LINCS_RE.findall(text)),
        "finished": bool(FINISHED_RE.search(text)),
        "em": EM_DONE_RE.search(text)[0] if EM_DONE_RE.search(text) else None,
    }
    i = text.find(CYCLE_HEAD)
    out["cycle_table"] = text[i:i + 6000] if i >= 0 else None
    return out


def pme_tuning_changed(parsed, rc=1.2, grid=(52, 52, 52)):
    """True iff any step of the leg ran at a grid/cutoff other than the TPR's: a timed trial, the optimal or the final
    setup (LYRA 0119, spec 9.2: a trial that returns to 52^3/1.200 still ran off the TPR Hamiltonian). Then the leg is
    no physics reference and the -notunepme arm runs."""
    for _step, nx, ny, nz, cut in parsed.get("pme_tune_timed_setups") or []:
        if (int(nx), int(ny), int(nz)) != tuple(grid) or abs(float(cut) - rc) > 5e-4:
            return True
    for nx, ny, nz, cut in parsed.get("pme_tune_optimal") or []:
        if (int(nx), int(ny), int(nz)) != tuple(grid) or abs(float(cut) - rc) > 5e-4:
            return True
    for row in parsed.get("pme_tune_final") or []:
        cut, nx, ny, nz = float(row[0]), int(row[2]), int(row[3]), int(row[4])
        if (nx, ny, nz) != tuple(grid) or abs(cut - rc) > 5e-4:
            return True
    return False


def grompp_messages(text):
    """WARNING / NOTE blocks of a grompp console, each joined onto one line (GROMACS wraps at 78 columns)."""
    blocks, cur = [], None
    for line in text.splitlines():
        if WARNING_HEAD_RE.match(line) or NOTE_HEAD_RE.match(line):
            if cur:
                blocks.append(cur)
            cur = {"kind": "WARNING" if line.startswith("WARNING") else "NOTE", "text": line.strip()}
        elif cur is not None:
            if line.strip():
                cur["text"] += " " + line.strip()
            else:
                blocks.append(cur)
                cur = None
    if cur:
        blocks.append(cur)
    return blocks


DUMP_FIELD_RE = re.compile(r"(?m)^\s{0,6}([A-Za-z][\w\-]*)\s*=\s*(\S+)\s*$")
DUMP_GRPOPT_RE = re.compile(r"(?m)^\s{0,6}(nrdf|ref-t|tau-t):\s+(\S+)\s*$")  # one tc group -> one value
# Lines of a merged stdout+stderr `gmx dump -s` capture that differ between two dumps of one build without any TPR
# difference (live M0 2026-12-20: Working dir, the command line, "Reading file ..., VERSION", the dump's own path
# title, and the random closing quote); blank lines go too. Everything else is compared line by line, so a quote
# that lands inside the body splits a line and fails closed.
DUMP_NOISE_RE = re.compile(r"^(?:\s*|\s*Working dir:.*|\s+gmx\S* dump(?: .*)?|Reading file .*, VERSION .*"
                           r"|GROMACS reminds you: .*|\S[^=]*\.tpr:\s*)$")
DUMP_TENSOR_RE = re.compile(r"(?m)^\s+(compressibility|ref-p)\[\s*(\d)\]=\{\s*([-+\d.eE]+),\s*([-+\d.eE]+),\s*"
                            r"([-+\d.eE]+)\}")


def parse_tpr_dump(text):
    """inputrec fields of a gmx dump -s listing: 'key = value', grpopts 'key: value', 3x3 tensors as key[i][j]."""
    out = {}
    for k, v in DUMP_FIELD_RE.findall(text):
        out.setdefault(k, v)
    for k, v in DUMP_GRPOPT_RE.findall(text):
        out.setdefault(k, v)
    for name, row, a, b, c in DUMP_TENSOR_RE.findall(text):
        for j, v in enumerate((a, b, c)):
            out.setdefault(f"{name}[{row}][{j}]", v)
    m = re.search(r"(?m)^\s*natoms\s*=\s*(\d+)", text)
    out["natoms"] = int(m[1]) if m else None
    return out


def dump_body(path):
    """The lines of a gmx dump -s capture that describe the TPR (DUMP_NOISE_RE lines dropped)."""
    return [ln for ln in Path(path).read_text(errors="replace").splitlines() if not DUMP_NOISE_RE.match(ln)]


def dump_diff(a_path, b_path, max_lines=60):
    """Line-aligned diff of two gmx dump -s captures (dump_body). Returns the differing inputrec keys (key = value
    lines) and up to max_lines raw differing lines; aligned=False if lengths differ."""
    a = dump_body(a_path)
    b = dump_body(b_path)
    out = {"aligned": len(a) == len(b), "keys": [], "lines": []}
    if not out["aligned"]:
        out["lines"].append(f"line counts differ: {len(a)} vs {len(b)}")
        return out
    for x, y in zip(a, b):
        if x != y:
            m = DUMP_FIELD_RE.match(x) or DUMP_GRPOPT_RE.match(x)
            out["keys"].append(m.group(1) if m else "<non-field line>")
            if len(out["lines"]) < max_lines:
                out["lines"] += [f"- {x}", f"+ {y}"]
    return out


def tpr_problems(fields, expect):
    bad = []
    for k, want in expect.items():
        got = fields.get(k)
        if want is None:
            if got is None:
                bad.append(f"{k} missing")
            continue
        if got is None:
            bad.append(f"{k} missing")
        elif isinstance(want, (int, float)) and not isinstance(want, bool):
            try:
                ok = math.isclose(float(got), float(want), rel_tol=1e-6, abs_tol=1e-12)
            except ValueError:
                ok = False
            if not ok:
                bad.append(f"{k}={got} != {want}")
        elif str(got).lower() != str(want).lower():
            bad.append(f"{k}={got} != {want}")
    return bad


def classify_kernel(name):
    for cat, pat in KERNEL_RULES:
        if re.search(pat, name, re.I):
            return cat
    return "other"


def gpu_trace_summary(rows, window=(0.25, 0.95)):
    """rows: [(start_ns, end_ns, name)] kernels. Busy union + per-category GPU time inside the steady window."""
    rows = sorted(rows)
    if not rows:
        return {"kernels": 0}
    t0, t1 = rows[0][0], max(r[1] for r in rows)
    w0, w1 = t0 + (t1 - t0) * window[0], t0 + (t1 - t0) * window[1]
    busy, cur_s, cur_e, cats, n = 0, None, None, {}, 0
    for s, e, name in rows:
        s, e = max(s, w0), min(e, w1)
        if e <= s:
            continue
        n += 1
        cat = classify_kernel(name)
        cats[cat] = cats.get(cat, 0) + (e - s)
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    span = w1 - w0
    return {"kernels": n, "window_ns": span, "busy_frac": round(busy / span, 4) if span > 0 else None,
            "idle_frac": round(1 - busy / span, 4) if span > 0 else None,
            "cat_ns": {k: int(v) for k, v in sorted(cats.items())}}


# =============================================================================================== VM worker
def effective_cpus():
    """CPUs this container may really use: the affinity mask bounded by a cgroup v2/v1 CPU quota."""
    n = float(len(os.sched_getaffinity(0)))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, float(quota) / float(period))
    except (OSError, ValueError):
        try:
            q = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            p = float(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if q > 0 and p > 0:
                n = min(n, q / p)
        except (OSError, ValueError):
            pass
    return max(1.0, n)


# =============================================================================================== GPU telemetry
# Boot D 2026-12-20: the host lowered g2's power cap from 285 to 220 W between boots (default 285, max 320), halving
# the m1c bench. NEON's M4 ruling: the paired stock arm counts only with a 1 Hz telemetry/gpu.csv proving the same
# power cap and clocks for both arms. Every worker whose plan carries "telemetry" samples the board for its whole run.
NVSMI = "nvidia-smi"
TELEMETRY_FIELDS = ("timestamp", "power.draw", "power.limit", "enforced.power.limit", "clocks.sm", "clocks.gr",
                    "clocks.mem", "temperature.gpu", "clocks_throttle_reasons.active", "utilization.gpu", "pstate")
TELEMETRY_CORE_FIELDS = ("timestamp", "power.draw", "power.limit", "clocks.sm", "clocks.mem", "temperature.gpu",
                         "clocks_throttle_reasons.active", "utilization.gpu")  # verified on g2's driver 2026-12-20
TELEMETRY_REL = "telemetry/gpu.csv"
TELEMETRY_ERR_REL = "telemetry/gpu_stderr.txt"
TELEMETRY_GZIP_BYTES = 1 << 20
BUSY_UTIL_PCT = 50.0
POWER_TOL_W = 0.5
THROTTLE_BITS = ((0x1, "gpu_idle"), (0x2, "applications_clocks_setting"), (0x4, "sw_power_cap"),
                 (0x8, "hw_slowdown"), (0x10, "sync_boost"), (0x20, "sw_thermal_slowdown"),
                 (0x40, "hw_thermal_slowdown"), (0x80, "hw_power_brake_slowdown"), (0x100, "display_clock_setting"))
GPU_POWER_FIELDS = (("power.limit", "limit_w"), ("enforced.power.limit", "enforced_w"),
                    ("power.default_limit", "default_w"), ("power.min_limit", "min_w"), ("power.max_limit", "max_w"),
                    ("clocks.max.sm", "max_sm_mhz"), ("clocks.max.mem", "max_mem_mhz"), ("pstate", "pstate"))


def nvsmi_env():
    """nvidia-smi stamps rows in local time: TZ=UTC lines them up with the worker's UTC leg windows."""
    env = dict(os.environ)
    env.update(TZ="UTC", LC_ALL="C")
    return env


def num_or_none(v):
    try:
        x = float(str(v).strip())
    except (TypeError, ValueError):
        return None  # "[N/A]", "[Not Supported]", ""
    return x if math.isfinite(x) else None


def nvsmi_epoch(s):
    try:
        return datetime.strptime(str(s).strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def fmt_epoch_ms(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def gpu_power_state():
    """The board's power cap beside its default/min/max and max clocks (one query): a host can lower the cap."""
    q = ",".join(f for f, _ in GPU_POWER_FIELDS)
    try:
        p = subprocess.run([NVSMI, f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                           capture_output=True, text=True, timeout=60, env=nvsmi_env(), stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"error": f"unavailable: {type(e).__name__}"}
    lines = p.stdout.strip().splitlines()
    vals = [x.strip() for x in lines[0].split(",")] if lines else []
    if p.returncode != 0 or len(vals) != len(GPU_POWER_FIELDS):
        return {"error": redact(f"rc={p.returncode}: {(p.stderr or p.stdout).strip()[:160]}")}
    return {k: (v if k == "pstate" else num_or_none(v)) for (_, k), v in zip(GPU_POWER_FIELDS, vals)}


def die_with_parent():
    """preexec: the sampler gets SIGTERM when the worker dies (PR_SET_PDEATHSIG); best effort."""
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)
    except Exception:  # noqa: BLE001
        pass


class GpuSampler:
    """nvidia-smi in loop mode (one process keeps its NVML handle: ~1 ms a sample, flushed per row) into a CSV under
    our own header line. The field set is probed first; an older driver falls back to the core set."""

    def __init__(self, path, period_ms=1000):
        self.path = Path(path)
        self.err_path = self.path.with_name(self.path.stem + "_stderr.txt")
        self.period_ms = int(period_ms)
        self.fields, self.proc, self.error, self.fallback_from, self.rc = (), None, None, None, None
        self.started_utc = self.stopped_utc = self.t0 = self.t1 = None
        self.died_early = False
        self._files = []

    def _probe(self, fields):
        try:
            p = subprocess.run([NVSMI, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-i", "0"],
                               capture_output=True, text=True, timeout=60, env=nvsmi_env(), stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"probe: {type(e).__name__}"
        first = p.stdout.strip().splitlines()[:1]
        if p.returncode != 0 or not first or len(first[0].split(",")) != len(fields):
            return redact(f"probe rc={p.returncode}: {(p.stderr or p.stdout).strip()[:160]}")
        return None

    def start(self):
        errs = []
        for fields in (TELEMETRY_FIELDS, TELEMETRY_CORE_FIELDS):
            e = self._probe(fields)
            if e is None:
                self.fields = fields
                break
            errs.append(e)
        else:
            self.error = "; ".join(errs)[:300]
            return False
        if errs:
            self.fallback_from = errs[0][:200]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(",".join(self.fields) + "\n")
        out, err = open(self.path, "a"), open(self.err_path, "w")
        self._files = [out, err]
        try:
            self.proc = subprocess.Popen([NVSMI, "--query-gpu=" + ",".join(self.fields), "--format=csv,noheader,nounits",
                                          "-i", "0", "-lms", str(self.period_ms)], stdout=out, stderr=err,
                                         stdin=subprocess.DEVNULL, env=nvsmi_env(), preexec_fn=die_with_parent)
        except OSError as e:
            self.error = f"popen: {type(e).__name__}"
            self._close()
            return False
        self.t0, self.started_utc = time.time(), utc_now()
        return True

    def _close(self):
        for f in self._files:
            try:
                f.close()
            except OSError:
                pass
        self._files = []

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is not None:
            self.died_early = True
        else:
            try:
                self.proc.send_signal(signal.SIGINT)
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.rc = self.proc.returncode
        self.t1, self.stopped_utc = time.time(), utc_now()
        self._close()

    def expected_samples(self):
        if self.t0 is None or self.t1 is None:
            return 0
        return int((self.t1 - self.t0) * 1000.0 / self.period_ms)


def telemetry_summary(path, window=None):
    """Ranges of a sampler CSV (optionally only rows with window[0] <= t <= window[1], epoch s): the evidence that two
    arms ran under one power cap and clock state. Busy rows (utilization >= 50%) carry the clock/draw ranges."""
    lines = Path(path).read_text(errors="replace").splitlines()
    head = [h.strip() for h in lines[0].split(",")] if lines else []
    rows, bad = [], 0
    for ln in lines[1:]:
        vals = [v.strip() for v in ln.split(",")]
        t = nvsmi_epoch(vals[0]) if len(vals) == len(head) and head and head[0] == "timestamp" else None
        if t is None:
            bad += 1
            continue
        if window is not None and not (window[0] <= t <= window[1]):
            continue
        r = dict(zip(head, vals))
        r["_t"] = t
        rows.append(r)
    busy = [r for r in rows if (num_or_none(r.get("utilization.gpu")) or 0.0) >= BUSY_UTIL_PCT]

    def col(rs, key):
        return [v for v in (num_or_none(r.get(key)) for r in rs) if v is not None]

    def rng(rs, key):
        v = sorted(col(rs, key))
        return {"min": v[0], "median": v[len(v) // 2], "max": v[-1]} if v else None

    def reasons(rs):
        union, counts = 0, {}
        for r in rs:
            try:
                m = int(r.get("clocks_throttle_reasons.active", ""), 16)
            except ValueError:
                continue
            union |= m
            for bit, name in THROTTLE_BITS:
                if m & bit:
                    counts[name] = counts.get(name, 0) + 1
        return f"0x{union:x}", counts

    ts = [r["_t"] for r in rows]
    u_all, c_all = reasons(rows)
    u_busy, c_busy = reasons(busy)
    return {"samples": len(rows), "bad_rows": bad, "busy_samples": len(busy),
            "first_utc": fmt_epoch_ms(ts[0]) if ts else None, "last_utc": fmt_epoch_ms(ts[-1]) if ts else None,
            "max_gap_s": round(max(b - a for a, b in zip(ts, ts[1:])), 3) if len(ts) > 1 else None,
            "power_limit_w": sorted(set(col(rows, "power.limit"))),
            "enforced_power_limit_w": sorted(set(col(rows, "enforced.power.limit"))),
            "pstates": sorted({r["pstate"] for r in rows if r.get("pstate")}),
            "throttle_union": u_all, "throttle_counts": c_all,
            "all": {"power_draw_w": rng(rows, "power.draw"), "temperature_c": rng(rows, "temperature.gpu")},
            "busy": {"power_draw_w": rng(busy, "power.draw"), "clocks_sm_mhz": rng(busy, "clocks.sm"),
                     "clocks_gr_mhz": rng(busy, "clocks.gr"), "clocks_mem_mhz": rng(busy, "clocks.mem"),
                     "temperature_c": rng(busy, "temperature.gpu"), "utilization_pct": rng(busy, "utilization.gpu"),
                     "throttle_union": u_busy, "throttle_counts": c_busy}}


def telemetry_problems(rec, tel, expect_w=None):
    probs = []
    caps = rec.get("enforced_power_limit_w") or rec.get("power_limit_w") or []
    if len(caps) > 1:
        probs.append(f"GPU power cap changed during the run: {caps} W")
    if expect_w is not None and any(abs(c - float(expect_w)) > POWER_TOL_W for c in caps):
        probs.append(f"GPU power cap {caps} W during the run is not the plan's {float(expect_w):g} W")
    if tel.get("required"):
        n, want = rec.get("samples") or 0, rec.get("expected_samples") or 0
        if rec.get("error") or rec.get("died_early") or n < max(1, int(0.8 * want) - 2):
            why = rec.get("error") or ("sampler exited early" if rec.get("died_early") else "sampler gap")
            probs.append(f"GPU telemetry incomplete: {n} of ~{want} samples ({why})"[:300])
    return probs


class Worker:
    def __init__(self, root, deadline_utc, vcpu, *, gmx_override=None, nsys_override=None, plan_name="plan_m0.json"):
        self.root = Path(root)
        self.plan_name = plan_name
        self.plan = read_json(self.root / "in" / plan_name)
        self.deadline = parse_utc(deadline_utc)
        self.vcpu = min(float(vcpu), effective_cpus())
        self.state = self.root / "state"
        self.work = self.root / "work"
        self.outdir = self.root / "outbox"
        for d in (self.state, self.work, self.outdir):
            d.mkdir(parents=True, exist_ok=True)
        b = self.plan["stock"]
        self.build = (self.root / b["dir"]).resolve()  # s0 reaches it as ../gmx-2026.4 (live 2026-12-20 09:55Z)
        self.gmx = gmx_override or str(self.build / "bin" / "gmx")
        self.nsys = nsys_override
        self.status = {"state": "running", "phase": "init", "started_utc": utc_now(), "pid": os.getpid(),
                       "deadline_utc": deadline_utc, "legs": {}, "problems": []}
        self.results = {"schema": SCHEMA, "plan_sha256": sha256_file(self.root / "in" / plan_name),
                        "systems": {}, "legs": [], "nsys": [], "step0": [], "nve": [], "layout": None}
        self.ntomp = None
        self.rate = {}
        self.stop_requested = False
        self.telemetry = None
        signal.signal(signal.SIGTERM, self._on_term)

    def _on_term(self, *_):
        self.stop_requested = True

    # ------------------------------------------------------------------ GPU power state + telemetry (boot D lesson)
    def power_gate(self):
        """A plan may pin the board's enforced power cap: flag a mismatch, or refuse before any leg."""
        exp = self.plan.get("expect_power_limit_w")
        if exp is None:
            return
        gp = (self.results.get("host") or {}).get("gpu_power") or {}
        have = gp.get("enforced_w") if gp.get("enforced_w") is not None else gp.get("limit_w")
        if have is not None and abs(float(have) - float(exp)) <= POWER_TOL_W:
            return
        msg = f"GPU power cap {have} W is not the plan's {float(exp):g} W"
        self.event(event="power_cap_mismatch", have_w=have, expect_w=float(exp))
        if self.plan.get("power_limit_refuse"):
            raise BenchError(msg + ": refused before any leg (power_limit_refuse)")
        self.status["problems"].append(msg)

    def telemetry_start(self):
        tel = self.plan.get("telemetry")
        if not tel:
            return
        period = int(tel.get("period_ms", 1000))
        need(100 <= period <= 60000, f"telemetry period {period} ms is outside 100..60000")
        s = GpuSampler(self.work / "telemetry" / "gpu.csv", period)
        ok = s.start()
        self.telemetry = s
        self.event(event="telemetry_start", ok=ok, period_ms=period, fields=len(s.fields), error=s.error,
                   fallback_from=s.fallback_from)
        need(ok or not tel.get("required"), f"GPU telemetry is required by the plan but unavailable: {s.error}")

    def telemetry_finish(self):
        """Stop the sampler, summarize, outbox telemetry/gpu.csv. Never raises: telemetry never costs a run its results."""
        s, self.telemetry = self.telemetry, None
        if s is None:
            return
        tel = self.plan.get("telemetry") or {}
        rec = {"period_ms": s.period_ms, "fields": list(s.fields), "error": s.error, "fallback_from": s.fallback_from}
        try:
            s.stop()
            rec.update(started_utc=s.started_utc, stopped_utc=s.stopped_utc, sampler_rc=s.rc,
                       died_early=s.died_early, expected_samples=s.expected_samples())
            if s.proc is not None and s.path.is_file():
                rec.update(telemetry_summary(s.path))
                rec["outbox_rel"] = self.outbox(s.path, TELEMETRY_REL,
                                                compress=s.path.stat().st_size >= TELEMETRY_GZIP_BYTES)
                if s.err_path.is_file() and s.err_path.stat().st_size:
                    rec["stderr_rel"] = self.outbox(s.err_path, TELEMETRY_ERR_REL)
            probs = telemetry_problems(rec, tel, self.plan.get("expect_power_limit_w"))
        except Exception as e:  # noqa: BLE001
            rec["error"] = redact(f"{type(e).__name__}: {e}")[:200]
            probs = [f"GPU telemetry incomplete: {rec['error']}"] if tel.get("required") else []
        for p in probs:
            if p not in self.status["problems"]:
                self.status["problems"].append(p)
        self.results["telemetry"] = rec
        self.event(event="telemetry_end", samples=rec.get("samples"), caps=rec.get("enforced_power_limit_w")
                   or rec.get("power_limit_w"), problems=len(probs))

    # ------------------------------------------------------------------ bookkeeping
    def save(self, **kw):
        self.status.update(kw, utc=utc_now())
        write_json(self.state / "status.json", self.status)

    def event(self, **rec):
        rec["utc"] = utc_now()
        with open(self.state / "events.jsonl", "a") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def outbox(self, src, rel, *, compress=False):
        """Copy a file into outbox/rel (gzip if asked), then append (rel, size, sha256) to MANIFEST.tsv."""
        rel = rel + (".gz" if compress else "")
        need(OUT_REL_RE.fullmatch(rel) and ".." not in rel.split("/"), f"unsafe outbox path {rel}")
        dest = self.outdir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        data = None
        if Path(src).name.endswith(TEXT_SUFFIXES) and Path(src).stat().st_size <= (96 << 20):
            data = privacy_filter(Path(src).read_text(errors="replace")).encode()
        if compress:
            with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as g:
                if data is not None:
                    g.write(data)
                else:
                    with open(src, "rb") as f:
                        shutil.copyfileobj(f, g)
        elif data is not None:
            tmp.write_bytes(data)
        else:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
        with open(self.outdir / "MANIFEST.tsv", "a") as f:
            f.write(f"{rel}\t{dest.stat().st_size}\t{sha256_file(dest)}\n")
        return rel

    def outbox_json(self, obj, rel):
        tmp = self.state / ("_ob_" + rel.replace("/", "_"))
        write_json(tmp, obj)
        r = self.outbox(tmp, rel)
        tmp.unlink(missing_ok=True)
        return r

    def remaining_s(self):
        return self.deadline - time.time()

    def can_start(self, est_s, what):
        left = self.remaining_s() - float(self.plan["reserve_s"])
        if self.stop_requested:
            return False, "stop requested (SIGTERM)"
        if est_s > left:
            return False, f"{what}: est {est_s:.0f} s > {left:.0f} s left before the stock deadline"
        return True, ""

    def run(self, argv, cwd, log, *, env=None, timeout=3600, err=None):
        t0 = time.monotonic()
        with open(log, "wb") as f, open(err if err is not None else os.devnull, "wb") as fe:
            p = subprocess.Popen(argv, cwd=cwd, stdout=f, stderr=fe if err is not None else subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, env=env if env is not None else clean_env(os.environ),
                                 start_new_session=True)
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    rc = p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    rc = p.wait()
                rc = rc if rc else -9
        return rc, round(time.monotonic() - t0, 3)

    def gmx_dump(self, flag, src, out, cwd, timeout=300):
        """gmx -quiet dump (no startup header, no closing quote), stderr kept in <out>.stderr. In a merged capture the
        quote, written to unbuffered stderr at exit, lands inside the block-buffered stdout body and splits a value
        line (LYRA 0310: a v[...] line near the end of every live M0 dump)."""
        return self.run([self.gmx, "-quiet", "dump", flag, str(src)], cwd, out,
                        env=clean_env(os.environ) | {"CUDA_VISIBLE_DEVICES": ""}, timeout=timeout,
                        err=Path(f"{out}.stderr"))

    def cpt_start_frame(self, st, wd, box_rel):
        """continuation = yes, so stock's step-0 frame is the TPR state, which grompp -t read from this checkpoint
        with the trxframe reader trjconv uses: trjconv -f leg.cpt gives those x, v, box bits with no stock MD. The
        header clock is reset to the stock run's (init-step 0, tinit) since grompp -t does not carry it over."""
        tpr, cpt = self.root / st["tpr"], self.root / st["cpt"]
        need(tpr.is_file() and sha256_file(tpr) == st["tpr_sha256"], "the start TPR is not the pinned M0 file")
        need(cpt.is_file(), "the M0 equilibration checkpoint is gone")
        wd.mkdir(parents=True, exist_ok=True)
        out, log = wd / "start.trr", wd / "start_trjconv.txt"
        out.unlink(missing_ok=True)
        env = clean_env(os.environ) | {"CUDA_VISIBLE_DEVICES": ""}
        with open(log, "wb") as f:
            p = subprocess.run([self.gmx, "trjconv", "-f", str(cpt), "-s", str(tpr), "-o", str(out)], cwd=wd,
                               input=b"0\n", stdout=f, stderr=subprocess.STDOUT, env=env, timeout=300)
        need(p.returncode == 0 and out.is_file(), f"trjconv from the M0 checkpoint failed (rc={p.returncode})")
        raw = sha256_file(out)
        info = trr_frame0_info(out)
        need(info["frames"] == 1 and info["natoms"] == int(st["natoms"]) and info["has_x"] and info["has_v"]
             and not info["has_f"], f"the start trr is not one x+v frame of {st['natoms']} atoms")
        b = info["box"] or [0.0] * 9
        need(all(b[i] == 0.0 for i in (1, 2, 3, 5, 6, 7)) and min(b[0], b[4], b[8]) > 0.0,
             "the start box is not rectangular")
        trr_set_frame0_clock(out, st["frame_step"], st["frame_time"])
        after = trr_frame0_info(out)
        need(after["step"] == int(st["frame_step"]) and after["box"] == info["box"], "trr clock rewrite failed")
        self.outbox(out, f"{box_rel}/start.trr", compress=True)
        self.outbox(log, f"{box_rel}/trjconv.txt")
        return {"start_kind": "cpt", "start_system": st["system"], "start_cpt_sha256": sha256_file(cpt),
                "start_cpt_bytes": cpt.stat().st_size, "start_tpr_sha256": st["tpr_sha256"],
                "start_trjconv_trr_sha256": raw, "start_trr_sha256": sha256_file(out),
                "start_trr_bytes": out.stat().st_size,
                "start_frame": {"natoms": info["natoms"], "box": info["box"], "cpt_step": info["step"],
                                "cpt_time": info["time"], "step": after["step"], "time": after["time"]}}

    # ------------------------------------------------------------------ phase 0: identity of the stock build
    def verify_stock(self):
        b = self.plan["stock"]
        exe, lib = self.build / "bin" / "gmx", self.build / "lib" / f"libgromacs.so.{b['so']}.0.0"
        rec = {"gmx_sha256": sha256_file(exe) if exe.exists() else None,
               "lib_sha256": sha256_file(lib) if lib.exists() else None}
        need(rec["gmx_sha256"] == b["gmx_sha256"] and rec["lib_sha256"] == b["lib_sha256"], "stock build identity")
        ldd = subprocess.run(["ldd", str(exe)], capture_output=True, text=True, timeout=60).stdout
        res = re.findall(r"libgromacs\.so\S*\s+=>\s+(\S+)", ldd)
        need(ldd.count("not found") == 0 and res and os.path.realpath(res[0]) == os.path.realpath(lib),
             "libgromacs resolution")
        ver = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=120,
                             env=clean_env(os.environ, None) | {"CUDA_VISIBLE_DEVICES": ""})
        text = ver.stdout + ver.stderr
        vline = re.search(r"(?m)^GROMACS version:\s*(\S+)", text)
        need(vline and vline[1] == b["version_line"], f"version line {vline[1] if vline else None}")
        bad = [r for r in self.plan["version_require"] if not re.search(r, text)]
        need(not bad, f"version requirements {bad}")
        top = self.build / "share" / "gromacs" / "top"
        nfiles = sum(1 for p in top.rglob("*") if p.is_file()) if top.is_dir() else 0
        need(nfiles >= b["min_data_files"] and (top / "residuetypes.dat").is_file(), "stock share/gromacs/top")
        rec.update(version_line=vline[1], data_files=nfiles, ok=True)
        keep = "\n".join(x for x in text.splitlines()
                         if not re.match(r"^\s*(Executable|Data prefix|Working dir|Command line)", x))
        (self.state / "version.txt").write_text(redact(keep) + "\n")
        self.outbox(self.state / "version.txt", "stock/version.txt")
        return rec

    def host_record(self):
        rec = {}
        try:
            q = subprocess.run([NVSMI, "--query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit,"
                                "pcie.link.gen.max,pcie.link.width.max", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=60)
            rec["gpu"] = redact(q.stdout.strip())[:300]
        except (OSError, subprocess.TimeoutExpired) as e:
            rec["gpu"] = f"unavailable: {type(e).__name__}"
        rec["gpu_power"] = gpu_power_state()
        try:
            rec["cpu_model"] = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                                     if ln.startswith("model name")), None)
        except OSError:
            rec["cpu_model"] = None
        rec["affinity_cpus"] = len(os.sched_getaffinity(0))
        try:
            rec["cgroup_cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
        except OSError:
            rec["cgroup_cpu_max"] = None
        rec["vcpu_effective"] = self.vcpu
        return rec

    # ------------------------------------------------------------------ phase 1: TPRs
    def grompp(self, sysk, ens, mdp_text, out_dir, *, start_gro, cpt=None, tag=None):
        s = self.plan["systems"][sysk]
        out_dir.mkdir(parents=True, exist_ok=True)
        name = tag or ens
        mdp = out_dir / f"{name}.mdp"
        mdp.write_text(mdp_text)
        inp = self.root / "in" / s["dir"]
        argv = [self.gmx, "grompp", "-f", str(mdp), "-c", str(start_gro), "-p", str(inp / s["top"]),
                "-o", str(out_dir / f"{name}.tpr"), "-po", str(out_dir / f"{name}_mdout.mdp"), "-maxwarn", "0"]
        if s["ndx"]:
            argv += ["-n", str(inp / s["ndx"])]
        if cpt:
            argv += ["-t", str(cpt)]
        rc, wall = self.run(argv, inp, out_dir / f"{name}_grompp.txt", env=clean_env(os.environ) |
                            {"CUDA_VISIBLE_DEVICES": ""}, timeout=600)
        text = (out_dir / f"{name}_grompp.txt").read_text(errors="replace")
        msgs = grompp_messages(text)
        rec = {"system": sysk, "tpr": name, "rc": rc, "wall_s": wall,
               "warnings": [m["text"][:400] for m in msgs if m["kind"] == "WARNING"],
               "notes": [m["text"][:400] for m in msgs if m["kind"] == "NOTE"]}
        self.outbox(out_dir / f"{name}_grompp.txt", f"tpr/{sysk}/{name}_grompp.txt")
        self.outbox(mdp, f"tpr/{sysk}/{name}.mdp")
        need(rc == 0 and (out_dir / f"{name}.tpr").exists(), f"grompp {sysk}/{name} failed rc={rc}: "
             f"{(rec['warnings'] or [text[-300:]])[0][:300]}")
        need(not rec["warnings"], f"grompp {sysk}/{name} produced WARNINGs (fail closed)")
        dump = out_dir / f"{name}_dump.txt"
        rc2, _ = self.gmx_dump("-s", out_dir / f"{name}.tpr", dump, out_dir, timeout=600)
        need(rc2 == 0, f"gmx dump of {sysk}/{name} failed")
        fields = parse_tpr_dump(dump.read_text(errors="replace"))
        expect = dict(self.plan["tpr_expect"]["common"]) if ens != "em" else {}
        expect.update(self.plan["tpr_expect"].get(ens, {}))
        bad = tpr_problems(fields, expect)
        if fields.get("natoms") != s["natoms"]:
            bad.append(f"natoms={fields.get('natoms')} != {s['natoms']}")
        rec.update(sha256=sha256_file(out_dir / f"{name}.tpr"), natoms=fields.get("natoms"), problems=bad,
                   resolved={k: fields.get(k) for k in RESOLVED_KEYS})
        self.outbox(out_dir / f"{name}.tpr", f"tpr/{sysk}/{name}.tpr")
        if (out_dir / f"{name}_mdout.mdp").exists():
            self.outbox(out_dir / f"{name}_mdout.mdp", f"tpr/{sysk}/{name}_mdout.mdp")
        self.outbox(dump, f"tpr/{sysk}/{name}_dump.txt", compress=True)
        need(not bad, f"TPR {sysk}/{name} expectations: {bad}")
        return rec

    def prepare_system(self, sysk):
        s = self.plan["systems"][sysk]
        inp = self.root / "in" / s["dir"]
        d = self.work / sysk
        rec = {"tprs": {}}
        self.save(phase=f"prepare:{sysk}")
        rec["tprs"]["em"] = self.grompp(sysk, "em", (inp / "em.mdp").read_text(), d, start_gro=inp / s["gro"])
        ok, why = self.can_start(120, f"{sysk} EM")
        need(ok, why)
        rc, wall = self.run([self.gmx, "mdrun", "-s", str(d / "em.tpr"), "-deffnm", "em", "-ntomp", str(self.ntomp_em()),
                             *self.plan["flags"]["em"]], d, d / "em_console.txt", env=clean_env(os.environ), timeout=1200)
        log = (d / "em.log").read_text(errors="replace") if (d / "em.log").exists() else ""
        p = parse_mdlog(log)
        rec["em"] = {"rc": rc, "wall_s": wall, "result": p["em"], "fatal": p["fatal"]}
        for nm, rel in (("em.log", "em.log"), ("em_console.txt", "em_console.txt")):
            if (d / nm).exists():
                self.outbox(d / nm, f"tpr/{sysk}/{rel}", compress=True)
        need(rc == 0 and p["em"] and "converged to" in p["em"] and (d / "em.gro").exists(), f"{sysk} EM did not converge")
        rec["tprs"]["npt"] = self.grompp(sysk, "npt", (inp / "npt.mdp").read_text(), d, start_gro=d / "em.gro")
        # 100 ps NPT equilibration (stock GPU, arm g0) from the minimized bundle structure
        eq = self.mdrun_leg(sysk, "npt", "g0", self.plan["equil_nsteps"], None, kind="equil", tpr=d / "npt.tpr")
        rec["equil"] = eq
        need(eq["verdict"] == "OK", f"{sysk} NPT equilibration failed: {eq.get('why')}")
        legd = Path(eq["dir"])
        # formal TPRs, both from the equilibrated state: npt_eq = npt.mdp verbatim (gen-vel = yes, x + box from the
        # checkpoint); nvt = md.mdp verbatim (continuation = yes, x + v + box from the checkpoint)
        rec["tprs"]["npt_eq"] = self.grompp(sysk, "npt", (inp / "npt.mdp").read_text(), d, start_gro=legd / "leg.gro",
                                            cpt=legd / "leg.cpt", tag="npt_eq")
        rec["tprs"]["nvt"] = self.grompp(sysk, "nvt", (inp / "md.mdp").read_text(), d, start_gro=legd / "leg.gro",
                                         cpt=legd / "leg.cpt")
        self.results["systems"][sysk] = rec
        return rec

    def tpr_for(self, sysk, ens):
        return self.work / sysk / ("npt_eq.tpr" if ens == "npt" else "nvt.tpr")

    def ntomp_em(self):
        return int(min(8, max(1, self.vcpu)))

    # ------------------------------------------------------------------ phase 2: MD legs
    def leg_flags(self, sysk, arm):
        s = self.plan["systems"][sysk]
        flags = list(self.plan["flags"]["gpu"]) + ["-bonded", "gpu" if s["bonded_gpu"] else "cpu"]
        a = self.plan["arms"][arm]
        flags += list(a["extra"])
        env = a["env"] if isinstance(a["env"], dict) else self.plan["arms"][self.best_graph_arm()]["env"]
        return flags, dict(env)

    def best_graph_arm(self):
        best = {}
        for leg in self.results["legs"]:
            if leg["kind"] == "formal" and leg["verdict"] == "OK" and leg["arm"] in ("g0", "g1"):
                best.setdefault(leg["arm"], []).append(leg["ns_day"])
        g0 = sorted(best.get("g0", []))
        g1 = sorted(best.get("g1", []))
        if not g0 or not g1:
            return "g1" if g1 else "g0"
        return "g1" if g1[len(g1) // 2] > g0[len(g0) // 2] else "g0"

    def mdrun_leg(self, sysk, ens, arm, nsteps, resetstep, *, kind, tpr=None, ntomp=None, rep=0, nsys=False,
                  extra_flags=()):
        idx = len(self.results["legs"]) + len(self.results["nsys"]) + 1
        leg_id = f"{idx:03d}_{kind}_{sysk}_{ens}_{arm}" + (f"_nt{ntomp}" if ntomp else "") + (f"_r{rep}" if rep else "")
        d = self.work / sysk / "legs" / leg_id
        d.mkdir(parents=True, exist_ok=True)
        tpr = tpr or self.tpr_for(sysk, ens)
        nt = int(ntomp or self.ntomp or self.ntomp_em())
        flags, env = self.leg_flags(sysk, arm)
        argv = [self.gmx, "mdrun", "-s", str(tpr), "-deffnm", "leg", "-nsteps", str(int(nsteps)), "-ntomp", str(nt),
                *flags]
        argv += [str(x) for x in extra_flags]
        if kind != "equil":
            argv.append("-noconfout")  # timing legs: no final .gro (cupot-bench convention); equil keeps it
        if resetstep:
            argv += ["-resetstep", str(int(resetstep))]
        if nsys:
            argv = [self.nsys or "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                    "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                    "--force-overwrite=true", "-o", str(d / "prof")] + argv
        rate = self.rate.get((sysk, ens)) or self.rate.get(("ddao", "npt")) or 8700.0
        est = float(nsteps) / rate + float(self.plan["startup_s"]) + (60.0 if nsys else 0.0)
        rec = {"id": leg_id, "kind": kind, "system": sysk, "ens": ens, "arm": arm, "nsteps": int(nsteps),
               "resetstep": resetstep, "ntomp": nt, "argv": [Path(argv[0]).name] + argv[1:], "env": env,
               "tpr_sha256": sha256_file(tpr), "dir": str(d), "est_s": round(est, 1)}
        ok, why = self.can_start(est, leg_id)
        if not ok:
            rec.update(verdict="NOT_RUN", why=why)
            self.event(event="leg_skipped", leg=leg_id, why=why)
            return rec
        self.save(phase=f"leg:{leg_id}")
        rec["start_utc"] = utc_now()
        rc, wall = self.run(argv, d, d / "console.txt", env=clean_env(os.environ, env), timeout=max(600, 6 * est))
        log = (d / "leg.log").read_text(errors="replace") if (d / "leg.log").exists() else ""
        console = (d / "console.txt").read_text(errors="replace")
        p = parse_mdlog(log)
        rec.update(rc=rc, wall_s=wall, end_utc=utc_now(), **{k: p[k] for k in (
            "ns_day", "hour_ns", "ms_step", "core_s", "nstlist_change", "lists", "pairlist_setup", "pme_tune_optimal",
            "pme_tune_final", "pme_tune_timed", "pme_tune_timed_setups", "pme_tune_last_step", "reset_lines",
            "graph_lines", "graph_env_seen",
            "gpu_lines", "constraint_warnings", "finished")})
        rec["mdrun_wall_s"] = p["wall_s"]
        rec["pme_tuned_off_tpr"] = pme_tuning_changed(p)
        fatal = p["fatal"] + [redact(x)[:200] for x in FATAL_RE.findall(console)][:4]
        rec["fatal"] = fatal[:6]
        problems = []
        if rc != 0:
            problems.append(f"rc={rc}")
        if not p["finished"]:
            problems.append("no 'Finished mdrun' line")
        if fatal:
            problems.append("fatal: " + fatal[0])
        if p["constraint_warnings"]:
            problems.append(f"{p['constraint_warnings']} constraint warnings")
        if resetstep and not p["reset_lines"]:
            problems.append("no counter-reset line")
        if not nsys and p["ns_day"] is None and kind not in ("smoke",):
            problems.append("no Performance line")
        if log and bool(env.get("GMX_CUDA_GRAPH")) != p["graph_env_seen"]:
            problems.append(f"GMX_CUDA_GRAPH arm mismatch (env set={bool(env.get('GMX_CUDA_GRAPH'))}, "
                            f"md.log detection line={p['graph_env_seen']})")
        if resetstep and p["pme_tune_last_step"] is not None and p["pme_tune_last_step"] >= int(resetstep):
            rec["note"] = f"PME tuning still timing at step {p['pme_tune_last_step']} >= resetstep {resetstep}"
        rec["verdict"] = "OK" if not problems else "HARD_FAIL"
        rec["why"] = "; ".join(problems) or None
        if rec["verdict"] == "OK" and p["ns_day"] and kind in ("probe", "formal", "equil"):
            self.rate[(sysk, ens)] = p["ns_day"] / 86400.0 * 1000.0 / 0.002  # steps/s at dt = 2 fs
        base = f"legs/{leg_id}"
        if kind in ("formal", "nve") and (d / "leg.edr").exists():
            self.gmx_dump("-e", d / "leg.edr", d / "edr_dump.txt", d)
        for nm, comp in (("leg.log", True), ("console.txt", True), ("leg.edr", False), ("leg.xtc", False),
                         ("edr_dump.txt", True)):
            if (d / nm).exists():
                self.outbox(d / nm, f"{base}/{nm}", compress=comp)
        if kind == "equil":
            for nm in ("leg.gro", "leg.cpt"):
                if (d / nm).exists():
                    self.outbox(d / nm, f"{base}/{nm}")
        if p["cycle_table"]:
            (d / "cycle.txt").write_text(p["cycle_table"])
        self.event(event="leg", leg=leg_id, verdict=rec["verdict"], ns_day=rec.get("ns_day"), wall_s=wall)
        return rec

    def formal_nsteps(self):
        """One (nsteps, resetstep) for every formal leg, fixed from the probe rate at the chosen -ntomp."""
        if getattr(self, "_formal_n", None) is None:
            lay = self.results.get("layout") or {}
            ns_day = (lay.get("ns_day") or {}).get(str(lay.get("chosen_ntomp")))
            rate = ns_day / 86400.0 * 1000.0 / 0.002 if ns_day else 8700.0
            self._formal_n = formal_steps(self.plan, rate)
            self.results["formal_sizing"] = {"probe_steps_per_s": round(rate, 1), "nsteps": self._formal_n[0],
                                             "resetstep": self._formal_n[1]}
        return self._formal_n

    def layout_probe(self):
        pr = self.plan["probe"]
        cands = [c for c in self.plan["ntomp_candidates"] if c <= max(1, int(self.vcpu))] or [max(1, int(self.vcpu))]
        rows = []
        # sized from the probe system's equilibration leg (whole-run ns/day incl. startup + tuning, i.e. low, so the
        # reset lands later in wall than reset_s, never earlier); no equilibration rate -> a fast-GPU anchor (later)
        rate = self.rate.get((pr["system"], pr["ens"])) or 15000.0
        n_probe, reset_probe = probe_steps(self.plan, rate)
        self.results["probe_sizing"] = {"equil_steps_per_s": round(rate, 1), "nsteps": n_probe,
                                        "resetstep": reset_probe}
        for c in cands:
            leg = self.mdrun_leg(pr["system"], pr["ens"], pr["arm"], n_probe, reset_probe, kind="probe", ntomp=c)
            self.results["legs"].append(leg)
            if leg["verdict"] == "OK" and leg.get("ns_day"):
                rows.append((leg["ns_day"], c))
        need(rows, "layout probe: no candidate completed")
        top = max(r[0] for r in rows)
        within = sorted(c for v, c in rows if v >= top * (1.0 - float(pr["tie_frac"])))
        self.ntomp = within[0]
        self.results["layout"] = {"candidates": cands, "ns_day": {str(c): v for v, c in rows}, "chosen_ntomp": self.ntomp,
                                  "rule": f"fastest; within {pr['tie_frac']:.0%} of it the fewest threads"}
        return self.results["layout"]

    def smoke_all(self):
        out = []
        for f in self.plan["formal"]:
            for arm in self.plan["formal_arms"]:
                leg = self.mdrun_leg(f["system"], f["ens"], arm, self.plan["smoke_nsteps"], None, kind="smoke")
                self.results["legs"].append(leg)
                out.append(leg)
        return out

    def formal_legs(self):
        smoke_ok = {(l["system"], l["ens"], l["arm"]) for l in self.results["legs"]
                    if l["kind"] == "smoke" and l["verdict"] == "OK"}
        order = []
        for f in self.plan["formal"]:
            for rep in range(1, int(f["reps"]) + 1):
                arms = list(self.plan["formal_arms"])
                if rep % 2 == 0:
                    arms.reverse()  # ABBA interleave
                order += [(f["system"], f["ens"], arm, rep) for arm in arms]
        for sysk, ens, arm, rep in order:
            if (sysk, ens, arm) not in smoke_ok:
                self.results["legs"].append({"id": f"skip_{sysk}_{ens}_{arm}_r{rep}", "kind": "formal", "system": sysk,
                                             "ens": ens, "arm": arm, "verdict": "NOT_RUN",
                                             "why": "smoke leg did not pass"})
                continue
            n, reset = self.formal_nsteps()
            self.results["legs"].append(self.mdrun_leg(sysk, ens, arm, n, reset, kind="formal", rep=rep))

    def conditional_legs(self):
        """-notunepme arm (exact TPR Hamiltonian): where any stock PME tuning step ran off the TPR grid/cutoff."""
        for f in self.plan["formal"]:
            moved = [l for l in self.results["legs"] if l["kind"] == "formal" and l["system"] == f["system"]
                     and l["ens"] == f["ens"] and l.get("verdict") == "OK" and l.get("pme_tuned_off_tpr")]
            for arm in self.plan["conditional_arms"]:
                if not moved:
                    self.results["legs"].append({"id": f"cond_{f['system']}_{f['ens']}_{arm}", "kind": "formal",
                                                 "system": f["system"], "ens": f["ens"], "arm": arm,
                                                 "verdict": "SKIPPED", "why": "PME tuning kept the TPR grid/cutoff"})
                    continue
                for rep in range(1, min(int(f["reps"]), int(self.plan["conditional_reps"])) + 1):
                    n, reset = self.formal_nsteps()
                    self.results["legs"].append(self.mdrun_leg(f["system"], f["ens"], arm, n, reset, kind="formal",
                                                               rep=rep))

    # ------------------------------------------------------------------ phase 3: LYRA references (G0 step 0/1, G1 NVE)
    def lyra_refs(self):
        """LYRA 0016 note: per system, GPU-a/GPU-b (identical repeats) and CPU-a/CPU-b (different -ntomp) on an
        output-only variant of the exact NVT TPR (-nsteps 1, every output every step, ld-seed pinned to the base
        TPR's so the dump diff shows output keys only), then a 100 ps stock NVE leg for the G1 envelope. Every item
        is non-fatal: a failure is recorded and the formal timing still runs."""
        cfg, nve = self.plan["step0"], self.plan["nve"]
        for sysk in self.plan["systems"]:
            srec = self.results["systems"].get(sysk) or {}
            if "nvt" not in srec.get("tprs", {}):
                continue
            if cfg["enabled"] and sysk in cfg["systems"]:
                try:
                    self._step0_for(sysk, srec)
                except BenchError as e:
                    self.results["step0"].append({"system": sysk, "verdict": "NOT_RUN", "why": redact(str(e))[:300]})
            if nve["enabled"] and sysk in nve["systems"]:
                try:
                    self._nve_for(sysk, srec)
                except BenchError as e:
                    self.results["nve"].append({"system": sysk, "verdict": "NOT_RUN", "why": redact(str(e))[:300]})

    def _variant_tpr(self, sysk, srec, tag, ens, changes, extra_allowed=(), ignore=()):
        s = self.plan["systems"][sysk]
        inp = self.root / "in" / s["dir"]
        legd = Path(srec["equil"]["dir"])
        base = (inp / "md.mdp").read_text()
        text = mdp_output_variant(base, changes, extra_allowed=extra_allowed)
        same, diff = physics_equal(base, text, ignore=ignore)
        need(same, f"{tag} variant changed physics: {diff}")
        d = self.work / sysk / tag
        rec = self.grompp(sysk, ens, text, d, start_gro=legd / "leg.gro", cpt=legd / "leg.cpt", tag=tag)
        return rec, d

    def _step0_for(self, sysk, srec):
        cfg = self.plan["step0"]
        s = self.plan["systems"][sysk]
        seed = (srec["tprs"]["nvt"].get("resolved") or {}).get("ld-seed")
        need(seed is not None and re.fullmatch(r"-?\d+", str(seed)), "base NVT TPR has no resolved ld-seed")
        rec, d = self._variant_tpr(sysk, srec, "nvt_step0", "nvt", dict(cfg["changes"], **{"ld-seed": seed}),
                                   extra_allowed=("ld-seed",), ignore=("ld-seed",))
        diff = dump_diff(self.work / sysk / "nvt_dump.txt", d / "nvt_step0_dump.txt")
        (d / "tpr_dump_diff.txt").write_text("\n".join(diff["lines"]) + "\n")
        self.outbox(d / "tpr_dump_diff.txt", f"step0/{sysk}/tpr_dump_diff.txt")
        # LYRA 0112: the g0-cal receipt pins the stock 2026.4 dump of this exact output-only TPR; keep it beside the runs
        self.outbox(d / "nvt_step0_dump.txt", f"step0/{sysk}/nvt_step0_dump.txt", compress=True)
        bad = sorted(set(diff["keys"]) - set(OUTPUT_KEYS))
        need(diff["aligned"] and not bad, f"step-0 TPR differs from the NVT TPR beyond output keys: {bad[:6]}")
        base_rec = {"system": sysk, "tpr_sha256": rec["sha256"], "base_tpr_sha256": srec["tprs"]["nvt"]["sha256"],
                    "dump_diff_keys": sorted(set(diff["keys"])), "nsteps": int(cfg["mdrun_nsteps"])}
        nt_a = int(min(8, max(1, self.vcpu)))
        nt_b = nt_a // 2 if nt_a >= 2 else 2
        runs = [("gpu_a", "gpu", self.ntomp or nt_a), ("gpu_b", "gpu", self.ntomp or nt_a), ("cpu_a", "cpu", nt_a),
                ("cpu_b", "cpu", nt_b)]
        for name, kind, nt in runs:
            vd = d / name
            vd.mkdir(parents=True, exist_ok=True)
            flags = (self.plan["flags"]["gpu"] + ["-bonded", "gpu" if s["bonded_gpu"] else "cpu"]) if kind == "gpu" \
                else list(self.plan["flags"]["cpu_ref"])
            argv = [self.gmx, "mdrun", "-s", str(d / "nvt_step0.tpr"), "-deffnm", "s0", "-nsteps",
                    str(int(cfg["mdrun_nsteps"])), "-ntomp", str(int(nt)), "-noconfout", *flags]
            env = clean_env(os.environ)
            r = dict(base_rec, run=name, ntomp=int(nt), argv=[Path(argv[0]).name] + argv[1:],
                     gmx_env={k: v for k, v in env.items() if k.startswith("GMX")})
            ok, why = self.can_start(45, f"step0 {sysk} {name}")
            if not ok:
                r.update(verdict="NOT_RUN", why=why)
                self.results["step0"].append(r)
                continue
            rc, wall = self.run(argv, vd, vd / "console.txt", env=env, timeout=600)
            okrun = rc == 0 and (vd / "s0.trr").exists() and (vd / "s0.edr").exists()
            for src, flag, nm in (("s0.trr", "-f", "trr_dump.txt"), ("s0.edr", "-e", "edr_dump.txt")):
                if (vd / src).exists():
                    self.gmx_dump(flag, vd / src, vd / nm, vd)
            log = (vd / "s0.log").read_text(errors="replace") if (vd / "s0.log").exists() else ""
            r.update(rc=rc, wall_s=wall, verdict="OK" if okrun else "HARD_FAIL",
                     lists=parse_mdlog(log)["lists"], graph_env_seen=bool(GRAPH_ON_RE.search(log)))
            for nm, comp in (("s0.log", True), ("console.txt", True), ("s0.edr", False), ("s0.trr", True),
                             ("trr_dump.txt", True), ("edr_dump.txt", True)):
                if (vd / nm).exists():
                    self.outbox(vd / nm, f"step0/{sysk}/{name}/{nm}", compress=comp)
            self.results["step0"].append(r)

    def _nve_for(self, sysk, srec):
        nve = self.plan["nve"]
        rec, d = self._variant_tpr(sysk, srec, "nve", "nve", dict(nve["changes"]), extra_allowed=("tcoupl",),
                                   ignore=("tcoupl",))
        leg = self.mdrun_leg(sysk, "nve", "g0", int(nve["nsteps"]), None, kind="nve", tpr=d / "nve.tpr",
                             extra_flags=nve.get("mdrun_flags", ()))
        legd = Path(leg["dir"])
        leg.update(tpr_notes=rec.get("notes"), tpr_resolved=rec.get("resolved"),
                   xtc=(f"legs/{leg['id']}/leg.xtc" if (legd / "leg.xtc").exists() else None))
        self.results["nve"].append(leg)

    # ------------------------------------------------------------------ phase 4: nsys
    def nsys_profiles(self):
        cfg = self.plan["nsys"]
        if not cfg["enabled"]:
            return
        exe = self.nsys or find_nsys()
        install = None
        if not exe:
            ok, why = self.can_start(150, "nsys install")
            install = {"attempted": ok, "why": why or None, "packages": []}
            if ok:
                for pkg in self.plan["nsys_packages"]:
                    r = subprocess.run(["bash", "-c", "export DEBIAN_FRONTEND=noninteractive; "
                                        f"apt-get -yq --no-install-recommends install {pkg}"],
                                       capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
                    install["packages"].append({"package": pkg, "rc": r.returncode})
                    if r.returncode == 0:
                        break
                exe = find_nsys()
        self.results["nsys_install"] = install
        if not exe:
            self.results["nsys"].append({"verdict": "NOT_RUN", "why": "nsys unavailable (not found, install failed)"})
            return
        self.nsys = exe
        ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120)
        self.results["nsys_version"] = redact((ver.stdout or ver.stderr).strip())[:200]
        for sysk, ens in cfg["targets"]:
            if sysk not in self.results["systems"]:
                continue
            arm = self.best_graph_arm()
            reset = self.formal_nsteps()[1]
            leg = self.mdrun_leg(sysk, ens, arm, reset + int(cfg["window_steps"]), reset, kind="nsys", nsys=True)
            d = Path(leg["dir"])
            rep = next(iter(sorted(d.glob("prof*.nsys-rep"))), None)
            if leg["verdict"] == "OK" and rep is not None:
                r = subprocess.run([exe, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--output",
                                    str(d / "trace"), str(rep)], capture_output=True, text=True, timeout=900,
                                   stdin=subprocess.DEVNULL)
                csvs = sorted(d.glob("trace*.csv"))
                leg["trace_rc"] = r.returncode
                if csvs:
                    leg["summary"] = gpu_trace_summary(read_trace_csv(csvs[0]), tuple(cfg["window"]))
                    leg["summary"]["steps_in_window"] = int(cfg["window_steps"])
                    self.outbox(csvs[0], f"nsys/{leg['id']}/trace.csv", compress=True)
                self.outbox(rep, f"nsys/{leg['id']}/prof.nsys-rep")
            elif leg["verdict"] == "OK":
                leg.update(verdict="HARD_FAIL", why="no nsys report written")
            self.results["nsys"].append(leg)

    # ------------------------------------------------------------------ driver
    def main(self):
        try:
            self.save(phase="verify_stock")
            self.results["stock"] = self.verify_stock()
            self.results["host"] = self.host_record()
            self.power_gate()
            self.telemetry_start()
            for sysk in self.plan["systems"]:
                self.prepare_system(sysk)
            self.save(phase="layout")
            self.layout_probe()
            self.save(phase="smoke")
            self.smoke_all()
            self.save(phase="refs")
            self.lyra_refs()
            self.save(phase="formal")
            self.formal_legs()
            self.save(phase="conditional")
            self.conditional_legs()  # physics references when stock tuning moved (LYRA 0034): before nsys
            self.save(phase="nsys")
            self.nsys_profiles()
            self.finish("done")
        except Exception as e:  # noqa: BLE001 - the worker always leaves a result + status behind
            self.status["problems"].append(redact(f"{type(e).__name__}: {e}")[:400])
            self.finish("error")
        return 0 if self.status["state"] == "done" else 1

    def tpr_hamiltonian_refs(self):
        """First OK formal leg per system/ens, in execution order, that ran at the TPR rc/grid (-notunepme, or no
        tuning move in md.log): LYRA 0034 / spec 7.3 rule. A pointer for the scorer, not a verdict."""
        out = {}
        for l in self.results["legs"]:
            if l.get("kind") != "formal" or l.get("verdict") != "OK" or not l.get("argv"):
                continue
            key = f"{l['system']}/{l['ens']}"
            if key not in out and ("-notunepme" in l["argv"] or not l.get("pme_tuned_off_tpr")):
                out[key] = l["id"]
        return out

    def finish(self, state):
        self.telemetry_finish()
        legs = self.results["legs"]
        self.results["counts"] = {}
        for l in legs:
            self.results["counts"][l["verdict"]] = self.results["counts"].get(l["verdict"], 0) + 1
        self.results["summary"] = summarize(legs)
        self.results["tpr_hamiltonian_refs"] = self.tpr_hamiltonian_refs()
        self.results["finished_utc"] = utc_now()
        self.results["state"] = state
        self.outbox_json(self.results, "results/m0_results.json")
        tsv = ["id\tkind\tsystem\tens\tarm\tntomp\tnsteps\tresetstep\tverdict\tns_day\twall_s\twhy"]
        for l in legs:
            tsv.append("\t".join(str(l.get(k, "")) for k in ("id", "kind", "system", "ens", "arm", "ntomp", "nsteps",
                                                              "resetstep", "verdict", "ns_day", "wall_s", "why")))
        (self.state / "legs.tsv").write_text("\n".join(tsv) + "\n")
        self.outbox(self.state / "legs.tsv", "results/legs.tsv")
        if (self.state / "events.jsonl").exists():
            self.outbox(self.state / "events.jsonl", "results/events.jsonl")
        self.save(state=state, phase="finished")


# =============================================================================================== M1+: engine suite leg
SUITE_SCHEMA = "vera.aa.suite/1"
SUITE_ENTRIES = ("src/aa_md_cli.cu", "src/aa_standalone_bench.cu")
SUITE_SCRIPT = "src/aa_run_m1_suite.sh"
INCLUDE_RE = re.compile(r'(?m)^\s*#\s*include\s+"([^"]+)"')
SUITE_ENV_RE = re.compile(r"^AA_[A-Z0-9_]{1,40}$")
SUITE_SCRIPT_RE = re.compile(r"src/aa_run_(m[1-5]_(suite|w7018|ddao)|v[1-9][0-9]?_(probe|w7018|ddao)|g[1-9]_(w7018|ddao))\.sh")
SUITE_TAG_RE = re.compile(r"m[1-5][b-z]?|g2[a-z]")  # g2<x>: a G2-only run of a shipped gated ELF (LYRA 0808); m5<x>: AA-M5
SUITE_RESERVED_ENV = ("AA_NVCC_ARCH", "AA_MD_BIN")
EXTRA_NAME_RE = re.compile(r"[A-Za-z0-9_.-]{1,80}")
ALREADY_COMPRESSED = (".gz", ".xtc", ".zst", ".png", ".nsys-rep")
SUITE_MIN_TIMEOUT_S = 60.0

# LYRA 1617 sec 5.6 / NEON 2026-12-20: fail-closed rows. Every completion row a suite wrote is scanned after the
# suite; a row with a nonzero counter or overflow bit (or one that cannot be read) is VOID and its throughput is
# withheld from the results. The raw logs travel unchanged.
VOID_RULE = ("LYRA 1617 sec 5.6 / NEON 2026-12-20: a run whose completion row reports nonzero missed, dup, coreV, cwarn "
             "or ovf (aa_md_cli RUN COMPLETE and G0 STEP0 COMPLETE), any aa_md_cli RUN FAILED (fail-closed VOID) row, "
             "nonzero missed pairs or flags in an aa_standalone_bench STEP0 AUDIT (it voids that log's later epochs) or "
             "nonzero overflow flags in a captured-graph epoch, a row whose counters or throughput cannot be read, or "
             "any row of a suite step that exited nonzero (suite_summary.tsv) is VOID; its throughput is withheld")
VOID_KEYS = ("missed", "dup", "coreV", "cwarn", "ovf")
VOID_SCAN_SUFFIXES = (".log", ".txt", ".out")
VOID_SCAN_MAX_BYTES = 16 << 20
VOID_PROBLEMS_MAX = 12
RUN_COMPLETE_RE = re.compile(r"^RUN COMPLETE \((?P<mode>[^)]*)\): meas_steps=(?P<steps>\S+) wall=\S+ s \| "
                             r"(?P<us>\S+) us/step \| (?P<nsd>\S+) ns/day \| (?P<rest>.*)$")
RUN_FAILED_RE = re.compile(r"^RUN FAILED \((?P<mode>[^,)]*)[^)]*\):(?P<rest>.*)$")  # NOVA m5u aa_md_cli (rc 3)
G0_COMPLETE_RE = re.compile(r"^G0 STEP0 COMPLETE: (?P<rest>.*)$")
STEP0_AUDIT_RE = re.compile(r"^STEP0 AUDIT: missed_pairs=(?P<missed>\S+) overflowFlags=(?P<ovf>\S+)")
EPOCH_WALL_RE = re.compile(r"^\s*Wall time/step\s*:\s*(?P<us>\S+) us/step")
EPOCH_TPUT_RE = re.compile(r"^\s*Throughput\s*:\s*(?P<nsd>\S+) ns/day")
EPOCH_FLAGS_RE = re.compile(r"^\s*Overflow flags\s*:\s*(?P<ovf>[^\s|]+)")
VOID_COUNTER_RE = re.compile(r"(?<![A-Za-z0-9_])(missed|dup|coreV|cwarn|ovf)=([^\s|]+)")
SUITE_STEPS_TSV = "suite_summary.tsv"  # aa_run_v10_probe.sh: step<TAB>rc<TAB>wall_s<TAB>notes, log at logs/<step>.log


def _void_int(s):
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def _void_float(s):
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _void_row(rel, line, kind, mode, counters, tput):
    """One completion row: VOID when a counter is nonzero, missing or not an integer, or when a row that reports
    throughput reports none that is finite; a VOID row keeps its counters but not its throughput."""
    missing = [k for k, v in counters.items() if v is None]
    nonzero = {k: v for k, v in counters.items() if v not in (None, 0)}
    bad_tput = [k for k in ("ns_day", "us_step") if k in tput and tput[k] is None]
    row = {"file": rel, "line": line, "kind": kind, "mode": mode, "counters": counters}
    if missing or nonzero or bad_tput:
        row.update(verdict="VOID", throughput_withheld=True,
                   why=", ".join([f"{k}={v}" for k, v in nonzero.items()] + [f"{k} unreadable" for k in missing + bad_tput]))
    else:
        row.update(verdict="OK", **tput)
    return row


def void_rows_in_text(text, rel):
    """The completion rows of one log, in order: aa_md_cli `RUN COMPLETE (<mode>)`, `RUN FAILED (<mode>, ...)` and
    `G0 STEP0 COMPLETE` lines, aa_standalone_bench `STEP0 AUDIT` lines and each captured-graph epoch (its Wall
    time/step and Throughput lines, closed by Overflow flags). An epoch throughput that no flags line follows is VOID,
    and so is every epoch after a VOID STEP0 AUDIT in the same log (fail-closed)."""
    rows, epoch, audit_line = [], {}, None
    for n, line in enumerate(text.splitlines(), 1):
        m = RUN_COMPLETE_RE.match(line)
        g = None if m else G0_COMPLETE_RE.match(line)
        if m or g:
            found = dict(VOID_COUNTER_RE.findall((m or g)["rest"]))
            counters = {k: _void_int(found.get(k)) for k in VOID_KEYS}
            tput = ({"ns_day": _void_float(m["nsd"]), "us_step": _void_float(m["us"]), "meas_steps": _void_int(m["steps"])}
                    if m else {})
            rows.append(_void_row(rel, n, "run_complete" if m else "g0", m["mode"] if m else "g0", counters, tput))
            continue
        f = RUN_FAILED_RE.match(line)
        if f:  # the engine's own fail-closed verdict: VOID whatever its counters say; it prints no throughput
            found = dict(VOID_COUNTER_RE.findall(f["rest"]))
            row = _void_row(rel, n, "run_failed", f["mode"].strip(), {k: _void_int(found.get(k)) for k in VOID_KEYS}, {})
            row.update(verdict="VOID", throughput_withheld=True,
                       why="; ".join(x for x in ("RUN FAILED (fail-closed VOID)", row.get("why")) if x))
            rows.append(row)
            continue
        a = STEP0_AUDIT_RE.match(line)
        if a:
            row = _void_row(rel, n, "bench_step0_audit", "step0", {"missed": _void_int(a["missed"]),
                                                                   "ovf": _void_int(a["ovf"])}, {})
            rows.append(row)
            if row["verdict"] == "VOID" and audit_line is None:
                audit_line = n
            continue
        e = EPOCH_WALL_RE.match(line)
        if e:
            epoch["us_step"] = _void_float(e["us"])
            epoch.setdefault("line", n)
            continue
        e = EPOCH_TPUT_RE.match(line)
        if e:
            epoch["ns_day"] = _void_float(e["nsd"])
            epoch.setdefault("line", n)
            continue
        e = EPOCH_FLAGS_RE.match(line)
        if e:
            tput = {"ns_day": epoch.get("ns_day"), "us_step": epoch.get("us_step")}
            rows.append(_void_row(rel, n, "bench_epoch", "graph", {"ovf": _void_int(e["ovf"])}, tput))
            epoch = {}
    if epoch:
        rows.append(_void_row(rel, epoch["line"], "bench_epoch", "graph", {"ovf": None},
                              {"ns_day": epoch.get("ns_day"), "us_step": epoch.get("us_step")}))
    if audit_line is not None:
        for r in rows:
            if r["kind"] == "bench_epoch" and r["line"] > audit_line:
                _void_force(r, f"STEP0 AUDIT VOID at line {audit_line}")
    return rows


def _void_force(row, why):
    """Make a row VOID for a reason outside its own counters; its throughput goes."""
    for k in ("ns_day", "us_step", "meas_steps"):
        row.pop(k, None)
    row.update(verdict="VOID", throughput_withheld=True, why="; ".join(x for x in (row.get("why"), why) if x))


def suite_step_rcs(outd):
    """aa_run_v10_probe.sh's step table: {step: rc} (rc None when unreadable), or None when there is no table."""
    p = Path(outd) / SUITE_STEPS_TSV
    if not p.is_file():
        return None
    steps = {}
    for line in p.read_text(errors="replace").splitlines()[1:]:
        cols = line.split("\t")
        if cols and cols[0]:
            steps[cols[0]] = _void_int(cols[1]) if len(cols) > 1 else None
    return steps


def void_scan_dir(outd):
    """Scan every *.log / *.txt / *.out a suite wrote under outd for completion rows (VOID_RULE). With a step table,
    every row of logs/<step>.log of a step that exited nonzero (or whose rc cannot be read) is VOID too."""
    outd, rows, files = Path(outd), [], 0
    for p in sorted(x for x in outd.rglob("*") if x.is_file()) if outd.is_dir() else []:
        if p.suffix not in VOID_SCAN_SUFFIXES:
            continue
        files += 1
        rel = p.relative_to(outd).as_posix()
        with open(p, "rb") as f:
            data = f.read(VOID_SCAN_MAX_BYTES + 1)
        if len(data) > VOID_SCAN_MAX_BYTES:  # fail-closed: the unread tail could hold a VOID row
            rows.append({"file": rel, "line": None, "kind": "unscanned", "mode": None, "counters": {}, "verdict": "VOID",
                         "throughput_withheld": True, "why": f"log larger than {VOID_SCAN_MAX_BYTES} bytes"})
            data = data[:VOID_SCAN_MAX_BYTES]
        rows += void_rows_in_text(data.decode("utf-8", "replace"), rel)
    steps = suite_step_rcs(outd)
    failed = {s: rc for s, rc in (steps or {}).items() if rc != 0}
    for r in rows:
        step = r["file"][len("logs/"):-len(".log")] if r["file"].startswith("logs/") and r["file"].endswith(".log") else None
        if step in failed:
            _void_force(r, f"suite step {step} exited rc={failed[step]}")
    return {"rule": VOID_RULE, "files_scanned": files, "rows": len(rows),
            "void": sum(1 for r in rows if r["verdict"] == "VOID"), "steps": len(steps) if steps is not None else None,
            "failed_steps": failed, "runs": rows}


def include_closure(entries, root=ROOT):
    """Repo-relative paths of the entries plus every quoted #include they reach (next to the includer, then src/)."""
    base = root.resolve()
    src = base / "src"
    seen, todo, missing = set(), [base / e for e in entries], []
    while todo:
        p = todo.pop().resolve()
        need(p.is_file(), f"suite file not found: {p.name}")
        need(src in p.parents, f"suite file outside src/: {p.name}")
        rel = p.relative_to(base).as_posix()
        if rel in seen:
            continue
        seen.add(rel)
        for inc in INCLUDE_RE.findall(p.read_text(errors="replace")):
            cands = [p.parent / inc, src / inc]
            hit = next((c for c in cands if c.is_file()), None)
            if hit is None:
                missing.append(f"{p.name}:{inc}")
            else:
                todo.append(hit)
    need(not missing, f"unresolved quoted includes {missing[:5]}")
    return sorted(seen)


def cmd_plan_suite(a):
    """plan_<tag>.json for one engine suite leg on the M0 VM (inputs, stock tools and start state already there)."""
    need(SUITE_TAG_RE.fullmatch(a.tag), "tag must be m1..m5 (a re-check: m1b..m5z) or g2<x> (a G2-only run)")
    need(a.tag.startswith("g") == bool(a.gated), "a g2<x> tag runs a shipped gated ELF (--gated) and only it does")
    m0 = read_json(PLAN_PATH)
    man_path = LOCAL_RUN / "m0" / "MANIFEST.tsv"
    need(man_path.is_file(), "no local M0 manifest (pull M0 first)")
    rows = {}
    for line in man_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            rows[parts[0]] = (int(parts[1]), parts[2])
    need(bool(a.start_rel) != bool(a.start_cpt), "give exactly one of --start-rel / --start-cpt")
    if a.start_rel:
        need(a.start_rel in rows and
             re.fullmatch(r"step0/w7018/[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)?\.trr\.gz", a.start_rel),
             f"start {a.start_rel!r} is not an M0 W7018 step-0 trr in the manifest")
        size, sha = rows[a.start_rel]
        start = {"rel": "../outbox/" + a.start_rel, "m0_rel": a.start_rel, "sha256": sha, "size": size}
    else:
        need(a.start_cpt in ("w7018", "ddao"), "--start-cpt is w7018 (water-only) or ddao (M2)")
        res_path = LOCAL_RUN / "m0" / "results" / "m0_results.json"
        need(res_path.is_file(), "no local M0 results (pull M0 first)")
        start = m0_cpt_start(read_json(res_path), rows, a.start_cpt)
    sysk = a.start_cpt or "w7018"
    script = a.script or SUITE_SCRIPT
    need(SUITE_SCRIPT_RE.fullmatch(script)
         and (ROOT / script).is_file(), f"suite script {script!r} is not an existing src/aa_run_m<1-5>_<suite|w7018|ddao>.sh"
                                        ", src/aa_run_v<k>_<probe|w7018|ddao>.sh or src/aa_run_g<k>_<w7018|ddao>.sh")
    need(not a.gated or script.startswith("src/aa_run_g"), "a gated run takes a src/aa_run_g<k>_<sys>.sh script")
    extra = tuple(a.extra or ())
    for e in extra:
        need(re.fullmatch(r"src/[A-Za-z0-9_./-]+\.(cu|cuh|hpp|h|cpp)", e) and ".." not in e.split("/")
             and (ROOT / e).is_file(), f"extra suite entry {e!r} is not a source file under src/")
    env = {"AA_NVCC_ARCH": a.arch}
    for kv in a.env or ():  # e.g. a probe mode of the suite script; pinned in the plan, AA_* only
        k, sep, v = kv.partition("=")
        need(sep and SUITE_ENV_RE.fullmatch(k) and k != "AA_NVCC_ARCH" and re.fullmatch(r"[A-Za-z0-9_.,:+-]{1,64}", v),
             f"--env {kv!r} refused (AA_KEY=VALUE with a plain value; the arch is --arch)")
        need(k not in env, f"--env {k} given twice")
        need(k not in SUITE_RESERVED_ENV, f"--env {k} refused (set by the worker)")
        env[k] = v
    gated = None
    if a.gated:  # LYRA 0808 / NEON: ship the gated ELF from R:, never rebuild (a rebuild embeds a new tmpxft_<pid>)
        need(re.fullmatch(r"m[0-9][a-z0-9]{0,3}", a.gated), f"--gated {a.gated!r} is not an R: run tag")
        need(not extra, "--gated runs the shipped ELF: no --extra sources (nothing is built)")
        gated = gated_info(a.gated, "nvt")
    extras = {}
    for kv in a.extra_input or ():
        k, sep, rest = kv.partition("=")
        path, sep2, sha = rest.rpartition("@")
        need(sep and sep2 and path and SUITE_ENV_RE.fullmatch(k) and k not in SUITE_RESERVED_ENV and k not in env
             and k not in extras and re.fullmatch(r"[0-9a-f]{64}", sha), f"--extra-input {kv!r} refused (AA_KEY=PATH@SHA256)")
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        p = p.resolve()
        need(p.is_file() and p.is_relative_to(ROOT.resolve()), f"--extra-input {k}: {path} is not a file in the worktree")
        need(EXTRA_NAME_RE.fullmatch(p.name), f"--extra-input {k}: bad file name {p.name!r}")
        need(sha256_file(p) == sha, f"--extra-input {k}: {path} is not the pinned bytes ({sha[:16]})")
        rel = f"extra/{a.tag}/{p.name}"
        need(all(e["local"] != rel for e in extras.values()), f"--extra-input {k}: {p.name} given twice")
        local = LOCAL_RUN / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        part = local.with_name(local.name + ".part")
        shutil.copyfile(p, part)
        os.replace(part, local)
        need(sha256_file(local) == sha, f"--extra-input {k}: the run copy is not the pinned bytes")
        extras[k] = {"local": rel, "vm_rel": rel, "sha256": sha, "size": local.stat().st_size,
                     "source": p.relative_to(ROOT.resolve()).as_posix()}
    rels = [script] if gated else include_closure(SUITE_ENTRIES + extra) + [script]
    files = [{"rel": r, "sha256": sha256_file(ROOT / r), "size": (ROOT / r).stat().st_size} for r in sorted(set(rels))]
    inputs = {f"../{k}": v for k, v in m0["inputs"].items() if k.startswith(f"in/{sysk}/")}
    gro = (m0.get("systems", {}).get(sysk) or {}).get("gro") or f"{sysk}.gro"
    need(f"../in/{sysk}/{gro}" in inputs, f"M0 plan pins no {sysk} inputs ({gro})")
    stock = dict(m0["stock"])
    stock["dir"] = "../" + stock["dir"]
    plan = {"schema": SUITE_SCHEMA, "kind": "suite", "tag": a.tag, "created_utc": utc_now(), "tool": "aa_bench.py",
            "tool_sha256": sha256_file(Path(__file__).resolve()), "files": files, "inputs": inputs,
            "inputs_dir": f"../in/{sysk}", "gro": gro, "system": sysk,
            "start": start,
            "stock": stock, "version_require": m0["version_require"],
            "suite": {"script": script, "timeout_s": float(a.timeout_s), "env": env},
            "reserve_s": 120.0, "compress_min_bytes": 1 << 20, "outbox_max_bytes": 3 << 30}
    if gated:
        plan["gated"] = gated
    if extras:
        plan["extra_inputs"] = extras
    need(100 <= a.telemetry_ms <= 60000, "--telemetry-ms is outside 100..60000")
    plan["telemetry"] = {"period_ms": int(a.telemetry_ms), "required": not a.telemetry_optional}
    if a.expect_power_w is not None:
        need(50.0 <= a.expect_power_w <= 1000.0, "--expect-power-w is outside 50..1000")
        plan["expect_power_limit_w"] = float(a.expect_power_w)
        plan["power_limit_refuse"] = bool(a.power_refuse)
    else:
        need(not a.power_refuse, "--power-refuse needs --expect-power-w")
    out = LOCAL_RUN / f"plan_{a.tag}.json"
    write_json(out, plan)
    print(json.dumps({"plan": out.name, "sha256": sha256_file(out), "files": len(files),
                      "inputs": len(inputs), "start": a.start_rel or start["cpt"],
                      "timeout_s": plan["suite"]["timeout_s"], "telemetry": plan["telemetry"],
                      "expect_power_limit_w": plan.get("expect_power_limit_w"),
                      "gated": {k: gated[k] for k in ("tag", "elf_sha256", "gz_sha256")} if gated else None,
                      "extra_inputs": {k: e["sha256"] for k, e in extras.items()}}, indent=1))
    return 0


M0_ROOT = "/root/aa"  # the M0 worker root on the VM (paths inside m0_results.json)


def trr_frame0_info(path):
    """First-frame header of a GROMACS TRR (XDR, big-endian; single precision only) and the frame count when the file
    is a whole number of frames of that size."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(84)
    need(len(head) == 84, "trr: short header")
    magic, slen, n = struct.unpack(">iii", head[:12])
    need(magic == 1993 and slen == 13 and n == 12 and head[12:24] == b"GMX_trn_file", "trr: bad magic or version")
    ir, e, box, vir, pres, top, sym, xs, vs, fs, natoms, step, nre = struct.unpack(">13i", head[24:76])
    need(ir == 0 and e == 0 and top == 0 and sym == 0 and natoms > 0, "trr: legacy ir/e/top/sym blocks or no atoms")
    prec = box // 9 if box else max(xs, vs, fs) // (3 * natoms)
    need(prec == 4, "trr: not single precision")
    t, lam = struct.unpack(">ff", head[76:84])
    frame = 84 + box + vir + pres + xs + vs + fs
    with open(path, "rb") as f:
        f.seek(84)
        b = list(struct.unpack(">9f", f.read(36))) if box == 36 else None
    return {"natoms": natoms, "step": step, "time": t, "lambda": lam, "box": b, "has_x": xs == 12 * natoms,
            "has_v": vs == 12 * natoms, "has_f": fs == 12 * natoms, "precision": prec, "frame_bytes": frame,
            "frames": size // frame if size % frame == 0 else None}


def trr_set_frame0_clock(path, step, time_ps):
    """Rewrite the first frame's header step and time in place (x, v, box bytes untouched)."""
    with open(path, "r+b") as f:
        f.seek(68)
        f.write(struct.pack(">i", int(step)))
        f.seek(76)
        f.write(struct.pack(">f", float(time_ps)))


class SuiteWorker(Worker):
    """One engine suite script as a single timed leg (no stock MD): pinned files and start state are verified, the
    script runs under a timeout, and everything it wrote lands in the MANIFEST outbox under <tag>/."""

    def __init__(self, root, deadline_utc, vcpu, *, plan_name, **kw):
        super().__init__(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
        self.tag = self.plan["tag"]
        need(self.plan.get("kind") == "suite" and SUITE_TAG_RE.fullmatch(self.tag or ""), "not a suite plan")
        self.md_bin = None
        self.build = (self.root / self.plan["stock"]["dir"]).resolve()
        self.gmx = str(self.build / "bin" / "gmx")
        self.results = {"schema": SUITE_SCHEMA, "tag": self.tag, "plan_sha256": sha256_file(self.root / "in" / plan_name),
                        "state": None}

    def verify_files(self):
        bad = [f["rel"] for f in self.plan["files"]
               if not (self.root / f["rel"]).is_file() or sha256_file(self.root / f["rel"]) != f["sha256"]]
        bad += [rel for rel, sha in sorted(self.plan["inputs"].items())
                if not (self.root / rel).is_file() or sha256_file(self.root / rel) != sha]
        for k, e in sorted((self.plan.get("extra_inputs") or {}).items()):  # LYRA 0808: e.g. the g2 start TRR
            need(SUITE_ENV_RE.fullmatch(k) and k not in SUITE_RESERVED_ENV and re.fullmatch(
                r"extra/g2[a-z]/[A-Za-z0-9_.-]{1,80}", str(e.get("vm_rel"))), f"bad extra input {k}")
            if not (self.root / e["vm_rel"]).is_file() or sha256_file(self.root / e["vm_rel"]) != e["sha256"]:
                bad.append(e["vm_rel"])
        need(not bad, f"staged files differ from the plan: {bad[:4]}")
        st = self.plan["start"]
        if st.get("kind") == "cpt":
            return {"files": len(self.plan["files"]), "inputs": len(self.plan["inputs"]), **self.start_from_cpt(st)}
        src = self.root / st["rel"]
        need(src.is_file() and sha256_file(src) == st["sha256"], "the start trr.gz is not the pinned M0 file")
        out, tmp = self.work / "start.trr", self.work / "start.trr.part"
        with gzip.open(src, "rb") as g, open(tmp, "wb") as f:
            shutil.copyfileobj(g, f)
        os.replace(tmp, out)
        return {"files": len(self.plan["files"]), "inputs": len(self.plan["inputs"]), "start_m0_rel": st["m0_rel"],
                "start_trr_sha256": sha256_file(out), "start_trr_bytes": out.stat().st_size}

    def start_from_cpt(self, st):
        return self.cpt_start_frame(st, self.work, f"{self.tag}/start")

    def install_gated(self):
        """LYRA 0808: a G2-only run executes exactly the gated ELF: the staged gz must be the pinned one and must unpack
        to the pinned ELF before the script starts; the gz travels with the pull."""
        g = self.plan.get("gated")
        if not g:
            return None
        need(GATED_BIN_RE.fullmatch(str(g.get("vm_rel"))), "bad gated binary path")
        gz = self.root / g["vm_rel"]
        need(gz.is_file() and sha256_file(gz) == g["gz_sha256"], f"the gated binary {g['vm_rel']} is not the pinned one")
        dest = self.work / "bin" / Path(g["vm_rel"]).name[:-3]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        with gzip.open(gz, "rb") as f, open(tmp, "wb") as o:
            shutil.copyfileobj(f, o)
        os.chmod(tmp, 0o755)
        os.replace(tmp, dest)
        elf = sha256_file(dest)
        need(elf == g["elf_sha256"], f"the gated ELF unpacks to {elf[:16]}, not {g['elf_sha256'][:16]}")
        self.md_bin = dest
        self.outbox(gz, f"{self.tag}/bin/aa_md_cli.gz")  # LYRA 0815: bin/aa_md_cli.gz in the run directory, as for G1
        return {"tag": g["tag"], "elf_sha256": elf, "gz_sha256": g["gz_sha256"], "match": True}

    def suite_env(self):
        env = clean_env(os.environ)
        for k, v in self.plan["suite"].get("env", {}).items():
            need(SUITE_ENV_RE.fullmatch(k) and k not in SUITE_RESERVED_ENV[1:], f"suite env {k} refused")
            env[k] = str(v)
        if self.plan.get("gated"):
            need(self.md_bin is not None, "the gated ELF is not installed")
            env["AA_MD_BIN"] = str(self.md_bin)
        for k, e in sorted((self.plan.get("extra_inputs") or {}).items()):
            env[k] = str((self.root / e["vm_rel"]).resolve())
        env["GMX_BIN"] = self.gmx
        env["PATH"] = "/usr/local/cuda/bin" + os.pathsep + env.get("PATH", "/usr/bin:/bin")
        return env

    def run_suite(self):
        su = self.plan["suite"]
        budget = self.remaining_s() - float(self.plan["reserve_s"])
        timeout = min(float(su["timeout_s"]), budget)
        need(not self.stop_requested, "stop requested (SIGTERM)")
        need(timeout >= SUITE_MIN_TIMEOUT_S, f"suite: only {budget:.0f} s left before the deadline")
        outd = self.work / "suite_out"
        argv = ["bash", su["script"], str((self.root / self.plan["inputs_dir"]).resolve()), str(self.work / "start.trr"),
                str(outd), self.plan["gro"]]
        self.event(event="suite_start", timeout_s=round(timeout))
        rc, wall = self.run(argv, self.root, self.work / "suite.log", env=self.suite_env(), timeout=timeout)
        self.event(event="suite_end", rc=rc, wall_s=wall)
        return {"script": su["script"], "rc": rc, "wall_s": wall, "timeout_s": round(timeout, 1),
                "timed_out": rc != 0 and wall >= 0.99 * timeout}

    def void_scan(self):
        """LYRA 1617 sec 5.6 / NEON 2026-12-20 (VOID_RULE): scan what the suite wrote, before collect(). Every VOID row
        and every suite step that exited nonzero is a problem; a VOID row keeps no throughput in the results."""
        scan = void_scan_dir(self.work / "suite_out")
        void = [r for r in scan["runs"] if r["verdict"] == "VOID"]
        for r in void[:VOID_PROBLEMS_MAX]:
            self.status["problems"].append(redact(f"VOID {r['file']}:{r['line']} {r['kind']} {r['mode']}: {r['why']}")[:240])
        if len(void) > VOID_PROBLEMS_MAX:
            self.status["problems"].append(f"VOID: {len(void) - VOID_PROBLEMS_MAX} more rows (results void_scan)")
        if scan["failed_steps"]:
            s = ", ".join(f"{k}={v}" for k, v in sorted(scan["failed_steps"].items())[:VOID_PROBLEMS_MAX])
            self.status["problems"].append(redact(f"STEP-RC: {len(scan['failed_steps'])} suite steps exited nonzero: {s}")[:400])
        self.event(event="void_scan", rows=scan["rows"], void=scan["void"], failed_steps=len(scan["failed_steps"]))
        return scan

    def collect(self):
        outd, tag = self.work / "suite_out", self.tag
        cap, minc = int(self.plan["outbox_max_bytes"]), int(self.plan["compress_min_bytes"])
        rec = {"files": 0, "bytes": 0, "skipped": [], "binaries": {}, "suite_summary": None}
        for p in sorted(x for x in outd.rglob("*") if x.is_file()) if outd.is_dir() else []:
            rel, size = p.relative_to(outd).as_posix(), p.stat().st_size
            if os.access(p, os.X_OK) and not p.name.endswith(".sh"):
                rec["binaries"][rel] = sha256_file(p)  # spec 9.5: the timed binary is the one that passed G0/G1
            if p.name == "suite_summary.json":
                try:
                    rec["suite_summary"] = read_json(p)
                except (OSError, ValueError):
                    rec["suite_summary"] = "unreadable"
            if rec["bytes"] + size > cap:
                rec["skipped"].append(rel)
                continue
            try:
                self.outbox(p, f"{tag}/{rel}", compress=size >= minc and not p.name.endswith(ALREADY_COMPRESSED))
            except BenchError:
                rec["skipped"].append(rel)
                continue
            rec["files"] += 1
            rec["bytes"] += size
        if (self.work / "suite.log").exists():
            self.outbox(self.work / "suite.log", f"{tag}/suite.log")
        return rec

    def finish_suite(self, state):
        self.telemetry_finish()
        self.results["finished_utc"] = utc_now()
        self.results["state"] = state
        self.results["problems"] = self.status["problems"]
        self.outbox_json(self.results, f"results/{self.tag}_results.json")
        if (self.state / "events.jsonl").exists():
            self.outbox(self.state / "events.jsonl", f"results/{self.tag}_events.jsonl")
        self.save(state=state, phase="finished")

    def main(self):
        try:
            self.save(phase="verify_stock")
            self.results["stock"] = self.verify_stock()
            self.results["host"] = self.host_record()
            self.power_gate()
            self.telemetry_start()
            self.save(phase="inputs")
            self.results["inputs"] = self.verify_files()
            if self.plan.get("gated"):
                self.save(phase="gated")
                self.results["gated"] = self.install_gated()
            if self.plan.get("extra_inputs"):
                self.results["extra_inputs"] = {k: e["sha256"] for k, e in sorted(self.plan["extra_inputs"].items())}
            self.save(phase="suite")
            self.results["suite"] = self.run_suite()
            self.save(phase="collect")
            self.results["void_scan"] = self.void_scan()
            self.results["collected"] = self.collect()
            self.finish_suite("done")
        except Exception as e:  # noqa: BLE001 - always leave a result + status behind
            self.status["problems"].append(redact(f"{type(e).__name__}: {e}")[:400])
            if "suite" in self.results and "void_scan" not in self.results:
                try:
                    self.results["void_scan"] = self.void_scan()
                except Exception as e2:  # noqa: BLE001
                    self.status["problems"].append(redact(f"void_scan: {type(e2).__name__}: {e2}")[:200])
            if "suite" in self.results and "collected" not in self.results:
                try:
                    self.results["collected"] = self.collect()
                except Exception as e2:  # noqa: BLE001
                    self.status["problems"].append(redact(f"collect: {type(e2).__name__}: {e2}")[:200])
            self.finish_suite("error")
        return 0 if self.status["state"] == "done" else 1


# =============================================================================================== M0-S0 step-0 refs
STEP0_SCHEMA = "vera.aa.step0/1"


def m0_cpt_start(m0_results, rows, sysk):
    """Start spec: one system's M0 equilibration checkpoint, read through its manifest-pinned NVT TPR."""
    srec = (m0_results.get("systems") or {}).get(sysk) or {}
    eq = str((srec.get("equil") or {}).get("dir") or "")
    need(re.fullmatch(re.escape(M0_ROOT) + r"(/[A-Za-z0-9_.-]+)+", eq) and ".." not in eq.split("/"),
         f"M0 equilibration dir {eq!r} is not under {M0_ROOT}")
    nvt = (srec.get("tprs") or {}).get("nvt") or {}
    trel = f"tpr/{sysk}/nvt.tpr"
    need(trel in rows and rows[trel][1] == nvt.get("sha256"), "M0 manifest and results disagree on the NVT TPR")
    natoms = int(nvt.get("natoms") or 0)
    need(natoms > 0, "M0 results carry no NVT natoms")
    return {"kind": "cpt", "system": sysk, "cpt": "../" + eq[len(M0_ROOT) + 1:] + "/leg.cpt",
            "tpr": "../outbox/" + trel, "tpr_m0_rel": trel, "tpr_sha256": rows[trel][1], "natoms": natoms,
            "frame_step": 0, "frame_time": 0.0}


def build_step0_plan(m0_plan, rows, m0_results, tool_sha256, timeout_s=600.0):
    """plan_s0.json: re-run only M0's pre-registered step-0 reference legs (NEON 2026-12-20 option A) from the M0
    state left on the VM; every M0 file it reads is pinned by the M0 manifest digest."""
    need(m0_results.get("plan_sha256") and m0_results.get("layout"), "M0 results lack the plan digest or layout")
    st0 = dict(m0_plan["step0"])
    need(st0.get("systems"), "the M0 plan has no step-0 systems")
    pins, tprs = {}, {}
    for k, sha in m0_plan["inputs"].items():
        need(k.startswith("in/") and ".." not in k.split("/"), f"bad M0 input path {k}")
        pins["../" + k] = sha
    for rel in ("results/m0_results.json",) + tuple(f"tpr/{s}/nvt.tpr" for s in st0["systems"]):
        need(rel in rows, f"{rel} is not in the M0 manifest")
        pins["../outbox/" + rel] = rows[rel][1]
    for s in st0["systems"]:
        rel = f"tpr/{s}/nvt_step0.tpr"
        tprs[s] = rows[rel][1] if rel in rows else None  # the M0 attempt's TPR: identity check only
        nvt = ((m0_results.get("systems") or {}).get(s) or {}).get("tprs", {}).get("nvt") or {}
        need(nvt.get("sha256") == rows[f"tpr/{s}/nvt.tpr"][1], f"M0 manifest and results disagree on {s} nvt.tpr")
    stock = dict(m0_plan["stock"])
    stock["dir"] = "../" + stock["dir"]
    return {"schema": STEP0_SCHEMA, "kind": "step0", "tag": "s0", "created_utc": utc_now(), "tool": "aa_bench.py",
            "tool_sha256": tool_sha256, "m0_plan_sha256": m0_results["plan_sha256"],
            "m0_results_rel": "../outbox/results/m0_results.json", "vm_pins": pins, "m0_step0_tpr_sha256": tprs,
            "step0": st0, "starts": {s: m0_cpt_start(m0_results, rows, s) for s in st0["systems"]},
            "systems": m0_plan["systems"], "flags": m0_plan["flags"],
            "tpr_expect": m0_plan["tpr_expect"], "inputs": m0_plan["inputs"], "stock": stock,
            "version_require": m0_plan["version_require"], "timeout_s": float(timeout_s), "reserve_s": 60.0}


def cmd_plan_step0(a):
    m0 = read_json(PLAN_PATH)
    man_path = LOCAL_RUN / "m0" / "MANIFEST.tsv"
    res_path = LOCAL_RUN / "m0" / "results" / "m0_results.json"
    need(man_path.is_file() and res_path.is_file(), "no local M0 manifest/results (pull M0 first)")
    rows = {}
    for line in man_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            rows[parts[0]] = (int(parts[1]), parts[2])
    res = read_json(res_path)
    need(rows.get("results/m0_results.json", (0, ""))[1] == sha256_file(res_path),
         "the local M0 results are not the manifest's")
    need(res["plan_sha256"] == sha256_file(PLAN_PATH), "the local plan_m0.json is not the plan M0 ran")
    plan = build_step0_plan(m0, rows, res, sha256_file(Path(__file__).resolve()), a.timeout_s)
    out = LOCAL_RUN / "plan_s0.json"
    write_json(out, plan)
    print(json.dumps({"plan": out.name, "sha256": sha256_file(out), "vm_pins": len(plan["vm_pins"]),
                      "systems": plan["step0"]["systems"], "timeout_s": plan["timeout_s"]}, indent=1))
    return 0


class Step0Worker(Worker):
    """M0-S0 (stock, 1-step legs only): the pre-registered _step0_for on the M0 state, from its own run root beside
    the M0 root; the M0 inputs are reached through links in <root>/in, nothing of M0 is written."""

    def __init__(self, root, deadline_utc, vcpu, *, plan_name, **kw):
        super().__init__(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
        need(self.plan.get("kind") == "step0" and self.plan.get("tag") == "s0", "not a step-0 plan")
        self.tag = "s0"
        self.m0 = (self.root / "..").resolve()
        self.m0res = None
        self.results.update(schema=STEP0_SCHEMA, kind="step0", tag="s0", state=None, starts={})

    def verify_m0_state(self):
        for s in sorted({v["dir"] for v in self.plan["systems"].values()}):
            link, target = self.root / "in" / s, self.m0 / "in" / s
            need(target.is_dir(), f"M0 inputs {s} are gone")
            if not link.is_symlink():
                need(not link.exists(), f"{link.name} exists and is not the M0 link")
                os.symlink(os.path.relpath(target, link.parent), link)
            need(link.resolve() == target.resolve(), f"in/{s} does not point at the M0 inputs")
        bad = [rel for rel, sha in sorted(self.plan["vm_pins"].items())
               if not (self.root / rel).is_file() or sha256_file(self.root / rel) != sha]
        bad += [rel for rel, sha in sorted(self.plan["inputs"].items())
                if not (self.root / rel).is_file() or sha256_file(self.root / rel) != sha]
        need(not bad, f"M0 state differs from the plan: {bad[:4]}")
        self.m0res = read_json(self.root / self.plan["m0_results_rel"])
        need(self.m0res.get("plan_sha256") == self.plan["m0_plan_sha256"], "the M0 results are from another plan")
        self.ntomp = int(self.m0res["layout"]["chosen_ntomp"])  # the GPU arms ran at M0's chosen layout
        for s in self.plan["step0"]["systems"]:
            eq = Path(self.m0res["systems"][s]["equil"]["dir"])
            need((eq / "leg.gro").is_file() and (eq / "leg.cpt").is_file(), f"M0 equilibration state of {s} is gone")
        return {"vm_pins": len(self.plan["vm_pins"]), "inputs": len(self.plan["inputs"]), "ntomp": self.ntomp,
                "m0_plan_sha256": self.plan["m0_plan_sha256"]}

    def redump_base(self, sysk):
        """The base NVT TPR's dump beside the step-0 work (dump_diff compares bodies, so a re-dump is equivalent)."""
        d = self.work / sysk
        d.mkdir(parents=True, exist_ok=True)
        tpr = self.root / f"../outbox/tpr/{sysk}/nvt.tpr"
        rc, _ = self.gmx_dump("-s", tpr, d / "nvt_dump.txt", d)
        need(rc == 0, f"gmx dump of the {sysk} base TPR failed rc={rc}")

    def tpr_identity(self):
        out = {}
        for s, m0sha in self.plan["m0_step0_tpr_sha256"].items():
            p = self.work / s / "nvt_step0" / "nvt_step0.tpr"
            new = sha256_file(p) if p.is_file() else None
            out[s] = {"identical": bool(new and new == m0sha), "sha256": new, "m0_sha256": m0sha}
        return out

    def finish_s0(self, state):
        self.telemetry_finish()
        self.results["finished_utc"] = utc_now()
        self.results["state"] = state
        self.results["problems"] = self.status["problems"]
        self.outbox_json(self.results, "results/s0_results.json")
        if (self.state / "events.jsonl").exists():
            self.outbox(self.state / "events.jsonl", "results/s0_events.jsonl")
        self.save(state=state, phase="finished")

    def main(self):
        try:
            self.save(phase="verify_stock")
            self.results["stock"] = self.verify_stock()
            self.results["host"] = self.host_record()
            self.power_gate()
            self.telemetry_start()
            self.save(phase="inputs")
            self.results["inputs"] = self.verify_m0_state()
            self.save(phase="step0")
            for s in self.plan["step0"]["systems"]:
                try:
                    self.redump_base(s)
                    self._step0_for(s, self.m0res["systems"][s])
                except BenchError as e:
                    self.results["step0"].append({"system": s, "verdict": "NOT_RUN", "why": redact(str(e))[:300]})
            self.results["tpr_identity"] = self.tpr_identity()
            self.save(phase="starts")
            for s, st in self.plan["starts"].items():
                try:
                    self.results["starts"][s] = dict(self.cpt_start_frame(st, self.work / "start" / s, f"start/{s}"),
                                                     verdict="OK")
                except BenchError as e:
                    self.results["starts"][s] = {"verdict": "NOT_RUN", "why": redact(str(e))[:300]}
            self.finish_s0("done")
        except Exception as e:  # noqa: BLE001 - always leave a result + status behind
            self.status["problems"].append(redact(f"{type(e).__name__}: {e}")[:400])
            self.finish_s0("error")
        return 0 if self.status["state"] == "done" else 1


# =============================================================================================== M4: paired timing
PAIRED_SCHEMA = "vera.aa.paired/1"
PAIRED_TAG_RE = re.compile(r"m[45][b-z]?")  # m5<x>: AA-M5-3 (the M5 gated ELF vs M0 nt)
PAIRED_CONFIG_RE = re.compile(r"(w7018|ddao)/(nvt|npt)")
ARM_SPEC_SCHEMA = "nova.aa.m4_arms/1"
PLACEHOLDER_RE = re.compile(r"\{([A-Z]+)\}")
ARG_TOKEN_RE = re.compile(r"[A-Za-z0-9_.,:=+/@{}-]{1,200}")
ENGINE_ENV_RE = re.compile(r"GMX5X_AA_[A-Z0-9_]{1,40}")
ENV_VALUE_RE = re.compile(r"[A-Za-z0-9_.,:+-]{1,64}")
DEVICE_TEST_RE = re.compile(r"src/tests/aa_[a-z0-9_]+_device_test\.cu")
DEVICE_BUILD = ["nvcc", "-std=c++17", "-O3", "-arch={ARCH}", "-Isrc", "{SRC}", "-o", "{BIN}"]  # as NOVA's suites
STDBUF = ["stdbuf", "-oL"]  # LYRA 0657 s6: line-buffered engine/device-test logs without a post-gate source edit (V6)
R_ARCHIVE = Path(os.environ.get("AA_ARCHIVE_ROOT", str(R_LAB / "aa_gpu_kernel_20261220")))  # read only here: the gated binaries and their G1 runs
GATED_RE = re.compile(r"(w7018|ddao)=(m[0-9][a-z0-9]{0,3})")
GATED_BIN_RE = re.compile(r"gated/m[0-9][a-z0-9]{0,3}_aa_md_cli\.gz")
PHYSICS_KEYS = ("water_mode", "ewald_mode", "nstlist", "prune_stride", "rlist_outer", "rlist_inner", "rlist_outer_sw",
                "natoms", "ndof", "pme_mode", "plain_step", "dt")  # LYRA 0657 V6's nine + the M3 mode keys
PME_TUNE_LINE_RE = re.compile(r"(?m)^.*(?:timed with pme grid|optimal pme grid).*$")
MDLOG_DT_RE = re.compile(r"(?m)^\s*(?:dt|delta-t)\s*=\s*([0-9.eE+-]+)\s*$")
NS_DAY_TOL = 0.005  # LYRA 0657: a printed ns/day off the recomputed one by more than 0.5% is flagged
V4_PER_30S = 22  # LYRA 0657 V4: telemetry samples per 30 s of every leg window
STOCK_REPLAY_FLAGS = {"-ntomp": 1, "-ntmpi": 1, "-pin": 1, "-nb": 1, "-pme": 1, "-pmefft": 1, "-update": 1,
                      "-bonded": 1, "-notunepme": 0, "-noconfout": 0}
# LYRA 0930 R1-R3 (a non-g2 M5-3; VERA 1122 schema): R1 re-probes -ntomp under M0's own layout-probe protocol before the
# first paired leg, R2 runs every comparator leg at R1's choice, R3 adds one GRAPH-unset sentinel per config block.
R1_ARM, R3_ARM, WARMUP_ARM = "r1_probe", "r3_sentinel", "r1_warmup"
STOCKLIKE_ARMS = ("stock", R1_ARM, R3_ARM, WARMUP_ARM)
R1_LEG_ARMS = (WARMUP_ARM, R1_ARM)
R1_WARMUP_NTOMP, R1_WARMUP_NSTEPS = 16, 100000  # LYRA 1127: M0's nt16 probe argv, only -nsteps changed; must be OK
R3_POSITION = "after_rep1"  # LYRA 1127: S E [R3] E S S E, strictly inside the block
# LYRA's aa_v7_census/1 lines (src/aa_v7_census.py 87ddcf4b): R1's L is the processing-unit count, lowered to the
# recommended max threads when the OS CPU-limit line is printed (LYRA 1127)
CENSUS_RUN_RE = re.compile(r"^Running on (\d+) nodes? with total (\d+) cores?, (\d+) processing units?"
                           r"(?:, (\d+) compatible GPUs?)?", re.M)
CENSUS_LIM_RE = re.compile(r"^\s*CPU limit set by OS:\s+([0-9.]+)\s+Recommended max number of threads:\s+(\d+)", re.M)
R1_PER_LEG_FLAGS = ("-s", "-deffnm", "-nsteps", "-ntomp", "-resetstep")


def nvml_sample():
    """One NVML reading of the telemetry fields just before or after a leg (LYRA 0657 V4); core set as fallback."""
    err = None
    for fields in (TELEMETRY_FIELDS, TELEMETRY_CORE_FIELDS):
        try:
            p = subprocess.run([NVSMI, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-i", "0"],
                               capture_output=True, text=True, timeout=30, env=nvsmi_env(), stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired) as e:
            return {"error": f"unavailable: {type(e).__name__}"}
        lines = p.stdout.strip().splitlines()
        vals = [x.strip() for x in lines[0].split(",")] if lines else []
        if p.returncode == 0 and len(vals) == len(fields):
            return {f: (v if f in ("timestamp", "pstate", "clocks_throttle_reasons.active") else num_or_none(v))
                    for f, v in zip(fields, vals)}
        err = redact(f"rc={p.returncode}: {(p.stderr or p.stdout).strip()[:160]}")
    return {"error": err}


def gated_info(tag, ens):
    """The binary that passed the gates in R: run <tag> (ELF + gz sha256) and its G1 run_summary physics fields
    (LYRA 0657 V6: M4 times exactly this ELF; the engine legs' physics fields must equal the gated G1 run's)."""
    base = R_ARCHIVE / tag / tag
    rel = f"{tag}/{tag}/bin/aa_md_cli.gz"
    gz_path = R_ARCHIVE / rel
    need(gz_path.is_file(), f"no gated binary {rel} in the R: archive")
    idx = {}
    for ln in (R_ARCHIVE / "SHA256SUMS.txt").read_text().splitlines():
        sha, _, path = ln.partition("  ")
        idx[path] = sha  # the last line of a path is its current one
    local = LOCAL_RUN / "gated" / f"{tag}_aa_md_cli.gz"  # VERA 0721: shipped, never rebuilt (tmpxft_<pid>)
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    shutil.copyfile(gz_path, part)
    os.replace(part, local)
    gz_sha = sha256_file(local)
    need(idx.get(rel) == gz_sha == sha256_file(gz_path),
         f"the gated binary {rel} is not the archived bytes (R: index {str(idx.get(rel))[:16]}, copy {gz_sha[:16]})")
    h = hashlib.sha256()
    with gzip.open(local, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    g1 = next((base / d / "run_summary.json" for d in (f"g1_{ens}", "g1_nve") if (base / d / "run_summary.json").is_file()),
              None)
    need(g1 is not None, f"no G1 run_summary.json in R: run {tag}")
    rs = read_json(g1)
    return {"tag": tag, "elf_sha256": h.hexdigest(), "gz_sha256": gz_sha, "local": f"gated/{local.name}",
            "vm_rel": f"gated/{local.name}", "g1_rel": g1.relative_to(R_ARCHIVE).as_posix(),
            "physics": {k: rs[k] for k in PHYSICS_KEYS if k in rs}}


# LYRA aa_m4_score v1.0 (0740 sec 4): every leg's output cadence; V6 needs one identical dict per config, no nulls.
CADENCE_KEYS = ("nstcalcenergy", "nstenergy", "nstlog", "nsttcouple", "nstcomm", "xtc_group", "xtc_every")
CADENCE_INT = ("nstcalcenergy", "nstenergy", "nstlog", "nsttcouple", "nstcomm")
MDLOG_PARAM_RE = {k: re.compile(r"^\s+" + re.escape(k) + r"\s+=\s+(-?\d+)\s*$", re.M)
                  for k in CADENCE_INT + ("nstxout-compressed",)}
ENGINE_CADENCE_FLAGS = {k: "--" + k for k in CADENCE_INT}  # aa_md_cli.cu: the last occurrence of a flag wins
ENGINE_XTC_FLAG = "--solute-xtc-every"  # aa_md_cli.cu: default 0 = no XTC
MDP_XTC_GRPS_RE = re.compile(r"^\s*(?:compressed[-_]x[-_]grps|xtc[-_]grps)\s*=\s*([^\s;]+)", re.M | re.I)


def mdlog_cadence(text, xtc_group):
    """A stock leg's output cadence from its own md.log parameter block. md.log does not name the xtc group: it is the
    pinned md.mdp's compressed-x-grps (from the plan) when nstxout-compressed > 0, else "none". Missing -> null."""
    out = {}
    for k in CADENCE_INT:
        m = MDLOG_PARAM_RE[k].search(text or "")
        out[k] = int(m.group(1)) if m else None
    m = MDLOG_PARAM_RE["nstxout-compressed"].search(text or "")
    every = int(m.group(1)) if m else None
    out["xtc_every"] = every
    out["xtc_group"] = None if every is None else ((xtc_group or None) if every > 0 else "none")
    return out


def argv_cadence(argv, xtc_group):
    """An engine leg's output cadence from the argv it ran. An absent --nst* flag is null (the arm must state it); an
    absent --solute-xtc-every is 0 (the engine writes no XTC); the engine's XTC group is its solute, named in the plan
    only after plan-paired proved it equals the stock group."""
    argv = [str(x) for x in argv]

    def val(flag):
        idx = [i for i, x in enumerate(argv) if x == flag]
        if not idx:
            return None
        i = idx[-1]
        return int(argv[i + 1]) if i + 1 < len(argv) and re.fullmatch(r"-?\d+", argv[i + 1]) else None
    out = {k: val(f) for k, f in ENGINE_CADENCE_FLAGS.items()}
    every = val(ENGINE_XTC_FLAG) if ENGINE_XTC_FLAG in argv else 0
    out["xtc_every"] = every
    out["xtc_group"] = None if every is None else ((xtc_group or None) if every > 0 else "none")
    return out


XTC_MAGIC = 1995
CADENCE_C3_NOTE = ("argv is evidence of the engine cadence only because aa_md_cli.cu's bench-mode rewrite (nstcalcenergy"
                   " or nstenergy 100 -> 1000; a missing --nstlog defaults to nstenergy) cannot fire at this reference:"
                   " the guard is exact equality with the stock md.log, no default fill-in (LYRA 0752 C3)")


def xtc_head(path):
    """LYRA 0752 C2: (natoms, first step, error) from a leg's own XTC first frame header, struct >iii = (1995, natoms,
    step). No file: (None, None, None); an unreadable or foreign header: (None, None, why)."""
    path = Path(path)
    if not path.is_file():
        return None, None, None
    try:
        with open(path, "rb") as f:
            magic, natoms, step = struct.unpack(">iii", f.read(12))
    except (OSError, struct.error) as e:
        return None, None, f"unreadable XTC header: {type(e).__name__}"
    if magic != XTC_MAGIC:
        return None, None, f"XTC magic {magic} != {XTC_MAGIC}"
    return natoms, step, None


def cadence_same(legs):
    """Worker mirror of LYRA V6's cadence clause plus LYRA 0752 C2: every run leg of a config records the same cadence
    (no nulls) and the same XTC observation (natoms, first step), and each observation agrees with its own cadence
    (a file iff xtc_every > 0, readable)."""
    run = [x for x in legs if x.get("t0") is not None]
    cads = {json.dumps(x.get("cadence"), sort_keys=True) for x in run}
    obs = {(x.get("xtc_natoms"), x.get("xtc_first_step")) for x in run}
    agree = all(not x.get("xtc_error") and ((((x.get("cadence") or {}).get("xtc_every") or 0) > 0)
                                            == (x.get("xtc_natoms") is not None)) for x in run)
    return bool(run) and len(cads) == 1 and len(obs) == 1 and agree and all(
        isinstance(x.get("cadence"), dict) and all(x["cadence"].get(k) is not None for k in CADENCE_KEYS) for x in run)


def tz_offset(env=None):
    """`date +%z` (LYRA 0752 C4: aa_m4_score reads the nvidia-smi timestamps as UTC)."""
    try:
        p = subprocess.run(["date", "+%z"], capture_output=True, text=True, timeout=10, env=env,
                           stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.strip() or None


def iso_utc(t):
    """An epoch second as the ISO 8601 UTC instant (microseconds) LYRA's scorer reads as t0_utc / t1_utc."""
    return datetime.fromtimestamp(float(t), timezone.utc).isoformat(timespec="microseconds")


def r_archive_index():
    idx = {}
    for ln in (R_ARCHIVE / "SHA256SUMS.txt").read_text().splitlines():
        sha, _, path = ln.partition("  ")
        idx[path] = sha  # the last line of a path is its current one
    return idx


def m0_input(m0, sysk, name):
    """A pinned M0 input file (local copy), checked against the M0 plan's sha256."""
    rel = f"in/{sysk}/{name}"
    path = LOCAL_INPUTS / sysk / name
    need(path.is_file() and sha256_file(path) == (m0.get("inputs") or {}).get(rel), f"{rel} is not the M0-pinned input")
    return path


def stock_cadence_ref(leg, sysk, m0):
    """The M4 cadence reference: the M0 nt leg's own md.log on R: (index-checked; what stock mdrun ran with), plus the
    pinned md.mdp's xtc group (md.log does not print it)."""
    rel = f"m0/legs/{leg['id']}/leg.log.gz"
    path = R_ARCHIVE / rel
    idx = r_archive_index()
    need(path.is_file() and idx.get(rel) == sha256_file(path), f"the M0 md.log {rel} is not vouched for by the R: index")
    text = gzip.decompress(path.read_bytes()).decode(errors="replace")
    mdp = m0_input(m0, sysk, "md.mdp")
    grps = MDP_XTC_GRPS_RE.findall(mdp.read_text())
    group = grps[-1] if grps else "System"  # gmx: no compressed-x-grps writes the whole system
    ref = mdlog_cadence(text, group)
    need(all(ref[k] is not None for k in CADENCE_KEYS), f"the M0 md.log {rel} lacks cadence fields: {ref}")
    return ref, {"m0_mdlog": rel, "m0_mdlog_sha256": idx[rel], "md_mdp_sha256": sha256_file(mdp)}


def solute_xtc_proof(sysk, m0, group):
    """The engine writes its solute (residue names with neither SOL nor WAT, aa_gro_top_loader.hpp) as the XTC; the
    stock writes the md.mdp group. They are one output iff the ndx group is atoms 1..n and those are exactly the gro's
    non-water atoms (checked on the M0-pinned inputs)."""
    sysd = (m0.get("systems") or {}).get(sysk) or {}
    need(sysd.get("gro") and sysd.get("ndx"), f"{sysk}: the stock writes the XTC group {group} but M0 pins no gro/ndx"
                                              " to prove it is the engine's solute")
    gro_p, ndx_p = m0_input(m0, sysk, sysd["gro"]), m0_input(m0, sysk, sysd["ndx"])
    groups, name = {}, None
    for ln in ndx_p.read_text().splitlines():
        s = ln.strip()
        if s.startswith("[") and s.endswith("]"):
            name = s[1:-1].strip()
            groups[name] = []
        elif name is not None and s:
            groups[name] += [int(x) for x in s.split()]
    atoms = groups.get(group) or []
    lines = gro_p.read_text().splitlines()
    n = int(lines[1].split()[0])
    solute = [i + 1 for i, ln in enumerate(lines[2:2 + n]) if "SOL" not in ln[5:10] and "WAT" not in ln[5:10]]
    need(atoms and atoms == list(range(1, len(atoms) + 1)) and atoms == solute,
         f"{sysk}: the stock XTC group {group} ({len(atoms)} atoms) is not the engine's solute ({len(solute)} atoms);"
         " the arms would not write the same output")
    return {"group": group, "ndx": sysd["ndx"], "ndx_sha256": sha256_file(ndx_p), "gro": sysd["gro"],
            "gro_sha256": sha256_file(gro_p), "first_atom": 1, "last_atom": len(atoms)}


def recompute_ns_day(rec):
    """ns/day = measured steps x dt / measured wall (LYRA 0657), and the printed value's relative difference."""
    ms, dt, mw = rec.get("measured_steps"), rec.get("dt"), rec.get("measured_wall_s")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in (ms, dt, mw)):
        return None, None
    nsd = float(ms) * float(dt) / float(mw) * 86.4
    pr = rec.get("ns_day")
    return round(nsd, 3), (round(abs(float(pr) - nsd) / nsd, 5) if isinstance(pr, (int, float)) else None)


def fill_placeholders(tok, vals):
    def sub(m):
        need(m.group(1) in vals, f"unknown placeholder {{{m.group(1)}}}")
        return str(vals[m.group(1)])
    return PLACEHOLDER_RE.sub(sub, tok)


def check_tokens(argv, allowed, what):
    need(isinstance(argv, list) and argv and all(isinstance(x, str) and ARG_TOKEN_RE.fullmatch(x) for x in argv),
         f"{what}: argv must be plain string tokens (no spaces or shell syntax)")
    bad = sorted({m for x in argv for m in PLACEHOLDER_RE.findall(x)} - set(allowed))
    need(not bad, f"{what}: placeholders {bad} not allowed (only {sorted(allowed)})")


def stock_replay_flags(argv):
    """The M0 baseline leg's mdrun flags without the per-leg ones (-s, -deffnm, -nsteps, -resetstep), verbatim."""
    need(list(argv[:2]) == ["gmx", "mdrun"], "the M0 leg is not a gmx mdrun leg")
    out, i = [], 2
    while i < len(argv):
        f = argv[i]
        if f in ("-s", "-deffnm", "-nsteps", "-resetstep"):
            i += 2
            continue
        need(f in STOCK_REPLAY_FLAGS, f"M0 leg flag {f} is not replayable")
        n = STOCK_REPLAY_FLAGS[f]
        out += [str(x) for x in argv[i:i + 1 + n]]
        i += 1 + n
    need("-notunepme" in out and "-noconfout" in out and "-ntomp" in out, "the M0 leg is not an nt (-notunepme) leg")
    return out


def flag_value(flags, name):
    """The token after the last occurrence of name in a flag list (mdrun: the last occurrence wins)."""
    idx = [i for i, x in enumerate(flags) if x == name]
    need(idx and idx[-1] + 1 < len(flags), f"no {name} value in {flags}")
    return str(flags[idx[-1] + 1])


def replace_ntomp(flags, n):
    """R2: the comparator's replayed M0 flags with only the -ntomp value replaced (every occurrence)."""
    out = [str(x) for x in flags]
    idx = [i for i, x in enumerate(out) if x == "-ntomp"]
    need(idx and all(i + 1 < len(out) for i in idx), f"no -ntomp value in {flags}")
    for i in idx:
        out[i + 1] = str(int(n))
    return out


def mdlog_census(text):
    """The md.log 'Running on' and OS CPU-limit lines (aa_v7_census/1: one distinct value each, re.M) and the L they
    give R1 (LYRA 1127): processing units, lowered to the recommended max threads when the CPU-limit line is printed."""
    runs = []
    for m in CENSUS_RUN_RE.finditer(text or ""):
        v = tuple(int(x) if x is not None else None for x in m.groups())
        if v not in runs:
            runs.append(v)
    lims = []
    for m in CENSUS_LIM_RE.finditer(text or ""):
        v = (m.group(1), int(m.group(2)))
        if v not in lims:
            lims.append(v)
    out = {"running_on": None, "cpu_limit": None, "L": None, "problems": []}
    if len(runs) == 1:
        out["running_on"] = dict(zip(("nodes", "cores", "processing_units", "compatible_gpus"), runs[0]))
    else:
        out["problems"].append("running_on " + ("missing" if not runs else "conflict"))
    if len(lims) == 1:
        out["cpu_limit"] = {"cpu_limit_os": lims[0][0], "recommended_max_threads": lims[0][1]}
    elif lims:
        out["problems"].append("cpu_limit conflict")
    if out["running_on"] and len(lims) <= 1:
        L = int(out["running_on"]["processing_units"])
        out["L"] = min(L, out["cpu_limit"]["recommended_max_threads"]) if out["cpu_limit"] else L
    return out


def r1_from_m0(m0res, m0, rows):
    """LYRA 0930/1127 R1: M0's own layout-probe legs, copied from M0's results (never retyped). Every probe argv is
    kept verbatim (the worker frees only the -s value); the four legs must be identical but for -ntomp, GRAPH unset,
    PME tuning on. The warm-up is M0's nt16 probe argv with only the -nsteps value changed (100000)."""
    probes = [x for x in m0res.get("legs", []) if x.get("kind") == "probe"]
    need(probes, "M0 has no layout-probe legs")
    lay = m0res.get("layout") or {}

    def split(leg):
        argv = [str(x) for x in leg.get("argv") or []]
        need(argv[:2] == ["gmx", "mdrun"], f"M0 probe leg {leg.get('id')} is not a gmx mdrun leg")
        flags, vals, i = [], {}, 2
        while i < len(argv):
            if argv[i] in R1_PER_LEG_FLAGS:
                need(i + 1 < len(argv) and argv[i] not in vals, f"M0 probe leg {leg.get('id')}: bad {argv[i]}")
                vals[argv[i]] = argv[i + 1]
                i += 2
                continue
            flags.append(argv[i])
            i += 1
        need(all(k in vals for k in R1_PER_LEG_FLAGS), f"M0 probe leg {leg.get('id')} lacks a per-leg flag")
        need(vals["-deffnm"] == "leg", f"M0 probe leg {leg.get('id')}: -deffnm is not leg")
        return argv, flags, vals
    argv0, flags0, vals0 = split(probes[0])
    m0_argv = {}
    for leg in probes:
        argv, f, v = split(leg)
        need(f == flags0 and v["-nsteps"] == vals0["-nsteps"] and v["-resetstep"] == vals0["-resetstep"]
             and v["-s"] == vals0["-s"] and leg.get("tpr_sha256") == probes[0].get("tpr_sha256")
             and int(v["-ntomp"]) == int(leg.get("ntomp") if leg.get("ntomp") is not None else v["-ntomp"])
             and [t for t in argv if t != v["-ntomp"]] == [t for t in argv0 if t != vals0["-ntomp"]],
             f"M0 probe leg {leg.get('id')} differs from {probes[0].get('id')} beyond -ntomp")
        need(not (leg.get("env") or {}), f"M0 probe leg {leg.get('id')} did not run with GMX_CUDA_GRAPH unset")
        need(leg.get("system") == probes[0].get("system") and leg.get("ens") == probes[0].get("ens"),
             "M0's probe legs ran different systems")
        need(v["-ntomp"] not in m0_argv, f"two M0 probe legs ran -ntomp {v['-ntomp']}")
        m0_argv[str(int(v["-ntomp"]))] = argv
    need("-notunepme" not in flags0, "M0's probe legs ran with -notunepme: R1 replays tuned probes only (LYRA 0930)")
    need(all(f in STOCK_REPLAY_FLAGS for f in flags0 if f.startswith("-")), f"M0 probe flags not replayable: {flags0}")
    sysk, ens, name = probes[0]["system"], probes[0]["ens"], Path(vals0["-s"]).name
    need(re.fullmatch(r"[a-z0-9_]{1,40}\.tpr", name) is not None, f"bad M0 probe TPR name {name}")
    rel = f"tpr/{sysk}/{name}"
    need(rows.get(rel, (0, None))[1] == probes[0].get("tpr_sha256"), f"the M0 manifest's {rel} is not the TPR M0's probe ran")
    cands = [int(c) for c in (lay.get("candidates") or m0.get("ntomp_candidates") or [])]
    need(cands and sorted(set(cands)) == sorted(cands) and all(1 <= c <= 256 for c in cands), "bad R1 candidates")
    need(sorted(int(c) for c in m0_argv) == sorted(cands), "M0's probe legs are not its layout candidates")
    tie = float((m0.get("probe") or {}).get("tie_frac", 0.02))
    need(0.0 < tie < 0.1, "bad R1 tie fraction")
    need(str(R1_WARMUP_NTOMP) in m0_argv, f"M0 has no nt{R1_WARMUP_NTOMP} probe leg for the R1 warm-up")
    wargv = list(m0_argv[str(R1_WARMUP_NTOMP)])
    wargv[wargv.index("-nsteps") + 1] = str(R1_WARMUP_NSTEPS)
    rates = {int(c): float(v) for c, v in (lay.get("ns_day") or {}).items() if isinstance(v, (int, float))}
    startup = float(m0.get("startup_s", 7.0))

    def est(nsteps, c):  # M0's measured rate at that -ntomp, + startup (dt 0.002 ps)
        return round(nsteps / (rates[c] / 86400.0 * 1000.0 / 0.002) + startup, 1) if rates.get(c) else None
    nst = int(vals0["-nsteps"])
    ests = {str(c): est(nst, c) for c in cands}
    ests["warmup"] = est(R1_WARMUP_NSTEPS, R1_WARMUP_NTOMP)
    r1 = {"system": sysk, "ens": ens, "tpr": f"../work/{sysk}/{name}", "tpr_m0_rel": rel,
          "tpr_sha256": probes[0]["tpr_sha256"], "m0_probe_legs": [x["id"] for x in probes],
          "m0_layout": {"ns_day": lay.get("ns_day"), "chosen_ntomp": lay.get("chosen_ntomp")},
          "m0_argv": m0_argv, "flags": flags0, "env": {}, "nsteps": nst, "resetstep": int(vals0["-resetstep"]),
          "candidates": cands, "tie_frac": tie,
          "rule": lay.get("rule") or f"fastest; within {tie:.0%} of it the fewest threads",
          "logical_cpus_rule": "L = md.log processing units, lowered to the recommended max threads when the OS "
                               "CPU-limit line is printed (aa_v7_census/1 lines; L from the warm-up's md.log)",
          "est_s_m0": ests}
    warm = {"arm": WARMUP_ARM, "ntomp": R1_WARMUP_NTOMP, "nsteps": R1_WARMUP_NSTEPS,
            "resetstep": int(vals0["-resetstep"]),
            "m0_probe_leg": next(x["id"] for x in probes if int(x["ntomp"] if x.get("ntomp") is not None else
                                                                split(x)[2]["-ntomp"]) == R1_WARMUP_NTOMP),
            "argv": wargv, "env": {}, "must_be_ok": True, "in_choice": False}
    return r1, warm


def cmd_plan_paired(a):
    """plan_<tag>.json for M4 (NEON ruling (b), 2026-12-20): one interleaved same-boot paired timing. Per configuration
    the stock arm replays the M0 baseline nt leg (argv + env; only -nsteps/-resetstep shortened) and the engine arm runs
    NOVA's pinned bench argv; arms alternate ABBA by rep; the worker holds a hard stock-seconds budget."""
    need(PAIRED_TAG_RE.fullmatch(a.tag), "tag must be m4 or m5 (a re-run: m4b..m5z)")
    m0 = read_json(PLAN_PATH)
    man_path, res_path = LOCAL_RUN / "m0" / "MANIFEST.tsv", LOCAL_RUN / "m0" / "results" / "m0_results.json"
    need(man_path.is_file() and res_path.is_file(), "no local M0 manifest/results (pull M0 first)")
    rows = {}
    for line in man_path.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) == 3:
            rows[parts[0]] = (int(parts[1]), parts[2])
    m0res = read_json(res_path)
    need(re.fullmatch(r"src/aa_m[45]_[a-z0-9_]+\.json", a.engine_spec or "") and (ROOT / a.engine_spec).is_file(),
         f"--engine-spec {a.engine_spec!r} is not an existing src/aa_m4_<name>.json or src/aa_m5_<name>.json")
    spec = read_json(ROOT / a.engine_spec)
    need(spec.get("schema") == ARM_SPEC_SCHEMA, f"the engine spec schema is not {ARM_SPEC_SCHEMA}")
    need("build" not in spec, "the arm spec takes no build: M4 times the gated ELFs themselves (a rebuild embeds a"
                              " new nvcc tmpxft_<pid> and is never the gated binary)")
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    need(configs and len(set(configs)) == len(configs) and all(PAIRED_CONFIG_RE.fullmatch(c) for c in configs),
         "--configs is a comma list of <w7018|ddao>/<nvt|npt>, each once")
    need(1 <= a.reps <= 5, "--reps is 1..5")
    need(0 < a.stock_resetstep < a.stock_nsteps <= 1_000_000, "need 0 < --stock-resetstep < --stock-nsteps <= 1e6")
    need(30.0 <= a.stock_budget_s <= 1800.0 and 10.0 <= a.stock_est_s <= a.stock_budget_s,
         "--stock-budget-s is 30..1800 and --stock-est-s 10..budget")
    need(100 <= a.telemetry_ms <= 60000, "--telemetry-ms is outside 100..60000")
    need(1.0 <= a.min_window_s <= 600.0, "--min-window-s is outside 1..600")
    need(a.stock_target_window_s == 0.0 or a.min_window_s <= a.stock_target_window_s <= 120.0,
         "--stock-target-window-s is 0 (fixed -nsteps) or --min-window-s..120")
    need(a.stock_nsteps - a.stock_resetstep >= a.stock_min_measured >= 1000,
         f"stock legs measure {a.stock_nsteps - a.stock_resetstep} steps < --stock-min-measured {a.stock_min_measured}")
    need(a.order in ("blocked", "interleaved"), "--order is blocked or interleaved")
    if a.host_reprobe:  # LYRA 0930 R1-R3 (VERA 1122 schema + LYRA 1127 amendments)
        need(a.tag.startswith("m5"), "R1-R3 are pre-registered for M5-3 (LYRA 0930): m5 tags only")
        need(a.order == "blocked", "R3 sentinels sit inside each config's block: --host-reprobe needs --order blocked")
        need(a.reps >= 2, "the R3 sentinel must sit strictly inside each block (after rep 1): --reps >= 2")
        need(not a.stock_target_window_s, "LYRA 1127 R3: the sentinel's argv equals every stock leg's argv, so the "
                                          "stock -nsteps stays fixed (no --stock-target-window-s)")
    gmap = {}
    for x in (a.gated or "").split(","):
        m = GATED_RE.fullmatch(x.strip())
        need(m is not None and m.group(1) not in gmap, f"--gated is <system>=<R: run tag>, each system once: {x!r}")
        gmap[m.group(1)] = m.group(2)
    need(R_ARCHIVE.is_dir(), "the R: archive is not mounted")
    dtests = [x.strip() for x in (a.device_tests or "").split(",") if x.strip()]
    need(len(set(dtests)) == len(dtests) and all(DEVICE_TEST_RE.fullmatch(x) and (ROOT / x).is_file() for x in dtests),
         "--device-tests is a comma list of existing src/tests/aa_<name>_device_test.cu, each once")
    stock_arms, engine_arms, starts, gros, inputs, gated = {}, {}, {}, {}, {}, {}
    cadence = {}
    for c in configs:
        sysk, ens = c.split("/")
        leg = next((x for x in m0res.get("legs", []) if x.get("kind") == "formal" and x.get("verdict") == "OK"
                    and x.get("arm") == "nt" and x.get("system") == sysk and x.get("ens") == ens), None)
        need(leg is not None, f"M0 has no OK formal nt leg for {c}")
        tpr_rel = f"tpr/{sysk}/{ens}.tpr"
        need(rows.get(tpr_rel, (0, None))[1] == leg.get("tpr_sha256"),
             f"the M0 manifest's {tpr_rel} is not the TPR the nt leg ran")
        env = dict(leg.get("env") or {})
        need(all(k.startswith("GMX_") and not k.startswith("GMX5X") and ENV_VALUE_RE.fullmatch(str(v))
                 for k, v in env.items()), f"the M0 nt leg env of {c} is not replayable")
        stock_arms[c] = {"tpr": f"../work/{sysk}/{ens}.tpr", "tpr_sha256": leg["tpr_sha256"],
                         "flags": stock_replay_flags(leg["argv"]), "env": {k: str(v) for k, v in env.items()},
                         "m0_leg": leg["id"], "m0_ns_day": leg.get("ns_day")}
        arm = (spec.get("arms") or {}).get(c)
        need(isinstance(arm, dict), f"the engine spec has no arm for {c}")
        check_tokens(arm.get("argv"), {"MD", "INDIR", "GRO", "START", "OUT"}, f"engine arm {c}")
        need(arm["argv"][0] == "{MD}", f"engine arm {c} must run {{MD}}")
        aenv = arm.get("env") or {}
        need(isinstance(aenv, dict) and all(ENGINE_ENV_RE.fullmatch(k) and ENV_VALUE_RE.fullmatch(str(v))
                                            for k, v in aenv.items()), f"engine arm {c}: env must be GMX5X_AA_*=plain")
        tmo = float(arm.get("timeout_s", 300))
        need(30.0 <= tmo <= 900.0, f"engine arm {c}: timeout_s is outside 30..900")
        engine_arms[c] = {"argv": list(arm["argv"]), "env": {k: str(v) for k, v in aenv.items()}, "timeout_s": tmo}
        need(sysk in gmap, f"--gated names no gated run for {sysk}")
        gated[c] = gated_info(gmap[sysk], ens)
        ref, src = stock_cadence_ref(leg, sysk, m0)  # LYRA 0740 V6: identical output cadence in both arms
        need(ref["nstcalcenergy"] != 100 and ref["nstenergy"] != 100,
             f"{c}: the stock reference has nstcalcenergy/nstenergy 100, which aa_md_cli.cu's bench mode rewrites to"
             " 1000: the engine argv would not be evidence of its cadence (LYRA 0752 C3)")
        proof = solute_xtc_proof(sysk, m0, ref["xtc_group"]) if ref["xtc_every"] > 0 else None
        if proof:  # LYRA 0752 C1: the proof read the very gro bytes the engine's --gro names
            av = [str(x) for x in arm["argv"]]
            gi = [i for i, x in enumerate(av) if x == "--gro"]
            need(gi and gi[-1] + 1 < len(av) and av[gi[-1] + 1] == "{GRO}",
                 f"engine arm {c}: the XTC group proof needs the engine to load --gro {{GRO}} ({proof['gro']})")
            proof.update(engine_gro="{GRO}", result="the ndx group is the engine's solute (atoms 1..n)")
        egroup = proof["group"] if proof else "none"  # no XTC at the reference: the engine arm must write none
        ecad = argv_cadence(arm["argv"], egroup)
        cdiff = sorted(k for k in CADENCE_KEYS if ecad.get(k) != ref.get(k))
        need(not cdiff, f"engine arm {c}: output cadence differs from the M0 stock md.log on {cdiff} (engine "
                        f"{ {k: ecad[k] for k in cdiff} }, stock { {k: ref[k] for k in cdiff} }): LYRA V6")
        stock_arms[c]["xtc_group"] = ref["xtc_group"] if ref["xtc_every"] > 0 else "none"
        engine_arms[c]["xtc_group"] = egroup
        cadence[c] = {"ref": ref, **src, "xtc_proof": proof, "note": CADENCE_C3_NOTE}
        if sysk not in starts:
            starts[sysk] = m0_cpt_start(m0res, rows, sysk)
            gros[sysk] = (m0.get("systems", {}).get(sysk) or {}).get("gro") or f"{sysk}.gro"
            inputs.update({f"../{k}": v for k, v in m0["inputs"].items() if k.startswith(f"in/{sysk}/")})
            need(f"../in/{sysk}/{gros[sysk]}" in inputs, f"the M0 plan pins no {sysk} inputs ({gros[sysk]})")
    legs = []

    def push(c, arm, r, **extra):
        k = len(legs) + 1
        tail = f"nt{extra['ntomp']}" if arm in (R1_ARM, WARMUP_ARM) else f"r{r}"
        legs.append({"order_index": k, "id": f"{k:03d}_{c.replace('/', '_')}_{arm}_{tail}", "config": c, "arm": arm,
                     "rep": r, **extra})

    def add(c, r):  # ABBA by rep within a configuration
        for arm in (("stock", "engine") if r % 2 else ("engine", "stock")):
            push(c, arm, r)
    host = None
    if a.host_reprobe:  # LYRA 0930/1127: warm-up, R1 probes, then the blocks, each with its R3 sentinel after rep 1
        r1, warm = r1_from_m0(m0res, m0, rows)
        r1c = f"{r1['system']}/{r1['ens']}"
        push(r1c, WARMUP_ARM, 0, ntomp=warm["ntomp"])  # unscored, must be OK (LYRA 1127)
        for c_n in r1["candidates"]:
            push(r1c, R1_ARM, 0, ntomp=c_n)
        host = {"rules": "LYRA 0930 R1-R3", "schema": "VERA 1122 + LYRA 1127", "r1": r1, "warmup": warm,
                "r3": {"per_config": 1, "position": R3_POSITION, "env_unset": ["GMX_CUDA_GRAPH"]}}
    if a.order == "blocked":  # NEON + LYRA 0702: every rep of the first config, then the next (a short budget costs
        for c in configs:      # only the last config its legs)
            for r in range(1, a.reps + 1):
                add(c, r)
                if host and r == 1:  # LYRA 1127: S E [R3] E S S E, strictly inside the block
                    push(c, R3_ARM, 0)
    else:
        for r in range(1, a.reps + 1):
            for c in configs:
                add(c, r)
    rels = include_closure(("src/aa_md_cli.cu", *dtests), root=ROOT) + [a.engine_spec]  # ROOT at call time
    files = [{"rel": r, "sha256": sha256_file(ROOT / r), "size": (ROOT / r).stat().st_size} for r in sorted(set(rels))]
    stock = dict(m0["stock"])
    stock["dir"] = "../" + stock["dir"]
    plan = {"schema": PAIRED_SCHEMA, "kind": "paired", "tag": a.tag, "created_utc": utc_now(), "tool": "aa_bench.py",
            "tool_sha256": sha256_file(Path(__file__).resolve()), "files": files, "inputs": inputs, "starts": starts,
            "gros": gros, "stock": stock, "version_require": m0["version_require"], "arch": a.arch,
            "engine": {"spec": a.engine_spec, "arms": engine_arms},
            "device_tests": [{"src": x, "name": Path(x).stem} for x in dtests], "device_build": list(DEVICE_BUILD),
            "device_timeout_s": 60.0, "min_window_s": float(a.min_window_s),
            "stock_arms": stock_arms, "stock_nsteps": int(a.stock_nsteps), "stock_resetstep": int(a.stock_resetstep),
            "stock_budget_s": float(a.stock_budget_s), "stock_est_s": float(a.stock_est_s),
            "stock_target_window_s": float(a.stock_target_window_s), "stock_min_measured": int(a.stock_min_measured),
            "order": a.order, "gated": gated, "cadence": cadence, "legs": legs,
            **({"host_reprobe": host} if host else {}),
            "timeout_s": float(a.timeout_s), "reserve_s": 120.0,
            "telemetry": {"period_ms": int(a.telemetry_ms), "required": True},
            "compress_min_bytes": 1 << 20, "outbox_max_bytes": 3 << 30}
    out = LOCAL_RUN / f"plan_{a.tag}.json"
    write_json(out, plan)
    print(json.dumps({"plan": out.name, "sha256": sha256_file(out), "files": len(files), "configs": configs,
                      "reps": a.reps, "legs": len(legs), "stock_legs": sum(x["arm"] == "stock" for x in legs),
                      "r1_legs": sum(x["arm"] == R1_ARM for x in legs), "r3_legs": sum(x["arm"] == R3_ARM for x in legs),
                      "warmup_legs": sum(x["arm"] == WARMUP_ARM for x in legs),
                      "r1_est_s_m0": (host or {}).get("r1", {}).get("est_s_m0"),
                      "stock_budget_s": plan["stock_budget_s"], "order": a.order,
                      "gated": {c: g["elf_sha256"][:16] for c, g in gated.items()}}, indent=1))
    return 0


class PairedWorker(Worker):
    """M4: interleaved same-boot paired timing. Stock legs replay the M0 nt leg (shortened) inside a hard
    stock-seconds budget (a stock leg is skipped when the budget cannot hold it, and its timeout is what is left);
    engine legs run NOVA's bench argv on each config's gated ELF, shipped from R: and checked before any leg (a
    rebuild is never the gated binary); one telemetry stream covers both arms and is cut into per-leg windows."""

    def __init__(self, root, deadline_utc, vcpu, *, plan_name, **kw):
        super().__init__(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
        self.tag = self.plan["tag"]
        need(self.plan.get("kind") == "paired" and PAIRED_TAG_RE.fullmatch(self.tag or ""), "not a paired plan")
        self.stock_used_s = 0.0
        self.starts = {}
        self.mds = {}
        self.r1_ntomp, self.r1_source = None, None  # LYRA 0930 R1: set before the first paired leg
        self.r1_census = None  # the warm-up md.log census that gives R1's L (LYRA 1127)
        self.results = {"schema": PAIRED_SCHEMA, "tag": self.tag, "plan_sha256": sha256_file(self.root / "in" / plan_name),
                        "state": None, "legs": [], "stock_seconds": 0.0}

    def verify_files(self):
        p = self.plan
        bad = [f["rel"] for f in p["files"]
               if not (self.root / f["rel"]).is_file() or sha256_file(self.root / f["rel"]) != f["sha256"]]
        bad += [rel for rel, sha in sorted(p["inputs"].items())
                if not (self.root / rel).is_file() or sha256_file(self.root / rel) != sha]
        bad += [sa["tpr"] for sa in p["stock_arms"].values()
                if not (self.root / sa["tpr"]).is_file() or sha256_file(self.root / sa["tpr"]) != sa["tpr_sha256"]]
        r1 = (p.get("host_reprobe") or {}).get("r1")
        if r1 and (not (self.root / r1["tpr"]).is_file() or sha256_file(self.root / r1["tpr"]) != r1["tpr_sha256"]):
            bad.append(r1["tpr"])
        need(not bad, f"staged files differ from the plan: {bad[:4]}")
        out = {"files": len(p["files"]), "inputs": len(p["inputs"]), "starts": {}, "input_sets": {}}
        for sysk in sorted(p["starts"]):  # LYRA 0657 s6: the input-set sha of the engine's --dir files
            d = (self.root / f"../in/{sysk}").resolve()
            lines = sorted(f"{q.relative_to(d).as_posix()}\t{sha256_file(q)}" for q in d.rglob("*") if q.is_file())
            out["input_sets"][sysk] = {"sha256": hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest(),
                                       "files": len(lines)}
        for sysk, st in sorted(p["starts"].items()):
            out["starts"][sysk] = self.cpt_start_frame(st, self.work / f"start_{sysk}", f"{self.tag}/start_{sysk}")
            self.starts[sysk] = self.work / f"start_{sysk}" / "start.trr"
        return out

    def engine_env(self, extra=None):
        env = clean_env(os.environ)
        env["PATH"] = "/usr/local/cuda/bin" + os.pathsep + env.get("PATH", "/usr/bin:/bin")
        env.update(extra or {})
        return env

    def install_gated(self):
        """LYRA 0657 V6: M4 times exactly the ELF that passed the gates on each system. Each config's gated gz (staged
        from the R: archive) is unpacked and its ELF digest checked before a single leg or stock second; any
        mismatch refuses the run. The timed binaries travel with the M4 pull (LYRA A2 H7)."""
        gated = self.plan.get("gated") or {}
        need(gated, "V6: the plan names no gated binaries")
        out = {}
        for c, g in sorted(gated.items()):
            need(GATED_BIN_RE.fullmatch(str(g.get("vm_rel"))), f"V6: bad gated binary path for {c}")
            gz = self.root / g["vm_rel"]
            need(gz.is_file() and sha256_file(gz) == g["gz_sha256"],
                 f"V6: the gated binary of {c} ({g['vm_rel']}) is not the pinned one")
            dest = self.work / "bin" / Path(g["vm_rel"]).name[:-3]
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            with gzip.open(gz, "rb") as f, open(tmp, "wb") as o:
                shutil.copyfileobj(f, o)
            os.chmod(tmp, 0o755)
            os.replace(tmp, dest)
            elf = sha256_file(dest)
            need(elf == g["elf_sha256"], f"V6: the gated ELF of {c} unpacks to {elf[:16]}, not {g['elf_sha256'][:16]}")
            self.mds[c] = dest
            out[c] = {"tag": g["tag"], "elf_sha256": elf, "gz_sha256": g["gz_sha256"], "match": True}
        for vm_rel in sorted({g["vm_rel"] for g in gated.values()}):
            self.outbox(self.root / vm_rel, f"{self.tag}/bin/{Path(vm_rel).name}")
        return out

    def run_device_tests(self):
        """The pinned device unit tests, built as NOVA's suites build them and run once before the legs. A failure is
        recorded (and becomes a problem) but the timing legs still run."""
        out = []
        for t in self.plan.get("device_tests") or []:
            name = t["name"]
            binp = self.work / "bin" / name
            binp.parent.mkdir(parents=True, exist_ok=True)
            blog = self.work / f"build_{name}.log"
            argv = [fill_placeholders(x, {"ARCH": self.plan["arch"], "SRC": t["src"], "BIN": str(binp)})
                    for x in self.plan["device_build"]]
            rc, wall = self.run(argv, self.root, blog, env=self.engine_env(), timeout=300)
            rec = {"name": name, "src_sha256": sha256_file(self.root / t["src"]), "src": t["src"], "build_rc": rc, "build_wall_s": wall, "rc": None, "wall_s": None,
                   "lines": [], "pass": False}
            if blog.exists():
                self.outbox(blog, f"{self.tag}/logs/build_{name}.log")
            if rc == 0 and binp.is_file():
                d = self.work / "unit_tests"
                d.mkdir(parents=True, exist_ok=True)
                rlog = self.work / f"run_{name}.log"
                rc2, wall2 = self.run([*STDBUF, str(binp)], d, rlog, env=self.engine_env(),
                                      timeout=float(self.plan.get("device_timeout_s", 60.0)))
                lines = []
                for ln in (rlog.read_text(errors="replace") if rlog.exists() else "").splitlines():
                    ln = ln.strip()
                    if ln.startswith("{") and ln.endswith("}"):
                        try:
                            lines.append(json.loads(ln))
                        except ValueError:
                            pass
                rec.update(rc=rc2, wall_s=wall2, lines=lines[:64], **{"pass": rc2 == 0})
                if rlog.exists():
                    self.outbox(rlog, f"{self.tag}/logs/run_{name}.log")
            out.append(rec)
            self.event(event="device_test", name=name, build_rc=rc, rc=rec["rc"], ok=rec["pass"])
        return out

    def next_stock_nsteps(self):
        """The first stock leg runs the planned -nsteps; later ones are sized so the measured window (after
        -resetstep) is ~stock_target_window_s at the slowest rate seen, never longer than planned (220 W: stock may
        run ~1.5-2x slower than at M0's 285 W, and the budget must hold six legs)."""
        p = self.plan
        base, reset = int(p["stock_nsteps"]), int(p["stock_resetstep"])
        target = float(p.get("stock_target_window_s") or 0.0)
        rates = [x["measured_steps"] / x["mdrun_wall_s"] for x in self.results["legs"]
                 if x.get("arm") == "stock" and x.get("verdict") == "OK" and (x.get("mdrun_wall_s") or 0) > 0
                 and x.get("measured_steps")]
        if target <= 0.0 or not rates:
            return base
        meas = int(math.ceil(target * min(rates) / 1000.0)) * 1000
        floor = max(10000, int(p.get("stock_min_measured") or 0))  # NEON/LYRA 0657: >= 210k measured steps
        return max(reset + floor, min(base, reset + meas))

    def stock_estimate(self, nsteps):
        """Expected wall of a stock leg of nsteps: OK legs' walls scaled by step count, +10%; before any OK leg,
        the planned estimate (or a longer failed leg's wall)."""
        stock = [x for x in self.results["legs"] if x.get("arm") == "stock" and x.get("wall_s")]
        ok = [x for x in stock if x.get("verdict") == "OK" and x.get("nsteps")]
        if ok:
            return max(1.1 * float(x["wall_s"]) * nsteps / int(x["nsteps"]) for x in ok)
        return max([float(self.plan["stock_est_s"])] + [float(x["wall_s"]) for x in stock])

    def stock_leg(self, leg, d, nsteps):
        """A comparator stock leg (the replayed M0 nt leg) or, with R1-R3, an R3 sentinel: the same argv at R1's
        -ntomp (R2: only the -ntomp value changes), the sentinel with GMX_CUDA_GRAPH unset (LYRA 1127)."""
        p, sa = self.plan, self.plan["stock_arms"][leg["config"]]
        flags, env, extra = list(sa["flags"]), dict(sa["env"]), {}
        host = p.get("host_reprobe")
        if host:
            n = self.r1_ntomp_used()
            flags = replace_ntomp(flags, n)
            extra = {"ntomp": n, "ntomp_m0": int(flag_value(sa["flags"], "-ntomp")), "ntomp_source": self.r1_source}
            if leg["arm"] == R3_ARM:
                env = {k: v for k, v in env.items() if k not in host["r3"]["env_unset"]}
        tpr = (self.root / sa["tpr"]).resolve()
        reset = int(p["stock_resetstep"])
        argv = [self.gmx, "mdrun", "-s", str(tpr), "-deffnm", "leg", "-nsteps", str(nsteps), *flags,
                "-resetstep", str(reset)]
        rec = self.mdrun_stock(leg, d, argv, tpr, env, nsteps, reset, sa.get("xtc_group"))
        rec.update(extra)
        return rec

    def r1_leg(self, leg, d):
        """LYRA 0930/1127 R1 probe or its warm-up: M0's own probe argv for that -ntomp, verbatim but for the -s value
        (the warm-up: M0's nt16 probe argv with -nsteps 100000), env {} (GMX_CUDA_GRAPH unset), PME tuning on."""
        host = self.plan["host_reprobe"]
        r1 = host["r1"]
        warm = leg["arm"] == WARMUP_ARM
        argv = [self.gmx] + list(host["warmup"]["argv"] if warm else r1["m0_argv"][str(int(leg["ntomp"]))])[1:]
        tpr = (self.root / r1["tpr"]).resolve()
        argv[argv.index("-s") + 1] = str(tpr)
        need(int(flag_value(argv, "-ntomp")) == int(leg["ntomp"]), f"R1 leg {leg['id']}: -ntomp is not the leg's")
        rec = self.mdrun_stock(leg, d, argv, tpr, dict(r1["env"]), int(flag_value(argv, "-nsteps")),
                               int(flag_value(argv, "-resetstep")), None)
        rec["ntomp"] = int(leg["ntomp"])
        rec["census"] = mdlog_census((d / "leg.log").read_text(errors="replace") if (d / "leg.log").exists() else "")
        return rec

    def mdrun_stock(self, leg, d, argv, tpr, env, nsteps, resetstep, xtc_group):
        """Run one stock mdrun leg (argv[0] the stock gmx) inside what is left of the stock budget; checks + record."""
        p = self.plan
        left = float(p["stock_budget_s"]) - self.stock_used_s
        tmo = max(1.0, left)
        tpr_sha = sha256_file(tpr)  # LYRA 0657 V5: the file this leg runs
        rc, wall = self.run(argv, d, d / "console.txt", env=clean_env(os.environ, env), timeout=tmo)
        self.stock_used_s += wall
        log = (d / "leg.log").read_text(errors="replace") if (d / "leg.log").exists() else ""
        m = parse_mdlog(log)
        probs = []
        if rc != 0:
            probs.append(f"rc={rc}" + (" (killed at the stock budget)" if wall >= 0.99 * left else ""))
        if not m["finished"]:
            probs.append("no 'Finished mdrun' line")
        if m["fatal"]:
            probs.append("fatal: " + m["fatal"][0])
        if m["constraint_warnings"]:
            probs.append(f"{m['constraint_warnings']} constraint warnings")
        if not m["reset_lines"]:
            probs.append("no counter-reset line")
        if m["ns_day"] is None:
            probs.append("no Performance line")
        if log and bool(env.get("GMX_CUDA_GRAPH")) != m["graph_env_seen"]:
            probs.append("GMX_CUDA_GRAPH arm mismatch (env vs md.log)")
        for nm in ("leg.log", "console.txt"):
            if (d / nm).exists():
                self.outbox(d / nm, f"{self.tag}/legs/{leg['id']}/{nm}", compress=True)
        dtm = MDLOG_DT_RE.findall(log)
        return {"argv": ["gmx"] + argv[1:], "env": env, "rc": rc, "wall_s": wall, "ns_day": m["ns_day"],
                "mdrun_wall_s": m["wall_s"], "measured_wall_s": m["wall_s"], "nsteps": nsteps,
                "resetstep": int(resetstep), "measured_steps": nsteps - int(resetstep),
                "dt": float(dtm[-1]) if dtm else None, "tpr_sha256": tpr_sha,
                "mdlog_sha256": sha256_file(d / "leg.log") if (d / "leg.log").exists() else None,
                "pme_tuning_lines": PME_TUNE_LINE_RE.findall(log)[:10],
                "version_line": (self.results.get("stock") or {}).get("version_line"),
                "cadence": mdlog_cadence(log, xtc_group),
                **dict(zip(("xtc_natoms", "xtc_first_step", "xtc_error"), xtc_head(d / "leg.xtc"))),
                "timed_out": rc != 0 and wall >= 0.99 * tmo, "problems": probs}

    def r1_logical_cpus(self):
        """R1's L (LYRA 1127): from the warm-up md.log census; the worker's vCPU count only if that census is absent
        (the warm-up then failed, and R1 with it)."""
        L = (self.r1_census or {}).get("L")
        return (int(L), "warmup_mdlog_census") if L else (max(1, int(self.vcpu)), "vcpu")

    def r1_ntomp_used(self):
        need(self.r1_ntomp is not None, "R1 has not been recorded before this stock leg")
        return self.r1_ntomp

    def r1_estimate(self, leg):
        """An R1 leg's wall for the budget check: M0's measured rate at that -ntomp (+ startup), +25%."""
        key = "warmup" if leg["arm"] == WARMUP_ARM else str(int(leg["ntomp"]))
        est = (self.plan["host_reprobe"]["r1"].get("est_s_m0") or {}).get(key)
        return 1.25 * float(est) if est else float(self.plan["stock_est_s"])

    @staticmethod
    def r1_choice(rows, tie):
        """LYRA 0930 R1: the fastest; within tie of it, the fewest threads. rows: [(ns_day, ntomp)]."""
        if not rows:
            return None
        top = max(v for v, _ in rows)
        return min(c for v, c in rows if v >= top * (1.0 - tie))

    def finalize_r1(self):
        """LYRA 0930/1127 R1, recorded (results.r1 + outbox <tag>/r1.json) before any paired leg. PASS needs the
        warm-up OK, every candidate <= L OK and every candidate > L NOT_RUN, and one choice from the printed and the
        recomputed ns/day. Otherwise the comparator runs at M0's -ntomp (clipped to L) and the headline is LYRA's
        call (v1.2: descriptive when V7 FAILs)."""
        r1 = self.plan["host_reprobe"]["r1"]
        tie = float(r1["tie_frac"])
        L, lsrc = self.r1_logical_cpus()
        legs = [x for x in self.results["legs"] if x.get("arm") == R1_ARM]
        warm = [x for x in self.results["legs"] if x.get("arm") == WARMUP_ARM]
        ok_legs = [x for x in legs if x.get("verdict") == "OK" and x.get("ns_day")]
        c_print = self.r1_choice([(float(x["ns_day"]), int(x["ntomp"])) for x in ok_legs], tie)
        c_recomp = self.r1_choice([(float(x["ns_day_recomputed"]), int(x["ntomp"])) for x in ok_legs
                                   if x.get("ns_day_recomputed")], tie)
        m0_nt = int(flag_value(next(iter(self.plan["stock_arms"].values()))["flags"], "-ntomp"))
        want_ok = [c for c in r1["candidates"] if c <= L]
        want_nr = [c for c in r1["candidates"] if c > L]
        why = []
        if len(warm) != 1 or warm[0].get("verdict") != "OK":
            why.append("the warm-up is not OK")
        if lsrc != "warmup_mdlog_census":
            why.append("no md.log census for L")
        got_ok = sorted(int(x["ntomp"]) for x in ok_legs)
        got_nr = sorted(int(x["ntomp"]) for x in legs if x.get("verdict") == "NOT_RUN")
        if got_ok != want_ok:
            why.append(f"OK candidates {got_ok} are not the candidates <= L ({want_ok})")
        if got_nr != want_nr:
            why.append(f"NOT_RUN candidates {got_nr} are not the candidates > L ({want_nr})")
        if c_print is None or c_print != c_recomp:
            why.append(f"no single choice (printed {c_print}, recomputed {c_recomp})")
        ok = not why
        if ok:
            used, source = c_print, "r1"
        else:
            fits = [c for c in r1["candidates"] if c <= L]
            used = m0_nt if m0_nt <= L else (max(fits) if fits else L)
            source = "m0" if m0_nt <= L else "m0_clipped"
        self.r1_ntomp, self.r1_source = used, source
        rec = {"ok": ok, "why": why, "candidates_planned": list(r1["candidates"]),
               "candidates_run": [int(x["ntomp"]) for x in legs if x.get("t0") is not None],
               "logical_cpus": L, "logical_cpus_source": lsrc, "census": self.r1_census,
               "warmup": {"leg": warm[0]["id"] if warm else None, "verdict": warm[0].get("verdict") if warm else None},
               "ns_day": {str(int(x["ntomp"])): x["ns_day"] for x in ok_legs},
               "ns_day_recomputed": {str(int(x["ntomp"])): x.get("ns_day_recomputed") for x in ok_legs},
               "legs": [x["id"] for x in legs], "chosen_ntomp": c_print if ok else None,
               "chosen_ntomp_recomputed": c_recomp, "ntomp_used": used, "ntomp_source": source, "ntomp_m0": m0_nt,
               "tie_frac": tie, "rule": r1["rule"], "recorded_utc": iso_utc(time.time()), "first_paired_leg_utc": None}
        self.results["r1"] = rec
        path = self.work / "r1.json"
        write_json(path, rec)
        self.outbox(path, f"{self.tag}/r1.json")
        self.save(phase="r1_recorded")
        self.event(event="r1", ok=ok, ntomp_used=used, source=source)
        return rec

    def engine_leg(self, leg, d):
        c = leg["config"]
        sysk = c.split("/")[0]
        arm = self.plan["engine"]["arms"][c]
        vals = {"MD": str(self.mds[c]), "INDIR": str((self.root / f"../in/{sysk}").resolve()),
                "GRO": self.plan["gros"][sysk], "START": str(self.starts[sysk]), "OUT": str(d)}
        argv = [fill_placeholders(x, vals) for x in arm["argv"]]
        tmo = float(arm["timeout_s"])
        rc, wall = self.run([*STDBUF, *argv], d, d / "console.txt", env=self.engine_env(arm["env"]), timeout=tmo)
        try:
            summ = read_json(d / "run_summary.json")
        except (OSError, ValueError):
            summ = None
        summ = summ if isinstance(summ, dict) else {}
        nsd = summ.get("ns_per_day")
        probs = [] if rc == 0 else [f"rc={rc}"]
        if not isinstance(nsd, (int, float)) or isinstance(nsd, bool) or not nsd > 0:
            probs.append("no ns_per_day in run_summary.json")
            nsd = None
        for k in ("missed_pairs", "constraint_warnings", "overflow_flags"):  # a bench leg may not audit; nonzero fails
            v = summ.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v != 0:
                probs.append(f"{k}={v}")
        gp = ((self.plan.get("gated") or {}).get(c) or {}).get("physics") or {}
        diff = sorted(k for k, v in gp.items() if summ.get(k) != v)
        if diff:  # LYRA 0657 V6: the timed run's physics fields equal the gated G1 run's
            probs.append(f"V6: run_summary physics differ from the gated G1 run: {diff}")
        for nm, comp in (("run_summary.json", False), ("console.txt", True)):
            if (d / nm).exists():
                self.outbox(d / nm, f"{self.tag}/legs/{leg['id']}/{nm}", compress=comp)
        rs_path = d / "run_summary.json"
        return {"argv": [Path(argv[0]).name] + argv[1:], "env": arm["env"], "rc": rc, "wall_s": wall, "ns_day": nsd,
                "measured_wall_s": summ.get("wall_s"), "measured_steps": summ.get("meas_steps"), "dt": summ.get("dt"),
                "us_per_step": summ.get("us_per_step"), "elf_sha256": self.results["gated"][c]["elf_sha256"],
                "gz_sha256": self.results["gated"][c]["gz_sha256"],
                "engine_bin": f"{self.tag}/bin/{Path(self.plan['gated'][c]['vm_rel']).name}",  # LYRA 0740: shipped
                "engine_elf_sha256": self.results["gated"][c]["elf_sha256"],
                "cadence": argv_cadence(argv, arm.get("xtc_group")),
                **dict(zip(("xtc_natoms", "xtc_first_step", "xtc_error"), xtc_head(d / "solute.xtc"))),
                "run_summary_sha256": sha256_file(rs_path) if rs_path.exists() else None,
                "run_summary": dict(list(summ.items())[:80]), "v6_physics_ok": not diff,
                "timed_out": rc != 0 and wall >= 0.99 * tmo, "problems": probs}

    def run_legs(self):
        p = self.plan
        host = p.get("host_reprobe")
        for leg in p["legs"]:
            rec = {"order_index": leg.get("order_index"), "id": leg["id"], "config": leg["config"], "arm": leg["arm"],
                   "rep": leg["rep"]}
            arm = leg["arm"]
            probe = arm in R1_LEG_ARMS
            if host and not probe and self.r1_ntomp is None:
                self.finalize_r1()  # LYRA 0930 R1: recorded before any paired leg
            stock = arm in STOCKLIKE_ARMS
            if probe:
                rec["ntomp"] = int(leg["ntomp"])
                nsteps, est = None, self.r1_estimate(leg)
            elif stock:
                nsteps = self.next_stock_nsteps()
                est = self.stock_estimate(nsteps)
            else:
                nsteps, est = None, float(p["engine"]["arms"][leg["config"]]["timeout_s"]) / 3.0
            why, verdict, reason = None, "NOT_RUN_BUDGET", None  # LYRA 0702/0740: every skip stays in the table
            if self.stop_requested:
                why, reason = "stop requested (SIGTERM)", "stop"
            elif arm == R1_ARM and int(leg["ntomp"]) > self.r1_logical_cpus()[0]:  # LYRA 1127: the only NOT_RUN
                why = "-ntomp {} > L = {} ({})".format(leg["ntomp"], *self.r1_logical_cpus())
                verdict, reason = "NOT_RUN", "logical_cpus"
            elif stock and self.stock_used_s + est > float(p["stock_budget_s"]):
                why = f"stock budget: {self.stock_used_s:.1f} s used + ~{est:.1f} s > {float(p['stock_budget_s']):g} s"
                reason = "stock_budget"  # LYRA 0702 / spec 9.6
            else:
                ok, w = self.can_start(est, leg["id"])
                why, reason = (None, None) if ok else (w, "deadline")
            if why:
                rec.update(verdict=verdict, why=why, skip_reason=reason)
                self.results["legs"].append(rec)
                self.event(event="leg_skipped", leg=leg["id"], why=why)
                continue
            d = self.work / "legs" / leg["id"]
            d.mkdir(parents=True, exist_ok=True)
            self.save(phase=f"leg:{leg['id']}")
            rec["nvml_before"] = nvml_sample()
            rec["start_utc"], rec["t0"] = utc_now(), time.time()
            if host and not probe and self.results["r1"].get("first_paired_leg_utc") is None:
                self.results["r1"]["first_paired_leg_utc"] = iso_utc(rec["t0"])  # == this leg's t0_utc
            rec.update(self.r1_leg(leg, d) if probe else
                       self.stock_leg(leg, d, nsteps) if stock else self.engine_leg(leg, d))
            rec["t1"], rec["end_utc"] = time.time(), utc_now()
            rec["t0_utc"], rec["t1_utc"] = iso_utc(rec["t0"]), iso_utc(rec["t1"])  # LYRA aa_m4_score windows
            rec["dir"] = f"{self.tag}/legs/{leg['id']}"  # the leg's outboxed files, relative to the outbox root
            rec["nvml_after"] = nvml_sample()
            probs, timed_out = rec.pop("problems"), rec.pop("timed_out", False)
            rec["ns_day_recomputed"], rec["ns_day_rel_diff"] = recompute_ns_day(rec)
            rec["verdict"] = "OK" if not probs else ("TIMEOUT" if timed_out else "FAILED")
            rec["why"] = "; ".join(probs) or None
            if arm == WARMUP_ARM:
                self.r1_census = rec.get("census")  # L for the R1 probes (LYRA 1127)
            self.results["legs"].append(rec)
            self.results["stock_seconds"] = round(self.stock_used_s, 3)
            self.event(event="leg", leg=leg["id"], arm=leg["arm"], verdict=rec["verdict"], ns_day=rec.get("ns_day"),
                       wall_s=rec.get("wall_s"), stock_used_s=round(self.stock_used_s, 1))
        if host and self.r1_ntomp is None:  # a plan of R1 legs only still records its choice
            self.finalize_r1()

    def leg_telemetry(self):
        csv = self.work / "telemetry" / "gpu.csv"
        if not csv.is_file():
            return
        for rec in self.results["legs"]:
            if rec.get("t0") is None:
                continue
            s = telemetry_summary(csv, window=(rec["t0"], rec["t1"]))
            b = s["busy"]
            rec["telemetry"] = {"samples": s["samples"], "busy_samples": s["busy_samples"],
                                "caps_w": s["enforced_power_limit_w"] or s["power_limit_w"],
                                "busy_sm_mhz": (b["clocks_sm_mhz"] or {}).get("median"),
                                "busy_mem_mhz": (b["clocks_mem_mhz"] or {}).get("median"),
                                "busy_draw_w": (b["power_draw_w"] or {}).get("median"),
                                "busy_temp_max_c": (b["temperature_c"] or {}).get("max"),
                                "busy_throttle": b["throttle_counts"], "max_gap_s": s["max_gap_s"],
                                "enforced_limits_w": s["enforced_power_limit_w"] or s["power_limit_w"],
                                "draw_median_w": ((s.get("all") or {}).get("power_draw_w") or {}).get("median"),
                                "temp_max_c": ((s.get("all") or {}).get("temperature_c") or {}).get("max"),
                                "throttle_fractions": {k: round(v / max(1, s["busy_samples"]), 4)
                                                       for k, v in b["throttle_counts"].items()}}

    @staticmethod
    def window_s(leg):
        """The leg's measured (timed) window: mdrun's post-reset Wall t, or the engine's run_summary wall_s."""
        v = leg.get("mdrun_wall_s") if leg.get("arm") in STOCKLIKE_ARMS else leg.get("measured_wall_s")
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0

    def paired_summary(self):
        legs, probs, out = self.results["legs"], [], {}
        minw = float(self.plan.get("min_window_s", 30.0))
        per30 = float(self.plan.get("v4_per_30s", V4_PER_30S))

        def v4_ok(x):  # LYRA 0657 V4: >= 22 samples per 30 s of the leg window, plus NVML readings around the leg
            want = int(per30 * (x["t1"] - x["t0"]) / 30.0)
            return ((x.get("telemetry") or {}).get("samples", 0) >= want and "error" not in (x.get("nvml_before") or
                    {"error": 1}) and "error" not in (x.get("nvml_after") or {"error": 1}))
        for c in sorted({x["config"] for x in legs if x.get("arm") in ("stock", "engine")}):
            pairs = []
            for r in sorted({x["rep"] for x in legs if x["config"] == c and x.get("arm") in ("stock", "engine")}):
                s = next((x for x in legs if x["config"] == c and x["rep"] == r and x["arm"] == "stock"), {})
                e = next((x for x in legs if x["config"] == c and x["rep"] == r and x["arm"] == "engine"), {})
                ok = s.get("verdict") == "OK" and e.get("verdict") == "OK"
                pairs.append({"rep": r, "stock_ns_day": s.get("ns_day"), "engine_ns_day": e.get("ns_day"),
                              "ratio": round(e["ns_day"] / s["ns_day"], 4) if ok else None,
                              "window_ok": ok and self.window_s(s) >= minw and self.window_s(e) >= minw})
            ratios = [x["ratio"] for x in pairs if x["ratio"] is not None]
            arms = {}
            for arm in ("stock", "engine"):
                v = [x["ns_day"] for x in legs if x["config"] == c and x["arm"] == arm and x.get("verdict") == "OK"]
                arms[arm] = {"n": len(v), "median_ns_day": statistics.median(v) if v else None}
            cl = [x for x in legs if x["config"] == c and x.get("arm") not in R1_LEG_ARMS]  # R1 is shared, not this config's
            okl = {arm: [x for x in cl if x["arm"] == arm and x.get("verdict") == "OK"] for arm in ("stock", "engine")}
            ns = {arm: [x["ns_day"] for x in okl[arm]] for arm in okl}
            ccaps = sorted({cap for x in cl if x.get("t0") is not None
                            for cap in ((x.get("telemetry") or {}).get("enforced_limits_w") or [])} |
                           {s.get("enforced.power.limit") for x in cl for s in (x.get("nvml_before"), x.get("nvml_after"))
                            if isinstance(s, dict) and isinstance(s.get("enforced.power.limit"), (int, float))})
            g = (self.plan.get("gated") or {}).get(c) or {}
            cond = {"V1": all(len(okl[arm]) >= 3 for arm in okl),
                    "V2": all(self.window_s(x) >= minw for arm in okl for x in okl[arm]),
                    "V3": len(ccaps) == 1,
                    "V4": all(v4_ok(x) for x in cl if x.get("t0") is not None),
                    "V5": all(x.get("tpr_sha256") == self.plan["stock_arms"][c]["tpr_sha256"] for x in okl["stock"]),
                    "V6": bool(g) and all(x.get("elf_sha256") == g.get("elf_sha256") and x.get("v6_physics_ok")
                                          for x in okl["engine"]) and cadence_same(cl)}
            both = bool(ns["stock"]) and bool(ns["engine"])
            head = {"label": "Track A", "cap_w": ccaps, "n_ok": {arm: len(ns[arm]) for arm in ns},
                    "median_ns_day": {arm: statistics.median(ns[arm]) if ns[arm] else None for arm in ns},
                    "ratio_of_medians": round(statistics.median(ns["engine"]) / statistics.median(ns["stock"]), 4) if both
                    else None,
                    "conservative_min_engine_over_max_stock": round(min(ns["engine"]) / max(ns["stock"]), 4) if both
                    else None,
                    "of_record_worker": all(cond.values()),
                    "status": "of record (worker view; LYRA's aa_m4_score.py decides)" if all(cond.values()) else
                    "descriptive, conditions not met: " + ",".join(k for k, v in cond.items() if not v)}
            r3 = [x for x in cl if x.get("arm") == R3_ARM]
            if self.plan.get("host_reprobe"):  # LYRA 0930 R3 (informational here; v1.2 decides)
                sent = next((x for x in r3 if x.get("verdict") == "OK" and x.get("ns_day")), None)
                med = head["median_ns_day"].get("stock")
                head["r3_sentinel"] = {"legs": [x["id"] for x in r3], "ns_day": (sent or {}).get("ns_day"),
                                       "comparator_median_ns_day": med,
                                       "beats_comparator_median": (sent["ns_day"] > med) if sent and med else None}
                head["r1"] = {k: (self.results.get("r1") or {}).get(k) for k in ("ok", "ntomp_used", "ntomp_source")}
            out[c] = {"headline": head, "conditions_worker": cond, "pairs": pairs, "n_pairs": len(ratios),
                      "median_ratio": statistics.median(ratios) if ratios else None,
                      "min_ratio": min(ratios) if ratios else None, "max_ratio": max(ratios) if ratios else None,
                      "arms": arms, "gated_elf_sha256": g.get("elf_sha256"), "gated_tag": g.get("tag"),
                      "input_set_sha256": (((self.results.get("inputs") or {}).get("input_sets") or {})
                                           .get(c.split("/")[0]) or {}).get("sha256")}
            if not all(cond.values()):
                probs.append(f"{c}: headline descriptive, conditions not met: "
                             + ",".join(k for k, v in cond.items() if not v))
        caps = sorted({cap for x in legs for cap in (x.get("telemetry") or {}).get("caps_w") or []})
        if len(caps) > 1:
            probs.append(f"GPU power cap differs across the paired legs: {caps} W")
        thin = [x["id"] for x in legs if x.get("t0") is not None and not v4_ok(x)]
        if thin:
            probs.append(f"telemetry is thin in leg windows: {thin[:4]}")
        off = [x["id"] for x in legs if (x.get("ns_day_rel_diff") or 0.0) > NS_DAY_TOL]
        if off:
            probs.append(f"printed ns/day off the recomputed value by > {NS_DAY_TOL:.1%} in legs: {off[:4]}")
        short = [x["id"] for x in legs if x.get("verdict") == "OK" and self.window_s(x) < minw
                 and x.get("arm") not in R1_LEG_ARMS]  # R1 keeps M0's probe sizing (LYRA 0930)
        if short:  # NEON/PI: >= 3 reps of >= 30 s each
            probs.append(f"measured window under {minw:g} s in legs: {short[:4]}")
        return out, caps, probs

    def finish_paired(self, state):
        self.telemetry_finish()
        try:
            self.leg_telemetry()
            summ, caps, probs = self.paired_summary()
            self.results["paired"], self.results["paired_caps_w"] = summ, caps
        except Exception as e:  # noqa: BLE001
            probs = [redact(f"paired summary: {type(e).__name__}: {e}")[:200]]
        probs += [f"leg {x['id']}: {x.get('verdict')} ({x.get('why')})"[:240]
                  for x in self.results["legs"] if x.get("verdict") != "OK"]
        probs += [f"device test {x['name']}: build rc={x['build_rc']}, rc={x['rc']}"
                  for x in self.results.get("device_tests") or [] if not x.get("pass")]
        for x in probs:
            if x not in self.status["problems"]:
                self.status["problems"].append(x)
        self.results["stock_seconds"] = round(self.stock_used_s, 3)
        self.results["finished_utc"] = utc_now()
        self.results["state"] = state
        self.results["problems"] = self.status["problems"]
        self.outbox_json(self.results, f"results/{self.tag}_results.json")
        tsv = ["order_index\tid\tconfig\tarm\trep\tverdict\tns_day\twall_s\tstart_utc\tend_utc\tcaps_w\tbusy_sm_mhz\twhy"]
        for x in self.results["legs"]:
            tel = x.get("telemetry") or {}
            tsv.append("\t".join(str(v) for v in (x.get("order_index"), x["id"], x["config"], x["arm"], x["rep"],
                                                  x.get("verdict"),
                                                  x.get("ns_day"), x.get("wall_s"), x.get("start_utc"),
                                                  x.get("end_utc"), tel.get("caps_w"), tel.get("busy_sm_mhz"),
                                                  x.get("why"))))
        (self.state / "legs.tsv").write_text("\n".join(tsv) + "\n")
        self.outbox(self.state / "legs.tsv", f"results/{self.tag}_legs.tsv")
        if (self.state / "events.jsonl").exists():
            self.outbox(self.state / "events.jsonl", f"results/{self.tag}_events.jsonl")
        self.save(state=state, phase="finished")

    def main(self):
        try:
            self.save(phase="verify_stock")
            self.results["stock"] = self.verify_stock()
            self.results["host"] = self.host_record()
            tz = {"vm": tz_offset(), "nvidia_smi_env": tz_offset(nvsmi_env())}
            self.results["host"]["tz_offset"] = tz
            need(tz["nvidia_smi_env"] == "+0000", f"LYRA 0752 C4: the telemetry clock is not UTC (date +%z under the"
                                                  f" nvidia-smi environment: {tz['nvidia_smi_env']!r})")
            self.power_gate()
            self.telemetry_start()
            self.save(phase="inputs")
            self.results["inputs"] = self.verify_files()
            self.save(phase="gated")
            self.results["gated"] = self.install_gated()
            self.save(phase="device_tests")
            self.results["device_tests"] = self.run_device_tests()
            self.save(phase="legs")
            self.run_legs()
            self.finish_paired("done")
        except Exception as e:  # noqa: BLE001 - always leave a result + status behind
            self.status["problems"].append(redact(f"{type(e).__name__}: {e}")[:400])
            self.finish_paired("error")
        return 0 if self.status["state"] == "done" else 1


def make_worker(root, deadline_utc, vcpu, plan_name="plan_m0.json", **kw):
    plan = read_json(Path(root) / "in" / plan_name)
    if plan.get("kind") == "suite":
        return SuiteWorker(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
    if plan.get("kind") == "step0":
        return Step0Worker(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
    if plan.get("kind") == "paired":
        return PairedWorker(root, deadline_utc, vcpu, plan_name=plan_name, **kw)
    return Worker(root, deadline_utc, vcpu, plan_name=plan_name, **kw)


def find_nsys(root=Path("/")):
    """nsys on PATH, else the CUDA/Nsight install locations (the ASTRA find_nsys search list)."""
    found = shutil.which("nsys")
    if found:
        return found
    for pattern in ("opt/nvidia/nsight-systems*/bin/nsys", "opt/nvidia/nsight-systems/*/bin/nsys",
                    "usr/local/cuda*/bin/nsys", "usr/local/cuda*/NsightSystems*/bin/nsys"):
        for p in sorted(root.glob(pattern), reverse=True):
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return None


def read_trace_csv(path):
    import csv
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            name = row.get("Name") or row.get("name") or ""
            start = row.get("Start (ns)") or row.get("Start(ns)") or row.get("start")
            dur = row.get("Duration (ns)") or row.get("Duration(ns)") or row.get("duration")
            if not start or not dur or not name or name.startswith("[CUDA"):
                continue  # memcpy/memset rows are labelled [CUDA memcpy ...]
            s, du = int(float(start)), int(float(dur))
            rows.append((s, s + du, name))
    return rows


def summarize(legs):
    """Median ns/day per (system, ens, arm) over OK formal legs, with the spread (descriptive)."""
    groups = {}
    for l in legs:
        if l.get("kind") == "formal" and l.get("verdict") == "OK" and l.get("ns_day"):
            groups.setdefault(f"{l['system']}/{l['ens']}/{l['arm']}", []).append(float(l["ns_day"]))
    out = {}
    for k, v in sorted(groups.items()):
        v = sorted(v)
        med = v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2])
        out[k] = {"n": len(v), "median_ns_day": round(med, 3), "min": v[0], "max": v[-1],
                  "us_per_step": round(0.002 * 86400.0 / med * 1e6 / 1000.0, 2)}
    by_se = {}
    for k, v in out.items():
        s, e, arm = k.split("/")
        if arm in ("g0", "g1", "nt"):
            cur = by_se.get(f"{s}/{e}")
            if cur is None or v["median_ns_day"] > out[cur]["median_ns_day"]:
                by_se[f"{s}/{e}"] = k
    return {"arms": out, "fastest_stock": by_se}


# =============================================================================================== VM probe / deadman
def worker_probe(root):
    root = Path(root)
    st = root / "state"
    status = read_json(st / "status.json") if (st / "status.json").exists() else {}
    pid = int(status.get("pid") or 0)
    man = (root / "outbox" / "MANIFEST.tsv")
    rows = man.read_text().splitlines() if man.exists() else []
    dm = read_json(st / "deadman.json") if (st / "deadman.json").exists() else {}
    hb = st / ".local_heartbeat"
    hb.parent.mkdir(parents=True, exist_ok=True)
    hb.touch()  # every probe from the local watcher is a heartbeat
    return {"state": status.get("state", "absent"), "phase": status.get("phase"), "alive": pid_is(pid, WORKER_NEEDLE),
            "problems": status.get("problems", [])[-3:], "manifest_rows": len(rows),
            "deadman_alive": pid_is(int(dm.get("pid") or 0), DEADMAN_NEEDLE), "utc": utc_now()}


def container_env(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            if item.startswith(name.encode() + b"="):
                return item.split(b"=", 1)[1].decode()
    except OSError:
        pass
    return None


def vast_api(method, ident, key, body=None):
    req = urllib.request.Request(f"https://console.vast.ai/api/v0/instances/{int(ident)}/", method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        rec = json.loads(r.read().decode() or "{}")
    return rec.get("instances", rec) if isinstance(rec, dict) else rec


def deadman_should_stop(*, now, horizon, hb_age, grace_s, worker_alive, state):
    """Stop this container past the hard horizon, or when the local watcher went quiet and the worker is not working."""
    if now > horizon:
        return True, "horizon"
    if hb_age >= grace_s and (not worker_alive or state in ("done", "error")):
        return True, "local watcher quiet and worker finished/dead"
    return False, ""


def worker_deadman(root, grace_min, horizon_utc, interval=60, api=vast_api):
    st = Path(root) / "state"
    st.mkdir(parents=True, exist_ok=True)
    expected = (st / "lease_id").read_text().strip() if (st / "lease_id").exists() else ""
    key, cid = container_env("CONTAINER_API_KEY"), container_env("CONTAINER_ID")
    info = {"pid": os.getpid(), "grace_min": grace_min, "horizon_utc": horizon_utc, "started_utc": utc_now(),
            "available": bool(key and cid and expected and cid == expected)}

    def own(rec):
        return isinstance(rec, dict) and str(rec.get("label") or "").startswith(LABEL_PREFIX) and \
            str(rec.get("id")) == str(cid)

    if info["available"]:
        try:
            info["api_ok"] = own(api("GET", cid, key))
        except Exception as e:  # noqa: BLE001
            info.update(api_ok=False, api_error=type(e).__name__)
    write_json(st / "deadman.json", info)
    if not (info["available"] and info.get("api_ok")):
        return 0
    horizon = parse_utc(horizon_utc)
    while True:
        time.sleep(interval)
        hb = st / ".local_heartbeat"
        age = time.time() - hb.stat().st_mtime if hb.exists() else float("inf")
        status = read_json(st / "status.json") if (st / "status.json").exists() else {}
        wpid = int(status.get("pid") or 0)
        alive = pid_is(wpid, WORKER_NEEDLE)
        stop, why = deadman_should_stop(now=time.time(), horizon=horizon, hb_age=age, grace_s=grace_min * 60,
                                        worker_alive=alive, state=status.get("state", "absent"))
        if not stop:
            continue
        if alive:
            os.kill(wpid, signal.SIGTERM)
            for _ in range(24):
                time.sleep(5)
                if not pid_is(wpid, WORKER_NEEDLE):
                    break
        if not own(api("GET", cid, key)):
            info.update(refused_utc=utc_now(), reason="label/id check failed")
            write_json(st / "deadman.json", info)
            return 2
        api("PUT", cid, key, {"state": "stopped"})
        info.update(stopped_utc=utc_now(), reason=why, heartbeat_age_s=None if math.isinf(age) else round(age))
        write_json(st / "deadman.json", info)
        return 0


# =============================================================================================== CLI
def build_parser():
    p = argparse.ArgumentParser(prog="aa_bench.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inputs")
    sub.add_parser("plan")
    ps = sub.add_parser("plan-suite")
    ps.add_argument("--tag", default="m1")
    ps.add_argument("--start-rel", help="M0 outbox path of the W7018 step-0 trr.gz (start state)")
    ps.add_argument("--start-cpt", help="system whose M0 equilibration checkpoint is the start (trjconv on the VM)")
    ps.add_argument("--script", help="suite script (default src/aa_run_m1_suite.sh)")
    ps.add_argument("--extra", action="append", help="more suite sources to stage with their includes (repeatable)")
    ps.add_argument("--env", action="append", help="AA_KEY=VALUE for the suite script, pinned in the plan (repeatable)")
    ps.add_argument("--gated", help="R: run tag whose gated ELF a G2-only suite runs (shipped, never rebuilt)")
    ps.add_argument("--extra-input", action="append", help="AA_KEY=PATH@SHA256: a pinned worktree file for the script")
    p0 = sub.add_parser("plan-step0")
    p0.add_argument("--timeout-s", type=float, default=600.0)
    ps.add_argument("--timeout-s", type=float, default=2700.0)
    ps.add_argument("--arch", default="sm_89")
    ps.add_argument("--telemetry-ms", type=int, default=1000, help="GPU sampler period (nvidia-smi loop), ms")
    ps.add_argument("--telemetry-optional", action="store_true", help="run on when the GPU cannot be sampled")
    ps.add_argument("--expect-power-w", type=float, help="flag a board power cap other than this (W)")
    ps.add_argument("--power-refuse", action="store_true", help="refuse the suite on a power-cap mismatch")
    pp = sub.add_parser("plan-paired")
    pp.add_argument("--tag", default="m4")
    pp.add_argument("--engine-spec", required=True, help="NOVA's src/aa_m4_<name>.json (build + per-config bench argv)")
    pp.add_argument("--configs", default="w7018/nvt,ddao/nvt")
    pp.add_argument("--reps", type=int, default=3)
    pp.add_argument("--stock-nsteps", type=int, default=250000, help="every stock leg (NEON/LYRA 0657: 250k)")
    pp.add_argument("--stock-min-measured", type=int, default=210000, help="NEON/LYRA 0657: >= 210k measured steps")
    pp.add_argument("--order", default="blocked", help="blocked (NEON/LYRA 0702: config by config) or interleaved")
    pp.add_argument("--gated", default="", help="system=R: run tag of its gated binary, e.g. w7018=m3w,ddao=m3d")
    pp.add_argument("--stock-resetstep", type=int, default=40000)
    pp.add_argument("--stock-budget-s", type=float, default=370.0, help="hard cap on stock-leg wall seconds")
    pp.add_argument("--stock-est-s", type=float, default=60.0, help="first stock leg estimate (then the max seen)")
    pp.add_argument("--timeout-s", type=float, default=2400.0)
    pp.add_argument("--arch", default="sm_89")
    pp.add_argument("--telemetry-ms", type=int, default=1000)
    pp.add_argument("--device-tests", default="", help="pinned src/tests/aa_<name>_device_test.cu, comma list")
    pp.add_argument("--min-window-s", type=float, default=30.0, help="shortest measured window per leg (NEON: 30 s)")
    pp.add_argument("--stock-target-window-s", type=float, default=0.0,
                    help="size later stock legs to this measured window from the slowest rate seen (0: fixed)")
    pp.add_argument("--host-reprobe", action="store_true",
                    help="LYRA 0930/1127 R1-R3 for a non-g2 M5-3: a 100k-step nt16 warm-up and the R1 -ntomp "
                         "re-probe first, R2 comparator at R1's choice, one R3 GRAPH-unset sentinel after each "
                         "config's rep 1")
    w = sub.add_parser("worker")
    w.add_argument("--root", required=True)
    w.add_argument("--deadline-utc", required=True)
    w.add_argument("--vcpu", type=float, required=True)
    w.add_argument("--plan-name", default="plan_m0.json")
    pr = sub.add_parser("probe")
    pr.add_argument("--root", required=True)
    d = sub.add_parser("deadman")
    d.add_argument("--root", required=True)
    d.add_argument("--grace-min", type=float, default=12.0)
    d.add_argument("--horizon-utc", required=True)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "inputs":
        return cmd_inputs(a)
    if a.cmd == "plan":
        return cmd_plan(a)
    if a.cmd == "plan-step0":
        return cmd_plan_step0(a)
    if a.cmd == "plan-suite":
        return cmd_plan_suite(a)
    if a.cmd == "plan-paired":
        return cmd_plan_paired(a)
    if a.cmd == "worker":
        root = Path(a.root)
        (root / "state").mkdir(parents=True, exist_ok=True)
        (root / "state" / "worker.pid").write_text(f"{os.getpid()}\n")
        return make_worker(root, a.deadline_utc, a.vcpu, a.plan_name, gmx_override=os.environ.get("AA_BENCH_GMX"),
                           nsys_override=os.environ.get("AA_BENCH_NSYS")).main()
    if a.cmd == "probe":
        print(json.dumps(worker_probe(a.root)))
        return 0
    if a.cmd == "deadman":
        return worker_deadman(a.root, a.grace_min, a.horizon_utc)
    return 2


if __name__ == "__main__":
    sys.exit(main())
