#!/usr/bin/env python3
"""VERA (0.3) AA lease owner: guarded Vast lifecycle for the AA-GPU-KERNEL track (gmx5x_aa_* only).

  python3 src/aa_remote.py status                       # lease, live credit, own instance (nothing else is shown)
  python3 src/aa_remote.py offers                       # sanitized passing offers (no IP / host / machine ids)
  python3 src/aa_remote.py create --gate FILE [--stock-session] [--execute]
  python3 src/aa_remote.py wait | stage | launch | watch | pull | readback
  python3 src/aa_remote.py stop --reason TEXT | start --reason TEXT | destroy --reason TEXT --confirm-label LABEL

Guards (CHARTER_AA.md section 3 + VERA live-launch lessons), all fail closed:
  * one gmx5x_aa_* instance at most; every action re-reads `show instance <lease id>` and checks id + label;
    other instances are never queried by id, stopped, started, SSHed or destroyed (list rows not ours are dropped);
  * total cap $7.50 (running + storage + network), stock sub-cap $0.35 (the whole M0 session counts as stock);
  * live shared credit before every create/start and every <= 5 min while running: stop below $4.00 while W2A runs
    (below $3.20 once the lease records w2a_finished_utc), never create/start below pause + $0.50, floor $3.00;
  * vastai 1.14 prints refusals with exit 0: start/destroy count only on their exact acceptance lines;
  * zero idle: watch pulls the outbox to R: (SHA-256 readback) and stops the VM when the worker ends; the VM deadman
    stops the container if this watcher goes quiet; destroy requires a complete R: readback and gone x2.
"""
import argparse
import fcntl
import hashlib
import ipaddress
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEASE_PATH = Path(os.environ.get("AA_LEASE", str(ROOT / "VAST_LEASE_AA.json")))
RUN = Path(os.environ.get("AA_RUN", str(ROOT / ".work" / "aa_run")))
VASTAI = os.environ.get("AA_VASTAI", str(Path.home() / ".local/bin/vastai"))
SSH = os.environ.get("AA_SSH", "ssh")
SCP = os.environ.get("AA_SCP", "scp")
SSH_KEY = Path(os.environ.get("AA_SSH_KEY", str(Path.home() / ".ssh/id_ed25519")))
R_MOUNT = Path(os.environ.get("AA_ARCHIVE_MOUNT", str(ROOT / "archive")))
R_LAB = Path(os.environ.get("AA_ARCHIVE_LAB", str(R_MOUNT / "gmx5x-lab")))
R_DEST_DEFAULT = R_LAB / "aa_gpu_kernel_20261220"
R_DEST = Path(os.environ.get("AA_R_DEST", str(R_DEST_DEFAULT)))
LABEL_PREFIX = "gmx5x_aa_"
LABEL_RE = re.compile(r"^gmx5x_aa_[a-z0-9]{1,12}$")
FOREIGN_IDS = frozenset(int(x) for x in os.environ.get("AA_FOREIGN_IDS", "").split(",") if x.strip())
BLACKLIST = frozenset(x.strip() for x in os.environ.get("AA_BLACKLIST_IPS", "").split(",") if x.strip())
IMAGE = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
DISK_GB = 50
HOURS_PER_MONTH = 720.0  # Vast storage_cost is $/GB/month
REMOTE_ROOT = "/root/aa"
HYBRID_CPU_RE = re.compile(r"1[234]th Gen|i[3579]-1[234]\d{3}|Core.*Ultra")
GPU_PRICE_CAPS = {"RTX 4090": 0.40, "RTX 4080S": 0.28, "RTX 4080 SUPER": 0.28, "RTX 4070S Ti": 0.28,
                  "RTX 4070 Ti SUPER": 0.28}
MIN_VCPU = 12
MIN_RELIABILITY = 0.95
MAX_INET_USD_GB = 0.05
CREDIT_MARGIN_USD = 0.50  # create/start need pause threshold + this
SPEND_MARGIN_USD = 0.10   # never start work that leaves less than this under the cap
STOCK_TEARDOWN_USD = 0.02  # reserved from the stock sub-cap for pull + stop
CREDIT_POLL_S = 300.0
WORKER_GRACE_MIN = 12.0
SUITE_SLACK_S = 900.0  # suite legs: verify + gunzip + collect around the script's own timeout
# VM clock (live g4 2026-12-20: the VM clock read ~1115 s behind ours; VERA 1406, LYRA 1408, NEON): the worker and the
# deadman compare --deadline-utc / --horizon-utc with the VM clock, so launch passes both on the VM's clock
VM_CLOCK_CMD = "date +%s.%N"  # the VM's CLOCK_REALTIME as epoch seconds (zone-free)
VM_CLOCK_SAMPLES = 3
VM_CLOCK_MAX_RTT_S = 10.0  # a slower round trip cannot place the VM clock well enough to convert the deadline
VM_CLOCK_STEP_S = 5.0  # watch: an offset change beyond this (plus both measurements' uncertainty) is a clock step
VM_CLOCK_NOTE_S = 60.0  # launch: an offset beyond this is printed (converted, never refused)
# LYRA 1408 sec 2.1: one nvidia-smi stamp in the telemetry sampler's own environment (aa_bench nvsmi_env: TZ=UTC,
# LC_ALL=C) between two VM epochs, then the VM's own zone
VM_TZ_CMD = ("date +%s.%N && TZ=UTC LC_ALL=C nvidia-smi --query-gpu=timestamp --format=csv,noheader -i 0 && "
             "date +%s.%N && env -u TZ date +%z")
VM_TZ_TOL_S = 2.0  # NEON 2026-12-20: refuse a launch whose nvidia-smi stamp reads > 2 s off the VM's UTC clock
NVSMI_STAMP_RE = re.compile(r"\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\.\d+")
VM_CLOCK_RULE = ("NEON-ratified LYRA 1408 sec 2.2: a timed leg whose window contains a recorded > 5 s VM clock step "
                 "(forward or backward) is not scored of record and is re-run")
SAFE_REL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./@+-]{0,220}$")
PRIVATE_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
GATE_DIRS = (ROOT / "inbox", ROOT / "docs") + tuple(
    Path(x) for x in os.environ.get("AA_GATE_DIRS", "").split(os.pathsep) if x.strip()
)


class AaError(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise AaError(why)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def fmt_utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact(text):
    return PRIVATE_RE.sub("<redacted>", str(text or ""))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def event(**rec):
    RUN.mkdir(parents=True, exist_ok=True)
    rec["utc"] = utc_now()
    with open(RUN / "events.jsonl", "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


# =============================================================================================== lease
@contextmanager
def lease_lock():
    RUN.mkdir(parents=True, exist_ok=True)
    with open(RUN / "lease.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def load_lease():
    with lease_lock():
        lease = read_json(LEASE_PATH)
    need(lease.get("label_prefix") == LABEL_PREFIX and str(lease.get("owner", "")).startswith("VERA"),
         "lease is not the VERA-owned gmx5x_aa_ lease")
    return lease


def update_lease(mutator):
    with lease_lock():
        data = read_json(LEASE_PATH)
        mutator(data)
        data["spent_usd"] = round(spend_estimate(data), 4)
        data["stock_spent_usd"] = round(stock_spend(data), 4)
        data["updated_utc"] = utc_now()
        write_json(LEASE_PATH, data)
        return data


def seg_cost(a, seg, now):
    t0 = parse_utc(seg["start_utc"])
    t1 = parse_utc(seg["end_utc"]) if seg.get("end_utc") else now
    rate = float(a["dph_total"]) if seg["state"] == "running" else float(a.get("storage_dph", 0.0))
    return max(0.0, t1 - t0) / 3600.0 * rate


def spend_estimate(lease, now=None):
    """Closed history + active segments (running: all-in dph; stopped: storage dph) + recorded network."""
    now = now or time.time()
    total = sum(float(h.get("cost_usd", 0.0)) for h in lease.get("history") or [])
    a = lease.get("active_instance")
    if a:
        total += sum(seg_cost(a, s, now) for s in a.get("segments", []))
        total += float(a.get("network_usd", 0.0))
    return total


def stock_spend(lease, now=None):
    """Running cost inside the stock windows (the whole M0 session, from create to its stop, counts as stock)."""
    now = now or time.time()
    total = sum(float(h.get("stock_usd", 0.0)) for h in lease.get("history") or [])
    a = lease.get("active_instance")
    if a:
        for ps in a.get("paired_stock", []):  # M4: stock legs inside an engine session (reservation until reconciled)
            s = ps.get("seconds") if ps.get("seconds") is not None else ps.get("reserved_s", 0.0)
            total += float(s) / 3600.0 * float(ps.get("dph") or a["dph_total"])
        for w in a.get("stock_windows", []):
            w0 = parse_utc(w["start_utc"])
            w1 = parse_utc(w["end_utc"]) if w.get("end_utc") else now
            for seg in a.get("segments", []):
                if seg["state"] != "running":
                    continue
                s0 = parse_utc(seg["start_utc"])
                s1 = parse_utc(seg["end_utc"]) if seg.get("end_utc") else now
                total += max(0.0, min(w1, s1) - max(w0, s0)) / 3600.0 * float(a["dph_total"])
    return total


def credit_thresholds(lease):
    floor = float(lease.get("shared_credit_floor_usd", 3.00))
    pause = 3.20 if lease.get("w2a_finished_utc") else float(lease.get("shared_credit_pause_while_w2a_usd", 4.00))
    return {"floor": floor, "pause": max(pause, floor), "start_min": max(pause, floor) + CREDIT_MARGIN_USD}


# =============================================================================================== vastai
def vast_json(*args, timeout=90):
    out = subprocess.run([VASTAI, *map(str, args), "--raw"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         timeout=timeout, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    need(out.returncode == 0, "vastai call failed: " + redact(out.stderr[-300:]))
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        raise AaError("vastai returned non-JSON output: " + redact(out.stdout[-200:])) from None


def credit_usd():
    return float(vast_json("show", "user").get("credit", 0.0))


def show_instance(ident):
    need(int(ident) not in FOREIGN_IDS, "refusing a foreign instance id")
    data = vast_json("show", "instance", int(ident))
    return data.get("instances", data) if isinstance(data, dict) else data


def own_rows():
    """`show instances` reduced in-process to gmx5x_aa_* rows; every other row is dropped unread."""
    data = vast_json("show", "instances")
    rows = data.get("instances", data) if isinstance(data, dict) else data
    return [r for r in rows if str(r.get("label") or "").startswith(LABEL_PREFIX)]


def offer_dph(o, disk_gb=DISK_GB):
    return float(o.get("dph_base") or 0.0) + float(o.get("storage_cost") or 0.0) * disk_gb / HOURS_PER_MONTH


MIN_DURATION_DAYS = 2.0
WAIVED_MIN_DURATION_DAYS = 1.0  # NEON 2026-12-20 (g2 GPU rented out): targeted waiver floor, never below one day


def offer_checks(o, min_days=MIN_DURATION_DAYS):
    gpu = str(o.get("gpu_name") or "")
    cap = GPU_PRICE_CAPS.get(gpu)
    dph = offer_dph(o)
    ip = str(o.get("public_ipaddr") or "").strip()
    checks = {
        "gpu_model": cap is not None,
        "sm89": int(o.get("compute_cap") or 0) == 890,
        "one_gpu": int(o.get("num_gpus") or 0) == 1,
        "unshared": float(o.get("gpu_frac") or 0.0) == 1.0,
        "verified": o.get("verification") == "verified" or o.get("verified") is True,
        "rentable": bool(o.get("rentable")) and not o.get("rented"),
        "on_demand": not o.get("is_bid"),
        "not_blacklisted": ip not in BLACKLIST,
        "non_hybrid": not HYBRID_CPU_RE.search(o.get("cpu_name") or ""),
        "vcpu": float(o.get("cpu_cores_effective") or 0) >= MIN_VCPU,
        "disk": float(o.get("disk_space") or 0) >= DISK_GB,
        "duration": float(o.get("duration") or 0) / 86400.0 >= min_days,
        "cuda": float(o.get("cuda_max_good") or 0) >= 12.8,
        "reliability": float(o.get("reliability") or o.get("reliability2") or 0) >= MIN_RELIABILITY,
        "direct_ports": int(o.get("direct_port_count") or 0) >= 1,
        "egress": float(o.get("inet_up_cost") or 0.0) <= MAX_INET_USD_GB,
        "price": cap is not None and dph <= cap,
    }
    return checks, dph


def rank_offers(offers, min_days=MIN_DURATION_DAYS):
    """Passing offers, cheapest first, RTX 4090 preferred over the 4080S / 4070 Ti SUPER tier at equal price."""
    passing, rejected = [], {}
    for o in offers:
        checks, dph = offer_checks(o, min_days)
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            rejected[bad[0]] = rejected.get(bad[0], 0) + 1
            continue
        passing.append((round(dph, 6), 0 if o.get("gpu_name") == "RTX 4090" else 1, int(o["id"]), o))
    passing.sort(key=lambda t: (t[1], t[0]))
    return passing, rejected


def sanitize_offer(dph, o):
    return {"offer_id": int(o["id"]), "gpu": o.get("gpu_name"), "dph_50gb": round(dph, 4),
            "vcpu": round(float(o.get("cpu_cores_effective") or 0), 1), "cpu": (o.get("cpu_name") or "").strip()[:40],
            "ram_gb": round(float(o.get("cpu_ram") or 0) / 1024, 1), "dur_days": round(float(o.get("duration") or 0) /
                                                                                       86400.0, 1),
            "reliability": round(float(o.get("reliability") or o.get("reliability2") or 0), 4),
            "cuda_max": o.get("cuda_max_good"), "inet_up_usd_gb": o.get("inet_up_cost"),
            "region": str(o.get("geolocation") or "").split(",")[-1].strip()}


def search_offers():
    """One query per allowed GPU model, deduplicated. An unfiltered sm_89 search returns only the CLI's default 64
    cheapest offers (live 2026-12-20: 61 rejected + 3 passing = 64, no RTX 4090 ever listed), so it hid the models
    the ranking prefers."""
    seen, out = set(), []
    for name in GPU_PRICE_CAPS:
        q = f"compute_cap=890 num_gpus=1 rentable=true verified=true gpu_name={name.replace(' ', '_')}"
        for o in vast_json("search", "offers", q, "-o", "dph_total", "--limit", "200", timeout=180):
            if int(o.get("id", 0)) not in seen:
                seen.add(int(o.get("id", 0)))
                out.append(o)
    return out


# =============================================================================================== instance checks
def check_record(record, lease, *, strict=True):
    a = lease.get("active_instance")
    need(a and not a.get("destroyed"), "no active AA instance in the lease")
    ident, label = int(a["id"]), str(a.get("label", ""))
    need(ident > 0 and ident not in FOREIGN_IDS, "refusing a foreign or invalid instance id")
    need(LABEL_RE.fullmatch(label), "lease label is not gmx5x_aa_*")
    need(isinstance(record, dict) and int(record.get("id", -1)) == ident, "instance id mismatch")
    need(str(record.get("label") or "") == label, "instance label mismatch")
    if strict:
        ip = str(record.get("public_ipaddr") or "").strip()
        if ip:
            ipaddress.IPv4Address(ip)
            need(ip not in BLACKLIST, "blacklisted host")
        if record.get("gpu_frac") is not None:
            need(float(record["gpu_frac"]) == 1.0, "shared GPU allocation")
        if record.get("num_gpus") is not None:
            need(int(record["num_gpus"]) == 1, "multi-GPU allocation")
        if record.get("actual_status") == "running" and record.get("dph_total") is not None:
            need(float(record["dph_total"]) <= float(a["dph_total"]) * 1.05 + 1e-6, "hourly cost changed")
    return a


def guard(*, require_running=False):
    lease = load_lease()
    a = lease.get("active_instance")
    need(a, "no active AA instance")
    record = show_instance(int(a["id"]))
    check_record(record, lease)
    if require_running:
        need(record.get("actual_status") == "running", "instance is not running")
    spent = spend_estimate(lease)
    need(spent < float(lease["budget_cap_usd"]) - SPEND_MARGIN_USD, f"track spend ${spent:.3f} reached the cap")
    return lease, record, spent


def ssh_target(record):
    ports = (record.get("ports") or {}).get("22/tcp") or []
    need(ports, "direct SSH port not ready")
    port = int(ports[0]["HostPort"])
    need(0 < port < 65536, "invalid port")
    ip = str(ipaddress.IPv4Address(str(record["public_ipaddr"]).strip()))
    need(ip not in BLACKLIST, "blacklisted host")
    return ip, port


def ssh_opts(ident):
    hosts = RUN / f"known_hosts_{int(ident)}"
    hosts.parent.mkdir(parents=True, exist_ok=True)
    return ["-F", "/dev/null", "-o", "IdentitiesOnly=yes", "-i", str(SSH_KEY), "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={hosts}", "-o", "UpdateHostKeys=no",
            "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3", "-o", "LogLevel=ERROR"]


class Remote:
    """Guarded SSH/SCP to the own lease; the target is re-derived from a fresh `show instance` on construction."""

    def __init__(self):
        self.lease, self.record, self.spent = guard(require_running=True)
        self.ident = int(self.lease["active_instance"]["id"])
        self.ip, self.port = ssh_target(self.record)
        self.master = None

    def mux(self):
        """Carry this Remote's later ssh/scp calls over one authenticated connection (live 2026-12-20: per-call
        handshakes were refused after ~54-158 connections; a stage made ~4 per file). main() closes it."""
        if self.master is None:
            self.master = SshMaster(self)
        self.master.ensure()
        return self

    def close(self):
        if self.master is not None:
            self.master.close()
            self.master = None

    def opts(self):
        return [*ssh_opts(self.ident), *(self.master.opts() if self.master is not None else [])]

    def run(self, command, *, timeout=600, check=True, stdin=None):
        argv = [SSH, *self.opts(), "-T", "-p", str(self.port), f"root@{self.ip}", command]
        res = subprocess.run(argv, stdin=stdin if stdin is not None else subprocess.DEVNULL, capture_output=True,
                             timeout=timeout)
        if check and res.returncode != 0:
            raise AaError(f"remote rc={res.returncode}: " + redact(res.stderr.decode(errors="replace")[-400:]))
        return res

    def text(self, command, **kw):
        return self.run(command, **kw).stdout.decode(errors="replace")

    def put(self, local, remote_path, sha, *, timeout=1800):
        """scp one file (CLAUDE.md: scp, never rsync), then verify its SHA-256 on the VM."""
        need(re.fullmatch(r"/root/aa/[A-Za-z0-9_./@+-]{1,200}", remote_path) and ".." not in remote_path,
             f"unsafe remote path {remote_path}")
        have = self.text(f"sha256sum {shlex.quote(remote_path)} 2>/dev/null || true", timeout=120).split()
        if have and have[0] == sha:
            return "present"
        self.run(f"mkdir -p {shlex.quote(str(Path(remote_path).parent))}", timeout=60)
        res = subprocess.run([SCP, *self.opts(), "-q", "-P", str(self.port), str(local),
                              f"root@{self.ip}:{remote_path}"], stdin=subprocess.DEVNULL, capture_output=True,
                             timeout=timeout)
        need(res.returncode == 0, f"scp of {Path(local).name} failed: " +
             redact(res.stderr.decode(errors='replace')[-200:]))
        got = self.text(f"sha256sum {shlex.quote(remote_path)}", timeout=300).split()
        need(got and got[0] == sha, f"remote digest mismatch for {Path(local).name}")
        return "uploaded"


# =============================================================================================== lifecycle
def accepted(stdout, verb, ident):
    return f"{verb} instance {int(ident)}." in [ln.strip() for ln in (stdout or "").splitlines()]


def gate_ok(path):
    p = Path(path).resolve()
    need(p.is_file() and any(str(p).startswith(str(d.resolve()) + "/") for d in GATE_DIRS),
         "the AA-P0 gate note must be a file under gmx5x-aa/inbox, gmx5x-aa/docs or gmx5x-lab/inbox/neon")
    return {"path": str(p), "sha256": sha256_file(p)}


def cmd_status(a):
    lease = load_lease()
    out = {"spent_usd": round(spend_estimate(lease), 4), "stock_spent_usd": round(stock_spend(lease), 4),
           "cap_usd": lease["budget_cap_usd"], "stock_subcap_usd": lease["stock_subcap_usd"],
           "credit_thresholds": credit_thresholds(lease)}
    try:
        out["credit_usd"] = round(credit_usd(), 2)
    except AaError as e:
        out["credit_error"] = str(e)[:120]
    act = lease.get("active_instance")
    if act:
        rec = show_instance(int(act["id"]))
        check_record(rec, lease, strict=False)
        out["instance"] = {"label": act["label"], "actual_status": rec.get("actual_status"),
                           "intended_status": rec.get("intended_status"), "gpu": rec.get("gpu_name"),
                           "dph_total": act["dph_total"], "segments": len(act.get("segments", []))}
    out["own_rows"] = [{"label": r.get("label"), "status": r.get("actual_status")} for r in own_rows()]
    print(json.dumps(out, indent=1))
    return 0


def cmd_offers(a):
    passing, rejected = rank_offers(search_offers())
    print(json.dumps({"passing": [sanitize_offer(d, o) for d, _, _, o in passing[:8]], "rejected": rejected}, indent=1))
    return 0


def cmd_create(a):
    gate = gate_ok(a.gate)
    need(LABEL_RE.fullmatch(a.label), "label must be gmx5x_aa_<a-z0-9>")
    lease = load_lease()
    need(not lease.get("active_instance"), "the AA lease already has an active instance")
    need(int(lease.get("max_active_gpus", 1)) == 1, "lease max_active_gpus is not 1")
    need(not own_rows(), "a gmx5x_aa_* instance already exists")
    th = credit_thresholds(lease)
    credit = credit_usd()
    need(credit >= th["start_min"], f"shared credit ${credit:.2f} < create minimum ${th['start_min']:.2f}")
    spent = spend_estimate(lease)
    cap = float(lease["budget_cap_usd"])
    need(spent < cap - 1.0, f"track spend ${spent:.2f} leaves under $1 of the ${cap:.2f} cap")
    if a.stock_session:
        need(stock_spend(lease) < float(lease["stock_subcap_usd"]) - 0.10, "stock sub-cap has no room left")
    min_days, waiver = MIN_DURATION_DAYS, None
    if a.min_duration_days is not None and a.min_duration_days < MIN_DURATION_DAYS:
        # NEON's targeted min-duration waiver: one named offer, a written reason, never under one day
        need(a.min_duration_days >= WAIVED_MIN_DURATION_DAYS, f"--min-duration-days is below {WAIVED_MIN_DURATION_DAYS:g}")
        need(a.offer and (a.duration_waiver or "").strip(), "a min-duration waiver needs --offer and --duration-waiver")
        min_days = float(a.min_duration_days)
        waiver = {"min_days": min_days, "reason": a.duration_waiver.strip()[:300]}
    passing, rejected = rank_offers(search_offers(), min_days)
    if a.offer:
        passing = [p for p in passing if p[2] == int(a.offer)]
    print(json.dumps({"credit_usd": round(credit, 2), "spent_usd": round(spent, 4), "rejected": rejected,
                      "passing": [sanitize_offer(d, o) for d, _, _, o in passing[:5]]}, indent=1))
    need(passing, "no offer passes the checks")
    if not a.execute:
        print(f"dry run: would create {a.label} from offer {passing[0][2]} (add --execute)")
        return 0
    for dph, _, offer, o in passing[:3]:
        res = subprocess.run([VASTAI, "create", "instance", str(offer), "--image", IMAGE, "--disk", str(DISK_GB),
                              "--label", a.label, "--ssh", "--direct", "--cancel-unavail", "--raw"],
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        try:
            ident = int(json.loads(res.stdout).get("new_contract") or 0)
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            ident = 0
        mine = own_rows()
        if ident <= 0 and not mine:
            event(event="create_refused", offer=offer)
            print(f"offer {offer}: create refused; next")
            continue
        need(len(mine) == 1 and (ident <= 0 or int(mine[0]["id"]) == ident), "unexpected gmx5x_aa_* instances")
        ident = int(mine[0]["id"])
        need(ident not in FOREIGN_IDS and str(mine[0].get("label")) == a.label, "create returned a foreign instance")
        now = utc_now()

        def record(d):
            d["active_instance"] = {
                "owner": "VERA", "id": ident, "label": a.label, "offer_id": offer, "gpu_name": o.get("gpu_name"),
                "cpu_name": (o.get("cpu_name") or "").strip()[:60], "vcpu": float(o.get("cpu_cores_effective") or 0),
                "disk_gb": DISK_GB, "image": IMAGE, "dph_total": round(dph, 6),
                "storage_dph": round(float(o.get("storage_cost") or 0) * DISK_GB / HOURS_PER_MONTH, 6),
                "inet_up_usd_gb": float(o.get("inet_up_cost") or 0.0), "gate": gate, "created_utc": now,
                "segments": [{"state": "running", "start_utc": now, "reason": "create"}],
                "stock_windows": [{"start_utc": now, "reason": "AA-M0 stock session"}] if a.stock_session else [],
                "network_usd": 0.0, "destroyed": False}
            if waiver:
                d["active_instance"]["duration_waiver"] = dict(waiver, offer_days=round(
                    float(o.get("duration") or 0) / 86400.0, 2))
        update_lease(record)
        event(event="created", label=a.label, offer=offer, dph=round(dph, 4), duration_waiver=waiver)
        print(json.dumps({"created": a.label, "offer": offer, "dph_total": round(dph, 4),
                          "vcpu": float(o.get("cpu_cores_effective") or 0), "gpu": o.get("gpu_name")}))
        return 0
    raise AaError("every passing offer refused the create: nothing was created")


def wait_running(timeout_s=900, poll_s=15):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        lease, rec = load_lease(), None
        rec = show_instance(int(lease["active_instance"]["id"]))
        check_record(rec, lease)
        if rec.get("actual_status") == "running" and ((rec.get("ports") or {}).get("22/tcp")):
            try:
                Remote().run("true", timeout=60)
                return rec
            except (AaError, subprocess.TimeoutExpired):
                pass
        time.sleep(poll_s)
    raise AaError("instance not reachable over SSH in time: stop it if it does not come up")


def cmd_wait(a):
    rec = wait_running(a.timeout)
    print(json.dumps({"running": True, "gpu": rec.get("gpu_name")}))
    return 0


def stop_instance(reason):
    lease = load_lease()
    act = lease.get("active_instance")
    need(act, "no active AA instance to stop")
    ident = int(act["id"])
    check_record(show_instance(ident), lease, strict=False)
    res = subprocess.run([VASTAI, "stop", "instance", str(ident)], stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, timeout=90)
    # require the acceptance line, not exit 0: vastai refuses with exit 0, and only an accepted explicit stop cancels a
    # queued start ("state change queued" can still start the VM minutes later; lab VAL-S5/S5b 2026-12-19)
    need(res.returncode == 0 and accepted(res.stdout, "stopping", ident),
         "vastai stop refused: " + redact(f"{res.stdout or ''} {res.stderr or ''}".strip()[-200:]))
    stopped = False
    for _ in range(8):
        after = show_instance(ident)
        stopped = str(after.get("intended_status") or after.get("cur_state") or "") in ("stopped", "exited") or \
            str(after.get("actual_status") or "") in ("stopped", "exited", "offline")
        if stopped:
            break
        time.sleep(5)
    now = utc_now()

    def mark(d):
        act2 = d["active_instance"]
        segs = act2.setdefault("segments", [])
        if segs and not segs[-1].get("end_utc"):
            segs[-1]["end_utc"] = now
        segs.append({"state": "stopped", "start_utc": now, "reason": reason[:160]})
        for w in act2.get("stock_windows", []):
            w.setdefault("end_utc", now)
    update_lease(mark)
    event(event="stop", reason=reason[:160], confirmed=stopped)
    need(stopped, "stop requested but the instance does not report stopped yet: re-check with status")
    return True


def start_instance(reason, stock_session=False):
    lease = load_lease()
    act = lease.get("active_instance")
    need(act, "no active AA instance to start")
    ident = int(act["id"])
    rec = show_instance(ident)
    check_record(rec, lease, strict=False)
    need(str(rec.get("actual_status") or "") != "running", "instance is already running")
    need(len(own_rows()) == 1, "expected exactly one gmx5x_aa_* instance")
    th = credit_thresholds(lease)
    credit = credit_usd()
    need(credit >= th["start_min"], f"shared credit ${credit:.2f} < start minimum ${th['start_min']:.2f}")
    spent = spend_estimate(lease)
    need(spent < float(lease["budget_cap_usd"]) - 0.5, f"track spend ${spent:.3f} leaves no room to resume")
    res = subprocess.run([VASTAI, "start", "instance", str(ident)], stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, timeout=90)
    need(res.returncode == 0 and accepted(res.stdout, "starting", ident),
         "vastai start refused: " + redact(f"{res.stdout or ''} {res.stderr or ''}".strip()[-200:]))
    now = utc_now()

    def mark(d):
        act2 = d["active_instance"]
        segs = act2.setdefault("segments", [])
        if segs and not segs[-1].get("end_utc"):
            segs[-1]["end_utc"] = now
        segs.append({"state": "running", "start_utc": now, "reason": reason[:160]})
        if stock_session:  # resume the M0 stock session: a new window, counted against the same $0.35 sub-cap
            act2.setdefault("stock_windows", []).append({"start_utc": now, "reason": reason[:160]})
    update_lease(mark)
    event(event="start", reason=reason[:160], stock_session=bool(stock_session))
    return True


def cmd_stop(a):
    stop_instance(a.reason)
    print("stopped")
    return 0


def cmd_start(a):
    start_instance(a.reason, stock_session=a.stock_session)
    print("start accepted")
    return 0


def stock_window(open_, reason):
    """Open or close the stock window on the running VM, so one boot can run engine work (e.g. a resumed pull) and
    the step-0 stock legs while only the stock legs' time counts against the stock sub-cap. stop still closes an open
    window; suite (engine) launches still refuse while one is open."""
    lease = load_lease()
    act = lease.get("active_instance")
    need(act, "no active AA instance")
    rec = show_instance(int(act["id"]))
    check_record(rec, lease, strict=False)
    need(str(rec.get("actual_status") or "") == "running", "the instance is not running: start --stock-session instead")
    wins = act.get("stock_windows") or []
    is_open = bool(wins) and not wins[-1].get("end_utc")
    if open_:
        need(not is_open, "a stock window is already open")
        left = float(lease["stock_subcap_usd"]) - stock_spend(lease) - STOCK_TEARDOWN_USD
        need(left > 0.01, f"stock sub-cap has no room left (${left:.3f})")
    else:
        need(is_open, "no stock window is open")
    now = utc_now()

    def mark(d):
        w = d["active_instance"].setdefault("stock_windows", [])
        if open_:
            w.append({"start_utc": now, "reason": reason[:160]})
        else:
            w[-1]["end_utc"] = now
    update_lease(mark)
    event(event="stock_window", open=bool(open_), reason=reason[:160])
    return True


def cmd_stock_window(a):
    stock_window(a.open, a.reason)
    print("stock window " + ("opened" if a.open else "closed"))
    return 0


# =============================================================================================== stage / launch
def stage_files(plan, plan_path, bench_path, inputs_root):
    """(local, remote, sha) for the worker, its plan and every pinned input."""
    files = [(bench_path, f"{REMOTE_ROOT}/aa_bench.py", sha256_file(bench_path)),
             (plan_path, f"{REMOTE_ROOT}/in/plan_m0.json", sha256_file(plan_path))]
    for rel, sha in sorted(plan["inputs"].items()):
        need(rel.startswith("in/") and ".." not in rel, f"bad input path {rel}")
        local = inputs_root / rel[3:]
        need(local.is_file() and sha256_file(local) == sha, f"staged input {rel} is not the pinned file")
        files.append((local, f"{REMOTE_ROOT}/{rel}", sha))
    return files


def cmd_stage(a):
    root_for(a.tag)  # validates the tag before any file is read
    if a.tag != "m0":
        return stage_suite(a.tag)
    plan_path = RUN / "plan_m0.json"
    plan = read_json(plan_path)
    bench = ROOT / "src" / "aa_bench.py"
    need(plan["tool_sha256"] == sha256_file(bench), "aa_bench.py changed after the plan was written: re-plan")
    files = stage_files(plan, plan_path, bench, ROOT / ".work" / "aa_inputs")
    rem = Remote().mux()
    rem.run(f"mkdir -p {REMOTE_ROOT}/in {REMOTE_ROOT}/state {REMOTE_ROOT}/incoming", timeout=60)
    rem.run("export DEBIAN_FRONTEND=noninteractive; (apt-get -qq update && apt-get -yq --no-install-recommends install "
            f"{' '.join(plan['apt'])}) > {REMOTE_ROOT}/state/apt.log 2>&1", timeout=1500)
    need(R_MOUNT.is_dir() and subprocess.call(["mountpoint", "-q", str(R_MOUNT)]) == 0 and R_LAB.is_dir(),
         "R: is not mounted")
    st = plan["stock"]
    for rel, sha, size in (st["archive"], st["data"][:3]):
        src = R_LAB / rel
        need(src.is_file() and src.stat().st_size == size, f"{rel} missing on R:")
        rem.put(src, f"{REMOTE_ROOT}/incoming/{src.name}", sha)
    d = st["dir"]
    rem.run(f"set -euo pipefail; cd {REMOTE_ROOT}; if [ ! -f {d}/bin/gmx ] || [ ! -f {d}/lib/libgromacs.so.{st['so']}.0.0 ];"
            f" then zstd -dcq --long=31 incoming/{Path(st['archive'][0]).name} | tar -xf - --no-same-owner "
            f"{' '.join(f'{d}/{p}' for p in st['parts'])}; fi", timeout=900)
    member = st["data"][3]
    top = f"{d}/share/gromacs/top"
    rem.run(f"set -euo pipefail; cd {REMOTE_ROOT}; if [ ! -f {top}/residuetypes.dat ]; then zstd -dcq --long=31 "
            f"incoming/{Path(st['data'][0]).name} | tar -xf - --no-same-owner --transform "
            f"'s,^{re.escape(member)},{top},' {member}; fi", timeout=900)
    got = {}
    for local, remote, sha in files:
        got[remote] = rem.put(local, remote, sha)
    rem.run(f"printf '%s\\n' {int(rem.ident)} > {REMOTE_ROOT}/state/lease_id", timeout=60)
    txt = rem.text(f"sha256sum {REMOTE_ROOT}/{d}/bin/gmx {REMOTE_ROOT}/{d}/lib/libgromacs.so.{st['so']}.0.0; "
                   f"nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc", timeout=120)
    digests = dict((p, h) for h, p in re.findall(r"(?m)^([0-9a-f]{64})\s+(\S+)$", txt))
    need(digests.get(f"{REMOTE_ROOT}/{d}/bin/gmx") == st["gmx_sha256"] and
         digests.get(f"{REMOTE_ROOT}/{d}/lib/libgromacs.so.{st['so']}.0.0") == st["lib_sha256"], "stock build identity")
    event(event="staged", files=len(files))
    print(json.dumps({"staged": len(files), "uploaded": sum(v == "uploaded" for v in got.values()),
                      "host": redact(txt.strip().splitlines()[-2:])}, indent=1))
    return 0



# Fresh host (NEON ruling 2026-12-20 on the rented-out g2 GPU): every M1+ stage verifies M0 state on the VM (inputs, stock
# build, the M0 equilibration checkpoint and TPR its start uses). restore-m0 puts that state on a new VM from the R:
# archive, with no stock MD: apt deps and the stock build as the M0 stage installed them, both systems' pinned inputs,
# both M0 equilibration checkpoints and every M0 TPR (digests from the readback-verified R: index).
INPUTS_ROOT = ROOT / ".work" / "aa_inputs"
M0_EQUIL_RE = re.compile(r"m0/legs/001_equil_(ddao|w7018)_npt_g0/leg\.cpt")
M0_TPR_RE = re.compile(r"m0/tpr/(ddao|w7018)/([a-z0-9_]{1,40})\.tpr")
M0_WORK_TPRS = ("nvt", "npt_eq")  # the M0 worker ran these from work/<sys>/ (tpr_for); paired stock arms and R1 replay them


def m0_state_uploads():
    """(R: file, VM path, sha) for both M0 equilibration checkpoints and every M0 TPR, as the R: index lists them."""
    out = []
    for rel, sha in sorted(r_index().items()):
        e, t = M0_EQUIL_RE.fullmatch(rel), M0_TPR_RE.fullmatch(rel)
        if not (e or t):
            continue
        need(re.fullmatch(r"[0-9a-f]{64}", sha), f"bad R: index digest for {rel}")
        if e:
            s = e.group(1)
            out.append((R_DEST / rel, f"{REMOTE_ROOT}/work/{s}/legs/001_equil_{s}_npt_g0/leg.cpt", sha))
        else:
            out.append((R_DEST / rel, f"{REMOTE_ROOT}/outbox/tpr/{t.group(1)}/{t.group(2)}.tpr", sha))
            if t.group(2) in M0_WORK_TPRS:  # the same bytes where the M0 worker kept them (paired plans pin ../work/)
                out.append((R_DEST / rel, f"{REMOTE_ROOT}/work/{t.group(1)}/{t.group(2)}.tpr", sha))
    vm = {v for _, v, _ in out}
    for s in ("ddao", "w7018"):
        need(f"{REMOTE_ROOT}/work/{s}/legs/001_equil_{s}_npt_g0/leg.cpt" in vm, f"the R: index lists no {s} M0 checkpoint")
        need(f"{REMOTE_ROOT}/outbox/tpr/{s}/nvt.tpr" in vm, f"the R: index lists no {s} M0 nvt.tpr")
    return out


def cmd_restore_m0(a):
    plan = read_json(RUN / "plan_m0.json")
    need(r_ready(), "R: is not mounted")
    inputs = []
    for rel, sha in sorted(plan["inputs"].items()):
        need(rel.startswith("in/") and ".." not in rel.split("/"), f"bad input path {rel}")
        local = INPUTS_ROOT / rel[3:]
        need(local.is_file() and sha256_file(local) == sha, f"input {rel} is not the pinned file")
        inputs.append((local, f"{REMOTE_ROOT}/{rel}", sha))
    state = m0_state_uploads()
    for src, _, sha in state:  # read back on R: before anything travels
        need(src.is_file() and sha256_file(src) == sha, f"{src.name} on R: differs from the archive index")
    st = plan["stock"]
    stock = []
    for rel, sha, size in (st["archive"], st["data"][:3]):
        src = R_LAB / rel
        need(src.is_file() and src.stat().st_size == size, f"{rel} missing on R:")
        stock.append((src, f"{REMOTE_ROOT}/incoming/{src.name}", sha))
    rem = Remote().mux()
    rem.run(f"mkdir -p {REMOTE_ROOT}/in {REMOTE_ROOT}/state {REMOTE_ROOT}/incoming", timeout=60)
    rem.run("export DEBIAN_FRONTEND=noninteractive; (apt-get -qq update && apt-get -yq --no-install-recommends install "
            f"{' '.join(plan['apt'])}) > {REMOTE_ROOT}/state/apt.log 2>&1", timeout=1500)
    got = {}
    for local, remote, sha in stock:
        got[remote] = rem.put(local, remote, sha)
    d = st["dir"]
    rem.run(f"set -euo pipefail; cd {REMOTE_ROOT}; if [ ! -f {d}/bin/gmx ] || [ ! -f {d}/lib/libgromacs.so.{st['so']}.0.0 ];"
            f" then zstd -dcq --long=31 incoming/{Path(st['archive'][0]).name} | tar -xf - --no-same-owner "
            f"{' '.join(f'{d}/{p}' for p in st['parts'])}; fi", timeout=900)
    member = st["data"][3]
    top = f"{d}/share/gromacs/top"
    rem.run(f"set -euo pipefail; cd {REMOTE_ROOT}; if [ ! -f {top}/residuetypes.dat ]; then zstd -dcq --long=31 "
            f"incoming/{Path(st['data'][0]).name} | tar -xf - --no-same-owner --transform "
            f"'s,^{re.escape(member)},{top},' {member}; fi", timeout=900)
    for local, remote, sha in inputs + state:
        got[remote] = rem.put(local, remote, sha)
    rem.run(f"printf '%s\\n' {int(rem.ident)} > {REMOTE_ROOT}/state/lease_id", timeout=60)
    txt = rem.text(f"cd {REMOTE_ROOT} && sha256sum {d}/bin/gmx {d}/lib/libgromacs.so.{st['so']}.0.0; "
                   f"nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc", timeout=120)
    digests = dict((p, h) for h, p in re.findall(r"(?m)^([0-9a-f]{64})\s+(\S+)$", txt))
    need(digests.get(f"{d}/bin/gmx") == st["gmx_sha256"] and
         digests.get(f"{d}/lib/libgromacs.so.{st['so']}.0.0") == st["lib_sha256"], "stock build identity")
    event(event="restore_m0", files=len(got), m0_state=len(state), inputs=len(inputs))
    print(json.dumps({"restored": len(got), "uploaded": sum(v == "uploaded" for v in got.values()),
                      "m0_state": len(state), "inputs": len(inputs), "host": redact(txt.strip().splitlines()[-2:])},
                     indent=1))
    return 0

TAG_RE = re.compile(r"m[0-5]|m[1-5][b-z]|s0|g2[a-z]")  # g2<x>: G2-only runs of a shipped ELF  # s0: M0-S0 stock refs (NEON option A); m1b..: milestone re-checks


def root_for(tag):
    """M0 owns REMOTE_ROOT itself; later suite legs get their own run root (state, outbox, deadman) beside it."""
    need(TAG_RE.fullmatch(tag or ""), f"bad tag {tag!r}")
    return REMOTE_ROOT if tag == "m0" else f"{REMOTE_ROOT}/{tag}"


def launch_path(tag):
    return RUN / ("launch.json" if tag == "m0" else f"launch_{tag}.json")


def stage_wants(plan):
    """VM paths the stage verifies by digest, and the checkpoints that must be present, for a suite/step-0/paired
    plan (M4 paired: every system's start state and the M0 TPRs its stock legs replay)."""
    kind = plan.get("kind")
    want = dict(plan["vm_pins"]) if kind == "step0" else dict(plan["inputs"])  # step0: M0 inputs, TPRs, results
    if kind == "paired":
        starts = list((plan.get("starts") or {}).values())
    else:
        starts = [plan["start"]] if plan.get("start") is not None else []
    need(starts or kind == "step0", "suite plan without a start state")
    cpts = []
    for start in starts:
        if start.get("kind") == "cpt":
            want[start["tpr"]] = start["tpr_sha256"]
            need(re.fullmatch(r"\.\./[A-Za-z0-9_./-]+/leg\.cpt", start["cpt"]) and ".." not in start["cpt"].split("/")[1:],
                 f"bad checkpoint path {start['cpt']}")
            cpts.append(start["cpt"])
        else:
            want[start["rel"]] = start["sha256"]
    for sa in (plan.get("stock_arms") or {}).values() if kind == "paired" else ():
        want[sa["tpr"]] = sa["tpr_sha256"]
    r1 = ((plan.get("host_reprobe") or {}).get("r1") or {}) if kind == "paired" else {}
    if r1:  # LYRA 0930 R1: the M0 layout-probe TPR it replays
        want[r1["tpr"]] = r1["tpr_sha256"]
    return want, cpts


GATED_BIN_RE = re.compile(r"gated/m[0-9][a-z0-9]{0,3}_aa_md_cli\.gz")


def gated_uploads(plan):
    """M4 (VERA 0721, NEON-approved): each config's gated ELF travels as the gz plan-paired copied out of the R:
    archive into <run>/gated/; a rebuild on the VM would embed a new nvcc tmpxft_<pid> (never the gated binary)."""
    if plan.get("kind") == "suite":  # LYRA 0808: a G2-only suite runs one shipped gated ELF (none: it builds)
        g = plan.get("gated")
        if not g:
            return {}
        rel = g.get("local")
        need(isinstance(rel, str) and GATED_BIN_RE.fullmatch(rel) and g.get("vm_rel") == rel, f"bad gated binary path: {rel!r}")
        need((RUN / rel).is_file() and sha256_file(RUN / rel) == g.get("gz_sha256"), f"{rel} is not the pinned gated binary: re-plan")
        return {rel: g["gz_sha256"]}
    if plan.get("kind") != "paired":
        return {}
    gated = plan.get("gated") or {}
    need(gated, "the paired plan names no gated binaries")
    out = {}
    for c, g in sorted(gated.items()):
        rel = g.get("local")
        need(isinstance(rel, str) and GATED_BIN_RE.fullmatch(rel) and g.get("vm_rel") == rel,
             f"bad gated binary path for {c}: {rel!r}")
        need(out.get(rel, g.get("gz_sha256")) == g.get("gz_sha256"), f"{rel} pinned twice with different digests")
        local = RUN / rel
        need(local.is_file() and sha256_file(local) == g.get("gz_sha256"), f"{rel} is not the pinned gated binary: re-plan")
        out[rel] = g["gz_sha256"]
    return out


def extra_uploads(plan):
    """LYRA 0808: pinned extra inputs of a G2-only suite (the g2 start TRR), copied into <run>/extra/<tag>/ at plan time."""
    out = {}
    for k, e in sorted((plan.get("extra_inputs") or {}).items()) if plan.get("kind") == "suite" else ():
        rel = e.get("local")
        need(isinstance(rel, str) and re.fullmatch(r"extra/g2[a-z]/[A-Za-z0-9_.-]{1,80}", rel) and e.get("vm_rel") == rel
             and re.fullmatch(r"AA_[A-Z0-9_]{1,40}", k), f"bad extra input {k}: {rel!r}")
        need((RUN / rel).is_file() and sha256_file(RUN / rel) == e.get("sha256"), f"{rel} is not the pinned extra input: re-plan")
        out[rel] = e["sha256"]
    return out


def stage_suite(tag):
    """Engine suite leg (M1+): the pinned aa_bench.py, plan and sources into <root>/<tag>; inputs, stock tools and the
    M0 start state must already sit on this VM with the plan's digests (nothing stock is re-staged)."""
    plan_path = RUN / f"plan_{tag}.json"
    plan = read_json(plan_path)
    kind = plan.get("kind")
    need(kind in ("suite", "step0", "paired") and plan.get("tag") == tag and (kind == "step0") == (tag == "s0")
         and (kind != "paired" or re.fullmatch(r"m[45][b-z]?", tag)),  # m5<x>: AA-M5-3 (aa_bench PAIRED_TAG_RE)
         f"{plan_path.name} is not a {tag} suite/step-0/paired plan")
    bench = ROOT / "src" / "aa_bench.py"
    need(plan["tool_sha256"] == sha256_file(bench), "aa_bench.py changed after the plan was written: re-plan")
    root = root_for(tag)
    files = [(bench, f"{root}/aa_bench.py", plan["tool_sha256"]),
             (plan_path, f"{root}/in/plan_{tag}.json", sha256_file(plan_path))]
    for f in plan.get("files", []):  # a step-0 plan runs the pinned tool alone
        rel = f["rel"]
        need(rel.startswith("src/") and ".." not in rel.split("/") and SAFE_REL_RE.fullmatch(rel), f"bad file {rel}")
        local = ROOT / rel
        need(local.is_file() and sha256_file(local) == f["sha256"], f"{rel} changed after the plan was written: re-plan")
        files.append((local, f"{root}/{rel}", f["sha256"]))
    for rel, sha in sorted({**gated_uploads(plan), **extra_uploads(plan)}.items()):  # gated ELFs (never rebuilt), extras
        files.append((RUN / rel, f"{root}/{rel}", sha))
    rem = Remote().mux()
    rem.run(f"mkdir -p {root}/in {root}/state {root}/src", timeout=60)
    # the VM deadman arms only when <root>/state/lease_id names this container (live M1 2026-12-20: without it the
    # deadman exited unarmed and the local watch was the only stop)
    rem.run(f"printf '%s\\n' {int(rem.ident)} > {root}/state/lease_id", timeout=60)
    got = {}
    for local, remote, sha in files:
        got[remote] = rem.put(local, remote, sha)
    want, cpts = stage_wants(plan)
    for cpt in cpts:  # trjconv on the VM from the M0 equilibration checkpoint (no stock MD)
        here = rem.text(f"cd {root} && if test -s {cpt}; then echo present; else echo absent; fi", timeout=60)
        need(here.strip() == "present", "the M0 equilibration checkpoint is not on this VM (M0 state gone?)")
    st = plan["stock"]
    want[f"{st['dir']}/bin/gmx"] = st["gmx_sha256"]
    want[f"{st['dir']}/lib/libgromacs.so.{st['so']}.0.0"] = st["lib_sha256"]
    for rel in want:
        need(re.fullmatch(r"[A-Za-z0-9_./-]+", rel) and rel.startswith("../"), f"bad pinned path {rel}")
    txt = rem.text(f"cd {root} && sha256sum {' '.join(sorted(want))} 2>/dev/null; true", timeout=300)
    have = dict((path, h) for h, path in re.findall(r"(?m)^([0-9a-f]{64})\s+(\S+)$", txt))
    bad = [rel for rel, sha in sorted(want.items()) if have.get(rel) != sha]
    need(not bad, f"VM files differ from the plan (M0 state gone?): {bad[:4]}")
    event(event="staged", tag=tag, files=len(files), verified=len(want))
    print(json.dumps({"staged": len(files), "uploaded": sum(v == "uploaded" for v in got.values()),
                      "verified_on_vm": len(want), "tag": tag}, indent=1))
    return 0


def paired_stock_check(lease, plan):
    """The paired plan's stock budget, priced at this instance's rate, must fit what is left of NEON's allowance for
    its milestone (M4: stock_m4_allowance_usd; M5-3: stock_m5_allowance_usd, NEON 2026-12-20; every paired reservation
    or measured spend of the same milestone so far counts) and the stock sub-cap. Returns its USD."""
    a = lease["active_instance"]
    ms = str(plan.get("tag") or "m4")[:2]
    need(ms in ("m4", "m5"), f"no paired stock allowance for milestone {ms!r}")
    usd = float(plan["stock_budget_s"]) / 3600.0 * float(a["dph_total"])
    allow = float(lease.get(f"stock_{ms}_allowance_usd") or 0.0)
    used = 0.0
    for h in [a] + list(lease.get("history") or []):
        for ps in h.get("paired_stock", []) or []:
            if str(ps.get("tag") or "m4")[:2] != ms:  # per-milestone accounting (NEON 2026-12-20)
                continue
            s = ps.get("seconds") if ps.get("seconds") is not None else ps.get("reserved_s", 0.0)
            used += float(s) / 3600.0 * float(ps.get("dph") or a["dph_total"])
    need(used + usd <= allow + 1e-9,
         f"the paired stock budget (${usd:.4f}) does not fit the {ms.upper()} stock allowance (${allow:.4f}, "
         f"${used:.4f} used)")
    need(stock_spend(lease) + usd <= float(lease["stock_subcap_usd"]) + 1e-9,
         "the paired stock budget would break the stock sub-cap")
    return usd


def reconcile_paired_stock(tag):
    """M4: replace the launch-time stock reservation with the stock seconds the worker measured, read from the
    R: copy of its results. Without a readable value the reservation stays (conservative)."""
    lease = load_lease()
    act = lease.get("active_instance") or {}
    if not any(r.get("tag") == tag and r.get("seconds") is None for r in act.get("paired_stock", [])):
        return None
    try:
        secs = float(read_json(R_DEST / tag / "results" / f"{tag}_results.json")["stock_seconds"])
        need(math.isfinite(secs) and secs >= 0.0, "bad stock_seconds")
    except (OSError, ValueError, KeyError, TypeError, AaError):
        event(event="paired_stock_unreconciled", tag=tag)
        return None

    def upd(d):
        for r in d["active_instance"].get("paired_stock", []):
            if r.get("tag") == tag and r.get("seconds") is None:
                r["seconds"], r["reconciled_utc"] = round(secs, 3), utc_now()
    update_lease(upd)
    event(event="paired_stock_reconciled", tag=tag, seconds=round(secs, 3))
    return secs


def suite_deadline(lease, timeout_s, now=None):
    """Engine-only legs: the suite timeout plus setup/collect slack, capped by what is left of the track cap."""
    now = now or time.time()
    a = lease["active_instance"]
    cap_left = float(lease["budget_cap_usd"]) - spend_estimate(lease, now) - SPEND_MARGIN_USD
    need(cap_left > 0.05, f"track cap nearly spent (${cap_left:.3f} left)")
    return now + min(float(timeout_s) + SUITE_SLACK_S, cap_left / float(a["dph_total"]) * 3600.0)


DEADMAN_PROBES = 4
DEADMAN_PROBE_S = 10.0


def vm_clock_offset(rem, *, samples=VM_CLOCK_SAMPLES, wall=time.time):
    """VM clock minus local clock (s), from the round trip with the narrowest local bracket."""
    best = None
    for _ in range(samples):
        t_a = wall()
        out = rem.text(VM_CLOCK_CMD, timeout=30)
        t_b = wall()
        try:
            vm = float(out.strip().splitlines()[-1])
        except (ValueError, IndexError):
            raise AaError(f"unreadable VM clock reply {redact(out)[:60]!r}") from None
        need(math.isfinite(vm) and vm > 1.6e9, f"implausible VM clock {vm!r}")
        if best is None or t_b - t_a < best[2]:
            best = (vm, (t_a + t_b) / 2.0, t_b - t_a)
    vm, mid, rtt = best
    need(rtt <= VM_CLOCK_MAX_RTT_S, f"VM clock round trip {rtt:.1f} s > {VM_CLOCK_MAX_RTT_S:g} s: the offset is not "
                                    f"measurable")
    return {"offset_s": round(vm - mid, 3), "rtt_s": round(rtt, 3), "vm_epoch": round(vm, 3),
            "local_epoch": round(mid, 3), "measured_utc": fmt_utc(mid)}


def nvsmi_stamp_epoch(text):
    """An nvidia-smi --query-gpu=timestamp value read as UTC, the way aa_m4_score reads gpu.csv."""
    return datetime.strptime(text.strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()


def vm_tz_check(rem):
    """LYRA 1408 sec 2.1 (NEON 2026-12-20): an nvidia-smi stamp taken in the telemetry sampler's own environment must
    read, as UTC, within VM_TZ_TOL_S of the VM's [before, after] epochs. Otherwise every telemetry window is shifted by
    the zone offset, and a suite longer than that offset could pass V4 on another leg's samples. Records date +%z."""
    out = rem.text(VM_TZ_CMD, timeout=90)
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    try:  # date, nvidia-smi (a driver may print a warning line before its stamp), date, zone
        stamp = next(x for x in lines[1:-2] if NVSMI_STAMP_RE.fullmatch(x))
        e1, nv, e2, tz = float(lines[0]), nvsmi_stamp_epoch(stamp), float(lines[-2]), lines[-1]
    except (ValueError, IndexError, StopIteration):
        raise AaError(f"unreadable VM time-zone check reply {redact(out)[:120]!r}") from None
    need(re.fullmatch(r"[+-]\d{4}", tz), f"unreadable VM zone {redact(tz)[:20]!r}")
    off = nv - min(max(nv, e1), e2)  # 0 inside the VM's own bracket
    rec = {"nvsmi_minus_vm_utc_s": round(off, 3), "bracket_s": round(e2 - e1, 3), "vm_tz": tz, "nvsmi_stamp": stamp}
    need(abs(off) <= VM_TZ_TOL_S, f"LYRA 1408 sec 2.1: nvidia-smi under TZ=UTC stamps {off:+.1f} s off the VM's UTC "
                                  f"clock (VM zone {tz}): telemetry windows would not line up with the legs")
    return rec


def vm_clock_at_launch(rem):
    """Clock offset + time-zone check before anything starts; a refusal leaves the VM untouched."""
    clk, tzr = vm_clock_offset(rem), vm_tz_check(rem)
    if abs(clk["offset_s"]) > VM_CLOCK_NOTE_S:
        print(f"NOTE: the VM clock is {clk['offset_s']:+.1f} s off the local clock: the worker and the deadman get the "
              f"deadline and the horizon on the VM's clock", file=sys.stderr)
    return clk, tzr


class VmClockTrack:
    """VM-minus-local offsets seen by the watch's probes (a whole-second VM utc against the local bracket), and the
    steps among them. A step rebases, so a later step is measured from the new level."""

    def __init__(self, launch_clock=None):
        lc = launch_clock or {}
        self.samples, self.steps = [], []
        self.base = lc.get("offset_s")
        self.base_unc = float(lc.get("rtt_s") or 0.0) / 2.0
        self.base_source = "launch" if self.base is not None else None
        self.prev = (lc.get("vm_epoch"), lc.get("local_epoch")) if self.base is not None else None
        self.first = self.base
        self.resumed = 0

    def probe(self, vm_utc, t_a, t_b, tag):
        try:
            vm = parse_utc(vm_utc) + 0.5  # a whole-second stamp: the VM read lies in [s, s + 1)
        except (TypeError, ValueError):
            return None
        mid, unc = (t_a + t_b) / 2.0, 0.5 + (t_b - t_a) / 2.0
        off = vm - mid
        self.samples.append({"local_utc": fmt_utc(mid), "vm_utc": vm_utc, "offset_s": round(off, 2),
                             "unc_s": round(unc, 2)})
        if self.base is None:
            self.base, self.base_unc, self.base_source, self.first = off, unc, "first probe", off
        elif abs(off - self.base) > VM_CLOCK_STEP_S + unc + self.base_unc:
            dev = off - self.base
            pv = self.prev[0] if self.prev and self.prev[0] is not None else vm
            lo, hi = min(pv, vm) - abs(dev) - 1.0, max(pv, vm) + abs(dev) + 1.0
            st = {"dev_s": round(dev, 1), "from_offset_s": round(self.base, 1), "to_offset_s": round(off, 1),
                  "local_from_utc": fmt_utc(self.prev[1]) if self.prev and self.prev[1] is not None else None,
                  "local_to_utc": fmt_utc(mid), "vm_window_utc": [fmt_utc(math.floor(lo)), fmt_utc(math.ceil(hi))]}
            self.steps.append(st)
            event(event="vm_clock_step", tag=tag, **st)
            print(f"WARNING: VM clock step {dev:+.1f} s (offset {self.base:+.1f} -> {off:+.1f} s): timed legs in "
                  f"{st['vm_window_utc'][0]}..{st['vm_window_utc'][1]} (VM clock) are re-run, not scored",
                  file=sys.stderr)
            self.base, self.base_unc = off, unc
        self.prev = (vm, mid)
        return off

    def summary(self):
        offs = [s["offset_s"] for s in self.samples]
        dev = max((o - self.first for o in offs), key=abs, default=0.0) if self.first is not None else None
        return {"base_source": self.base_source, "base_offset_s": None if self.first is None else round(self.first, 2),
                "last_offset_s": offs[-1] if offs else None, "max_dev_s": None if dev is None else round(dev, 2),
                "samples": len(offs), "steps": len(self.steps)}

    def state(self):
        """The exact level, last probe and origin a restarted watch continues from (the rounded fields are for reading)."""
        return {"base": self.base, "base_unc": self.base_unc, "base_source": self.base_source, "first": self.first,
                "prev": list(self.prev) if self.prev else None, "resumed": self.resumed}

    @classmethod
    def resume(cls, tag, launch):
        """The track a watch starts with. A restarted watch continues RUN/vm_clock_<tag>.json of the same launch (its
        probes, steps, level and last probe, so a step during the gap is measured from the last probe before it); a
        record of another launch, or one that cannot be read, is set aside and the track starts at the launch's clock."""
        tr = cls(launch.get("vm_clock"))
        path = RUN / f"vm_clock_{tag}.json"
        if not path.exists():
            return tr
        try:
            old = read_json(path)
            st = old["track_state"]
            keep = same_launch(old, launch)
            got = (list(old["probes"]), list(old["steps"]), st["base"], float(st["base_unc"]), st["base_source"],
                   st["first"], tuple(st["prev"]) if st["prev"] else None, int(st["resumed"]) + 1)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            keep = False
        if keep:
            tr.samples, tr.steps, tr.base, tr.base_unc, tr.base_source, tr.first, tr.prev, tr.resumed = got
            event(event="vm_clock_resumed", tag=tag, samples=len(tr.samples), steps=len(tr.steps))
            return tr
        stamp, k = _aside_stamp(), 0
        aside = path.with_name(f"vm_clock_{tag}.superseded-{stamp}.json")
        while aside.exists():  # never rename over an earlier set-aside
            k += 1
            aside = path.with_name(f"vm_clock_{tag}.superseded-{stamp}-{k}.json")
        path.rename(aside)
        event(event="vm_clock_set_aside", tag=tag, to=aside.name)
        return tr


def same_launch(rec, launch):
    """A clock record belongs to the launch whose measured clock and deadline it carries."""
    return rec.get("launch_vm_clock") == launch.get("vm_clock") and rec.get("deadline_utc") == launch.get("deadline_utc")


def legs_in_step_windows(tag, steps):
    """Timed legs (results legs with t0_utc / t1_utc, VM clock) whose window meets a step's VM-clock window; None when
    the pulled results cannot be read (the rule is then applied on the R: copy)."""
    if not steps:
        return []
    try:
        legs = read_json(R_DEST / tag / "results" / f"{tag}_results.json").get("legs") or []
    except (OSError, ValueError, AttributeError):
        return None
    wins = [(parse_utc(s["vm_window_utc"][0]), parse_utc(s["vm_window_utc"][1])) for s in steps]
    out = []
    for leg in legs:
        try:
            t0, t1 = (datetime.fromisoformat(str(leg[k]).replace("Z", "+00:00")).timestamp()
                      for k in ("t0_utc", "t1_utc"))
        except (KeyError, TypeError, ValueError):
            continue
        if any(t0 <= hi and t1 >= lo for lo, hi in wins):
            out.append(leg.get("id"))
    return out


def vm_clock_doc(tag, launch, track, legs=None):
    return {"schema": "vera.aa.vm_clock/1", "tag": tag, "rule": VM_CLOCK_RULE, "step_threshold_s": VM_CLOCK_STEP_S,
            "launch_vm_clock": launch.get("vm_clock"), "launch_vm_tz": launch.get("vm_tz"),
            "deadline_utc": launch.get("deadline_utc"), "deadline_vm_utc": launch.get("deadline_vm_utc"),
            "horizon_utc": launch.get("horizon_utc"), "horizon_vm_utc": launch.get("horizon_vm_utc"),
            **track.summary(), "steps": track.steps, "legs_in_step_windows": legs, "probes": track.samples,
            "track_state": track.state()}


def vm_clock_save(tag, launch, track):
    """RUN/vm_clock_<tag>.json, after every sample: a watch that dies, or whose pull fails, leaves its record."""
    write_json(RUN / f"vm_clock_{tag}.json", vm_clock_doc(tag, launch, track))


def vm_clock_archive(tag, launch=None):
    """Complete RUN/vm_clock_<tag>.json (legs_in_step_windows from the pulled results on R:) and archive it as R:
    vm_clock/<tag>_vm_clock.json (indexed, read back; an identical copy is kept, an older one superseded). The watch
    calls it after its pull; a manual pull calls it when the watch's own pull failed or was skipped (LYRA 1428 sec 2.1,
    NEON-ratified: a run without its R: record is not of record). A record of another launch is never archived."""
    path = RUN / f"vm_clock_{tag}.json"
    launch = read_json(launch_path(tag)) if launch is None else launch
    rec = read_json(path)
    need(same_launch(rec, launch), f"RUN/vm_clock_{tag}.json is the record of another launch: not archived")
    legs = legs_in_step_windows(tag, rec.get("steps") or [])
    if legs != rec.get("legs_in_step_windows"):
        rec["legs_in_step_windows"] = legs
        write_json(path, rec)
    rel = f"vm_clock/{tag}_vm_clock.json"
    data = path.read_bytes()
    how = stream_to_r(["cat", str(path)], rel, hashlib.sha256(data).hexdigest(), len(data))
    event(event="vm_clock_archived", tag=tag, r_rel=rel, how=how)
    return rel, legs


def vm_clock_record(tag, launch, track, pulled):
    """The watch's last word: RUN/vm_clock_<tag>.json and, after a pull, R: vm_clock/<tag>_vm_clock.json."""
    vm_clock_save(tag, launch, track)
    rel = legs = None
    if pulled and r_ready():
        try:
            rel, legs = vm_clock_archive(tag, launch)
        except (AaError, OSError) as e:
            event(event="vm_clock_record_failed", tag=tag, why=redact(str(e))[:160])
    out = {k: v for k, v in track.summary().items() if k != "steps"}
    return dict(out, legs_in_step_windows=legs, steps=len(track.steps), r_rel=rel)


def launch_suite(tag, fresh=False):
    rem = Remote().mux()
    lease = rem.lease
    act = lease["active_instance"]
    wins = act.get("stock_windows") or []
    root = root_for(tag)
    plan = read_json(RUN / f"plan_{tag}.json")
    stock_legs = plan.get("kind") == "step0"
    if stock_legs:  # the step-0 refs are stock runs: their time must count against the stock sub-cap
        need(wins and not wins[-1].get("end_utc"), "the step-0 refs are stock legs: start --stock-session first")
    else:
        need(not wins or wins[-1].get("end_utc"),
             "suite legs are engine-only: the stock window is open (stop, then start without --stock-session)")
    paired = plan.get("kind") == "paired"
    if paired:  # M4 (NEON ruling b): stock legs inside the engine session, paid from the M4 allowance
        paired_stock_check(lease, plan)
    st = rem.text(f"cat {root}/state/status.json 2>/dev/null || true", timeout=60)
    if st.strip():
        # live M0-S0 2026-12-20: the s0 worker ended in error before its first leg; a relaunch keeps the old run aside
        try:
            prev = json.loads(st).get("state")
        except (json.JSONDecodeError, AttributeError):
            prev = None
        need(fresh and prev in ("done", "error"),
             f"a {tag} worker already ran (or runs) here: inspect, then relaunch with --fresh once it ended")
        old = json.loads(rem.text(f"cd {root} && python3 -B aa_bench.py probe --root {root}", timeout=60))
        need(not old.get("alive") and not old.get("deadman_alive"),
             f"the previous {tag} worker or deadman is still alive: stop it first")
        stamp = int(time.time())
        rem.run(f"cd {root} && for d in work outbox state/status.json state/events.jsonl state/legs.tsv; do "
                f"[ -e $d ] && mv $d $d.old-{stamp}; done; true", timeout=120)
        event(event="fresh", tag=tag, previous=prev, stamp=stamp)
    if stock_legs:
        deadline = min(worker_deadline(lease), time.time() + float(plan["timeout_s"]))
    else:
        deadline = suite_deadline(lease, plan["timeout_s"] if paired else plan["suite"]["timeout_s"])
    horizon = deadline + 15 * 60
    clk, tzr = vm_clock_at_launch(rem)
    off = clk["offset_s"]
    vcpu = max(1, int(math.floor(float(act.get("vcpu") or 8))))
    w = (f"setsid nohup python3 -B aa_bench.py worker --root {root} --plan-name plan_{tag}.json --deadline-utc "
         f"{fmt_utc(deadline + off)} --vcpu {vcpu} > state/worker.out 2>&1 < /dev/null &")
    dm = (f"setsid nohup python3 -B aa_bench.py deadman --root {root} --grace-min "
          f"{WORKER_GRACE_MIN} --horizon-utc {fmt_utc(horizon + off)} > state/deadman.out 2>&1 < /dev/null &")
    rem.run(f"cd {root} || exit 1; touch state/.local_heartbeat; {dm} sleep 2; {w} sleep 1; echo launched", timeout=60)
    time.sleep(5)
    probe = json.loads(rem.text(f"cd {root} && python3 -B aa_bench.py probe --root {root}", timeout=60))
    need(probe["alive"] or probe["state"] in ("done", "error"), f"worker did not start: {probe}")
    for _ in range(DEADMAN_PROBES):  # the deadman writes its pid after one API round trip
        if probe.get("deadman_alive"):
            break
        time.sleep(DEADMAN_PROBE_S)
        probe = json.loads(rem.text(f"cd {root} && python3 -B aa_bench.py probe --root {root}", timeout=60))
    if not probe.get("deadman_alive"):  # warn, never fail: the worker already runs and still needs its watch
        print(f"WARNING: the {tag} VM deadman is not armed: the local watch is the only stop", file=sys.stderr)
    if paired:
        def reserve(d):
            d["active_instance"].setdefault("paired_stock", []).append(
                {"tag": tag, "reserved_s": float(plan["stock_budget_s"]), "dph": float(act["dph_total"]),
                 "launched_utc": utc_now(), "seconds": None})
        update_lease(reserve)
    event(event="launched", tag=tag, deadline=fmt_utc(deadline), deadman_alive=probe.get("deadman_alive"),
          vm_clock_offset_s=off, vm_clock_rtt_s=clk["rtt_s"], vm_tz=tzr["vm_tz"])
    write_json(launch_path(tag), {"tag": tag, "deadline_utc": fmt_utc(deadline), "horizon_utc": fmt_utc(horizon),
                                  "deadline_vm_utc": fmt_utc(deadline + off), "horizon_vm_utc": fmt_utc(horizon + off),
                                  "vm_clock": clk, "vm_tz": tzr, "vcpu": vcpu, "launched_utc": utc_now()})
    print(json.dumps({"launched": True, "tag": tag, "deadline_utc": fmt_utc(deadline), "vm_clock_offset_s": off,
                      "vm_tz": tzr["vm_tz"], "probe": probe}))
    return 0


def worker_deadline(lease, now=None):
    """Stock sub-cap left (minus a teardown reserve) converted to wall seconds at this lease's dph."""
    now = now or time.time()
    a = lease["active_instance"]
    left = float(lease["stock_subcap_usd"]) - stock_spend(lease, now) - STOCK_TEARDOWN_USD
    cap_left = float(lease["budget_cap_usd"]) - spend_estimate(lease, now) - SPEND_MARGIN_USD
    usd = min(left, cap_left)
    need(usd > 0.01, f"no stock budget left (${left:.3f})")
    return now + usd / float(a["dph_total"]) * 3600.0


def cmd_launch(a):
    root_for(a.tag)
    if a.tag != "m0":
        return launch_suite(a.tag, fresh=a.fresh)
    rem = Remote().mux()
    lease = rem.lease
    act = lease["active_instance"]
    need(act.get("stock_windows") and not act["stock_windows"][-1].get("end_utc"),
         "launch is the M0 stock session: create with --stock-session (open stock window) first")
    st = rem.text(f"cat {REMOTE_ROOT}/state/status.json 2>/dev/null || true", timeout=60)
    if st.strip():
        need(a.fresh and json.loads(st).get("state") in ("done", "error"),
             "a worker already ran (or runs) here: relaunch only with --fresh after it ended")
        tag = int(time.time())
        rem.run(f"cd {REMOTE_ROOT} && for d in work outbox state/status.json state/events.jsonl state/legs.tsv; do "
                f"[ -e $d ] && mv $d $d.old-{tag}; done; true", timeout=120)
    deadline = worker_deadline(lease)
    horizon = deadline + 15 * 60
    clk, tzr = vm_clock_at_launch(rem)
    off = clk["offset_s"]
    vcpu = max(1, int(math.floor(float(act.get("vcpu") or 8))))
    # each background job is a simple command with its own redirections, and cd runs in the foreground shell: bash
    # runs a backgrounded `cd X && cmd &` list in a subshell that keeps ssh's stdout open until cmd exits (live
    # 2026-12-20: launch ssh timed out after 60 s although the worker and deadman had both started)
    w = (f"setsid nohup python3 -B aa_bench.py worker --root {REMOTE_ROOT} --deadline-utc "
         f"{fmt_utc(deadline + off)} --vcpu {vcpu} > state/worker.out 2>&1 < /dev/null &")
    dm = (f"setsid nohup python3 -B aa_bench.py deadman --root {REMOTE_ROOT} --grace-min "
          f"{WORKER_GRACE_MIN} --horizon-utc {fmt_utc(horizon + off)} > state/deadman.out 2>&1 < /dev/null &")
    rem.run(f"cd {REMOTE_ROOT} || exit 1; touch state/.local_heartbeat; {dm} sleep 2; {w} sleep 1; echo launched",
            timeout=60)
    time.sleep(5)
    probe = json.loads(rem.text(f"cd {REMOTE_ROOT} && python3 -B aa_bench.py probe --root {REMOTE_ROOT}", timeout=60))
    need(probe["alive"] or probe["state"] in ("done", "error"), f"worker did not start: {probe}")
    event(event="launched", deadline=fmt_utc(deadline), deadman_alive=probe.get("deadman_alive"),
          vm_clock_offset_s=off, vm_clock_rtt_s=clk["rtt_s"], vm_tz=tzr["vm_tz"])
    write_json(RUN / "launch.json", {"deadline_utc": fmt_utc(deadline), "horizon_utc": fmt_utc(horizon),
                                     "deadline_vm_utc": fmt_utc(deadline + off),
                                     "horizon_vm_utc": fmt_utc(horizon + off), "vm_clock": clk, "vm_tz": tzr,
                                     "vcpu": vcpu, "launched_utc": utc_now()})
    print(json.dumps({"launched": True, "deadline_utc": fmt_utc(deadline), "probe": probe}))
    return 0


# =============================================================================================== R: archive
def r_ready():
    if R_DEST != R_DEST_DEFAULT:  # tests only: an explicit sandbox destination
        return R_DEST.parent.is_dir()
    return subprocess.call(["mountpoint", "-q", str(R_MOUNT)]) == 0 and R_LAB.is_dir()


def r_index():
    out = {}
    p = R_DEST / "SHA256SUMS.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.split("  ", 1)
            if len(parts) == 2:
                out[parts[1]] = parts[0]
    return out


def r_bytes():
    sizes = {}
    p = R_DEST / "readback.tsv"
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 5 and parts[4] == "OK":
                sizes[parts[0]] = int(parts[1])
    return sum(sizes.values())


def _r_index_lines():
    p = R_DEST / "SHA256SUMS.txt"
    return p.read_text().splitlines() if p.exists() else []


def _r_index_write(lines):
    """SHA256SUMS.txt rewritten atomically (.part + os.replace): a reader sees the old or the new index."""
    p = R_DEST / "SHA256SUMS.txt"
    tmp = p.with_name(p.name + ".part")
    with open(tmp, "w") as f:
        f.write("".join(f"{ln}\n" for ln in lines))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def _r_record(rel, n, digest, readback):
    """One SHA256SUMS line per path (NEON 2026-12-20: a re-run's second line for s0_results.json made sha256sum -c
    fail on the first): a path that already has a line is re-recorded by an atomic rewrite."""
    lines = _r_index_lines()
    if any(ln.partition("  ")[2] == rel for ln in lines):
        _r_index_write([ln for ln in lines if ln.partition("  ")[2] != rel] + [f"{digest}  {rel}"])
    else:
        with open(R_DEST / "SHA256SUMS.txt", "a") as f:
            f.write(f"{digest}  {rel}\n")
    with open(R_DEST / "readback.tsv", "a") as f:
        f.write(f"{rel}\t{n}\t{digest}\t{readback}\t{'OK' if readback == digest else 'BAD'}\t{utc_now()}\n")


def stream_to_r(argv, rel, sha, size):
    """Stream argv's stdout into R_DEST/rel via .part; verify size + digest; rename; independent readback."""
    need(SAFE_REL_RE.fullmatch(rel) and ".." not in rel.split("/"), f"unsafe R: path {rel!r}")
    dest = R_DEST / rel
    if dest.exists():
        have = sha256_file(dest)
        if have == sha:
            if r_index().get(rel) != sha:
                _r_record(rel, dest.stat().st_size, sha, sha)
            return "present"
        _r_set_aside(rel, have)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    h, n = hashlib.sha256(), 0
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL) as proc, \
            open(part, "xb") as out:
        for block in iter(lambda: proc.stdout.read(1 << 20), b""):
            h.update(block)
            out.write(block)
            n += len(block)
        rc = proc.wait()
    if rc != 0 or h.hexdigest() != sha or n != size:
        part.unlink(missing_ok=True)
        raise AaError(f"stream of {rel} failed (rc={rc}, bytes={n})")
    os.replace(part, dest)
    readback = sha256_file(dest)
    _r_record(rel, n, sha, readback)
    need(readback == sha, f"R: readback mismatch for {rel}")
    return "copied"


def _aside_stamp():
    return int(time.time())


def _r_set_aside(rel, have):
    """R_DEST/rel holds other bytes than the incoming file. If the index vouches for them (a re-run under the same
    tag), they stay beside it as <name>.superseded-<ts> and their line is re-pointed there; else (bytes nobody
    recorded) they go to <name>.bad-<ts> unindexed. Either way rel is left with no line and no file, and every
    index line still names one file holding exactly those bytes."""
    dest = R_DEST / rel
    stamp = _aside_stamp()
    lines = _r_index_lines()
    mine = [ln.partition("  ")[0] for ln in lines if ln.partition("  ")[2] == rel]
    kind = "superseded" if mine and mine[-1] == have else "bad"
    aside_rel, k = f"{rel}.{kind}-{stamp}", 1
    while (R_DEST / aside_rel).exists():  # two set-asides of one path in one second: never rename over a copy
        aside_rel, k = f"{rel}.{kind}-{stamp}-{k}", k + 1
    dest.rename(R_DEST / aside_rel)
    out = []
    for ln in lines:
        digest, _, path = ln.partition("  ")
        if path != rel:
            out.append(ln)
        elif kind == "superseded" and digest == have and f"{have}  {aside_rel}" not in out:
            out.append(f"{have}  {aside_rel}")
    _r_index_write(out)
    if kind == "superseded":  # the superseded bytes still count against the archive quota
        with open(R_DEST / "readback.tsv", "a") as f:
            f.write(f"{aside_rel}\t{(R_DEST / aside_rel).stat().st_size}\t{have}\t{have}\tOK\t{utc_now()}\n")
    event(event="r_set_aside", rel=rel, kind=kind, aside=aside_rel)
    return aside_rel


def _r_stale(tag, rows):
    """Indexed R: files under tag/ that this outbox no longer lists: an earlier attempt's outputs (launch --fresh
    moves the old outbox aside on the VM) at paths that look current. Reported, never moved: while the run is
    still going, a file may simply not be written yet."""
    prefix = f"{tag}/"
    return sorted(p for p in r_index() if p.startswith(prefix) and p[len(prefix):] not in rows
                  and not re.search(r"\.superseded-\d+(-\d+)?$", p))


def _puller_alive():
    """Another aa_remote pull or watch of this tree (it appends to SHA256SUMS.txt) is running."""
    me = os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [w.decode(errors="replace") for w in argv if w]
        if any(w.endswith("aa_remote.py") for w in words) and any(w in ("pull", "watch") for w in words):
            return True
    return False


def r_dedupe(dry_run=False):
    """Repair an index written before one-line-per-path (live: s0_results.json, attempt 1 then 2). For a path with
    several lines, the line matching its current bytes stays; an older line whose bytes sit in a set-aside copy
    (<path>.bad-<ts>) is re-pointed there and the copy renamed .superseded-<ts>; any other line is dropped."""
    need(r_ready(), "R: is not mounted")
    need(not _puller_alive(), "a pull or watch is running: dedupe when nothing writes the index")
    lines = _r_index_lines()
    paths = [ln.partition("  ")[2] for ln in lines]
    dup = sorted({p for p in paths if paths.count(p) > 1})
    actions, out, taken = [], [], set()
    for ln in lines:
        digest, _, path = ln.partition("  ")
        if path not in dup:
            out.append(ln)
            continue
        cur = R_DEST / path
        if cur.is_file() and digest == sha256_file(cur) and path not in taken:
            out.append(ln)
            taken.add(path)
            continue
        aside = None
        for cand in sorted(cur.parent.glob(cur.name + ".bad-*")) if cur.parent.is_dir() else []:
            if re.fullmatch(re.escape(cur.name) + r"\.bad-\d+(-\d+)?", cand.name) and sha256_file(cand) == digest:
                aside = cand
                break
        if aside is None:
            actions.append({"path": path, "digest": digest[:16], "action": "dropped (bytes not on R:)"})
            continue
        new = aside.with_name(aside.name.replace(".bad-", ".superseded-"))
        new_rel = new.relative_to(R_DEST).as_posix()
        actions.append({"path": path, "digest": digest[:16], "action": f"re-pointed to {new_rel}"})
        if not dry_run:
            aside.rename(new)
            with open(R_DEST / "readback.tsv", "a") as f:
                f.write(f"{new_rel}\t{new.stat().st_size}\t{digest}\t{digest}\tOK\t{utc_now()}\n")
        out.append(f"{digest}  {new_rel}")
    if actions and not dry_run:
        _r_index_write(out)
        event(event="r_dedupe", actions=actions)
    return {"duplicate_paths": dup, "actions": actions, "lines_before": len(lines), "lines_after": len(out),
            "dry_run": bool(dry_run)}


def cmd_r_dedupe(a):
    rec = r_dedupe(dry_run=a.dry_run)
    print(json.dumps(rec, indent=1))
    if not a.dry_run:
        rb = readback_all()
        print(json.dumps({"readback_files": rb["files"], "readback_bad": rb["bad"]}))
        return 0 if not rb["bad"] else 1
    return 0


LOCAL_KEEP = re.compile(r"^(results/[^/]+|stock/version\.txt|tpr/[^/]+/[^/]+_(grompp\.txt|mdout\.mdp)|"
                        r"tpr/[^/]+/[^/]+\.mdp)$")


PULL_ATTEMPTS = 5
PULL_BACKOFF_S = 30.0
TRANSPORT_FAIL_RE = re.compile(r"\(rc=(?!0,)-?\d+,")  # stream_to_r's message for a non-zero ssh exit
CM_PERSIST_S = 900


_OPEN_MASTERS = []  # every master this process opened; main() closes them when the command ends


class SshMaster:
    """One authenticated SSH connection that every stream of a pull reuses (OpenSSH ControlMaster). Live 2026-12-20:
    one connection per file met refused handshakes (kex_exchange_identification, rc=255) after ~158 (M0) and ~54 (M1)
    files, and the refusals outlasted 90 s of backoff; a multiplexed stream needs no new handshake."""

    def __init__(self, rem):
        self.rem = rem
        self.path = RUN / f"cm_{int(rem.ident)}"  # a unix socket: keep the path short
        self.up = False

    def _ctl(self, op):
        res = subprocess.run([SSH, "-F", "/dev/null", "-o", f"ControlPath={self.path}", "-O", op, "-p",
                              str(self.rem.port), f"root@{self.rem.ip}"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return res.returncode == 0

    def ensure(self):
        """Keep or (re)start the master; False if it cannot come up (streams then connect one by one)."""
        if self.up and self._ctl("check"):
            return True
        self.close()
        res = subprocess.run([SSH, *ssh_opts(self.rem.ident), "-o", "ControlMaster=yes", "-o",
                              f"ControlPath={self.path}", "-o", f"ControlPersist={int(CM_PERSIST_S)}", "-f", "-N", "-T",
                              "-p", str(self.rem.port), f"root@{self.rem.ip}"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        self.up = res.returncode == 0 and self._ctl("check")
        if self.up and self not in _OPEN_MASTERS:
            _OPEN_MASTERS.append(self)
        event(event="ssh_master", up=self.up)
        return self.up

    def opts(self):
        return ["-o", f"ControlPath={self.path}", "-o", "ControlMaster=no"] if self.up else []

    def close(self):
        if self.up or self.path.exists():
            try:
                self._ctl("exit")
            except subprocess.TimeoutExpired:
                pass
        self.up = False
        if self in _OPEN_MASTERS:
            _OPEN_MASTERS.remove(self)


def pull_outbox(rem, tag="m0", *, sleep=time.sleep):
    """Every outbox file (MANIFEST.tsv) -> R_DEST/tag/rel with readback; small result files also kept locally.
    A file whose ssh stream exits non-zero is re-streamed with backoff (live M0 2026-12-20: one refused connection
    aborted a 252-file pull and the watch stopped the VM); a clean stream with a wrong digest or size fails at once."""
    need(r_ready(), "R: is not mounted")
    lease = rem.lease
    quota = float(lease.get("r_quota_gb", 10.0)) * 1e9
    root = root_for(tag)
    man = rem.text(f"cat {root}/outbox/MANIFEST.tsv 2>/dev/null || true", timeout=120)
    rows = {}
    for line in man.splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and re.fullmatch(r"[0-9a-f]{64}", parts[2]):
            rows[parts[0]] = (int(parts[1]), parts[2])  # later rows win (a file re-written keeps its last digest)
    need(rows, "empty outbox manifest")
    incoming = sum(s for s, _ in rows.values())
    need(r_bytes() + incoming <= quota, "the R: archive quota would be exceeded")
    done = {"copied": 0, "present": 0}
    opened = rem.master is None
    rem.mux()
    try:
        for rel, (size, sha) in sorted(rows.items()):
            need(SAFE_REL_RE.fullmatch(rel) and ".." not in rel.split("/"), f"unsafe outbox path {rel!r}")
            for attempt in range(PULL_ATTEMPTS):
                argv = [SSH, *rem.opts(), "-T", "-p", str(rem.port), f"root@{rem.ip}",
                        f"cat {shlex.quote(f'{root}/outbox/{rel}')}"]
                try:
                    done[stream_to_r(argv, f"{tag}/{rel}", sha, size)] += 1
                    break
                except AaError as e:
                    if attempt + 1 >= PULL_ATTEMPTS or not TRANSPORT_FAIL_RE.search(str(e)):
                        raise
                    event(event="stream_retry", rel=rel, attempt=attempt + 1, why=redact(str(e))[:160])
                    sleep(PULL_BACKOFF_S * (attempt + 1))
                    rem.master.ensure()  # a dropped master comes back with one handshake before the retry
            if LOCAL_KEEP.match(rel) and size <= 4 << 20:
                local = RUN / tag / rel
                local.parent.mkdir(parents=True, exist_ok=True)
                tmp = local.with_name(local.name + ".part")
                with open(R_DEST / tag / rel, "rb") as f, open(tmp, "wb") as g:
                    g.write(f.read())
                os.replace(tmp, local)
    finally:
        if opened:
            rem.close()
    mtsv = RUN / tag / "MANIFEST.tsv"
    mtsv.parent.mkdir(parents=True, exist_ok=True)
    mtsv.write_text(man)
    egress_gb = incoming / 1e9

    def net(d):
        act = d["active_instance"]
        act["network_usd"] = round(float(act.get("network_usd", 0.0)) + egress_gb * float(act.get("inet_up_usd_gb", 0)),
                                   6)
    if done["copied"]:
        update_lease(net)
    stale = _r_stale(tag, rows)
    extra = {"stale_on_r": len(stale), "stale_examples": stale[:5]} if stale else {}
    event(event="pulled", tag=tag, files=len(rows), bytes=incoming, **done, **extra)
    return {"files": len(rows), "bytes": incoming, **done, **extra}


def readback_all():
    """Independent re-hash of every file in R_DEST/SHA256SUMS.txt (last digest per path)."""
    idx = r_index()
    bad = [rel for rel, sha in idx.items() if not (R_DEST / rel).is_file() or sha256_file(R_DEST / rel) != sha]
    rec = {"files": len(idx), "bad": bad, "utc": utc_now()}
    write_json(RUN / "readback.json", rec)
    return rec


def cmd_pull(a):
    rem = Remote()
    out = pull_outbox(rem, a.tag)
    if (RUN / f"vm_clock_{a.tag}.json").exists():  # the watch's own pull failed or was skipped: its record follows
        try:
            rel, legs = vm_clock_archive(a.tag)
            out["vm_clock"] = {"r_rel": rel, "legs_in_step_windows": legs}
        except (AaError, OSError, ValueError) as e:
            out["vm_clock"] = {"r_rel": None, "why": redact(str(e))[:160]}
            print(f"WARNING: no VM clock record archived for {a.tag}: {redact(str(e))[:160]}", file=sys.stderr)
    print(json.dumps(out))
    return 0


def cmd_readback(a):
    rec = readback_all()
    print(json.dumps(rec))
    return 0 if not rec["bad"] and rec["files"] else 1


# =============================================================================================== watch
def watch(poll_s=60.0, *, tag="m0", sleep=time.sleep, clock=time.time, wall=time.time):
    """Heartbeat probes, credit/cap/stock guards; at worker end (or deadline + grace): pull -> readback -> stop.
    Each probe also places the VM clock; a step beyond VM_CLOCK_STEP_S is recorded with its VM-clock window, and the
    record (vm_clock/<tag>_vm_clock.json on R:) lists the timed legs it touches (VM_CLOCK_RULE). The record is on disk
    after every sample, a restarted watch continues it, and it is written even when the pull or the stop fails."""
    launch = read_json(launch_path(tag))
    hard_end = parse_utc(launch["horizon_utc"])
    root = root_for(tag)
    track = VmClockTrack.resume(tag, launch)
    last_credit = 0.0
    reason = None
    fails = absent = 0
    while True:
        lease = load_lease()
        now = clock()
        th = credit_thresholds(lease)
        if now - last_credit >= CREDIT_POLL_S:
            credit = credit_usd()
            last_credit = now
            event(event="credit", usd=round(credit, 2))
            if credit < th["pause"]:
                reason = f"shared credit ${credit:.2f} below ${th['pause']:.2f}: emergency stop"
                break
        if spend_estimate(lease, now) >= float(lease["budget_cap_usd"]) - SPEND_MARGIN_USD:
            reason = "track cap reached"
            break
        if stock_spend(lease, now) >= float(lease["stock_subcap_usd"]):
            reason = "stock sub-cap reached"
            break
        try:
            rem = Remote()
            t_a = wall()
            probe = json.loads(rem.text(f"cd {root} && python3 -B aa_bench.py probe --root {root}", timeout=90))
            t_b = wall()
        except (AaError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            event(event="probe_failed", why=redact(str(e))[:160])
            probe = None
            fails += 1
            if fails >= 3:
                rec = show_instance(int(lease["active_instance"]["id"]))
                if rec.get("actual_status") != "running":
                    reason = f"instance {rec.get('actual_status')} (not running) after {fails} failed probes"
                    break
        if probe:
            fails = 0
            if track.probe(probe.get("utc"), t_a, t_b, tag) is not None:
                vm_clock_save(tag, launch, track)
            write_json(RUN / ("probe.json" if tag == "m0" else f"probe_{tag}.json"), probe)
            absent = absent + 1 if probe["state"] == "absent" and not probe["alive"] else 0
            if probe["state"] in ("done", "error") or (not probe["alive"] and probe["state"] != "absent") \
                    or absent >= 3:
                reason = f"worker {probe['state']} (alive={probe['alive']})"
                break
        if now > hard_end:
            reason = "watch horizon passed"
            break
        sleep(poll_s)
    event(event="watch_end", reason=reason, vm_clock_steps=len(track.steps))
    pulled = vmc = None
    try:
        try:
            if "credit" not in (reason or "") and "not running" not in (reason or ""):
                pulled = pull_outbox(Remote(), tag)
        finally:
            stop_instance(f"watch: {reason}")
    finally:  # even when the pull or the stop raised: the record is the pre-data re-run rule's input
        vmc = vm_clock_record(tag, launch, track, pulled)  # before the readback, which then covers it
    rb = readback_all() if pulled else None
    paired_s = reconcile_paired_stock(tag) if pulled and not (rb or {}).get("bad") else None
    return {"reason": reason, "pulled": pulled, "readback_bad": (rb or {}).get("bad"), "paired_stock_s": paired_s,
            "vm_clock": vmc}


def cmd_watch(a):
    print(json.dumps(watch(a.poll, tag=a.tag)))
    return 0


# =============================================================================================== destroy
def destroy_instance(reason, confirm_label, no_readback_auth=None):
    lease = load_lease()
    act = lease.get("active_instance")
    need(act, "no active AA instance")
    ident, label = int(act["id"]), act["label"]
    need(confirm_label == label and LABEL_RE.fullmatch(label), "confirm-label must equal the lease label")
    if no_readback_auth:
        # waiver for a VM that cannot start (so nothing can be pulled): NEON's written authorization must name the
        # label and say "without readback"; a VM that runs is pulled and read back instead (charter rule)
        auth = gate_ok(no_readback_auth)
        text = Path(auth["path"]).read_text(errors="replace")
        need(label in text and re.search(r"(?i)without\s+(r:\s+)?(sha-?256\s+)?readback", text),
             "the authorization note must name the label and authorize destroy without readback")
        cur = show_instance(ident)
        need(str(cur.get("actual_status") or "") not in ("running", "loading", "created"),
             "the instance is up: pull + readback instead of the no-readback waiver")
        rb = {"files": 0, "bad": [], "waiver": auth}
    else:
        rb = readback_all()
        need(rb["files"] > 0 and not rb["bad"], f"R: readback is not complete and clean: {rb['bad'][:3]}")
    check_record(show_instance(ident), lease, strict=False)
    res = subprocess.run([VASTAI, "destroy", "instance", str(ident), "-y"], stdin=subprocess.DEVNULL,
                         capture_output=True, text=True, timeout=120)
    need(accepted(res.stdout, "destroying", ident),
         "vastai destroy refused: " + redact(f"{res.stdout or ''} {res.stderr or ''}".strip()[-200:]))
    gone = 0
    for _ in range(18):
        time.sleep(10)
        gone = gone + 1 if all(int(r.get("id", -1)) != ident for r in own_rows()) else 0
        if gone >= 2:
            break
    need(gone >= 2, "destroy accepted but the instance is still listed: re-check")
    now = utc_now()

    def close(d):
        a2 = d["active_instance"]
        for seg in a2.get("segments", []):
            seg.setdefault("end_utc", now)
        for w in a2.get("stock_windows", []):
            w.setdefault("end_utc", now)
        tmp = {"history": [], "active_instance": a2}
        d.setdefault("history", []).append({
            "label": a2["label"], "id": ident, "gpu_name": a2.get("gpu_name"), "created_utc": a2.get("created_utc"),
            "destroyed_utc": now, "destroyed": True, "cost_usd": round(spend_estimate(tmp), 4),
            "stock_usd": round(stock_spend(tmp), 4), "segments": a2.get("segments"), "reason": reason[:200],
            "readback_files": rb["files"], "readback_waiver": rb.get("waiver")})
        d["active_instance"] = None
    update_lease(close)
    event(event="destroyed", label=label, gone=gone)
    return gone


def cmd_destroy(a):
    print(json.dumps({"destroyed": True, "gone_checks": destroy_instance(a.reason, a.confirm_label,
                                                                          no_readback_auth=a.no_readback_auth)}))
    return 0


# =============================================================================================== CLI
def build_parser():
    p = argparse.ArgumentParser(prog="aa_remote.py", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    sub.add_parser("offers")
    c = sub.add_parser("create")
    c.add_argument("--gate", required=True)
    c.add_argument("--label", default="gmx5x_aa_g1")
    c.add_argument("--offer", type=int)
    c.add_argument("--stock-session", action="store_true")
    c.add_argument("--execute", action="store_true")
    c.add_argument("--min-duration-days", type=float, default=None,
                   help="NEON's targeted waiver of the 2-day offer minimum (>= 1 day; needs --offer and --duration-waiver)")
    c.add_argument("--duration-waiver", default=None, help="the waiver's source and reason, recorded in the lease")
    w = sub.add_parser("wait")
    w.add_argument("--timeout", type=float, default=900)
    sg = sub.add_parser("stage")
    sg.add_argument("--tag", default="m0")
    sub.add_parser("restore-m0", help="put the M0 state (stock build, inputs, M0 checkpoints and TPRs) on a fresh VM "
                                      "from the R: archive; no stock MD")
    la = sub.add_parser("launch")
    la.add_argument("--fresh", action="store_true")
    la.add_argument("--tag", default="m0")
    wa = sub.add_parser("watch")
    wa.add_argument("--poll", type=float, default=60.0)
    wa.add_argument("--tag", default="m0")
    pl = sub.add_parser("pull")
    pl.add_argument("--tag", default="m0")
    sub.add_parser("readback")
    for name in ("stop", "start"):
        s = sub.add_parser(name)
        s.add_argument("--reason", required=True)
        if name == "start":
            s.add_argument("--stock-session", action="store_true",
                           help="reopen the M0 stock window (stop closes it); spend still counts against the sub-cap")
    rd = sub.add_parser("r-dedupe")
    rd.add_argument("--dry-run", action="store_true")
    sw = sub.add_parser("stock-window")
    g = sw.add_mutually_exclusive_group(required=True)
    g.add_argument("--open", action="store_true")
    g.add_argument("--close", action="store_true")
    sw.add_argument("--reason", required=True)
    d = sub.add_parser("destroy")
    d.add_argument("--reason", required=True)
    d.add_argument("--confirm-label", required=True)
    d.add_argument("--no-readback-auth", default=None,
                   help="NEON's written authorization (a gate-dir note naming the label) to destroy a VM that cannot "
                        "start without R: readback")
    return p


COMMANDS = {"status": cmd_status, "offers": cmd_offers, "create": cmd_create, "wait": cmd_wait, "stage": cmd_stage,
            "launch": cmd_launch, "watch": cmd_watch, "pull": cmd_pull, "readback": cmd_readback, "stop": cmd_stop,
            "start": cmd_start, "destroy": cmd_destroy, "stock-window": cmd_stock_window,
            "r-dedupe": cmd_r_dedupe, "restore-m0": cmd_restore_m0}


def main(argv=None):
    a = build_parser().parse_args(argv)
    try:
        return COMMANDS[a.cmd](a)
    except AaError as e:
        print(f"aa_remote: {redact(e)}", file=sys.stderr)
        return 2
    finally:
        for m in list(_OPEN_MASTERS):
            m.close()


if __name__ == "__main__":
    sys.exit(main())
