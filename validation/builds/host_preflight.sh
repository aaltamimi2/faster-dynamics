#!/usr/bin/env bash
# Remote-host acquisition & sanity preflight (GROMACS-validation.md section 04).
# Rejects MIG slices, competing GPU processes, and mismatched GPU models/memory on multi-GPU nodes.
# Writes a sanitized host_preflight.json with SHA-256-hashed GPU UUIDs and host IDs (no raw UUIDs/PCI/IPs).
set -euo pipefail

HOST_LABEL="${1:?Usage: $0 <HOST_LABEL> <OUT_DIR> [EXPECTED_GPUS=1]}"
OUT_DIR="${2:?Usage: $0 <HOST_LABEL> <OUT_DIR> [EXPECTED_GPUS=1]}"
EXPECTED_GPUS="${3:-1}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found (run on an authorized remote GPU host only)." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

python3 -B - "$HOST_LABEL" "$OUT_DIR" "$EXPECTED_GPUS" <<'PY'
import datetime, hashlib, json, os, pathlib, re, shutil, subprocess, sys

host_label = sys.argv[1]
out_dir = pathlib.Path(sys.argv[2])
expected_gpus = int(sys.argv[3])

def h_id(val: str, ns: str) -> str:
    return hashlib.sha256(f"gmx5x-pub-v1|{ns}|{val.strip()}".encode("utf-8")).hexdigest()

def run(cmd):
    return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)

q = run([
    "nvidia-smi",
    "--query-gpu=index,name,uuid,driver_version,memory.total,compute_cap,power.limit,power.max_limit,mig.mode.current",
    "--format=csv,noheader,nounits",
]).strip().splitlines()

gpus = []
reject_reasons = []
for line in q:
    if not line.strip():
        continue
    parts = [p.strip() for p in line.split(",")]
    idx, name, uuid, driver, mem_mib, cc, plim, pmax, mig = parts[:9]
    if uuid.startswith("MIG-") or mig.lower() == "enabled":
        reject_reasons.append(f"gpu_{idx}_mig_enabled")
    gpus.append({
        "index": int(idx),
        "name": name,
        "gpu_uuid_hash": h_id(uuid, "gpu-uuid"),
        "driver_version": driver,
        "memory_total_mib": int(float(mem_mib)),
        "compute_cap": cc,
        "power_limit_w": None if plim in ("[N/A]", "N/A", "") else float(plim),
        "power_max_limit_w": None if pmax in ("[N/A]", "N/A", "") else float(pmax),
        "mig_mode": mig,
    })

if len(gpus) < expected_gpus:
    reject_reasons.append(f"gpu_count_lt_expected:{len(gpus)}<{expected_gpus}")
if len({(g["name"], g["memory_total_mib"], g["compute_cap"]) for g in gpus}) > 1:
    reject_reasons.append("heterogeneous_gpu_devices")

procs = run([
    "nvidia-smi",
    "--query-compute-apps=pid,process_name,used_memory",
    "--format=csv,noheader,nounits",
]).strip().splitlines()
active_procs = [p.strip() for p in procs if p.strip() and "No running" not in p]
if active_procs:
    reject_reasons.append(f"competing_gpu_processes:{len(active_procs)}")

# Hash host identity from machine-id or hostname without persisting raw strings.
raw_host = ""
for cand in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
    p = pathlib.Path(cand)
    if p.is_file():
        raw_host = p.read_text().strip()
        break
if not raw_host:
    raw_host = os.uname().nodename
host_id_hash = h_id(raw_host, "host-id")

# CPU / RAM / cgroup / affinity
cpu_count = os.cpu_count()
affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
cgroup_cpu_max = pathlib.Path("/sys/fs/cgroup/cpu.max").read_text().strip() if pathlib.Path("/sys/fs/cgroup/cpu.max").is_file() else None
cgroup_mem_max = pathlib.Path("/sys/fs/cgroup/memory.max").read_text().strip() if pathlib.Path("/sys/fs/cgroup/memory.max").is_file() else None
mem_total_kb = None
if pathlib.Path("/proc/meminfo").is_file():
    m = re.search(r"^MemTotal:\s+(\d+)\s+kB", pathlib.Path("/proc/meminfo").read_text(), re.M)
    if m:
        mem_total_kb = int(m.group(1))
lscpu_model = None
try:
    for ln in run(["lscpu"]).splitlines():
        if ln.startswith("Model name:"):
            lscpu_model = ln.split(":", 1)[1].strip()
            break
except Exception:
    pass
disk = shutil.disk_usage(out_dir)

# Topology matrix (strip any raw PCI IDs if present in legend)
topo_raw = ""
try:
    topo_raw = run(["nvidia-smi", "topo", "-m"])
    topo_raw = re.sub(r"\b[0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]\b", "<PCI_REDACTED>", topo_raw)
except Exception:
    pass
(out_dir / "nvidia_topo_sanitized.txt").write_text(topo_raw)

record = {
    "schema": "nova.host_preflight.1",
    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": host_label,
    "host_id_hash": host_id_hash,
    "expected_gpus": expected_gpus,
    "gpus": gpus,
    "competing_gpu_process_count": len(active_procs),
    "cpu_count_logical": cpu_count,
    "cpu_affinity_count": len(affinity),
    "cpu_model": lscpu_model,
    "mem_total_gib": round(mem_total_kb / (1024 * 1024), 2) if mem_total_kb else None,
    "cgroup_cpu_max": cgroup_cpu_max,
    "cgroup_mem_max": cgroup_mem_max,
    "scratch_free_gib": round(disk.free / (1024 ** 3), 2),
    "scratch_total_gib": round(disk.total / (1024 ** 3), 2),
    "topology_sha256": hashlib.sha256(topo_raw.encode("utf-8")).hexdigest(),
    "ok": len(reject_reasons) == 0,
    "reject_reasons": reject_reasons,
}
tmp = out_dir / ".host_preflight.json.part"
tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
os.replace(tmp, out_dir / "host_preflight.json")
print(f"PREFLIGHT {host_label}: ok={record['ok']} gpus={len(gpus)} reasons={reject_reasons}")
sys.exit(0 if record["ok"] else 2)
PY
