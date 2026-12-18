#!/usr/bin/env python3
"""Open one command on the active gmx5x lease after live, fail-closed checks.

Usage: python3 -B src/astra_remote.py status
       python3 -B src/astra_remote.py ssh 'cd /workspace/gmx5x-lab && ...'
All command streams other than the label guard are passed through verbatim.
No create, destroy, cross-instance discovery or persistent connections here.
"""
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
VAST = "/home/aaltamimi2/.local/bin/vastai"


def need(ok, why):
    if not ok:
        raise SystemExit(why)


def vast(*args):
    out = subprocess.check_output([VAST, *args, "--raw"], stdin=subprocess.DEVNULL,
                                  env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=25)
    return json.loads(out)


def guard():
    with (ROOT / "VAST_LEASE.json").open() as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        data = json.load(f)
    lease = data["active_instance"]
    need(lease and lease.get("owner") == "ASTRA" and lease.get("label") in ("gmx5x_dev_g1", "gmx5x_dev_g2")
         and not lease.get("destroyed", False),
         "No matching reservation")
    ident = int(lease["id"])
    need(ident > 0, "Bad id")
    record = vast("show", "instance", str(ident))
    record = record.get("instances", record)
    need(record.get("label", "").startswith("gmx5x_") and record["label"] == lease["label"]
         and record["id"] == ident, "Refusing mismatched label or id")
    ip = str(ipaddress.IPv4Address(record["public_ipaddr"]))
    need(ip == lease["ip"] and ip not in data["blacklisted_ips"], "Unexpected or blacklisted address")
    need(record["gpu_frac"] == 1 and record["gpu_name"] == lease["gpu_name"]
         and record["disk_space"] == lease["disk_gb"] and record["num_gpus"] == 1,
         "Resource allocation mismatch")
    need(0 < record["dph_total"] <= min(0.208, data["max_hourly_usd_continuous"]),
         "Hourly cost mismatch")
    return lease, record


def main():
    need(len(sys.argv) >= 2 and sys.argv[1] in ("status", "ssh"), "Expected status or ssh command")
    lease, record = guard()
    ports = (record.get("ports") or {}).get("22/tcp") or []
    state = record.get("actual_status")
    elapsed = (datetime.now(timezone.utc) - datetime.fromisoformat(lease["started_utc"])).total_seconds()
    rent = lease["total_dph"] * elapsed / 3600
    if sys.argv[1] == "status":
        print(json.dumps(dict(id=record["id"], label=record["label"], state=state,
                              msg=str(record.get("status_msg"))[-180:], direct=ports,
                              ssh_host=record["ssh_host"], ssh_port=record["ssh_port"],
                              elapsed_s=round(elapsed), rent_before_transfer=round(rent, 5),
                              credit=round(float(vast("show", "user")["credit"]), 5))))
        return
    need(len(sys.argv) == 3, "Supply one remote command")
    need(state == "running" and ports, "Direct SSH not ready")
    port = int(ports[0]["HostPort"])
    need(0 < port <= 65535, "Invalid port")
    hosts = ROOT / (".astra_known_hosts_" + str(lease["id"]))
    args = ["ssh", "-F", "/dev/null", "-T", "-o", "IdentitiesOnly=yes", "-i",
            str(Path.home() / ".ssh/id_ed25519"), "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "UserKnownHostsFile=" + str(hosts),
            "-o", "UpdateHostKeys=no", "-o", "ForwardAgent=no", "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=3", "-p", str(port),
            "root@" + lease["ip"], sys.argv[2]]
    os.execvp("ssh", args)


if __name__ == "__main__":
    main()
