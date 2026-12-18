#!/usr/bin/env python3
"""Stream an ASTRA-owned archive to the authorized fallback. Never delete files.

Inputs are restricted to known trees and an allowlist of individually owned logs.
Compressed and original byte counts and SHA256 are verified after sync.
"""
import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import threading

from astra_remote import ROOT, need


PARTS = {
    "static": [".work/astra/src", ".work/astra/inspect", ".work/astra/toolchain",
               ".work/astra/build-cpu"],
    "runtime": [".work/astra"],  # excludes static subtrees
    "legacy": ["results/astra_smoke/v2025.6"],
    "results": ["results/astra_smoke/v2026.4"]
}


def digest_stream(src, dest, receipt):
    digest = hashlib.sha256()
    size = 0
    with src:
        while block := src.read(1024 * 1024):
            digest.update(block)
            size += len(block)
            if dest:
                dest.write(block)
    if dest:
        dest.close()
    receipt.update(bytes=size, sha256=digest.hexdigest())


def tar_command(part):
    exclusions = [f"--exclude={f}" for f in PARTS["static"]] if part == "runtime" else []
    if part == "runtime":
        exclusions.append("--exclude=.work/astra/cpu-*.log")
    return ["tar", "--sort=name", "--format=gnu", *exclusions, "-cf", "-", "--", *PARTS[part]]


def verify_source(part, receipt):
    reader = subprocess.Popen(tar_command(part), cwd=ROOT, stdout=subprocess.PIPE)
    raw = {}
    digest_stream(reader.stdout, None, raw)
    need(reader.wait() == 0 and raw == receipt["raw"], "Local files changed after archival")


def archive(part):
    now = datetime.datetime.now(datetime.timezone.utc)
    lease = json.loads((ROOT / "VAST_LEASE.json").read_text())["active_instance"]
    name = "astra_" + part + now.strftime("_%Y%m%d_%H%M%S")
    remote = "/workspace/archive_smoke/" + name + ".tar.zst"
    receipt = dict(raw={}, packed={}, part=part, paths=PARTS[part], utc=now.isoformat(),
                   id=lease["id"], label=lease["label"], remote=remote)
    log = ROOT / "results" / (name + ".json")
    # Use a single connection with the live label/instance guard. No local archive.
    cmd = f"""set -euo pipefail
umask 077
set -C
cat > {remote}
sync -f {remote}
sleep 3
ls -lh {remote} >&2
stat -c %s {remote}
sha256sum {remote}
zstd -qdc {remote} | wc -c
zstd -qdc {remote} | sha256sum
zstd -qdc {remote} | tar tf - >/dev/null
"""
    remote_proc = subprocess.Popen([sys.executable, "-B", ROOT / "src/astra_remote.py", "ssh", cmd],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    tar = subprocess.Popen(tar_command(part), cwd=ROOT, stdout=subprocess.PIPE)
    zip_proc = subprocess.Popen(["zstd", "-q", "--long=27", "-T2", "-10", "-c"],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    thread = threading.Thread(target=digest_stream, args=(tar.stdout, zip_proc.stdin, receipt["raw"]))
    thread.start()
    digest_stream(zip_proc.stdout, remote_proc.stdin, receipt["packed"])
    thread.join()
    out = remote_proc.stdout.read().decode().strip().splitlines()
    need(tar.wait() == 0 and zip_proc.wait() == 0 and remote_proc.wait() == 0, "Archive transfer failed")
    need(len(out) == 4, "Invalid remote digest report")
    for i, key in enumerate(("packed", "raw")):
        expected = dict(bytes=int(out[2*i]), sha256=out[2*i+1].split()[0])
        need(receipt[key] == expected, f"Mismatch on {key}")
    verify_source(part, receipt)
    receipt["verified"] = True
    with log.open("x") as f:
        json.dump(receipt, f, sort_keys=True, indent=2)
        f.write("\n")
    print(log, receipt, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("part", choices=PARTS)
    archive(cli.parse_args().part)
