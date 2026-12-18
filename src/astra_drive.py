#!/usr/bin/env python3
"""Relay verified fallback archives to an ALREADY MOUNTED gmx5x-storage via SSH.

Only a project CPU session explicitly granted to ASTRA on the board may be used.
No startup, mount, logout or stop here. No host credentials are ever copied.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

from astra_remote import ROOT, need

CONFIG = ROOT / ".colab_sessions.json"
DEST = "/content/drive/MyDrive/gmx5x-lab/astra"
SESSION = "gmx5x-storage"
COLAB = ["/home/aaltamimi2/.local/bin/colab", "--auth=adc", "--config", str(CONFIG),
         "ssh", "-s", SESSION, "--"]
VAST = [sys.executable, "-B", str(ROOT / "src/astra_remote.py"), "ssh"]


def forward(name):
    need(re.fullmatch(r"astra_[a-z0-9_-]+_\d{8}_\d{6}\.tar\.zst", name), "Invalid archive name")
    need(ROOT == Path("/home/aaltamimi2/gmx5x-lab") and CONFIG.is_file() and not CONFIG.is_symlink(),
         "Missing isolated storage configuration")
    need(SESSION in CONFIG.read_text(), "No active storage session")
    source = "/workspace/archive_smoke/" + name
    target = DEST + "/" + name
    local = ROOT / "results" / ("astra_drive_" + name[6:-8] + ".json")
    need(not local.exists(), "Already verified by ASTRA")
    info = sp.check_output([*VAST, f"set -eu; test -f {source}; test ! -L {source}; "
                            f"stat -c %s {source}; sha256sum {source}"],
                           stdin=sp.DEVNULL, text=True, timeout=90).splitlines()
    size, sha = int(info[0]), info[1].split()[0]
    need(size > 0 and re.fullmatch("[0-9a-f]{64}", sha), "Invalid source receipt")
    receipt = ROOT / "results" / (name[:-8] + ".json")
    if receipt.is_file():
        prev = json.loads(receipt.read_text())
        need(prev["verified"] and prev["packed"] == dict(bytes=size, sha256=sha), "Changed archive")
    print("Relaying", name, size, sha, flush=True)
    cmd = f"""set -eu
mountpoint -q /content/drive
test -d /content/drive/MyDrive
mkdir -p {DEST}
test "$(realpath {DEST})" = {DEST}
umask 077
set -C
cat > {target}
sleep 3
ls -lh {target} >&2
stat -c %s {target}
sha256sum {target}
"""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    h = hashlib.sha256()
    count = 0
    with sp.Popen([*COLAB, cmd], stdin=sp.PIPE, stdout=sp.PIPE, start_new_session=True, env=env) as sink:
        with sp.Popen([*VAST, f"cat {source}"], stdin=sp.DEVNULL, stdout=sp.PIPE) as src:
            while block := src.stdout.read(1024 * 1024):
                sink.stdin.write(block)
                h.update(block)
                count += len(block)
                if count % (32 << 20) == 0:
                    print(f"{name}: {count >> 20} MiB", flush=True)
            sink.stdin.close()
            need(src.wait(timeout=15) == 0 and (count, h.hexdigest()) == (size, sha), "Read mismatch")
        need(sink.wait(timeout=180) == 0, "Drive upload or checksum failed")
        output = sink.stdout.read().decode().splitlines()
    need(int(output[-2]) == size and output[-1].split()[0] == sha, "Drive verification mismatch")
    record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), archived_from=source,
                  drive=target, bytes=size, sha256=sha, verified=True)
    with local.open("x") as out:
        json.dump(record, out, indent=2)
        out.write("\n")
    print("Verified", target, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        forward(arg)
