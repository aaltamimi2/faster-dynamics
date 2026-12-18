#!/usr/bin/env python3
"""Safe, isolated, CPU-only Google Drive offload helper via google-colab-cli.

Strictly enforces STORAGE_POLICY_ADDENDUM_20261217.md:
  - Always passes --auth=adc --config /home/aaltamimi2/gmx5x-lab/.colab_sessions.json
  - Always uses session name prefixed `gmx5x-` (default `gmx5x-storage`)
  - CPU-only runtime (NEVER passes --gpu or --tpu)
  - NEVER runs `stop --all`, NEVER runs `logout`, NEVER touches non-gmx5x sessions
  - Drive writes restricted strictly to /content/drive/MyDrive/gmx5x-lab/
  - Headless drivemount with stdin=DEVNULL, start_new_session=True, strict timeout
    (never hangs on /dev/tty)
  - Always stops `gmx5x-storage` in `finally:` so no idle CPU VM lingers.

Owner lock in BOARD.md: src/neon_drive_offload.py, .colab_sessions.json ([NEON]).
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

COLAB_BIN = "/home/aaltamimi2/.local/bin/colab"
CONFIG_PATH = "/home/aaltamimi2/gmx5x-lab/.colab_sessions.json"
SESSION = "gmx5x-storage"
MOUNT_PATH = "/content/drive"
DRIVE_ROOT = "/content/drive/MyDrive/gmx5x-lab"

AUTH_MARKERS = (
    "Go to this URL",
    "Enter your authorization code",
    "accounts.google.com",
    "OAuth",
    "Sign in",
    "authorize",
    "/dev/tty",
    "No such device or address",
    "EOFError",
    "authentication",
)


def base_cmd() -> list[str]:
    assert SESSION.startswith("gmx5x-"), "Session must start with gmx5x-"
    return [COLAB_BIN, "--auth=adc", "--config", CONFIG_PATH]


def run_detached(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    # Sanity guard: never allow --gpu, --tpu, --all, or logout
    for tok in cmd:
        if tok in ("--gpu", "--tpu", "--all", "logout") or tok.startswith(("--gpu=", "--tpu=")):
            raise RuntimeError(f"Refusing forbidden colab argument: {tok}")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, int(proc.returncode), out or "", err or "")
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        out_t, err_t = proc.communicate(timeout=5.0)
        return subprocess.CompletedProcess(cmd, 124, (exc.stdout or "") + out_t, f"TIMEOUT after {timeout}s\n" + (exc.stderr or "") + err_t)


def stop_session() -> None:
    cp = run_detached(base_cmd() + ["stop", "-s", SESSION], timeout=60.0)
    print(f"[colab] stop -s {SESSION}: rc={cp.returncode}", flush=True)
    if cp.returncode != 0 and (cp.stderr or cp.stdout).strip():
        print((cp.stderr or cp.stdout).strip()[-400:], file=sys.stderr, flush=True)


def start_and_mount(mount_timeout: float = 75.0) -> tuple[bool, str]:
    t0 = time.monotonic()
    print(f"[colab] starting CPU-only session {SESSION}...", flush=True)
    cp_new = run_detached(base_cmd() + ["new", "-s", SESSION], timeout=120.0)
    if cp_new.returncode != 0:
        msg = f"colab new failed (rc={cp_new.returncode}): {(cp_new.stderr or cp_new.stdout).strip()[-600:]}"
        return False, msg
    print(f"[colab] session started in {time.monotonic() - t0:.1f}s; mounting Drive headlessly...", flush=True)
    t1 = time.monotonic()
    cp_m = run_detached(base_cmd() + ["drivemount", "-s", SESSION, MOUNT_PATH], timeout=mount_timeout)
    combined = f"{cp_m.stdout}\n{cp_m.stderr}"
    if cp_m.returncode != 0:
        return False, f"drivemount failed (rc={cp_m.returncode}, {time.monotonic()-t1:.1f}s):\n{combined.strip()[-1200:]}"
    for mk in AUTH_MARKERS:
        if mk in combined and "Mounted at" not in combined:
            head = combined.strip()[:2000]
            tail = combined.strip()[-1000:] if len(combined.strip()) > 2000 else ""
            return False, f"drivemount auth/TTY marker ({mk}):\n{head}\n...\n{tail}"
    cp_chk = run_detached(
        base_cmd() + ["ssh", "-s", SESSION, "--", f"mkdir -p '{DRIVE_ROOT}' && ls -ld '{DRIVE_ROOT}' && df -h '{MOUNT_PATH}'"],
        timeout=60.0,
    )
    if cp_chk.returncode != 0:
        return False, f"drive verify failed (rc={cp_chk.returncode}): {(cp_chk.stderr or cp_chk.stdout).strip()[-600:]}"
    print(f"[colab] Drive mounted & verified in {time.monotonic() - t1:.1f}s:\n{cp_chk.stdout.strip()}", flush=True)
    return True, "ok"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_drive_path(rel: str) -> str:
    rel = rel.lstrip("/")
    if not rel or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe relative Drive path: {rel}")
    full = f"{DRIVE_ROOT}/{rel}"
    assert full.startswith(DRIVE_ROOT + "/"), f"Path escapes {DRIVE_ROOT}: {full}"
    return full


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test-mount", help="Start CPU session, test headless drivemount, stop immediately")
    pu = sub.add_parser("upload", help="Upload local file to Drive gmx5x-lab/ and verify SHA-256 + size")
    pu.add_argument("local", type=Path)
    pu.add_argument("drive_rel", help="Path relative to MyDrive/gmx5x-lab/")
    pu.add_argument("--timeout", type=float, default=600.0)
    pl = sub.add_parser("ls", help="List MyDrive/gmx5x-lab/[rel]")
    pl.add_argument("drive_rel", nargs="?", default="")
    args = ap.parse_args()

    started = False
    try:
        started = True
        ok, msg = start_and_mount()
        if not ok:
            print(f"ERROR: {msg}", file=sys.stderr, flush=True)
            return 2
        if args.cmd == "test-mount":
            print("TEST_MOUNT_OK", flush=True)
            return 0
        if args.cmd == "ls":
            target = safe_drive_path(args.drive_rel) if args.drive_rel else DRIVE_ROOT
            cp = run_detached(base_cmd() + ["ssh", "-s", SESSION, "--", f"ls -lh '{target}'"], timeout=60.0)
            print(cp.stdout)
            return cp.returncode
        if args.cmd == "upload":
            local = args.local.resolve()
            if not local.is_file():
                print(f"ERROR: not a file: {local}", file=sys.stderr)
                return 1
            remote = safe_drive_path(args.drive_rel)
            rdir = os.path.dirname(remote)
            lsize = local.stat().st_size
            lsha = sha256_file(local)
            print(f"[upload] {local} ({lsize} B, sha256={lsha}) -> {remote}", flush=True)
            cp_md = run_detached(base_cmd() + ["ssh", "-s", SESSION, "--", f"mkdir -p '{rdir}'"], timeout=60.0)
            if cp_md.returncode != 0:
                print(f"ERROR mkdir: {cp_md.stderr}", file=sys.stderr)
                return 3
            cp_up = run_detached(base_cmd() + ["upload", "-s", SESSION, str(local), remote], timeout=args.timeout)
            if cp_up.returncode != 0:
                print(f"ERROR upload (rc={cp_up.returncode}): {(cp_up.stderr or cp_up.stdout)[-800:]}", file=sys.stderr)
                return 4
            time.sleep(3.0)
            cp_ver = run_detached(
                base_cmd() + ["ssh", "-s", SESSION, "--", f"stat -c '%s' '{remote}' && sha256sum '{remote}'"],
                timeout=120.0,
            )
            if cp_ver.returncode != 0:
                print(f"ERROR verify: {cp_ver.stderr}", file=sys.stderr)
                return 5
            lines = [ln.strip() for ln in cp_ver.stdout.splitlines() if ln.strip()]
            rsize = int(lines[0])
            rsha = lines[1].split()[0]
            if rsize != lsize or rsha != lsha:
                print(f"ERROR MISMATCH: local=({lsize},{lsha}) remote=({rsize},{rsha})", file=sys.stderr)
                return 6
            print(f"VERIFIED_SAFE_TO_DELETE local={local} remote={remote} bytes={rsize} sha256={rsha}", flush=True)
            return 0
    finally:
        if started:
            stop_session()
    return 0


if __name__ == "__main__":
    sys.exit(main())
