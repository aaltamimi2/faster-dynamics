#!/usr/bin/env python3
"""Stage closed experiment files on the assigned host, without using Drive.

The primary archive groups are small enough to verify and retry individually.
All raw measurements, including negative results, are retained. Only the
assigned VM filesystem is used. This tool never removes source files.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path("/workspace/gmx5x-lab")
OUT = ROOT / "final_offload"
LIMIT = 400 * 1024**2
SMOKE = ("astra_cuda_20261217_181200", "astra_diagnostics_20261217_181050",
         "astra_legacy_20261217_180600")
PREFIXES = ("stock-", "default-primary", "neutral-primary", "a48", "b48",
            "native48", "m48age", "n48", "n09a8", "repeat20", "series50")


def digest(path):
    h = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def categories(path):
    p = path.parts
    if p[0] in ("src", "notes", "benchmarks", "release_notes"):
        return "01_sources"
    if p[0] == "build":
        if len(p) > 2 and p[1] in ("native", "main", "v2026.4", "v2025.6") and p[2] in ("bin", "lib"):
            return "01_binaries"
        if p[1] in ("cache", ".cache"):
            return None
        return "07_build"
    if p[0] == "provenance":
        if p[1] == "iterations" and p[2] not in ("native48", "native09"):
            return "06_history"
        return "01_provenance"
    if p[0] == "upstream":
        # The clean upstream trees plus all git patches reproduce the
        # derived trees. Skip Git internals, caches and duplicate worktrees.
        if p[1] in ("main", "v2026.4", "v2025.6") and ".git" not in p:
            return "07_upstream"
        return None
    if p[0] == "opus_build":
        if p[1] in ("stage", "l5", "l6") or (
                p[1] == "main-l1" and len(p) > 2 and p[2] in ("build", "provenance")):
            return "03_opus"
        return None
    if p[0] == "results":
        if p[1].startswith("opus"):
            return "03_opus"
        if p[1] != "astra_gpu" or len(p) <= 4:
            return "01_receipts"
        if p[4] == "input" or len(p) == 5:
            return "01_receipts"
        if p[4].startswith(PREFIXES):
            return "02_phase4"
        return "05_development"
    return None


def fileset():
    groups = defaultdict(list)
    scratch = Path("a.out")
    if scratch.exists():
        if scratch.is_symlink() or not scratch.is_file():
            raise SystemExit("Invalid local development binary")
        groups["05_development"].append((scratch, scratch.stat().st_size))
    for root in ("benchmarks", "src", "notes", "release_notes", "results", "provenance",
                 "build", "opus_build", "upstream"):
        if not Path(root).exists() and root == "release_notes":
            continue
        if not Path(root).is_dir() or (ROOT / root).resolve() != ROOT / root:
            raise SystemExit(f"Missing or linked project directory: {root}")
        for parent, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(set(dirs) - {".git", "__pycache__", ".cache", ".ruff_cache"})
            for name in sorted(files + [d for d in dirs if (Path(parent) / d).is_symlink()]):
                path = Path(parent) / name
                group = categories(path)
                if group is None:
                    continue
                if path.is_symlink():
                    if os.path.isabs(os.readlink(path)) or not path.resolve().is_relative_to(ROOT):
                        raise SystemExit(f"Link outside the workspace: {path}")
                elif not path.is_file():
                    raise SystemExit(f"Special file in archive source: {path}")
                groups[group].append((path, path.lstat().st_size))
    for group, files in sorted(groups.items()):
        seq, size, batch = 1, 0, []
        for path, length in sorted(files):
            if length > LIMIT:
                raise SystemExit(f"File too large to stage: {path}")
            if batch and size + length > LIMIT:
                yield f"{group}_{seq:02d}.tar.zst", size, batch
                seq, size, batch = seq + 1, 0, []
            size += length
            batch.append(path)
        if batch:
            yield f"{group}_{seq:02d}.tar.zst", size, batch


def archive(dst, paths):
    # Never follow links, use shell expansion or pass untrusted member names
    # as options. GNU tar's comparison verifies every archived file.
    partial = dst.with_suffix(".part")
    if dst.exists() or dst.is_symlink() or partial.exists() or partial.is_symlink():
        raise SystemExit(f"Archive path already exists: {dst}")
    payload = b"".join(os.fsencode(p) + b"\0" for p in paths)
    subprocess.run(["tar", "-I", "zstd -T3 -5 -q", "-cf", partial, "--no-recursion",
                    "--null", "--verbatim-files-from", "-T", "-"], input=payload, check=True)
    subprocess.run(["tar", "-I", "zstd -q", "-df", partial], check=True)
    partial.rename(dst)


def verify_index(folder, *, contents=False):
    """Validate the two flat transfer indexes with or without the volumes."""
    with (folder / "manifest.tsv").open() as source:
        rows = csv.DictReader(source, delimiter="\t")
        if rows.fieldnames != ["file", "bytes", "sha256"]:
            raise ValueError("Unexpected transfer header")
        listed = {}
        for row in rows:
            name, n, h = row["file"], int(row["bytes"]), row["sha256"]
            if (name in listed or None in row or n <= 0 or n > 500 * 1024**2
                    or not re.fullmatch(r"0[1-7]_[A-Za-z0-9_-]+\.tar\.zst", name)
                    or not re.fullmatch("[a-f0-9]{64}", h)):
                raise ValueError(f"Bad volume record for {name}")
            listed[name] = (n, h)
            if contents:
                path = folder / name
                if (path.is_symlink() or not path.is_file() or path.stat().st_size != n
                        or digest(path) != h):
                    raise ValueError(f"Unexpected size or contents for {name}")
    required = ("01_sources", "01_binaries", "01_provenance", "01_receipts", "02_phase4",
                "03_opus", "05_development", "06_history", "07_upstream", "07_build")
    names = sorted(listed)
    if any(prefix + "_01.tar.zst" not in listed for prefix in required):
        raise ValueError("Missing one or more experiment groups")
    if any("04_" + item + ".tar.zst" not in listed for item in SMOKE):
        raise ValueError("Missing legacy volumes")
    expected = "".join(f"{listed[name][1]}  {name}\n" for name in names)
    if expected != (folder / "final_sha256sums.txt").read_text():
        raise ValueError("Transfer manifest differs from digest file")
    return len(listed), sum(n for n, _ in listed.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "pack", "check", "index", "verify"))
    p.add_argument("--folder", type=Path, help="volume or index location for index and verify")
    args = p.parse_args()
    if args.action in ("index", "verify"):
        if args.folder is None:
            p.error("Specify --folder containing the two transfer indexes")
        count, size = verify_index(args.folder, contents=args.action == "verify")
        print("Verified", args.action, count, "volumes", size, "bytes")
        return
    if args.folder:
        p.error("--folder is only valid for index and verify")
    if Path.cwd() != ROOT or ROOT.resolve() != ROOT:
        raise SystemExit("Only use the assigned remote project workspace")
    if args.action == "check":
        if not OUT.is_dir() or OUT.is_symlink():
            raise SystemExit("Missing archive directory")
        subprocess.run(["sha256sum", "--check", "final_sha256sums.txt"], check=True, cwd=OUT)
        return
    planned = list(fileset())
    source_bytes = sum(size for _, size, _ in planned)
    for name, size, paths in planned:
        print(name, len(paths), size, flush=True)
    print("source_bytes", source_bytes, flush=True)
    if args.action != "pack":
        return
    if shutil.disk_usage(ROOT).free < source_bytes + 2 * 1024**3:
        raise SystemExit("Insufficient remote scratch space")
    OUT.mkdir(mode=0o700)
    for name, _, paths in planned:
        dst = OUT / name
        archive(dst, paths)
        print("compared", name, dst.stat().st_size, flush=True)
    for item in SMOKE:
        path = ROOT.parent / "archive_smoke" / (item + ".tar.zst")
        if not path.is_file() or path.resolve() != path:
            raise SystemExit(f"Missing fallback archive: {path}")
        # The archived CUDA builds use a 256 MiB window (log 28).
        subprocess.run(["zstd", "--long=28", "-tq", path], check=True)
        os.link(path, OUT / ("04_" + path.name))
    rows = [(f.name, f.stat().st_size, digest(f)) for f in sorted(OUT.glob("*.tar.zst"))]
    with (OUT / "manifest.tsv").open("x") as table, (OUT / "final_sha256sums.txt").open("x") as sums:
        table.write("file\tbytes\tsha256\n")
        for name, size, h in rows:
            table.write(f"{name}\t{size}\t{h}\n")
            sums.write(f"{h}  {name}\n")
    print("archives", len(rows), "bytes", sum(size for _, size, _ in rows), flush=True)
    verify_index(OUT)
    subprocess.run(["sha256sum", "--check", "final_sha256sums.txt"], check=True, cwd=OUT)


if __name__ == "__main__":
    main()
