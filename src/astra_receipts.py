#!/usr/bin/env python3
"""Fetch only lightweight audit records from the guarded active gmx5x host.

No local trajectories, binaries, dumps, profiler databases or staging tarballs.
Each source must be a regular file, collisions must be byte-identical, and the
local storage budget must hold. Archive the original runs separately on Drive.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

from verify_equiv import ROOT, require

MIB = 1024**2


def paths(key, label, build, stock, version):
    base = f"results/astra_gpu/{version}/{key}"
    yield f"{base}/input/input.json"
    yield f"{base}/*_{label}.json"
    for run in (label, stock):
        prefix = f"{base}/{run}"
        yield f"{prefix}/time??-clocks.csv"
        for folder in ("time??", "step0", "thermo", "cycles", "nsys"):
            for file in ("run.json", "command.json"):
                yield f"{prefix}/{folder}/{file}"
        yield f"{prefix}/cycles/cycles.tsv"
        yield f"{prefix}/nsys/nsys-stats.csv"
        yield f"{prefix}/timing_screen.json"
    yield f"results/astra_ablation/{key}/stopcm_{label}_spec3.json"
    if build:
        for item in ("applied.patch", "sha256", "patch.sha256", "native-inputs.json", "rebuild.sh",
                     "commit", "version", "configure.sh", "callback", "start", "end"):
            yield f"provenance/iterations/{build}/{item}"


def collect(args):
    for value in [args.label, args.stock, args.build or "none"]:
        require(re.fullmatch(r"[a-zA-Z0-9_-]+", value), "Unexpected label")
    patterns = list(paths(args.key, args.label, args.build, args.stock, args.version))
    before = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file() and not p.is_symlink())
    capacity = min(12*MIB, 185*MIB-before)
    require(capacity > 0, "Offload local receipts first")
    remote = ("set -eo pipefail; cd /workspace/gmx5x-lab; shopt -s nullglob; "
              "files=(); for f in " + " ".join(patterns) + "; do "
              'if [[ -f "$f" && ! -L "$f" ]]; then files+=("$f"); fi; done; '
              '(( ${#files[@]} > 0 )); tar czf - -- "${files[@]}"')
    cmd = [sys.executable, "-B", str(ROOT/"src/astra_remote.py"), "ssh", remote]
    data = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child:
        with tarfile.open(fileobj=child.stdout, mode="r|gz") as archive:
            for info in archive:
                path = Path(info.name)
                require(info.isfile() and any(path.match(p) for p in patterns)
                        and not path.is_absolute() and ".." not in path.parts,
                        "Unexpected member in receipt archive")
                capacity -= info.size
                require(0 <= info.size < 3*MIB and capacity >= 0, "Over receipt size limit")
                target = ROOT / ("results/astra_native" if path.parts[0] == "provenance" else ".")
                target /= Path(*path.parts[2:]) if path.parts[0] == "provenance" else path
                require(target.resolve() == target and target not in data, "Duplicate or linked receipt")
                source = archive.extractfile(info).read()
                require(len(source) == info.size and (not target.exists() or target.read_bytes() == source),
                        f"Truncated or colliding receipt {target}")
                data[target] = source
        require(child.wait() == 0, f"Failed transfer via {shlex.join(cmd[:3])}")
    if args.build:
        dst = ROOT / "results/astra_native" / args.build
        for name in ("applied.patch", "patch.sha256", "sha256", "native-inputs.json", "commit"):
            require(dst / name in data, f"Missing {name}")
        require(sha256(data[dst/"applied.patch"]).hexdigest() == data[dst/"patch.sha256"].split()[0].decode(),
                "Patch digest mismatch")
    for target, source in data.items():
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(source)
        require(target.read_bytes() == source, "Local readback mismatch")
    print(f"{len(data)} receipts, {sum(map(len, data.values()))} bytes, original paths preserved under results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("A", "B"))
    parser.add_argument("label")
    parser.add_argument("--build")
    parser.add_argument("--version", choices=("main", "v2026.4", "v2025.6"), default="main")
    parser.add_argument("--stock", default="stock-port")
    collect(parser.parse_args())
