#!/usr/bin/env python3
"""Puts the minimized boxes, run.sh and a stock GROMACS into one file for a rented GPU.

    package.py BOXES IMAGE.sif OUT.tar.gz

BOXES = output folder of archetypes.py build. GROMACS is taken out of a sealed CG image: its engine is off unless GMX5X_NATIVE is set, so it runs as stock.
It comes with its own loader and C library and starts on any Linux with an NVIDIA driver. Nothing is unpacked on the local disk."""
import hashlib
import io
import os
import pathlib
import subprocess
import sys
import tarfile

HERE = pathlib.Path(__file__).resolve().parent
LIBRARIES = "ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 libgcc_s.so.1 libgomp.so.1 libstdc++.so.6"
START = """#!/bin/sh
# stock GROMACS with its own loader
here=$(dirname "$(readlink -f "$0")")
export GMXDATA=$here/share/gromacs GMXLIB=$here/share/gromacs/top
exec "$here/lib/ld-linux-x86-64.so.2" --library-path "$here/lib:/usr/lib/x86_64-linux-gnu:/usr/lib64:/usr/local/nvidia/lib64" --argv0 gmx "$here/bin/gmx" "$@"
"""


def main():
    boxes, image, out = map(pathlib.Path, sys.argv[1:4])
    top, sums, part = out.name.split(".")[0], [], pathlib.Path(f"{out}.part")
    root, *data = subprocess.run(["apptainer", "exec", "--contain", "--no-home", "--pwd", "/", image, "sh", "-c", "r=${GMX5X_BIN%/bin/gmx}; echo $r; ls -d $r/share/gromacs/top/*.dat"],
                                 capture_output=True, text=True, check=True).stdout.split()
    inside = data + [f"{root}/bin/gmx", f"{root}/lib/libgromacs.so.13", f"{root}/lib/libmuparser.so.2", "/opt/gmx5x/cuda_libs/libcufft.so.11", "/opt/gmx5x/cuda_libs/libfftw3f.so.3"] + [f"/usr/lib/x86_64-linux-gnu/{q}" for q in LIBRARIES.split()]
    pigz = subprocess.Popen(["pigz", "-p", "2", "-6"], stdin=subprocess.PIPE, stdout=open(part, "wb"))
    with tarfile.open(fileobj=pigz.stdin, mode="w|", format=tarfile.GNU_FORMAT) as tar:

        def add(name, data, mode=0o644):
            t = tarfile.TarInfo(f"{top}/{name}")
            t.size, t.mode = len(data), mode
            tar.addfile(t, io.BytesIO(data))
            if name != "MANIFEST.sha256":
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")

        source = subprocess.Popen(["apptainer", "exec", "--contain", "--no-home", "--pwd", "/", str(image), "tar", "-chf", "-", "-C", "/", *[q.lstrip("/") for q in inside]], stdout=subprocess.PIPE)
        found = 0
        with tarfile.open(fileobj=source.stdout, mode="r|") as given:
            for m in given:
                name = m.name.rsplit("/", 1)[1]
                add(f"gmx/{'bin' if name == 'gmx' else 'share/gromacs/top' if name.endswith('.dat') else 'lib'}/{name}", given.extractfile(m).read(), 0o755)
                found += 1
        if source.wait() or found != len(inside):
            sys.exit("the image does not hold all files")
        add("gmx/gmx", START.encode(), 0o755)
        add("run.sh", (HERE / "equilibrate.sh").read_bytes(), 0o755)
        size = {}
        for d in sorted(q.parent for q in boxes.glob("*/em.g96")):
            files = {"topol.top": "start.top", "start.g96": "em.g96", "box.json": "box.json", **{f"{s}.mdp": f"{s}.mdp" for s in ("nvt", "press", "relax", "run")}}
            if "refcoord" in (d / "run.mdp").read_text():
                files["ref.g96"] = "start.g96"
            for name, given in files.items():
                add(f"boxes/{d.name}/{name}", (d / given).read_bytes())
            size[d.name] = (d / "em.g96").stat().st_size
        add("boxes/ORDER", ("\n".join(sorted(size, key=size.get, reverse=True)) + "\n").encode())
        add("MANIFEST.sha256", "".join(sums).encode())
    pigz.stdin.close()
    if pigz.wait():
        sys.exit("compression failed")
    os.replace(part, out)
    digest = hashlib.sha256()
    with open(out, "rb") as f:
        while block := f.read(1 << 22):
            digest.update(block)
    pathlib.Path(f"{out}.sha256").write_text(f"{digest.hexdigest()}  {out.name}\n")
    print(f"{out}: {out.stat().st_size / 1e6:.0f} MB, {len(size)} boxes, sha256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
