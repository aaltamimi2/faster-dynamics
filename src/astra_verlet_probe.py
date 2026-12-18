#!/usr/bin/env python3
"""Compile a tiny diagnostic against an existing Ninja-built GROMACS 2026.4."""
import argparse
import ctypes
import os
import pathlib
import shlex
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", type=pathlib.Path)
parser.add_argument("tpr", type=pathlib.Path)
parser.add_argument("--ninja", default="ninja")
args = parser.parse_args()
build = args.build.resolve(strict=True)
src = pathlib.Path(__file__).resolve().with_name("astra_verlet.cpp")
cmds = subprocess.check_output([args.ninja, "-C", build, "-t", "commands"], text=True)
cmd = next(c for c in cmds.splitlines() if c.endswith("/mdlib/calc_verletbuf.cpp") and " -c " in c)
flags = shlex.split(cmd)
flags = flags[:flags.index("-MD")]
# Anonymous ELF avoids leaving a second set of local binaries behind.
fd = ctypes.CDLL(None).memfd_create(b"astra_probe", 0)
if fd < 0:
    raise OSError("Unable to create memory file")
exe = f"/proc/self/fd/{fd}"
lib = build / "lib"
os.environ["TMPDIR"] = str(build)
subprocess.run([*flags, "-O1", "-pipe", src, f"-L{lib}", f"-Wl,-rpath,{lib}",
                "-lgromacs", "-o", exe], pass_fds=(fd,), cwd=build, check=True)
subprocess.run([exe, args.tpr.resolve(strict=True)], pass_fds=(fd,), check=True)
