#!/usr/bin/env python3
"""[OPUS] S3-4-OPUS-01: per-entry ptxas -v table (regs, smem B, stack B, spill stores B, spill loads B, max resident
warps/SM from registers at sm_80/86 (64K regs, 256-register warp granularity, 48-warp cap), demangled name).
Usage: opus_ptxas_table.py PTXAS_LOG"""
import re
import subprocess
import sys
log = open(sys.argv[1]).read().splitlines()
ents, cur, props = {}, None, None
for line in log:
    m = re.search(r"Compiling entry function '([^']+)'", line)
    if m:
        cur = m.group(1); ents[cur] = {}; props = None; continue
    m = re.search(r"Function properties for (\S+)", line)
    if m:
        props = m.group(1); continue
    if props is not None and props in ents:
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            ents[props].update(stack=int(m.group(1)), st=int(m.group(2)), ld=int(m.group(3))); props = None; continue
    m = re.search(r"Used (\d+) registers(?:, (\d+) bytes smem)?", line)
    if m and cur:
        ents[cur].update(regs=int(m.group(1)), smem=int(m.group(2) or 0))
names = list(ents)
dem = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
for mangled, d in zip(names, dem):
    e = ents[mangled]
    r = e.get("regs", 0)
    per_warp = ((r * 32 + 255) // 256) * 256 if r else 256
    warps = min(48, 65536 // per_warp)
    print("%3d %6d %3d %3d %3d %2d %s" % (r, e.get("smem", 0), e.get("stack", 0), e.get("st", 0), e.get("ld", 0), warps, d))
