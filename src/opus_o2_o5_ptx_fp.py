#!/usr/bin/env python3
"""PTX floating-point sequence of two kernel instances (S3-3-OPUS-06, OPUS; offline).

  opus_o2_o5_ptx_fp.py OBJ PATTERN_A PATTERN_B LABEL

Reads the PTX embedded in OBJ (cuobjdump -ptx), takes the .entry whose mangled name contains PATTERN_A / PATTERN_B
(e.g. shortPruneKernelILi192E), and compares their floating-point instructions in program order: opcode with all
modifiers (add/sub/mul/fma/div/rcp/sqrt/rsqrt/min/max/abs/neg/setp/cvt with an f16/f32/f64 type) and the source
operands, with virtual register numbers renumbered in order of first use and integer immediates masked.
Identical sequences mean NVVM emitted the same FP computation for both instances: any difference in the SASS order
is then ptxas scheduling, which does not reassociate IEEE operations. Exit 0 identical, 1 different, 2 usage.
"""
import re
import subprocess
import sys

FP = re.compile(r"^\s*(?:@%p\d+\s+)?((?:add|sub|mul|fma|div|rcp|sqrt|rsqrt|min|max|abs|neg|setp|cvt|ex2|lg2|sin|cos)"
                r"(?:\.[a-z0-9]+)*)\s+(.*);")
TYPED = re.compile(r"\.(f16|f16x2|f32|f64)\b")


def entries(obj):
    ptx = subprocess.run(["cuobjdump", "-ptx", obj], capture_output=True, text=True, check=True).stdout
    out, name, body = {}, None, []
    for line in ptx.splitlines():
        m = re.match(r"^\.visible \.entry (\S+)\(", line) or re.match(r"^\.visible \.entry (\S+)$", line)
        if m:
            if name:
                out[name] = body
            name, body = m.group(1), []
        elif name is not None:
            body.append(line)
            if line.startswith("}"):
                out[name] = body
                name = None
    return out


def fp_sequence(body):
    seq, regs = [], {}

    def ren(m):
        r = m.group(0)
        if r not in regs:
            regs[r] = "%%v%d" % len(regs)
        return regs[r]

    for line in body:
        m = FP.match(line)
        if not m or not TYPED.search(m.group(1)):
            continue
        ops = re.sub(r"%[a-z]+\d+", ren, m.group(2))
        ops = re.sub(r"\b0[xX][0-9a-fA-F]+\b|(?<![\w.%])-?\d+\b(?!\.)", "#", ops)
        seq.append("%s %s" % (m.group(1), ops))
    return seq


def main():
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(2)
    obj, pa, pb, label = sys.argv[1:]
    ents = entries(obj)
    a = [k for k in ents if pa in k]
    b = [k for k in ents if pb in k]
    if len(a) != 1 or len(b) != 1:
        print("FAIL %s: %d / %d PTX entries match" % (label, len(a), len(b)))
        sys.exit(1)
    sa, sb = fp_sequence(ents[a[0]]), fp_sequence(ents[b[0]])
    if sa == sb:
        print("PASS %s: PTX floating-point sequence identical in order (%d instructions)" % (label, len(sa)))
        sys.exit(0)
    k = next((i for i, (x, y) in enumerate(zip(sa, sb)) if x != y), min(len(sa), len(sb)))
    print("FAIL %s: PTX floating-point sequences differ (%d vs %d instructions; first difference at %d: %s | %s)"
          % (label, len(sa), len(sb), k, sa[k] if k < len(sa) else "-", sb[k] if k < len(sb) else "-"))
    sys.exit(1)


if __name__ == "__main__":
    main()
