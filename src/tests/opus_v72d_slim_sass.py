#!/usr/bin/env python3
"""[OPUS] S3-3-OPUS-01: load-placement evidence for src/opus_bonded_v72d_slim.cuh from `cuobjdump --dump-sass`.

usage: python3 -I src/tests/opus_v72d_slim_sass.py TEST.sass [NVCC_PTXAS.log]

Reads the SASS of src/tests/test_opus_v72d_slim.cu (sm_86) and, for every kernel key (APPLY, VIR, ENER):
  * checks that slim HOIST_REFRESH_V=false is instruction-identical to V72D tri-early (DEFER=false, EARLY=true);
  * counts global loads (LDG) issued before the first CALL.REL.NOINC (the IEEE division slow path), and finds the
    int64 *epochStartStep load (the LDG.E.64 that feeds the /1000 magic-number modulo, 0x20c49ba5);
  * counts MUFU.RCP reading a kernel parameter (c[0x0][...]): the in-kernel 1.0F / dt division of frozen V72.
Exits 1 if a slim requirement fails.
"""
import re
import sys

KEYS = [(a, v, e) for e in (0, 1) for v in (0, 1) for a in (0, 1)]  # key = a | v << 1 | e << 2
MAGIC = "0x20c49ba5"  # high word of 0x20C49BA5E353F7CF, the /1000 multiplier


def mangled(kind, a, v, e, hoist=0):
    b = lambda x: "Lb%dE" % x
    if kind == "slim":
        return "34constrainedUpdateTriV72dSlimKernelI%s%s%s%sEEvNS1_12V72dSlimArgsE" % (b(a), b(v), b(e), b(hoist))
    if kind == "v72d":
        return "30constrainedUpdateTriV72dKernelI%s%s%s%s%sEEvNS1_8V72dArgsE" % (b(a), b(v), b(e), b(0), b(1))
    return "29constrainedUpdateTriV72KernelI%s%s%sEEvNS1_7V72ArgsE" % (b(a), b(v), b(e))


def functions(text):
    out = {}
    for block in re.split(r"\n\s*Function : ", text)[1:]:
        name = block.split("\n", 1)[0].strip()
        ins = []
        for line in block.split("\n"):
            m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s*(.*?)\s*;", line)
            if m:
                ins.append((int(m.group(1), 16), m.group(2)))
        out[name] = ins
    return out


def find(funcs, frag):
    hits = [n for n in funcs if frag in n]
    if len(hits) != 1:
        raise SystemExit("expected one function matching %s, found %d" % (frag, len(hits)))
    return funcs[hits[0]]


def op(text):
    t = text.split()
    return t[1] if t[0].startswith("@") else t[0]


def division_targets(ins):
    """Subroutines that are the IEEE division/reciprocal slow path: a MUFU.RCP within their first 12 instructions.
    (The other CALL target in these kernels is the compiler's WARPSYNC + SHFL.IDX helper for divergent shuffles.)"""
    index = {o: i for i, (o, _) in enumerate(ins)}
    targets = set()
    for _, s in ins:
        m = re.search(r"CALL\.REL\.NOINC (0x[0-9a-f]+)", s)
        if m:
            t = int(m.group(1), 16)
            if t in index and any("MUFU.RCP" in x for _, x in ins[index[t]:index[t] + 12]):
                targets.add(t)
    return targets


def stats(ins):
    ops = [(o, op(s), s) for o, s in ins]
    div = division_targets(ins)
    calls = [o for o, p, s in ops if p.startswith("CALL")]
    div_calls = [o for o, p, s in ops if p.startswith("CALL") and any(("0x%x" % t) in s for t in div)]
    first_call = div_calls[0] if div_calls else None
    ldg = [(o, p, s) for o, p, s in ops if p.startswith("LDG")]
    magic = [o for o, p, s in ops if MAGIC in s]
    ld64 = [o for o, p, _ in ldg if p.startswith("LDG.E.64")]
    epoch = max((o for o in ld64 if magic and o < magic[0]), default=None)
    rcp = [(o, s) for o, p, s in ops if p.startswith("MUFU.RCP")]
    # The retire counter is the only returning atomic (ATOMG); failure flags and virial sums use RED.
    retire = [o for o, p, _ in ops if p.startswith("ATOMG")]
    return {
        "n": len(ins),
        "ldg": len(ldg),
        "ldg_before_call": sum(1 for o, _, _ in ldg if first_call is not None and o < first_call),
        "ldg_after_atom": sum(1 for o, _, _ in ldg if retire and o > retire[0]),
        "calls": len(div_calls),
        "all_calls": len(calls),
        "first_call": first_call,
        "epoch_ld": epoch,
        "magic": magic[0] if magic else None,
        "rcp": len(rcp),
        "rcp_param": sum(1 for _, s in rcp if "c[0x0]" in s),
    }


def hx(x):
    return "-" if x is None else "0x%04x" % x


def ptxas_table(path):
    """Per-kernel registers / smem / stack / spills from an `nvcc -Xptxas=-v` log; checks the slim kernels."""
    info, cur = {}, None
    for line in open(path).read().split("\n"):
        m = re.search(r"Compiling entry function '([^']+)' for 'sm_\d+'", line) or re.search(
            r"Function properties for (\S+)", line)
        if m:
            cur = m.group(1)
            info.setdefault(cur, {})
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur:
            info[cur].update(stack=int(m.group(1)), sst=int(m.group(2)), sld=int(m.group(3)))
            continue
        m = re.search(r"Used (\d+) registers(?:, (\d+) bytes smem)?", line)
        if m and cur:
            info[cur].update(regs=int(m.group(1)), smem=int(m.group(2) or 0))
    bad = 0
    print("key APPLY/VIR/ENER | regs v72 / v72d-early / slim-F / slim-T | smem slim | stack+spill slim-F, slim-T")
    for a, v, e in KEYS:
        row = []
        for kind, hoist in (("v72", 0), ("v72d", 0), ("slim", 0), ("slim", 1)):
            name = [n for n in info if mangled(kind, a, v, e, hoist) in n]
            row.append(info[name[0]] if len(name) == 1 else {})
        if any("regs" not in r for r in row):
            raise SystemExit("ptxas log lacks a kernel for key %d%d%d" % (a, v, e))
        spill = [r["stack"] + r["sst"] + r["sld"] for r in row[2:]]
        print("%d%d%d                | %3d / %3d / %3d / %3d                    | %4d      | %d, %d" % (
            a, v, e, row[0]["regs"], row[1]["regs"], row[2]["regs"], row[3]["regs"], row[2]["smem"], spill[0],
            spill[1]))
        bad += sum(1 for s in spill if s != 0) + (row[1]["regs"] != row[2]["regs"])
    total = [d for d in info.values() if "regs" in d]
    nspill = sum(1 for d in total if d.get("stack", 0) + d.get("sst", 0) + d.get("sld", 0) > 0)
    print("entry functions in the unit: %d, with stack or spills: %d" % (len(total), nspill))
    print("    %s  16 slim kernels: 0 B stack, 0 B spill stores/loads; slim-F registers == V72D tri-early" % (
        "PASS" if bad == 0 else "FAIL"))
    return bad


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    funcs = functions(open(sys.argv[1]).read())
    bad = ptxas_table(sys.argv[2]) if len(sys.argv) == 3 else 0
    print("key APPLY/VIR/ENER | arm        | instr | LDG | LDG<divCALL | LDG>retire | divCALL(all) | 1st divCALL | epoch LDG.E.64 | magic  | RCP(param)")
    for a, v, e in KEYS:
        tag = "%d%d%d" % (a, v, e)
        arms = [("v72", find(funcs, mangled("v72", a, v, e))), ("v72d-early", find(funcs, mangled("v72d", a, v, e))),
                ("slim-F", find(funcs, mangled("slim", a, v, e, 0))), ("slim-T", find(funcs, mangled("slim", a, v, e, 1)))]
        st = {k: stats(ins) for k, ins in arms}
        for k, _ in arms:
            s = st[k]
            print("%s               | %-10s | %5d | %3d | %11d | %10d | %5d(%3d) | %11s | %14s | %6s | %d(%d)" % (
                tag, k, s["n"], s["ldg"], s["ldg_before_call"], s["ldg_after_atom"], s["calls"], s["all_calls"], hx(s["first_call"]),
                hx(s["epoch_ld"]), hx(s["magic"]), s["rcp"], s["rcp_param"]))
        same = [s for _, s in arms[1][1]] == [s for _, s in arms[2][1]]
        f, t = st["slim-F"], st["slim-T"]
        tail = t["ldg_after_atom"]
        checks = [
            (same, "slim HOIST=false is instruction-identical to V72D tri-early"),
            (t["epoch_ld"] is not None and t["first_call"] is not None and t["epoch_ld"] < t["first_call"],
             "HOIST=true issues the *epochStartStep LDG.E.64 before the first CALL"),
            (t["ldg_before_call"] + tail == t["ldg"],
             "HOIST=true: every LDG except the VIR/ENER retire tail is before the first CALL"),
            (f["epoch_ld"] is not None and f["first_call"] is not None and f["epoch_ld"] > f["first_call"],
             "HOIST=false keeps V72D's late epoch load (after the first CALL)"),
            (f["rcp_param"] == 0 and t["rcp_param"] == 0, "no MUFU.RCP of a kernel parameter (no in-kernel 1.0F / dt)"),
            (t["calls"] == f["calls"], "same number of division CALL sites in both arms"),
        ]
        for ok, what in checks:
            print("    %s  key %s: %s" % ("PASS" if ok else "FAIL", tag, what))
            bad += 0 if ok else 1
    print("%s: %d failed check(s)" % ("ALL PASS" if bad == 0 else "FAILED", bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
