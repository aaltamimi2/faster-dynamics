#!/usr/bin/env python3
"""C22b v2: value-flow fingerprint of print_large_forces (scorer v1.6, pre-data).

Purpose is unchanged from section 8.10(b) C-b: refuse a library unless its print_large_forces prints exactly
|F| = sqrtf(fmaf(fz, fz, fmaf(fx, fx, round32(fy*fy)))) with PLF_FORMAT. The v1.5 tracer followed one register from
vsqrtss to printf in straight-line code. GCC 11.4 lays the same arithmetic out differently:
  (1) the float32 square root is stored on the stack across ddglatnr(), reloaded, and only then converted to double;
  (2) the format pointer is loaded once before the loop into a callee-saved register and copied to rdx;
  (3) a negative argument takes a call to sqrtf(), whose result joins the main path right after vsqrtss.
v2 replaces the tracer by a forward must-analysis over the whole control-flow graph. A register or a private stack slot
carries one of the values
  F2   float32 force2 of the verified chain          SQ   float32 square root of F2 (vsqrtss, or sqrtf() of F2)
  DSQ  float64(SQ) (vcvtss2sd)                        VA   a rip-relative address
only if it carries it on every path from the entry. Joins keep a value only where all predecessors agree.

Refused, never tolerated: anything the v1.5 rules refuse about the chain, indirect jumps and the .cold part; a square root
of anything but F2; any libm square root call except sqrtf(F2); a printf call whose xmm3 is not DSQ or whose rdx is not the
address of exactly PLF_FORMAT; a value taken from a stack slot whose address escapes (an address taken at or below it).

Usage: plf_flow.py --scorer <scorer_v15>/opus_v73_scorer.py LIBRARY [LIBRARY ...]
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

RULE = "C22b v2 (scorer v1.6): value flow force2 -> sqrtf -> double -> %12.5e on every path"
F2, SQ, DSQ = "F2", "SQ", "DSQ"
WIDTH = {"BYTE": 1, "WORD": 2, "DWORD": 4, "QWORD": 8, "TBYTE": 10, "XMMWORD": 16, "YMMWORD": 32, "ZMMWORD": 64}
SIZE = {F2: 4, SQ: 4, DSQ: 8}
R64 = frozenset("rax rbx rcx rdx rsi rdi rbp rsp r8 r9 r10 r11 r12 r13 r14 r15".split())
LIBM_SQRT = re.compile(r"^_{0,2}(?:ieee754_)?r?sqrt(?:f|l|d|f32|f64|f128)?(?:_finite|x)?(?:@.*)?$")
STOP = ("ret", "ud2", "hlt")
_MEM = re.compile(r"(?:([A-Z]+) PTR )?(?:([a-z]s):)?\[([a-z0-9]+)(?:\+([a-z0-9]+)\*([1248]))?(?:([+-])0x([0-9a-f]+))?\]")


def mem(op):
    """(width, base, has_index, displacement) of a memory operand; None if it is not one."""
    if "[" not in op:
        return None
    m = _MEM.fullmatch(op.strip())
    if not m or m.group(2) in ("fs", "gs"):
        return (0, None, True, 0)                   # unparsed or thread-local: never a slot
    d = int(m.group(7), 16) if m.group(7) else 0
    return (WIDTH.get(m.group(1) or "", 0), m.group(3), bool(m.group(4)), -d if m.group(6) == "-" else d)


def is_jump(m):
    return m.startswith("j") or m.startswith("loop")


def fingerprint(s, lib, disasm=None, cstr=None) -> dict:
    """s: the sealed scorer v1.5 module (parser, register names, write sets and constants are reused unchanged)."""
    need = s.need
    lib = Path(lib)
    need(lib.is_file(), f"C22b: pforce_binary {lib.name} is missing")
    dis, cs = disasm or s._plf_objdump, cstr or s.elf_cstring
    main = s._plf_parse(dis(lib, s.PLF_SYMBOL), s.PLF_SYMBOL, "main")
    need(bool(main), f"C22b: print_large_forces ({s.PLF_SYMBOL}) not found in {lib.name}; refusing")
    cold = s._plf_parse(dis(lib, s.PLF_SYMBOL + ".cold"), s.PLF_SYMBOL + ".cold", "cold")
    allins = main + cold
    need(not any(x["mnem"] in ("", "(bad)") for x in allins), f"C22b: undecodable instruction in {lib.name}; refusing")
    lo, hi = main[0]["addr"], main[-1]["addr"]
    at = {x["addr"]: k for k, x in enumerate(main)}
    need(len(at) == len(main), "C22b: duplicate instruction addresses; refusing")

    def noreturn(x):
        return x["mnem"] == "call" and any(t in (x["tsym"] or "") for t in s._PLF_NORETURN)

    for x in allins:
        if (is_jump(x["mnem"]) or x["mnem"] == "call") and x["target"] is None:
            raise s.ScoreError(f"C22b: indirect {x['mnem']} at {x['addr']:x} in {lib.name}; refusing")
        if is_jump(x["mnem"]) and lo <= x["target"] <= hi:
            need(x["part"] == "main", f"C22b: the .cold part jumps back into print_large_forces at {x['addr']:x}; refusing")
            need(x["target"] in at, f"C22b: jump into the middle of an instruction at {x['target']:x}; refusing")

    # control-flow graph of the main part (a jump out of it leaves the function)
    n = len(main)
    jt = {at[x["target"]] for x in main if is_jump(x["mnem"]) and x["target"] in at}
    leaders = sorted({0} | jt | {k + 1 for k, x in enumerate(main)
                                 if k + 1 < n and (is_jump(x["mnem"]) or x["mnem"] in STOP or noreturn(x))})
    blocks = [(b, leaders[i + 1] if i + 1 < len(leaders) else n) for i, b in enumerate(leaders)]
    blk = {k: bi for bi, (b, e) in enumerate(blocks) for k in range(b, e)}
    succ = [[] for _ in blocks]
    for bi, (b, e) in enumerate(blocks):
        x = main[e - 1]
        if is_jump(x["mnem"]):
            if x["target"] in at:
                succ[bi].append(blk[at[x["target"]]])
            if x["mnem"] != "jmp" and bi + 1 < len(blocks):
                succ[bi].append(bi + 1)
        elif not (x["mnem"] in STOP or noreturn(x)) and bi + 1 < len(blocks):
            succ[bi].append(bi + 1)
    preds = [[] for _ in blocks]
    for bi, ss in enumerate(succ):
        for t in ss:
            preds[t].append(bi)
    pad = {bi for bi in range(1, len(blocks)) if not preds[bi] and all(main[k]["mnem"] == "nop" for k in range(*blocks[bi]))}
    preds = [[p for p in ps if p not in pad] for ps in preds]
    W = [s._plf_writes(x) for x in main]

    def regs(x):
        return [s._plf_reg(o) for o in x["ops"]]

    # the single force2 chain (the v1.5 rule, unchanged)
    def last_write(k, r):
        return next((j for j in range(k - 1, -1, -1) if r in W[j]), None)

    def load_base(j, r, off):
        x = main[j]
        mm = s._PLF_LOAD.fullmatch(x["ops"][1]) if x["mnem"] == "vmovss" and len(x["ops"]) == 2 else None
        if not mm or s._plf_reg(x["ops"][0]) != r or (int(mm.group(2), 16) if mm.group(2) else 0) != off:
            return None
        return s._plf_reg(mm.group(1))
    chains = []
    for k0, x0 in enumerate(main):
        r0 = regs(x0)
        if x0["mnem"] != "vmulss" or len(r0) != 3 or None in r0 or r0[1] != r0[2] or r0[0] == r0[1]:
            continue
        T, Y = r0[0], r0[1]
        k1 = next((j for j in range(k0 + 1, n) if main[j]["mnem"] == "vfmadd132ss" and T in regs(main[j])), None)
        r1 = regs(main[k1]) if k1 is not None else []
        if not (len(r1) == 3 and r1[1] == T and r1[0] == r1[2] and r1[0] not in (T, Y) and last_write(k1, T) == k0):
            continue
        Xr = r1[0]
        k2 = next((j for j in range(k1 + 1, n) if main[j]["mnem"] == "vfmadd132ss" and Xr in regs(main[j])), None)
        r2 = regs(main[k2]) if k2 is not None else []
        if not (len(r2) == 3 and r2[1] == Xr and r2[0] == r2[2] and r2[0] not in (T, Y, Xr) and last_write(k2, Xr) == k1):
            continue
        Z = r2[0]
        jy, jx, jz = last_write(k0, Y), last_write(k1, Xr), last_write(k2, Z)
        if None in (jy, jx, jz):
            continue
        B = {load_base(jy, Y, 4), load_base(jx, Xr, 0), load_base(jz, Z, 8)}
        if len(B) != 1 or None in B:
            continue
        B = B.pop()
        w0, wl = min(jy, jx, jz), max(jy, jx, jz)
        straight = (not any(is_jump(main[j]["mnem"]) or main[j]["mnem"] in ("call",) + STOP for j in range(w0, k2))
                    and not any(j in jt for j in range(w0 + 1, k2 + 1)) and not any(B in W[j] for j in range(w0, wl)))
        chains.append({"k": (jy, jx, jz, k0, k1, k2), "B": B, "Y": Y, "X": Xr, "Z": Z, "T": T, "straight": straight})
    need(len(chains) == 1 and chains[0]["straight"],
         f"C22b: {lib.name} needs exactly one straight-line force2 chain (vmovss [B+0x4], [B], [B+0x8] -> vmulss -> "
         f"vfmadd132ss x2); found {len(chains)}, {sum(1 for c in chains if c['straight'])} straight; refusing")
    c = chains[0]
    k2 = c["k"][5]

    # stack frame: which slots are private. An object whose address is taken at [B+e] extends upward from e, so a slot that
    # ends at or below every taken address of its base cannot be reached through a pointer or by a callee.
    frame_rbp = any(x["mnem"] == "mov" and x["ops"] == ["rbp", "rsp"] for x in main)
    base = "rbp" if frame_rbp else "rsp"
    taken = []
    for x in allins:
        ops, m = x["ops"], x["mnem"]
        a = mem(ops[1]) if m == "lea" and len(ops) == 2 else None
        if a and a[1] in ("rsp", "rbp") and (a[1] == "rsp" or frame_rbp) and ops[0] not in ("rsp",):
            need(a[1] == base, f"C22b: {x['text']} at {x['addr']:x} takes an address from the other frame register; refusing")
            taken.append(a[3] if not a[2] else -(1 << 40))
        elif m in ("mov", "add", "sub", "xchg") and len(ops) == 2 and ops[1] in ("rsp",) + (("rbp",) if frame_rbp else ()) \
                and ops != ["rbp", "rsp"] and ops != ["rsp", "rbp"]:
            taken.append(-(1 << 40))                 # the frame address itself is copied or stored: nothing is private
    floor = min(taken) if taken else (1 << 40)
    # the displacement of a slot and of a taken address compare only at one stack depth (rsp frames)
    depth_in, depth = {0: 0}, {}
    todo = [0]
    while todo:
        bi = todo.pop()
        d = depth_in[bi]
        for k in range(*blocks[bi]):
            x = main[k]
            depth[k] = d
            if d is None:
                continue
            if x["mnem"] == "push":
                d -= 8
            elif x["mnem"] == "pop":
                d += 8
            elif "rsp" in W[k]:
                imm = re.fullmatch(r"0x([0-9a-f]+)", x["ops"][1]) if x["mnem"] in ("sub", "add") and len(x["ops"]) == 2 else None
                d = None if not imm else d + (int(imm.group(1), 16) if x["mnem"] == "add" else -int(imm.group(1), 16))
        for t in succ[bi]:
            if t not in depth_in:
                depth_in[t] = d
                todo.append(t)
            elif depth_in[t] != d and depth_in[t] is not None:
                depth_in[t] = None
                todo.append(t)
    body = {depth[k] for k, x in enumerate(main) if k in depth and x["ops"] and
            (x["mnem"] == "lea" and mem(x["ops"][-1]) and mem(x["ops"][-1])[1] == "rsp")}
    if base == "rbp":
        rw = [x for k, x in enumerate(main) if "rbp" in W[k]]
        need(all(x["mnem"] in ("pop", "leave") or x["ops"] == ["rbp", "rsp"] for x in rw) and
             sum(1 for x in rw if x["ops"] == ["rbp", "rsp"]) == 1, "C22b: rbp is not a constant frame pointer; refusing")
    need(not any("rsp" in s._plf_writes(x) and x["mnem"] != "call" for x in cold) or base == "rbp",
         "C22b: the .cold part moves the stack pointer; refusing")

    def slot(op, k):
        a = mem(op)
        if a is None or a[1] != base or a[2] or not a[0] or a[3] + a[0] > floor:
            return None
        if base == "rsp" and (depth.get(k) is None or any(b != depth[k] for b in body)):
            return None
        return (a[1], a[3], a[0])

    def step(k, st):
        x = main[k]
        m, ops, st = x["mnem"], x["ops"], dict(st)
        r = regs(x)
        if m == "call":
            root = (x["tsym"] or "").split("@")[0]
            got = SQ if root == "sqrtf" and st.get("v0") == F2 else None
            st = {q: v for q, v in st.items() if isinstance(q, tuple) or q not in W[k]}
            if got:
                st["v0"] = got
            return st
        put, val = None, None
        if k == k2:
            put, val = c["Z"], F2
        elif m == "vsqrtss" and len(r) == 3 and r[0] and r[1] and r[1] == r[2] and st.get(r[1]) == F2:
            put, val = r[0], SQ
        elif m == "vcvtss2sd" and len(r) == 3 and r[0] and r[2] and st.get(r[2]) == SQ:
            put, val = r[0], DSQ
        elif m in ("vmovss", "movss", "vmovsd", "movsd", "vmovq", "movq") and len(ops) == 2:
            size = 4 if m.endswith("ss") else 8
            src = st.get(r[1]) if r[1] else st.get(slot(ops[1], k)) if mem(ops[1]) else None
            if src in SIZE and SIZE[src] == size and (r[1] or mem(ops[1])[0] == size):
                if r[0] and (r[0].startswith("v")) and (r[1] is None or r[1].startswith("v")):
                    put, val = r[0], src
                elif mem(ops[0]) and mem(ops[0])[0] == size and r[1] and r[1].startswith("v"):
                    put, val = slot(ops[0], k), src
        elif m in ("vmovaps", "movaps", "vmovapd", "movapd") and len(ops) == 2 and r[0] and r[1] and st.get(r[1]) in SIZE:
            put, val = r[0], st[r[1]]
        elif m == "mov" and len(ops) == 2 and ops[0] in R64 and ops[1] in R64 and isinstance(st.get(ops[1]), tuple):
            put, val = ops[0], st[ops[1]]
        elif m == "lea" and len(ops) == 2 and ops[0] in R64 and "[rip" in ops[1] and x["va"] is not None:
            put, val = ops[0], ("VA", x["va"])
        # kills: written registers, slots of a moved base, slots a store may overlap
        w = W[k]
        st = {q: v for q, v in st.items() if q not in w and not (isinstance(q, tuple) and q[0] in w)}
        a = mem(ops[0]) if ops else None
        if a is not None:
            if a[1] == base:
                if a[2] or not a[0]:
                    st = {q: v for q, v in st.items() if not isinstance(q, tuple)}
                else:
                    st = {q: v for q, v in st.items() if not (isinstance(q, tuple) and q[1] < a[3] + a[0] and a[3] < q[1] + q[2])}
            elif a[1] in ("rsp", "rbp") and (a[1] == "rsp" or frame_rbp) or a[1] is None:
                st = {q: v for q, v in st.items() if not isinstance(q, tuple)}
        if put is not None:
            st[put] = val
        return st

    OUT = [None] * len(blocks)                       # None: not reached yet (every value still possible)

    def entry(bi):
        if bi == 0 or not preds[bi]:
            return {}
        seen = [OUT[p] for p in preds[bi] if OUT[p] is not None]
        if not seen:
            return None
        return {q: v for q, v in seen[0].items() if all(q in t and t[q] == v for t in seen[1:])}
    for _ in range(4 * len(blocks) + 16):
        changed = False
        for bi in range(len(blocks)):
            st = entry(bi)
            if st is None:
                continue
            for k in range(*blocks[bi]):
                st = step(k, st)
            if st != OUT[bi]:
                OUT[bi], changed = st, True
        if not changed:
            break
    need(not changed, "C22b: the value flow did not converge; refusing")
    before = {}
    for bi in range(len(blocks)):
        st = entry(bi)
        st = {} if st is None else st
        for k in range(*blocks[bi]):
            before[k] = st
            st = step(k, st)

    xmm = lambda q: "xmm" + q[1:] if isinstance(q, str) and q.startswith("v") else q  # noqa: E731
    sites, libm, prints = [], [], []
    for x in allins:
        r = regs(x)
        if s._PLF_SQRT.match(x["mnem"]):
            need(x["part"] == "main" and x["mnem"] == "vsqrtss" and len(r) == 3 and r[0] is not None and r[1] is not None
                 and r[1] == r[2] and before[at[x["addr"]]].get(r[1]) == F2,
                 f"C22b: {x['text']} at {x['addr']:x} is not vsqrtss S,Z,Z of the force2 value on every path; refusing")
            sites.append({"at": f"{x['addr']:x}", "S": xmm(r[0])})
        if x["mnem"] == "call" or is_jump(x["mnem"]):
            sym = x["tsym"] or ""
            if LIBM_SQRT.match(sym):
                need(x["part"] == "main" and x["mnem"] == "call" and sym.split("@")[0] == "sqrtf"
                     and before[at[x["addr"]]].get("v0") == F2,
                     f"C22b: the call to {sym} at {x['addr']:x} is not sqrtf of the force2 value; refusing")
                libm.append(f"{x['addr']:x}")
            if "printf" in sym:
                need(x["part"] == "main" and x["mnem"] == "call", f"C22b: printf outside the main part at {x['addr']:x}; refusing")
                st = before[at[x["addr"]]]
                need(st.get("v3") == DSQ, f"C22b: xmm3 at the printf call {x['addr']:x} is not float64(sqrtf(force2)) on every "
                                          f"path (found {st.get('v3')}); refusing")
                va = st.get("rdx")
                need(isinstance(va, tuple), f"C22b: no known format address in rdx at the printf call {x['addr']:x}; refusing")
                fmt = cs(lib, va[1])
                need(fmt == s.PLF_FORMAT, f"C22b: the printf format at {va[1]:x} is {fmt!r}, not {s.PLF_FORMAT!r}; refusing")
                prints.append({"at": f"{x['addr']:x}", "format_at": f"{va[1]:x}"})
    need(bool(sites), f"C22b: no square root in print_large_forces of {lib.name}; refusing")
    need(bool(prints), f"C22b: no printf call in print_large_forces of {lib.name}; refusing")
    shape = {"loads": "vmovss Y,[B+0x4]; vmovss X,[B]; vmovss Z,[B+0x8]",
             "chain": "vmulss T,Y,Y; vfmadd132ss X,T,X; vfmadd132ss Z,X,Z",
             "value": "xmm3 = float64(sqrtf(Z)) at every printf call, on every path", "format": s.PLF_FORMAT.decode()}
    return {"pass": True, "rule": RULE, "library": lib.name, "sha256": s.sha256(lib), "symbol": s.PLF_SYMBOL,
            "instructions": {"main": len(main), "cold": len(cold)},
            "chain": {"base": c["B"], "regs": {q: xmm(c[q]) for q in ("Y", "X", "Z", "T")},
                      "at": [f"{main[k]['addr']:x}" for k in c["k"]]},
            "frame": {"base": base, "lowest_address_taken": None if not taken else floor},
            "sqrt_sites": sites, "sqrtf_calls": libm, "printf_calls": prints,
            "shape": shape, "fingerprint_sha256": hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorer", required=True, help="the sealed opus_v73_scorer.py (v1.5)")
    ap.add_argument("libs", nargs="+")
    a = ap.parse_args(argv)
    spec = importlib.util.spec_from_file_location("opus_v73_scorer_v15", a.scorer)
    s = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = s
    spec.loader.exec_module(s)
    bad = 0
    for lib in a.libs:
        try:
            print(json.dumps(fingerprint(s, Path(lib).resolve()), indent=1))
        except s.ScoreError as ex:
            bad += 1
            print(json.dumps({"pass": False, "library": Path(lib).name, "refused": str(ex)}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
