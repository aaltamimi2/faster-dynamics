"""Planted faults in the real GCC 11.4 print_large_forces code: every edit must be refused, the harmless neighbour must pass.
Used by selftest_v16.py (part flow); alone: python3 -I -B plf_planted_faults.py <folder with scorer_v15 and scorer_v16>"""
import importlib.util
import json
import re
import sys
from pathlib import Path

FMT = {"gcc114_observer": 0x1aae508, "gcc114_v714": 0x1aae430}      # address of PLF_FORMAT in each library


def repl(t, a, new):
    r = re.compile(rf"(?m)^(\s*{a:x}:\s+).*$")
    assert len(r.findall(t)) == 1, hex(a)
    return r.sub(lambda m: m.group(1) + new, t)


def ins(t, a, *new):
    r = re.compile(rf"(?m)^(\s*{a:x}:\s+.*)$")
    assert len(r.findall(t)) == 1, hex(a)
    return r.sub(lambda m: m.group(1) + "".join("\n %x:\t%s" % (a + 1 + i, x) for i, x in enumerate(new)), t)


def run_all(s, f, listings):
    """s: scorer v1.5 module, f: plf_flow module. Returns (name, wanted, got, detail) per case."""
    L = json.loads(Path(listings).read_text())
    O, M = L["gcc114_observer"]["main"], L["gcc114_v714"]["main"]

    def run(n, main, c=None):
        cstr = c or (lambda _l, va: s.PLF_FORMAT if va == FMT[n] else b"other")
        try:
            r = f.fingerprint(s, Path(__file__), lambda _l, sym: main if sym == s.PLF_SYMBOL else L[n]["cold"], cstr)
            return "PASS", r["fingerprint_sha256"][:16]
        except s.ScoreError as e:
            return "REFUSED", re.sub(r"C22b: ", "", str(e))[:160]
    T=[("reload_from_the_force2_slot",O,"gcc114_observer",repl(O,0x13180bd,"vmovss xmm1,DWORD PTR [rsp+0x1c]")),
     ("store_overlapping_the_spill",O,"gcc114_observer",ins(O,0x13180a1,"vmovsd QWORD PTR [rsp+0x1c],xmm15")),
     ("wide_store_over_the_spill",O,"gcc114_observer",ins(O,0x13180a1,"vmovups YMMWORD PTR [rsp+0x10],ymm15")),
     ("unaligned_store_over_the_spill",O,"gcc114_observer",ins(O,0x13180a1,"vmovups XMMWORD PTR [rsp+0x14],xmm15")),
     ("indexed_store_on_the_frame",O,"gcc114_observer",ins(O,0x13180a1,"mov    DWORD PTR [rsp+rax*4+0x10],ecx")),
     ("convert_another_register",O,"gcc114_observer",repl(O,0x13180db,"vcvtss2sd xmm3,xmm1,xmm2")),
     ("convert_the_force2_value",O,"gcc114_observer",repl(O,0x13180bd,"vmovaps xmm1,xmm14")),
     ("sqrtf_path_returns_its_argument",O,"gcc114_observer",repl(O,0x13182bd,"vmovaps xmm13,xmm14")),
     ("sqrtf_path_result_not_copied",O,"gcc114_observer",repl(O,0x13182bd,"nop")),
     ("sqrtf_of_another_register",O,"gcc114_observer",repl(O,0x13182a6,"vmovaps xmm0,xmm8")),
     ("sqrtf_replaced_by_double_sqrt",O,"gcc114_observer",repl(O,0x13182af,"call   2f3af0 <sqrt@plt>")),
     ("sqrtf_replaced_by_another_call",O,"gcc114_observer",repl(O,0x13182af,"call   2f3af0 <cbrtf@plt>")),
     ("format_pointer_from_another_register",O,"gcc114_observer",repl(O,0x13180c5,"mov    rdx,rbx")),
     ("format_pointer_moves_in_the_loop",O,"gcc114_observer",ins(O,0x1318115,"add    rbp,0x1")),
     ("format_pointer_lost_on_the_sqrtf_path",O,"gcc114_observer",ins(O,0x13182b4,"mov    rbp,rax")),
     ("format_pointer_from_a_call_clobbered_register",O,"gcc114_observer",repl(O,0x13180c5,"mov    rdx,r9")),
     ("format_string_differs",O,"gcc114_observer",O),
     ("spill_slot_address_escapes",O,"gcc114_observer",repl(O,0x1317f8a,"lea    r13,[rsp+0x10]")),
     ("stack_pointer_copied",O,"gcc114_observer",ins(O,0x1317f88,"mov    r13,rsp")),
     ("stack_pointer_moves_between_spill_and_reload",O,"gcc114_observer",ins(O,0x13180b3,"push   rax")),
     ("reload_as_a_double",O,"gcc114_observer",repl(O,0x13180bd,"vmovsd xmm1,QWORD PTR [rsp+0x20]")),
     ("jump_past_the_square_root",O,"gcc114_observer",re.sub(r"(1318016:\s+jle\s+)1318133",r"\g<1>13180c8",O)),
     ("sqrt_of_two_registers",O,"gcc114_observer",repl(O,0x1318080,"vsqrtss xmm13,xmm14,xmm8")),
     ("sqrt_missing_from_the_spill",O,"gcc114_observer",repl(O,0x131809b,"vmovss DWORD PTR [rsp+0x20],xmm10")),
     ("force2_overwritten_before_the_sqrt",O,"gcc114_observer",ins(O,0x1318070,"vmovss xmm14,DWORD PTR [r15]")),
     ("extra_printf",O,"gcc114_observer",ins(O,0x131814a,"call   2dc730 <__fprintf_chk@plt>")),
     ("printf_tail_jump",O,"gcc114_observer",repl(O,0x131815b,"jmp    2dc730 <__fprintf_chk@plt>")),
     ("v714_reload_from_the_force2_slot",M,"gcc114_v714",repl(M,0x1317f61,"vmovss xmm11,DWORD PTR [rsp+0x24]")),
     ("v714_spill_slot_address_escapes",M,"gcc114_v714",repl(M,0x131802f,"lea    rsi,[rsp+0x28]")),
     ("v714_unfused_chain",M,"gcc114_v714",repl(M,0x1317ef5,"vmulss xmm0,xmm0,xmm0"))]
    out = [(f"{n}_unchanged", "PASS", *run(n, L[n]["main"])) for n in sorted(FMT)]
    out.append(("store_that_ends_at_the_spill_slot", "PASS", *run("gcc114_observer", ins(O, 0x13180a1, "vmovaps XMMWORD PTR [rsp+0x10],xmm15"))))
    for nm, base, n, t in T:
        if nm == "format_string_differs":
            r = run(n, t, c=lambda _l, va: b"step %ld atom %6d  x %8.3f %8.3f %8.3f  force %12.6e\n")
        else:
            assert t != base, nm
            r = run(n, t)
        out.append((nm, "REFUSED", *r))
    return out


if __name__ == "__main__":
    V = Path(sys.argv[1])

    def load(p, n):
        sp = importlib.util.spec_from_file_location(n, p)
        m = importlib.util.module_from_spec(sp)
        sys.modules[n] = m
        sp.loader.exec_module(m)
        return m
    R = run_all(load(V / "scorer_v15/opus_v73_scorer.py", "s15"), load(V / "scorer_v16/plf_flow.py", "flow"), V / "scorer_v16/fixtures/plf_gcc114_listings.json")
    for nm, want, got, det in R:
        print("ok " if want == got else "BAD", nm.ljust(48), got, det)
    print("wrong results:", sum(1 for r in R if r[1] != r[2]), "of", len(R))
    sys.exit(any(r[1] != r[2] for r in R))
