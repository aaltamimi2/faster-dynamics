#!/usr/bin/env python3
"""aa_v7_census/1 (LYRA, AA-M5 pre-registration 0930 §(a), approved by NEON): V7 host census for the AA timing
comparator. V5 (aa_m4_score A3.2) proves the stock argv/env/TPR equal AA-M0's `nt` legs, but names no host; the M0
ranking it inherits (-ntomp 16, GRAPH=1, -notunepme) was measured on one host. V7 PASS iff every candidate stock
leg's md.log census equals the census of the AA-M0 `nt` legs (which must agree among themselves) on every field
below; a missing or self-conflicting field fails closed. V7 FAIL means V5 is not native on this host: the M5 rules
R1-R3 apply (in-boot -ntomp re-probe under M0's protocol, nt at the probed ntomp, GRAPH-unset sentinel).

Fields (whitelisted md.log lines only; hostname, UUID, PCI and IP text is never extracted; a value that looks like
one aborts the run):
  gmx_version, precision, simd, cuda_compiler (NVIDIA version only), cuda_driver, cuda_runtime,
  nodes / cores / processing_units / compatible_gpus ("Running on ..."), cpu_vendor, cpu_brand, cpu_fms,
  hw_topology, cpu_limit_os + recommended_max_threads ("CPU limit set by OS"), pin_disabled_note,
  gpus_detected, gpus (name, compute cap, ECC, stat per device), mpi_threads, omp_threads.
The cpu_limit_os / pin_disabled_note pair was added before any M5 stock result (only M0 and M4 of record seen):
on M0/M4 the container's OS CPU limit (53.76 < 56 logical CPUs) disabled -pin on, so a host where pinning takes
effect is a different stock configuration in practice.

Usage:
  aa_v7_census.py check --ref LOG... --cand LOG... --out OUT.json
  aa_v7_census.py selftest --ref LOG... --cand LOG... --out OUT.json   (retro PASS + negative controls)
Logs may be md.log or .gz. Run from the worktree root with python3 -B. Refuses to overwrite OUT.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

TOOL = "aa_v7_census/1"

_ONE = {
    "gmx_version":   r"^GROMACS version:\s+(\S+)",
    "precision":     r"^Precision:\s+(.+?)\s*$",
    "simd":          r"^SIMD instructions:\s+(\S+)",
    "cuda_compiler": r"^CUDA compiler:\s+.*\((NVIDIA [^)]+)\)",
    "cuda_driver":   r"^CUDA driver:\s+(\S+)",
    "cuda_runtime":  r"^CUDA runtime:\s+(\S+)",
    "cpu_vendor":    r"^\s+Vendor:\s+(.+?)\s*$",
    "cpu_brand":     r"^\s+Brand:\s+(.+?)\s*$",
    "cpu_fms":       r"^\s+Family:\s+(\d+\s+Model:\s+\d+\s+Stepping:\s+\d+)",
    "hw_topology":   r"^\s+Hardware topology:\s+(\S+)",
    "gpus_detected": r"^\s+Number of GPUs detected:\s+(\d+)",
    "mpi_threads":   r"^Using (\d+) MPI threads?\b",
    "omp_threads":   r"^Using (\d+) OpenMP threads?\b",
}
_RUN = r"^Running on (\d+) nodes? with total (\d+) cores?, (\d+) processing units?(?:, (\d+) compatible GPUs?)?"
_LIM = r"^\s*CPU limit set by OS:\s+([0-9.]+)\s+Recommended max number of threads:\s+(\d+)"
_PIN = r"NOTE: OS CPU limit is lower than logical cpu count, thread pinning disabled"
_GPU = r"^\s+#(\d+):\s+(.+?), compute cap\.:\s+([0-9.]+), ECC:\s+(\S+), stat:\s+(\S+)"
REQUIRED = ("gmx_version", "cuda_driver", "cuda_runtime", "cpu_brand", "running_on", "gpus", "omp_threads")
FIELDS = tuple(_ONE) + ("running_on", "cpu_limit", "pin_disabled_note", "gpus")
_PRIV = re.compile(r"(?i)GPU-[0-9a-f]{8}-|\b[0-9a-f]{4,8}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9]\b|\b(?:\d{1,3}\.){3}\d{1,3}\b|host")


def read_text(p):
    p = Path(p)
    if p.name.endswith(".gz"):
        with gzip.open(p, "rt", errors="replace") as f:
            return f.read()
    return p.read_text(errors="replace")


def _uniq(vals):
    """(value, problem): one distinct value, or None if absent; several distinct values are a conflict."""
    s = []
    for v in vals:
        if v not in s:
            s.append(v)
    if not s:
        return None, "missing"
    if len(s) > 1:
        return None, "conflict"
    return s[0], None


def census_from_text(t):
    out, problems = {}, {}
    for k, rx in _ONE.items():
        vals = [re.sub(r"\s+", " ", m.group(1).strip()) for m in re.finditer(rx, t, re.M)]
        out[k], pr = _uniq(vals)
        if pr:
            problems[k] = pr
    runs = [tuple(int(x) if x is not None else None for x in m.groups()) for m in re.finditer(_RUN, t, re.M)]
    v, pr = _uniq(runs)
    out["running_on"] = None if v is None else dict(nodes=v[0], cores=v[1], processing_units=v[2], compatible_gpus=v[3])
    if pr:
        problems["running_on"] = pr
    lims = [(m.group(1), int(m.group(2))) for m in re.finditer(_LIM, t, re.M)]
    v, pr = _uniq(lims)
    out["cpu_limit"] = None if v is None else dict(cpu_limit_os=v[0], recommended_max_threads=v[1])
    if pr == "conflict":
        problems["cpu_limit"] = pr  # absence is a legitimate census value (no OS limit printed)
    out["pin_disabled_note"] = bool(re.search(_PIN, t))
    blocks = {}
    for m in re.finditer(_GPU, t, re.M):
        g = (int(m.group(1)), re.sub(r"\s+", " ", m.group(2)), m.group(3), m.group(4), m.group(5))
        blocks.setdefault(g[0], []).append(g)
    gl = []
    for idx in sorted(blocks):
        v, pr = _uniq(blocks[idx])
        if pr:
            problems[f"gpus[{idx}]"] = pr
        else:
            gl.append(dict(index=v[0], name=v[1], compute_cap=v[2], ecc=v[3], stat=v[4]))
    out["gpus"] = gl or None
    if not gl and "gpus" not in problems:
        problems["gpus"] = "missing"
    for k in REQUIRED:
        if out.get(k) is None and k not in problems:
            problems[k] = "missing"
    for k, v in out.items():
        if v is not None and _PRIV.search(json.dumps(v)):
            raise SystemExit(f"privacy guard: field {k} looks like an identifier; refusing")
    return out, problems


def check(ref_texts, cand_texts):
    """ref_texts / cand_texts: lists of (label, text). Returns the V7 verdict dict."""
    refs = []
    for lab, t in ref_texts:
        c, pr = census_from_text(t)
        refs.append(dict(label=lab, census=c, problems=pr))
    ref_ok = bool(refs) and all(not r["problems"] for r in refs)
    ref_census = refs[0]["census"] if refs else None
    ref_diffs = []
    for r in refs[1:]:
        d = [k for k in FIELDS if r["census"].get(k) != ref_census.get(k)]
        if d:
            ref_diffs.append(dict(label=r["label"], fields=d))
    ref_ok = ref_ok and not ref_diffs
    cands = []
    for lab, t in cand_texts:
        c, pr = census_from_text(t)
        d = [k for k in FIELDS if ref_census is None or c.get(k) != ref_census.get(k)]
        cands.append(dict(label=lab, problems=pr, differs=d,
                          diff_values={k: dict(ref=None if ref_census is None else ref_census.get(k), cand=c.get(k)) for k in d},
                          ok=(not pr and not d)))
    v7 = ref_ok and bool(cands) and all(c["ok"] for c in cands)
    return dict(reference=dict(n=len(refs), census=ref_census, self_consistent=ref_ok, problems={r["label"]: r["problems"] for r in refs if r["problems"]},
                               differs=ref_diffs),
                candidates=cands, n_candidates=len(cands),
                V7="PASS" if v7 else "FAIL",
                ruling=("V5 native on this machine (M0 census)" if v7 else
                        "V5 not native: R1 in-boot -ntomp re-probe under M0's protocol, R2 nt at the probed -ntomp, R3 GRAPH-unset sentinel (LYRA 0930)"))


def _label(p):
    p = Path(p)
    return p.parent.name + "/" + p.name


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _controls(ref_texts, cand_text):
    """Negative controls: each mutation of one real candidate log must turn V7 to FAIL; the hostname-only change and
    a no-op must keep PASS (V7 ignores the machine name by design)."""
    lab0, t0 = cand_text
    def sub(rx, rep, count=1):
        def f(t):
            t2, n = re.subn(rx, rep, t, count=count, flags=re.M)
            if n == 0:
                raise SystemExit(f"control pattern not found: {rx}")
            return t2
        return f
    muts = [
        ("N01_gpu_model", sub(r"(#0:\s+)(.+?)(, compute cap)", r"\1NVIDIA GeForce RTX 4090\3"), "FAIL"),
        ("N02_compute_cap", sub(r"(compute cap\.:\s+)8\.9", r"\g<1>8.6"), "FAIL"),
        ("N03_cpu_brand", sub(r"(^\s+Brand:\s+).+$", r"\1AMD EPYC 7B13 64-Core Processor"), "FAIL"),
        ("N04_processing_units", sub(r"(total \d+ cores?, )\d+( processing units?)", r"\g<1>12\2"), "FAIL"),
        ("N05_cpu_limit_absent", sub(r"^\s*CPU limit set by OS:.*\n", ""), "FAIL"),
        ("N06_pinning_effective", sub(r"^.*thread pinning disabled.*\n", ""), "FAIL"),
        ("N07_omp_threads", sub(r"^Using 16 OpenMP threads", "Using 12 OpenMP threads"), "FAIL"),
        ("N08_cuda_driver", sub(r"^(CUDA driver:\s+)\S+", r"\g<1>12.8"), "FAIL"),
        ("N09_cuda_runtime", sub(r"^(CUDA runtime:\s+)\S+", r"\g<1>12.40"), "FAIL"),
        ("N10_gmx_version", sub(r"^(GROMACS version:\s+)\S+", r"\g<1>2026.3"), "FAIL"),
        ("N11_second_gpu", sub(r"^(\s+#0:.*)$", r"\1\n    #1: NVIDIA GeForce RTX 4070 Ti SUPER, compute cap.: 8.9, ECC:  no, stat: compatible"), "FAIL"),
        ("N12_empty_log", lambda t: "", "FAIL"),
        ("N13_truncated_header", lambda t: t[: t.find("CUDA driver:")] if "CUDA driver:" in t else "", "FAIL"),
        ("N14_conflicting_append_header", lambda t: t + "\nCUDA runtime:        12.40\n", "FAIL"),
        ("N15_cpu_limit_value", sub(r"(CPU limit set by OS:\s+)[0-9.]+", r"\g<1>11.76"), "FAIL"),
        ("P01_machine_name_only", sub(r"^(Hardware detected on host )\S+", r"\1renamed-container"), "PASS"),
        ("P02_noop", lambda t: t, "PASS"),
    ]
    out = []
    for name, f, want in muts:
        got = check(ref_texts, [(f"{lab0}#{name}", f(t0))])["V7"]
        out.append(dict(control=name, expect=want, got=got, ok=(got == want)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "selftest"])
    ap.add_argument("--ref", nargs="+", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    ref = [(_label(p), read_text(p)) for p in a.ref]
    cand = [(_label(p), read_text(p)) for p in a.cand]
    res = dict(tool=TOOL, tool_sha256=_sha(__file__), mode=a.mode,
               inputs=dict(ref={_label(p): _sha(p) for p in a.ref}, cand={_label(p): _sha(p) for p in a.cand}))
    res.update(check(ref, cand))
    rc = 0 if res["V7"] == "PASS" else 1
    if a.mode == "selftest":
        ctl = _controls(ref, cand[0])
        res["controls"] = ctl
        res["controls_ok"] = sum(c["ok"] for c in ctl)
        res["selftest"] = "PASS" if (res["V7"] == "PASS" and all(c["ok"] for c in ctl)) else "FAIL"
        rc = 0 if res["selftest"] == "PASS" else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{TOOL}: V7 {res['V7']} ref {res['reference']['n']} (self-consistent {res['reference']['self_consistent']}) "
          f"cand {res['n_candidates']}" + (f" | controls {res['controls_ok']}/{len(res['controls'])} | selftest {res['selftest']}" if a.mode == "selftest" else "")
          + f" | {hashlib.sha256(out.read_bytes()).hexdigest()[:16]}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
