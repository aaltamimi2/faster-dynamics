#!/usr/bin/env python3
"""LYRA aa_cubic64_audit/1: independent exhaustive Track-A audit of NOVA's Cubic-64 Ewald direct-force table.

Pre-declared in LYRA 1009 section 4 (before any Cubic-64 result was seen):
  gate  : max |g_dev - g_exact| * r^3 <= 1e-6 over EVERY float32 r2 in [0, p.rc2) (spec section 2, special
          functions, force relative to bare Coulomb), for BOTH compiler forms of t (unfused / FMA-contracted);
          all in-domain values finite; engine beta and rc2 as the engine forms them.
  controls (must behave): P1 independent LYRA table passes; N1 (beta +3 ppm), N2 (cubic term dropped),
          N3 (one-segment c0 defect) each exceed 1e-6, N3 only in segment 17.
  descriptive: energy-force consistency dV_cons*r, boundary jumps, end-to-end force, method-only error,
          out-of-domain finiteness, table parity NOVA vs LYRA.

Usage: python3 -B cubic64_audit.py <src_dir> <out_dir>     (refuses to overwrite out_dir)
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

TOOL = "lyra aa_cubic64_audit/1"
PINS = {
    "aa_types.cuh": "d787b7d50066ae45cd6e07ba34ab26d62196ba62f38427f911d3a6613c28abcb",
    "aa_water_nb.cuh": "62e91d8f1bad82eaabcd7420bc1ff774a7732a7f2f02e7051ecda465df07687a",
    "aa_water_quad_nb.cuh": "09d2ec54471d526a496407f581e64762c704ba482a4baf5bb22fce9a31e8b77d",
    "aa_force_engine.cuh": "fa33ff1c140f4c56a830ec9ab8224487d07098eeb5b4e22ca09982b247a0536a",
}
# the exact device text this tool emulates (any change -> refuse)
DEVICE_LINES = [
    "const float pos = r2 * cubicScale;",
    "const float fl  = floorf(pos);",
    "const int   idx = min(__float2int_rz(fl), kEwaldCubicN - 1);",
    "const float t   = pos - __int2float_rn(idx);",
    "const float4 c  = s_c[idx];",
    "float g = fmaf(c.w, t, c.z);",
    "g = fmaf(g, t, c.y);",
    "g = fmaf(g, t, c.x);",
    "const float invR2 = invR * invR;",
    "return fmaf(invR, invR2, -g);",
]
CONTRACT = {
    "aa_force_engine.cuh": ["aaBuildEwaldCubic64Host(h_c64, double(p.ewaldBeta), double(p.rc));"],
    "aa_water_nb.cuh": ["const float cubicScale = float(kEwaldCubicN) / p.rc2;",
                        "const float fC = (CoreGuaranteed || r2 < p.rc2) ? (fcQ * fScalar) : 0.0f;",
                        "if (CoreGuaranteed || r2OO < p.rc2)"],
    "aa_water_quad_nb.cuh": ["const float cubicScale = float(kEwaldCubicN) / p.rc2;"],
}
GATE = 1.0e-6
NOVA_CLAIM_DG = 2.123e-7
NOVA_CLAIM_DV = 3.937e-9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fn_text(src, head):
    i = src.index(head)
    j = src.index("\n}\n", i)
    return src[i:j + 3]


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    if out.exists():
        sys.exit(f"refusing to overwrite {out.name}")
    here = Path(__file__).resolve().parent
    cpp = here / "c64_audit.cpp"

    pins = {f: (sha(src / f) == h) for f, h in PINS.items()}
    if not all(pins.values()):
        sys.exit(f"pin mismatch: {pins}")
    types_txt = (src / "aa_types.cuh").read_text()
    dev_fn = fn_text(types_txt, "AA_HD float aaEwaldDirectForceCubic64(")
    pre, rest = dev_fn.split("#ifdef __CUDA_ARCH__")
    dev_cuda = pre + rest.split("#else")[0] + rest.split("#endif")[1]
    missing = [ln for ln in DEVICE_LINES if ln not in dev_cuda]
    for f, lines in CONTRACT.items():
        txt = (src / f).read_text()
        missing += [f"{f}: {ln}" for ln in lines if ln not in txt]
    core_true = []
    for f in ("aa_water_nb.cuh", "aa_water_quad_nb.cuh", "aa_water_cluster_nb.cuh"):
        txt = (src / f).read_text()
        core_true += [f"{f}: {m.group(0)}" for m in re.finditer(r"aaEvalWaterWaterPairCore\s*<[^>]*\btrue\s*>", txt)
                      if m.group(0).count(",") == 3 and m.group(0).rstrip(">").rstrip().endswith("true")]
    if missing:
        sys.exit(f"emulation contract changed: {missing}")

    out.mkdir(parents=True)
    exe = out / "c64_audit"
    flags = ["-O2", "-std=c++17", "-fopenmp", "-ffp-contract=off", "-fno-fast-math", f"-I{src}"]
    gxx = subprocess.run(["g++", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    subprocess.run(["g++", *flags, str(cpp), "-o", str(exe), "-lquadmath"], check=True)
    env = dict(os.environ, OMP_NUM_THREADS="12")
    raw_p, tab_p = out / "raw.json", out / "table_nova.bin"
    subprocess.run([str(exe), str(raw_p), str(tab_p)], check=True, env=env)
    exe.unlink()
    raw = json.loads(raw_p.read_text())

    m = raw["main_nova_table"]
    worst = max(m["max_dg_r3_unfused"], m["max_dg_r3_fused"])
    gate = {
        "max_dg_r3_unfused": m["max_dg_r3_unfused"], "max_dg_r3_fused": m["max_dg_r3_fused"],
        "max_dg_r3_worst": worst, "limit": GATE,
        "in_domain_nonfinite": m["nonfinite"], "beta_ok": raw["engine_inputs"]["beta_ok"],
        "rc2_ok": raw["engine_inputs"]["rc2_ok"], "n_points": m["n_points"],
    }
    gate["pass"] = bool(worst <= GATE and m["nonfinite"] == 0 and gate["beta_ok"] and gate["rc2_ok"])

    def seg_only17(d):
        segs = d["seg_max_dg_r3_unfused"]
        return segs[17] > GATE and all(v <= GATE for k, v in enumerate(segs) if k != 17)

    ctl = {
        "P1_pass": raw["P1_lyra_independent_table"]["max_dg_r3_unfused"] <= GATE
                   and raw["P1_lyra_independent_table"]["max_dg_r3_fused"] <= GATE,
        "N1_fail": raw["N1_beta_plus_3ppm"]["max_dg_r3_unfused"] > GATE,
        "N2_fail": raw["N2_cubic_term_dropped"]["max_dg_r3_unfused"] > GATE,
        "N3_fail": raw["N3_segment17_c0_defect"]["max_dg_r3_unfused"] > GATE,
        "N3_only_segment17": seg_only17(raw["N3_segment17_c0_defect"]),
    }
    ctl["controls_ok"] = all(ctl.values())
    claims = {
        "nova_max_dg_r3_sampled_unfused": NOVA_CLAIM_DG,
        "lyra_exhaustive_unfused": m["max_dg_r3_unfused"],
        "nova_dV_cons_r_claim": NOVA_CLAIM_DV,
        "nova_dV_cons_source": "no Cubic-64 dV_cons computation in test_aa_ewald_lut1536.cpp dca69c73 (only Poly13)",
        "lyra_dV_cons_r_method": m["dV_cons_r_boundary_method"],
        "lyra_dV_cons_r_fp32_unfused": m["dV_cons_r_boundary_unfused"],
        "lyra_dV_cons_r_fp32_fused": m["dV_cons_r_boundary_fused"],
    }
    receipt = {
        "tool": TOOL, "tool_py_sha256": sha(__file__), "tool_cpp_sha256": sha(cpp), "compiler": gxx,
        "flags": flags[:-1] + ["-I<src>"], "omp_threads": 12,
        "input_pins_ok": pins, "input_pins": PINS,
        "device_fn_sha256": hashlib.sha256(dev_fn.encode()).hexdigest(),
        "core_guaranteed_true_instantiations": core_true,
        "table_nova_sha256": sha(tab_p), "raw_sha256": sha(raw_p),
        "gate": gate, "controls": ctl, "claims": claims,
        "verdict": "PASS" if (gate["pass"] and ctl["controls_ok"]) else
                   ("FAIL" if not gate["pass"] else "CONTROLS_INVALID"),
    }
    (out / "cubic64_audit.json").write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({"verdict": receipt["verdict"], "gate": gate, "controls": ctl}, indent=1))


if __name__ == "__main__":
    main()
