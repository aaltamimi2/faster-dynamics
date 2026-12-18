#!/usr/bin/env python3
"""[OPUS] Independent scorer for the pre-registered Option A checks OA-2 and OA-3 (notes/opus_p2_rf_validation_spec.md
§1.2a, ruling S2B1-RULE-02). It reads only raw run files (md.cpt, _energy_all.xvg, command.json). Every convention
below was fixed before any OA-2/OA-3 number was read. Astra's summary is used only for an optional cross-check, and
that cross-check never changes a verdict.

Criteria, copied from §1.2a (no new number):
  OA-2 (N in {1, 2, 5, 10, 25}; confirmatory): Vir-* 6-component RMS and x_rms, each vs double:
        V71 <= 3.0 * max(stock_SIMD, stock_noSIMD, stock_static)
  OA-3 (N = 100; descriptive): report x_rms vs double for V71, stock_SIMD, stock_noSIMD, stock_static and
        stock_tuned, and the ratio V71 / max(stock_SIMD, stock_noSIMD, stock_static). Compare it with 3.0 (no verdict).

Conventions:
  * x_rms(arm) = sqrt(mean_i |x_i(arm) - x_i(double)|^2) over all atoms of the final checkpoint, with x as stored (FP32
    or FP64). Minimum image is applied per dimension with the double run's checkpoint box, which must be rectangular.
  * RMS6(arm) = sqrt(mean over (XX, YY, ZZ, XY, XZ, YZ) of (Vir(arm) - Vir(double))^2), from the _energy_all.xvg row
    at t = N * dt. That row is the last one, and its time is asserted.
  * Repeats: V71 (native) and stock_static have r = 1 and 2; stock_SIMD and stock_noSIMD have one.
    Primary pairing: V71 repeat r is compared with max(SIMD, noSIMD, static repeat r).
    OA-2 PASS requires both metrics, both repeats, both systems (pinned, tail) and all five N: 40 inequalities.
    Sensitivity, reported but not a verdict: static taken as the min and as the max over its two repeats.
  * Arms, under <root>/results/astra_s2/v71-03/:
      double  test-c-double/<sys>/double_N            noSIMD  test-c-double/<sys>/nosimd_N
      SIMD    test-c-static/cpu/<sys>/stock_N_1        for N <= 25, and test-c-double/<sys>/simd_100 for N = 100
      static  test-c-static/static/<sys>/stock_N_r     V71     test-c/<sys>/native_N_r
      tuned   test-c/<sys>/stock_N_r
  * Integrity: each checkpoint's header step must equal N, and its natoms must equal double's. A precision mismatch is
    allowed, since double runs write FP64.
Usage (stdlib + numpy; writes only --out and refuses to overwrite it):
  python3 -I src/opus_p2_oa23_score.py score --root <dir that contains results/astra_s2/v71-03> --out <score.json>
         [--astra <test-c-double summary.json>]
  python3 -I src/opus_p2_oa23_score.py selftest
Exit code: 0 OA-2 PASS, 1 OA-2 FAIL, 2 error.
"""
import argparse
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np

CPT_MAGIC = 171817
DT_PS = 0.02
OA2_STEPS = (1, 2, 5, 10, 25)
OA3_STEP = 100
FACTOR = 3.0
SYSTEMS = ("pinned", "tail")
VIR6 = ("Vir-XX", "Vir-YY", "Vir-ZZ", "Vir-XY", "Vir-XZ", "Vir-YZ")
BASE = Path("results/astra_s2/v71-03")


class ScoreError(Exception):
    pass


def require(cond, msg):
    if not cond:
        raise ScoreError(msg)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------
# Readers
def _xdr_string(b: bytes, o: int):
    n, = struct.unpack_from(">i", b, o)
    require(0 <= n < 4096, f"bad XDR string length {n} at {o}")
    o += 4
    return b[o:o + n], o + (n + 3) // 4 * 4


def read_cpt(path: Path) -> dict:
    """GROMACS checkpoint (XDR): header fields we need, then the first 9-vector (box) and the first 3*natoms vector
    (x). Vectors are written as [int count][int type: 1 float, 2 double][count values, big endian]."""
    b = path.read_bytes()
    require(len(b) >= 64, f"{path}: too short")
    magic, = struct.unpack_from(">i", b, 0)
    require(magic == CPT_MAGIC, f"{path}: not a GROMACS checkpoint")
    o = 4
    for _ in range(6):  # version, build time, build user, build host, program, generation time
        _, o = _xdr_string(b, o)
    version, double_prec = struct.unpack_from(">ii", b, o)
    o += 8
    require(version >= 18, f"{path}: checkpoint version {version} predates the host field")
    _, o = _xdr_string(b, o)  # generating host
    natoms, ngtc, _nhchain, _nnhpres, _nlambda, _integrator, _part = struct.unpack_from(">7i", b, o)
    o += 28
    step, = struct.unpack_from(">q", b, o)
    t, = struct.unpack_from(">d", b, o + 8)
    o += 16
    require(0 < natoms < 10_000_000, f"{path}: bad natoms {natoms}")
    box = x = None
    p = o
    while p + 8 <= len(b):
        nf, dtc = struct.unpack_from(">ii", b, p)
        size = {1: 4, 2: 8}.get(dtc)
        if size and box is None and nf == 9 and p + 8 + 9 * size <= len(b):
            box = np.frombuffer(b, dtype=">f8" if dtc == 2 else ">f4", count=9, offset=p + 8).astype(float)
            p += 8 + 9 * size
            continue
        if size and box is not None and nf == 3 * natoms and p + 8 + nf * size <= len(b):
            x = np.frombuffer(b, dtype=">f8" if dtc == 2 else ">f4", count=nf, offset=p + 8).astype(float)
            x_dtype = "f8" if dtc == 2 else "f4"
            break
        p += 4
    require(box is not None and x is not None, f"{path}: box or x not found")
    box = box.reshape(3, 3)
    require(np.all(np.diag(box) > 0.5) and np.all(np.diag(box) < 1000), f"{path}: implausible box {box}")
    return dict(natoms=natoms, step=step, t=t, double=bool(double_prec), box=box, x=x.reshape(natoms, 3),
                x_dtype=x_dtype, ngtc=ngtc, version=version)


def read_xvg_last(path: Path) -> dict:
    legends, last = {}, None
    with open(path) as f:
        for line in f:
            if line.startswith("@"):
                m = re.match(r'@ s(\d+) legend "(.*)"', line)
                if m:
                    legends[int(m.group(1))] = m.group(2)
                continue
            if line.startswith("#") or not line.strip():
                continue
            last = line
    require(last is not None and legends, f"{path}: no data")
    vals = [float(v) for v in last.split()]
    require(len(vals) == len(legends) + 1, f"{path}: column count mismatch")
    out = {"time": vals[0]}
    for k, name in legends.items():
        out[name] = vals[k + 1]
    return out


# ------------------------------------------------------------------------------------------------------------------
# Metrics
def x_rms(arm: dict, dbl: dict) -> tuple:
    require(arm["natoms"] == dbl["natoms"], "natoms mismatch")
    box = dbl["box"]
    require(np.allclose(box - np.diag(np.diag(box)), 0.0), "triclinic box: minimum image not implemented")
    length = np.diag(box)
    d = arm["x"] - dbl["x"]
    d -= length * np.round(d / length)
    r2 = np.einsum("ij,ij->i", d, d)
    return float(math.sqrt(r2.mean())), float(math.sqrt(r2.max()))


def rms6(arm: dict, dbl: dict) -> float:
    return float(math.sqrt(sum((arm[k] - dbl[k]) ** 2 for k in VIR6) / 6.0))


# ------------------------------------------------------------------------------------------------------------------
def arm_dirs(sysname: str, n: int) -> dict:
    """{arm label: [run dirs]} relative to the root."""
    simd = (BASE / f"test-c-double/{sysname}/simd_{n}" if n == OA3_STEP
            else BASE / f"test-c-static/cpu/{sysname}/stock_{n}_1")
    return {
        "double": [BASE / f"test-c-double/{sysname}/double_{n}"],
        "nosimd": [BASE / f"test-c-double/{sysname}/nosimd_{n}"],
        "simd": [simd],
        "static": [BASE / f"test-c-static/static/{sysname}/stock_{n}_{r}" for r in (1, 2)],
        "native": [BASE / f"test-c/{sysname}/native_{n}_{r}" for r in (1, 2)],
        "tuned": [BASE / f"test-c/{sysname}/stock_{n}_{r}" for r in (1, 2)],
    }


def load_run(root: Path, d: Path, n: int, inputs: dict) -> dict:
    cpt, xvg = root / d / "md.cpt", root / d / "_energy_all.xvg"
    c = read_cpt(cpt)
    require(c["step"] == n, f"{d}: checkpoint step {c['step']} != {n}")
    e = read_xvg_last(xvg)
    require(abs(e["time"] - n * DT_PS) < 1e-6, f"{d}: last xvg time {e['time']} != {n * DT_PS}")
    for p in (cpt, xvg):
        inputs[str(p.relative_to(root))] = sha256(p)
    return dict(cpt=c, edr=e)


def score_step(root: Path, sysname: str, n: int, inputs: dict) -> dict:
    runs = {arm: [load_run(root, d, n, inputs) for d in dirs] for arm, dirs in arm_dirs(sysname, n).items()}
    dbl = runs["double"][0]
    require(dbl["cpt"]["x_dtype"] == "f8", f"{sysname} N={n}: double arm checkpoint is not FP64")
    metrics = {}
    for arm, lst in runs.items():
        if arm == "double":
            continue
        metrics[arm] = []
        for run in lst:
            xr, xmax = x_rms(run["cpt"], dbl["cpt"])
            metrics[arm].append(dict(x_rms=xr, x_max=xmax, virial_rms6=rms6(run["edr"], dbl["edr"]),
                                     precision=run["cpt"]["x_dtype"]))
    floors = {}
    for arm in ("native", "static", "tuned"):
        a, b = runs[arm]
        xr, xmax = x_rms(a["cpt"], b["cpt"])
        floors[arm] = dict(x_rms=xr, x_max=xmax, virial_rms6=rms6(a["edr"], b["edr"]))
    return dict(metrics=metrics, replicate_floor=floors, box_double=np.diag(dbl["cpt"]["box"]).tolist())


def judge(metrics: dict, rep: int, key: str, static_mode: str = "paired") -> dict:
    v71 = metrics["native"][rep][key]
    static = [m[key] for m in metrics["static"]]
    s = {"paired": static[rep], "min": min(static), "max": max(static)}[static_mode]
    ref = max(metrics["simd"][0][key], metrics["nosimd"][0][key], s)
    limit = FACTOR * ref
    return dict(v71=v71, reference=ref, limit=limit, ratio=(v71 / ref if ref > 0 else math.inf), ok=v71 <= limit)


def cmd_score(a) -> int:
    root, out = Path(a.root), Path(a.out)
    if out.exists():
        print(f"refusing to overwrite {out}", file=sys.stderr)
        return 2
    inputs, oa2, oa3, sens = {}, {}, {}, {}
    checks = []
    for sysname in SYSTEMS:
        oa2[sysname], sens[sysname] = {}, {}
        for n in OA2_STEPS:
            s = score_step(root, sysname, n, inputs)
            verdicts = {}
            for rep in (0, 1):
                v = {key: judge(s["metrics"], rep, key) for key in ("virial_rms6", "x_rms")}
                verdicts[f"r{rep + 1}"] = v
                for key, j in v.items():
                    checks.append(dict(system=sysname, N=n, repeat=rep + 1, metric=key, **j))
            sens[sysname][str(n)] = {
                mode: all(judge(s["metrics"], rep, key, mode)["ok"] for rep in (0, 1) for key in ("virial_rms6", "x_rms"))
                for mode in ("min", "max")}
            oa2[sysname][str(n)] = dict(verdicts=verdicts, **s)
        s = score_step(root, sysname, OA3_STEP, inputs)
        oa3[sysname] = dict(
            x_rms={arm: [m["x_rms"] for m in lst] for arm, lst in s["metrics"].items()},
            ratio_vs_3={f"r{rep + 1}": judge(s["metrics"], rep, "x_rms") for rep in (0, 1)},
            virial_rms6={arm: [m["virial_rms6"] for m in lst] for arm, lst in s["metrics"].items()},
            replicate_floor=s["replicate_floor"])
    ok = all(c["ok"] for c in checks)
    worst = max(checks, key=lambda c: c["ratio"])
    receipt = dict(
        tool="src/opus_p2_oa23_score.py", tool_sha256=sha256(Path(__file__)),
        spec="notes/opus_p2_rf_validation_spec.md §1.2a OA-2/OA-3", factor=FACTOR, dt_ps=DT_PS,
        oa2_pass=ok, oa2_checks=len(checks), oa2_failed=[c for c in checks if not c["ok"]],
        oa2_worst=worst, oa2_sensitivity_static=sens, oa2=oa2, oa3=oa3, inputs=dict(sorted(inputs.items())))
    if a.astra:
        receipt["astra_crosscheck"] = crosscheck(Path(a.astra), oa2, oa3)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=False) + "\n")
    print(f"OA-2 {'PASS' if ok else 'FAIL'} {sum(c['ok'] for c in checks)}/{len(checks)}; worst ratio "
          f"{worst['ratio']:.3f} ({worst['system']} N={worst['N']} r{worst['repeat']} {worst['metric']}); "
          f"inputs {len(inputs)}; wrote {out}")
    return 0 if ok else 1


def crosscheck(path: Path, oa2: dict, oa3: dict) -> dict:
    """Compare every per-arm OA-2/OA-3 metric with the same quantity in Astra's summary (descriptive only)."""
    d = json.loads(path.read_text())
    comp = d.get("comparisons", {})
    rows, missing = [], 0
    for sysname in SYSTEMS:
        for n in list(OA2_STEPS) + [OA3_STEP]:
            for rep in ("1", "2"):
                node = comp.get(sysname, {}).get(str(n), {}).get(rep)
                if not node:
                    missing += 1
                    continue
                vs = node.get("versus_double", {})
                mine = (oa2[sysname][str(n)]["metrics"] if n != OA3_STEP else None)
                for arm, val in vs.items():
                    for key in ("x_rms", "virial_rms_6", "virial_rms6"):
                        if isinstance(val, dict) and key in val:
                            ours_key = "virial_rms6" if key.startswith("virial") else "x_rms"
                            if mine is not None:
                                lst = mine.get(arm)
                            else:
                                lst = [{"x_rms": xv, "virial_rms6": vv} for xv, vv in
                                       zip(oa3[sysname]["x_rms"].get(arm, []), oa3[sysname]["virial_rms6"].get(arm, []))]
                            if not lst:
                                continue
                            idx = min(int(rep) - 1, len(lst) - 1)
                            if ours_key not in lst[idx]:
                                continue
                            a, b = float(val[key]), lst[idx][ours_key]
                            rows.append(dict(system=sysname, N=n, repeat=int(rep), arm=arm, metric=ours_key,
                                             astra=a, opus=b, rel=abs(a - b) / max(abs(a), abs(b), 1e-300)))
    worst = max(rows, key=lambda r: r["rel"]) if rows else None
    return dict(source=str(path), sha256=sha256(path), compared=len(rows), missing_nodes=missing,
                max_rel_diff=(worst["rel"] if worst else None), worst=worst)


# ------------------------------------------------------------------------------------------------------------------
def _synth_cpt(x: np.ndarray, box: np.ndarray, step: int, double: bool) -> bytes:
    def s(v: bytes) -> bytes:
        return struct.pack(">i", len(v)) + v + b"\0" * ((4 - len(v) % 4) % 4)
    natoms = len(x)
    fmt = ">f8" if double else ">f4"
    head = struct.pack(">i", CPT_MAGIC) + b"".join(s(v) for v in (b"2028.0-test", b"", b"", b"", b"gmx", b"now"))
    head += struct.pack(">ii", 23, int(double)) + s(b"host") + struct.pack(">7i", natoms, 2, 0, 0, 0, 0, 1)
    head += struct.pack(">q", step) + struct.pack(">d", step * DT_PS) + struct.pack(">6i", 1, 1, 1, 1, 0, 0)
    vec = lambda a: struct.pack(">ii", a.size, 2 if double else 1) + a.astype(fmt).tobytes()
    therm = struct.pack(">ii", 2, 2) + np.zeros(2).astype(">f8").tobytes()
    return head + vec(box.ravel()) + vec(box.ravel()) + therm + vec(x.ravel()) + vec(np.zeros_like(x).ravel())


def selftest() -> int:
    import tempfile
    rng = np.random.default_rng(3)
    failures = 0

    def check(name, cond):
        nonlocal failures
        print(("ok   " if cond else "FAIL ") + name)
        failures += not cond

    box = np.diag([6.9, 6.9, 11.3])
    x = rng.random((50, 3)) * np.diag(box)
    with tempfile.TemporaryDirectory() as td:
        pd, pf = Path(td, "d.cpt"), Path(td, "f.cpt")
        pd.write_bytes(_synth_cpt(x, box, 5, True))
        xf = x.copy()
        xf[0, 0] = x[0, 0] + 1e-6 - 6.9 if x[0, 0] > 1 else x[0, 0] + 1e-6 + 6.9   # wrapped image, 1e-6 apart
        pf.write_bytes(_synth_cpt(xf.astype(np.float32).astype(float), box, 5, False))
        d, f = read_cpt(pd), read_cpt(pf)
        check("cpt header step/natoms/precision", d["step"] == 5 and d["natoms"] == 50 and d["x_dtype"] == "f8"
              and f["x_dtype"] == "f4")
        check("cpt x exact (FP64)", np.array_equal(d["x"], x))
        check("cpt box", np.allclose(d["box"], box))
        xr, xmax = x_rms(f, d)
        check("minimum image removes the wrap", xmax < 1e-5)
        xg = x.copy()
        xg[:, 1] += 0.001
        pg = Path(td, "g.cpt")
        pg.write_bytes(_synth_cpt(xg, box, 5, True))
        check("x_rms of a uniform 0.001 shift", abs(x_rms(read_cpt(pg), d)[0] - 0.001) < 1e-9)
        xvg = Path(td, "e.xvg")
        xvg.write_text("@ s0 legend \"Vir-XX\"\n@ s1 legend \"Vir-YY\"\n@ s2 legend \"Vir-ZZ\"\n@ s3 legend \"Vir-XY\"\n"
                       "@ s4 legend \"Vir-XZ\"\n@ s5 legend \"Vir-YZ\"\n0.0 1 1 1 1 1 1\n0.1 2 3 4 5 6 7\n")
        e = read_xvg_last(xvg)
        check("xvg last row", e["time"] == 0.1 and e["Vir-ZZ"] == 4)
        check("rms6", abs(rms6(e, {k: 0.0 for k in VIR6}) - math.sqrt((4 + 9 + 16 + 25 + 36 + 49) / 6)) < 1e-12)
    m = {"native": [{"k": 3.0}, {"k": 2.9}], "static": [{"k": 1.0}, {"k": 0.5}], "simd": [{"k": 0.2}],
         "nosimd": [{"k": 0.1}]}
    check("judge paired r1 at the limit passes", judge(m, 0, "k")["ok"])
    check("judge paired r2 fails (2.9 > 3*0.5)", not judge(m, 1, "k")["ok"])
    check("judge static=max r2 passes", judge(m, 1, "k", "max")["ok"])
    check("judge static=min r1 fails", not judge(m, 0, "k", "min")["ok"])
    print(f"selftest {'PASS' if not failures else 'FAIL'} ({failures} failures)")
    return 0 if not failures else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--astra")
    sub.add_parser("selftest")
    a = ap.parse_args()
    try:
        return cmd_score(a) if a.cmd == "score" else selftest()
    except ScoreError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
