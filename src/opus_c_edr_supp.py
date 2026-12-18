#!/usr/bin/env python3
"""Supplementary NPT thermodynamics from `gmx dump -e` text (OPUS, System C+). Exploratory, NOT a gate.

Every energy frame of an edr dump carries, per term, the instantaneous value, the within-block sum of squared deviations
and the block sum over `sum steps` samples (nstenergy / nstcalcenergy). From these this tool forms, per run and term:
the run mean (sample-weighted), its blocked standard error (blocks = energy frames), and the all-sample SD. Derived:
isothermal compressibility kappa_T = Var(V) / (kB <T> <V>) and isobaric heat capacity C_p = Var(H) / (R <T>^2)
(GROMACS writes Enthalpy = Total Energy + ref_p V). Off-diagonal tensor duplicates (YX, ZX, ZY) are dropped.

Each candidate run is scored against the stock-run ensemble, for run means and for sample SDs:
  z_ens = (x_cand - mean_stock) / (sd_stock * sqrt(1 + 1/n_stock))      (between-run spread; the |z| > 2 watch rule)
  z_blk = (x_cand - mean_stock) / sqrt(se_cand^2 + sum(se_stock^2) / n_stock^2)   (means only; assumes block independence)

Usage:
  python3 src/opus_c_edr_supp.py --stock name=a/thermo/energy.dump,name=... --cand name=c/thermo/energy.dump,... \
      [--out supp.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

KB_J = 1.380649e-23
R_KJ = 0.00831446261815324
NUM = r"(-?\d+\.\d+e[+-]\d+)"
ROW = re.compile(rf"^\s*(\S.*?)\s+{NUM}(?:\s+{NUM}\s+{NUM})?\s*$")
DUPLICATE = {"Vir-YX", "Vir-ZX", "Vir-ZY", "Pres-YX", "Pres-ZX", "Pres-ZY"}


def parse_dump(path: Path) -> dict:
    """Return {term: [(n, block_sum, block_ssd), ...]} over frames with n > 0, plus frame metadata."""
    blocks: dict[str, list] = {}
    nsum, steps, in_frame = None, [], False
    for line in path.read_text().splitlines():
        if "time:" in line and "step:" in line:
            steps.append(int(line.split("step:")[1]))
            in_frame = False
            continue
        if "sum steps:" in line:
            nsum = int(line.split("sum steps:")[1])
            continue
        if line.strip().startswith("Component"):
            in_frame = True
            continue
        if not in_frame or not nsum:
            continue
        m = ROW.match(line)
        if m and m.group(3) is not None:
            name = m.group(1).strip()
            blocks.setdefault(name, []).append((nsum, float(m.group(4)), float(m.group(3))))
    return {"blocks": blocks, "frames": len(steps), "last_step": steps[-1] if steps else None}


def run_stats(blocks: list) -> dict:
    n = sum(b[0] for b in blocks)
    means = [b[1] / b[0] for b in blocks]
    mean = sum(b[1] for b in blocks) / n
    ss = sum(b[2] for b in blocks) + sum(b[0] * (mb - mean) ** 2 for b, mb in zip(blocks, means))
    se = st.stdev(means) / math.sqrt(len(means)) if len(means) > 1 else float("nan")
    return {"mean": mean, "se": se, "sd": math.sqrt(ss / (n - 1)), "var": ss / (n - 1), "samples": n, "blocks": len(blocks)}


def summarize(path: Path) -> dict:
    d = parse_dump(path)
    out = {k: run_stats(v) for k, v in d["blocks"].items() if k not in DUPLICATE}
    T, V = out["Temperature"]["mean"], out["Volume"]["mean"]
    out["kappa_T_per_bar"] = {"mean": out["Volume"]["var"] / (V * T) * 1e-54 / (KB_J * 1e-27) * 1e5}
    out["C_p_kJ_mol_K"] = {"mean": out["Enthalpy"]["var"] / (R_KJ * T * T)}
    meta = {"frames": d["frames"], "last_step": d["last_step"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {"terms": out, "meta": meta}


def score(stock: dict, cand: dict) -> dict:
    res = {}
    ns = len(stock)
    for q in next(iter(cand.values()))["terms"]:
        for stat in ("mean", "sd"):
            sv = [r["terms"][q].get(stat) for r in stock.values()]
            if any(v is None for v in sv):
                continue
            m, s = st.mean(sv), (st.stdev(sv) if ns > 1 else float("nan"))
            row = {"stock_mean": m, "stock_sd_between_runs": s, "stock_values": sv, "cand": {}}
            for c, r in cand.items():
                x = r["terms"][q].get(stat)
                z_ens = (x - m) / (s * math.sqrt(1 + 1 / ns)) if s and s > 0 else None
                z_blk = None
                if stat == "mean" and "se" in r["terms"][q]:
                    v = r["terms"][q]["se"] ** 2 + sum(rr["terms"][q]["se"] ** 2 for rr in stock.values()) / ns ** 2
                    z_blk = (x - m) / math.sqrt(v) if v > 0 else None
                row["cand"][c] = {"value": x, "rel_delta": (x - m) / abs(m) if m else None, "z_ens": z_ens, "z_blk": z_blk}
            res[f"{q}|{stat}"] = row
    return res


def parse_runs(spec: str) -> dict:
    runs = {}
    for item in spec.split(","):
        name, _, p = item.partition("=")
        runs[name] = Path(p)
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stock", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--show", type=float, default=2.0, help="print rows with |z_ens| above this (default 2)")
    a = ap.parse_args()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    stock = {k: summarize(p) for k, p in parse_runs(a.stock).items()}
    cand = {k: summarize(p) for k, p in parse_runs(a.cand).items()}
    for name, r in {**stock, **cand}.items():
        print(f"[supp] {name}: frames {r['meta']['frames']} last_step {r['meta']['last_step']} "
              f"blocks {r['terms']['Temperature']['blocks']} samples {r['terms']['Temperature']['samples']}")
    sc = score(stock, cand)
    nrows = sum(len(row["cand"]) for row in sc.values())
    flagged = [(k, c, v) for k, row in sc.items() for c, v in row["cand"].items()
               if v["z_ens"] is not None and abs(v["z_ens"]) > a.show]
    print(f"[supp] {len(sc)} quantities x {len(cand)} candidates = {nrows} scores; |z_ens| > {a.show}: {len(flagged)}")
    for k, c, v in sorted(flagged, key=lambda t: -abs(t[2]["z_ens"])):
        zb = f"{v['z_blk']:+.2f}" if v["z_blk"] is not None else "n/a"
        print(f"  {c:10s} {k:28s} value {v['value']:.6g} stock {sc[k]['stock_mean']:.6g} "
              f"rel {v['rel_delta']:+.3g} z_ens {v['z_ens']:+.2f} z_blk {zb}")
    if a.out is not None:
        tmp = a.out.with_suffix(a.out.suffix + ".part")
        tmp.write_text(json.dumps({"tool": "src/opus_c_edr_supp.py", "exploratory": True, "stock": stock,
                                   "cand": cand, "scores": sc}, indent=1))
        tmp.rename(a.out)
        print(f"[supp] wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
