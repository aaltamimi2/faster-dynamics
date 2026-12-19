#!/usr/bin/env python3
"""S3-4-OPUS-01 part A: Verlet-buffer pair-loss model for the V72E P4/P5 contact audit (System B, nstlist 20).

Offline and CPU only. Reads the System B frame and topology and the archived GMX5X_AUDIT rows (C04B-01 v72e.json).

The model is GROMACS's own buffer displacement model: each bead moves in a straight line with a Maxwell velocity
(variance kT/m per dimension) during the list lifetime, so a pair's relative displacement after t is Gaussian with
variance kT t^2 (1/m_i + 1/m_j) per dimension. The audit's in-range test is |r| < rc (1.1 nm), directed.

* Outer-buffer loss at outer age A (the only source of misses at inner age 0): the expected number of directed pairs
  with |r(0)| >= r_outer at the outer search and |r(A dt)| < rc. Computed exactly for every pair of the frame with
  the closed-form 3-D non-central chi CDF (no sampling).
* Inner-buffer loss: a pair in the outer list (|r(0)| < r_outer) that the last prune at outer age A - k dropped
  (|r((A - k) dt)| >= r_inner) and that is in range at A. Straight-line motion makes |r(t)| convex, so only pairs
  with |r(0)| >= r_inner can contribute. Estimated by sampling K relative velocities per pair (fixed seed).

Each audit row (inner age k) sums the steps 0..101 whose inner age is k, with outer searches at steps 0, 20, ...,
100 and prunes every P steps from each search. The P4, P5 and P10 runs share the start, so the model predicts all
three (P4/P5 rows from the C04B-01 v72e.json recovery, P10 rows from the V72E-01 summary.json trace).

Usage: opus_v72e_pair_loss.py GRO TOP AUDIT_JSON P10_SUMMARY_JSON OUT_JSON [--samples K] [--seed S]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

KB = 0.0083144626  # kJ mol^-1 K^-1; kJ/mol = amu nm^2 ps^-2
T = 300.0
DT = 0.02
RC = 1.1
R_OUTER = 1.342
R_INNER = {4: 1.147, 5: 1.165, 10: 1.250}
NSTLIST = 20
LAST_STEP = 101


def read_gro(path):
    lines = Path(path).read_text().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]])
    box = np.array([float(v) for v in lines[2 + n].split()[:3]])
    return xyz, box


def masses_from_top(top):
    """Masses per atom from [molecules], [moleculetype]/[atoms] (mass column, else the atomtype mass)."""
    top = Path(top)
    atomtype_mass, moltypes, molecules = {}, {}, []

    def parse(path):
        section, current = None, None
        for raw in path.read_text().splitlines():
            line = raw.split(";")[0].strip()
            if not line:
                continue
            inc = re.match(r'#include\s+"([^"]+)"', line)
            if inc:
                parse((path.parent / inc.group(1)).resolve())
                continue
            if line.startswith("#"):
                continue
            sec = re.match(r"\[\s*(\w+)\s*\]", line)
            if sec:
                section = sec.group(1)
                continue
            f = line.split()
            if section == "atomtypes" and len(f) >= 6:
                atomtype_mass[f[0]] = float(f[1])
            elif section == "moleculetype":
                current = f[0]
                moltypes[current] = []
            elif section == "atoms" and current is not None:
                moltypes[current].append(float(f[7]) if len(f) >= 8 else atomtype_mass[f[1]])
            elif section == "molecules":
                molecules.append((f[0], int(f[1])))

    parse(top)
    return np.concatenate([np.tile(np.array(moltypes[name]), count) for name, count in molecules])


def chi3_cdf(rc, r0, sigma):
    """P(|r0 e + N(0, sigma^2 I3)| < rc), closed form."""
    a, b = (rc - r0) / sigma, (rc + r0) / sigma
    g = sigma / (r0 * math.sqrt(2.0 * math.pi))
    return ndtr(a) + ndtr(b) - 1.0 + g * (np.exp(-0.5 * b * b) - np.exp(-0.5 * a * a))


def schedule(prune):
    """(outer age A, inner age k) for every audited step 0..LAST_STEP."""
    out = []
    for s in range(LAST_STEP + 1):
        a = s % NSTLIST
        out.append((a, a % prune))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gro")
    ap.add_argument("top")
    ap.add_argument("audit_json")
    ap.add_argument("p10_summary_json")
    ap.add_argument("out_json")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261219)
    a = ap.parse_args()

    xyz, box = read_gro(a.gro)
    m = masses_from_top(a.top)
    if len(m) != len(xyz):
        sys.exit("topology has %d atoms, frame %d" % (len(m), len(xyz)))
    n = len(xyz)
    kt = KB * T
    xyz = np.mod(xyz, box)
    tree = cKDTree(xyz, boxsize=box)
    rmax = 2.0
    pairs = tree.query_pairs(rmax, output_type="ndarray")
    d = xyz[pairs[:, 1]] - xyz[pairs[:, 0]]
    d -= box * np.rint(d / box)
    r0 = np.sqrt((d * d).sum(1))
    inv_mu = 1.0 / m[pairs[:, 0]] + 1.0 / m[pairs[:, 1]]
    density = n / box.prod()
    in_range0 = int((r0 < RC).sum()) * 2

    # outer-buffer loss per outer age (exact expectation, directed = 2 x unordered)
    sel = r0 >= R_OUTER
    r_o, mu_o = r0[sel], inv_mu[sel]
    e_outer = {0: 0.0}
    for age in range(1, NSTLIST):
        sigma = np.sqrt(kt * mu_o) * age * DT
        e_outer[age] = float(2.0 * chi3_cdf(RC, r_o, sigma).sum())

    # union of outer and inner loss by sampling straight-line relative motion
    rng = np.random.default_rng(a.seed)
    sel = r0 >= min(R_INNER.values())
    dv, rv, mv = d[sel], r0[sel], inv_mu[sel]
    keep_outer = rv < R_OUTER
    union = {p: np.zeros((NSTLIST, p)) for p in R_INNER}
    chunk = 400000
    for start in range(0, len(rv), chunk):
        d0 = dv[start:start + chunk]
        mu = mv[start:start + chunk]
        inside_outer = keep_outer[start:start + chunk]
        for _ in range(a.samples):
            v = rng.standard_normal(d0.shape) * np.sqrt(kt * mu)[:, None]
            dist = [np.sqrt(((d0 + v * (t * DT)) ** 2).sum(1)) for t in range(NSTLIST)]
            for p, rin in R_INNER.items():
                for age in range(NSTLIST):
                    k = age % p
                    hit = dist[age] < RC
                    if not hit.any():
                        continue
                    pruned_out = dist[age - k] >= rin
                    miss = hit & (~inside_outer | pruned_out)
                    union[p][age, k] += 2.0 * miss.sum() / a.samples

    audit = json.loads(Path(a.audit_json).read_text())["runs"]
    p10 = json.loads(Path(a.p10_summary_json).read_text())["runs"]["B20_v72e_p10_101"]["trace"]["audit"]
    audit["10"] = {"rows": [dict(missing=r["missing"], contacts=r["contacts"], steps=r["frames"]) for r in p10]}
    result = dict(
        model="ballistic Gaussian (GROMACS buffer model), kT/m per dimension, straight-line pair motion",
        T_K=T, dt_ps=DT, rc_nm=RC, r_outer_nm=R_OUTER, r_inner_nm={str(k): v for k, v in R_INNER.items()},
        atoms=n, box_nm=box.tolist(), density_nm3=density, frame_directed_in_range=in_range0,
        masses_amu=sorted({float(x) for x in m}), samples=a.samples, seed=a.seed,
        outer_loss_per_step_directed={str(k): v for k, v in e_outer.items()}, rows={})
    for p in R_INNER:
        rows = []
        sched = schedule(p)
        obs = audit[str(p)]["rows"]
        for k in range(p):
            ages = [A for A, kk in sched if kk == k]
            pred_outer = sum(e_outer[A] for A in ages)
            pred_union = sum(union[p][A, k] for A in ages)
            o = obs[k]
            if o.get("steps", len(ages)) != len(ages):
                sys.exit("P%d row %d: %d audited steps, schedule %d" % (p, k, o["steps"], len(ages)))
            rows.append(dict(inner_age=k, steps=len(ages), outer_ages=sorted(set(ages)),
                             observed_missing=o["missing"], observed_contacts=o["contacts"],
                             predicted_outer_only=round(pred_outer, 2), predicted_outer_or_inner=round(pred_union, 2),
                             ratio_observed_to_predicted=round(o["missing"] / pred_union, 3) if pred_union else None))
        result["rows"]["P%d" % p] = rows
    Path(a.out_json).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("atoms", "density_nm3", "frame_directed_in_range", "masses_amu")}))
    for age in (4, 5, 8, 10, 12, 15, 16, 19):
        print("outer age %2d: %.3f directed misses per step" % (age, e_outer[age]))
    for key, rows in result["rows"].items():
        for row in rows:
            print(key, row["inner_age"], row["steps"], row["observed_missing"], row["predicted_outer_only"],
                  row["predicted_outer_or_inner"], row["ratio_observed_to_predicted"])


if __name__ == "__main__":
    main()
