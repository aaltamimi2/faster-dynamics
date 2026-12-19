#!/usr/bin/env python3
"""[OPUS] S3-4-OPUS-02: exact null for slot22b's G-X2 repeated-run envelope (read-only, offline).

slot22b's release-floor rule, per frame (25k, 50k, 75k, 100k steps) and EDR column (39):
    ok  <=>  |X_restart - X_u1| <= max(X_u1, X_u2, X_u3) - min(X_u1, X_u2, X_u3)
12 decisions = {C, F2} x {i7, ns50, term} x {append, noappend}; 156 frame-terms each.

This script never changes a decision. It recomputes every decision from the archived EDR values (and requires an
exact match with ASTRA's floor receipts), then computes what the same rule gives when the restart is just another
independent realization:
  * permutation null (exact, conditional on the four observed values of a frame-term): the 4 runs
    (u1, u2, u3, restart) are exchangeable under H0, so each of the 12 assignments of the roles
    (actual, first; the other two complete the reference triple) is equally likely;
  * whole-run permutation null: the same 12 role assignments applied jointly to all 156 frame-terms of a
    decision (keeps the strong cross-term and cross-frame correlation); the observed decision is one of 12;
  * uninterrupted leave-one-out: each u_k as "actual" against the triple formed by the other two and
    a copy of the "first" (the rule's own 2-run analogue): |u_a - u_f| > |u_f - u_o|;
  * i.i.d. Gaussian / uniform / Laplace Monte Carlo of the rule (distribution dependence of the 1-in-N rate).
Usage: opus_slot22b_envelope_null.py COPY_DIR OUT_JSON
"""
import json
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

SYSTEMS = ("C", "F2")
SEAMS = ("i7", "ns50", "term")
MODES = ("append", "noappend")
FRAMES = ("25000", "50000", "75000", "100000")


def load(copy, name):
    return json.loads((copy / (name + ".json")).read_text())


def rule_fail(actual, first, triple):
    return abs(actual - first) > (max(triple) - min(triple))


def perm_null(values):
    """values: 4 floats (u1, u2, u3, restart). Exact P(fail) over the 12 role assignments."""
    fails = 0
    for a in range(4):
        ref = [v for i, v in enumerate(values) if i != a]
        rng = max(ref) - min(ref)
        for f in range(3):
            fails += abs(values[a] - ref[f]) > rng
    return fails / 12.0


def loo_uninterrupted(u):
    """Each u_a as actual, u_f as first, envelope of (u_f, u_o): 6 ordered choices."""
    fails = 0
    for a, f, o in permutations(range(3)):
        fails += abs(u[a] - u[f]) > abs(u[f] - u[o])
    return fails / 6.0


def iid_rate(draw, n=400000, seed=20261219):
    rng = np.random.default_rng(seed)
    x = draw(rng, (n, 4))
    r = x[:, :3].max(1) - x[:, :3].min(1)
    return float((np.abs(x[:, 3] - x[:, 0]) > r).mean())


def main():
    copy, out = Path(sys.argv[1]), Path(sys.argv[2])
    result = dict(rule="|X_restart - X_u1| <= max(u1,u2,u3) - min(u1,u2,u3) per frame and column",
                  iid_rate={
                      "gaussian": iid_rate(lambda g, s: g.standard_normal(s)),
                      "uniform": iid_rate(lambda g, s: g.random(s)),
                      "laplace": iid_rate(lambda g, s: g.laplace(size=s)),
                  }, decisions={}, systems={})
    total_obs = total_null = 0.0
    for sysn in SYSTEMS:
        u = [load(copy, "%s-rel-u%d" % (sysn, k))["energy"] for k in (1, 2, 3)]
        cols = list(u[0][FRAMES[0]].keys())
        loo = []
        const_cols = []
        for c in cols:
            vals = [[uk[fr][c] for uk in u] for fr in FRAMES]
            if all(max(v) - min(v) == 0 for v in vals):
                const_cols.append(c)
            loo.extend(loo_uninterrupted(v) for v in vals)
        sys_info = dict(columns=len(cols), frame_terms=len(cols) * len(FRAMES),
                        zero_range_columns=const_cols,
                        uninterrupted_loo_rate=float(np.mean(loo)))
        # are the append and noappend continuations of one checkpoint identical trajectories?
        same = {}
        for seam in SEAMS:
            a = load(copy, "%s-rel-%s-append" % (sysn, seam))["energy"]
            b = load(copy, "%s-rel-%s-noappend" % (sysn, seam))["energy"]
            same[seam] = sum(a[fr][c] == b[fr][c] for fr in FRAMES for c in cols)
        sys_info["append_equals_noappend_frame_terms"] = same
        result["systems"][sysn] = sys_info
        for seam in SEAMS:
            for mode in MODES:
                name = "%s-%s-%s" % (sysn, seam, mode)
                r = load(copy, "%s-rel-%s-%s" % (sysn, seam, mode))["energy"]
                floor = load(copy, "%s-floor-%s-%s" % (sysn, seam, mode))
                obs = null = 0.0
                per_frame = {}
                mismatch = 0
                joint = np.zeros(12, int)  # whole-run role permutations: (actual, first) over 4 runs
                roles = [(a, f) for a in range(4) for f in [k for k in range(4) if k != a]]
                for fr in FRAMES:
                    fobs = 0
                    for c in cols:
                        vals = [u[0][fr][c], u[1][fr][c], u[2][fr][c], r[fr][c]]
                        fail = rule_fail(vals[3], vals[0], vals[:3])
                        if fail == floor["metrics"][fr][c]["ok"]:
                            mismatch += 1
                        fobs += fail
                        null += perm_null(vals)
                        for k, (ai, fi) in enumerate(roles):
                            ref = [vals[q] for q in range(4) if q != ai]
                            joint[k] += rule_fail(vals[ai], vals[fi], ref)
                    per_frame[fr] = fobs
                    obs += fobs
                observed_role = roles.index((3, 0))
                assert joint[observed_role] == obs
                if mismatch:
                    sys.exit("%s: %d decisions differ from the floor receipt" % (name, mismatch))
                if int(obs) != len(floor["failed"]) or floor["total"] != len(cols) * len(FRAMES):
                    sys.exit("%s: %d fails recomputed, receipt lists %d" % (name, obs, len(floor["failed"])))
                result["decisions"][name] = dict(observed_fail=int(obs), null_expected=round(null, 2),
                                                 frame_terms=len(cols) * len(FRAMES), per_frame=per_frame,
                                                 receipt_failed=len(floor["failed"]),
                                                 whole_run_null=sorted(joint.tolist()),
                                                 p_ge=float(np.mean(joint >= obs)), p_le=float(np.mean(joint <= obs)))
                total_obs += obs
                total_null += null
    result["total"] = dict(observed_fail=int(total_obs), null_expected=round(total_null, 2),
                           frame_terms=len(SYSTEMS) * len(SEAMS) * len(MODES) * 156)
    by_seam = {}
    for seam in SEAMS:
        o = sum(v["observed_fail"] for k, v in result["decisions"].items() if "-%s-" % seam in k)
        n = sum(v["null_expected"] for k, v in result["decisions"].items() if "-%s-" % seam in k)
        by_seam[seam] = dict(observed_fail=o, null_expected=round(n, 2), frame_terms=4 * 156)
    result["by_seam"] = by_seam
    # Does the seam type matter? Permute the 6 restart-arm counts of each system across the seam labels
    # (exchangeable under H0 even though the arms share u1..u3) and compare the spread of the seam means.
    counts = {sysn: [result["decisions"]["%s-%s-%s" % (sysn, seam, mode)]["observed_fail"]
                     for seam in SEAMS for mode in MODES] for sysn in SYSTEMS}

    def spread(cs):
        means = [sum(cs[sysn][2 * k] + cs[sysn][2 * k + 1] for sysn in SYSTEMS) / 4.0 for k in range(3)]
        return max(means) - min(means)

    obs_spread = spread(counts)
    rng = np.random.default_rng(20261219)
    trials, ge = 200000, 0
    for _ in range(trials):
        perm = {sysn: list(rng.permutation(counts[sysn])) for sysn in SYSTEMS}
        ge += spread(perm) >= obs_spread - 1e-12
    pairs = [abs(counts[sysn][2 * k] - counts[sysn][2 * k + 1]) for sysn in SYSTEMS for k in range(3)]
    result["seam_test"] = dict(statistic="max - min of the per-seam mean fail count (4 decisions each)",
                               observed=obs_spread, p_value=ge / trials, trials=trials,
                               append_vs_noappend_abs_diff=pairs)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(dict(iid_rate=result["iid_rate"], total=result["total"], by_seam=by_seam,
                          seam_test=result["seam_test"], systems=result["systems"]), indent=1))
    for k, v in result["decisions"].items():
        print(k, v["observed_fail"], v["receipt_failed"], v["null_expected"], v["per_frame"],
              "whole-run null", v["whole_run_null"], "P>=", round(v["p_ge"], 3), "P<=", round(v["p_le"], 3))


if __name__ == "__main__":
    main()
