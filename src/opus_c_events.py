#!/usr/bin/env python3
"""Micelle contact/fusion/fission event table from opus_c_metrics trajectory stats (OPUS, System C+).

Reads the per-frame series written by `src/opus_c_metrics.py struct` (locked 263e8356e062; imported read-only, never
modified) and reconstructs every change of the primary tail-contact cluster partition.

Inputs, all from the series: N_clusters, sum n^2 = N_agg_w * n_amph, s_max, f_monomer. With no surfactant exchange,
a change is one of:
  merge  : dN = -1, d(sum n^2) = +2ab  (clusters a, b -> a+b)
  split  : dN = +1, d(sum n^2) = -2ab  (cluster a+b -> a, b)
The partition multiset is tracked from the start structure (--start-gro, same topology; e.g. prod.gro or the TPR
frame) or, without it, from the sizes the solver can prove. Each change is solved exactly against the tracked
multiset and s_max. Anything else (exchange, multi-cluster rearrangement, ambiguous factorisation) is reported as
"unresolved", never guessed.

Episodes (NEON s6.6a): a merge whose merged state lasts >= --persist (default 5) consecutive frames is a "fusion",
even if it is later reverted ("reverted": true, with the reversal frame). A shorter merge that is reverted is a
"contact". A shorter merge still open at the last frame (it started in the final persist-1 frames) is
"contact_censored" (right-censored, never counted as a fusion). A split that does not revert an open merge is a
"fission". Bookkeeping is by size; micelle identities need the xtc. When two equal-size clusters make that
ambiguous, the change is flagged, never guessed.

Arms (optional): --arm stock=a.json,b.json --arm cand=c.json gives an exact conditional binomial test of equal
fusion hazards, given n_s + n_c fusions over the exposure times. p0 = T_b/(T_a+T_b); the two-sided p is the sum
of P(k) <= P(observed) x (1+1e-7), as in R binom.test. Also reported: the Clopper-Pearson-based rate-ratio CI. With small counts only large rate differences are detectable; the report says so.

Usage:
  python3 src/opus_c_events.py --stats R1/trajectory-stats.json R2/... --start-gro benchmarks/sp2_surf762_pme/prod.gro \
      [--arm stock=R1/...,R2/... --arm cand=R3/...] [--persist 5] [--out events.json]
  python3 src/opus_c_events.py --self-test
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def start_partition(gro: Path, top: Path, natoms_traj: int, tail_regex: str, d: float) -> list[int]:
    """Primary tail-contact partition of a start structure, computed with the locked module's own primitives."""
    import opus_c_metrics as cm  # read-only use of the locked module
    import opus_ewald_ref as v1
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    x_all, H, _ = v1.read_gro(gro)
    box = np.diag(np.asarray(H, float)).copy()
    T = cm.classify(top, natoms_traj, tail_regex)
    x = np.asarray(x_all[:natoms_traj], float)
    xs = np.minimum(np.mod(x, box), np.nextafter(box, 0.0))
    amph, tail, n, nper = T["_amph_atoms"], T["_tail"], T["n_amph"], T["beads_per_amph"]
    molof = np.full(x.shape[0], -1, dtype=np.int64)
    molof[amph] = (amph - amph[0]) // nper
    mp, md = cm._mol_pairs(xs, tail, molof, d, box)
    sel = mp[md <= d]
    if len(sel):
        adj = csr_matrix((np.ones(len(sel), dtype=np.int8), (sel[:, 0], sel[:, 1])), shape=(n, n))
        _, lab = connected_components(adj, directed=False)
    else:
        lab = np.arange(n)
    return sorted(np.bincount(lab).tolist())


def _merge_candidates(ms: Counter, ab: int, smax_new: int) -> list[tuple[int, int]]:
    out = []
    for a in sorted(ms):
        if ab % a:
            continue
        b = ab // a
        if b < a or b not in ms or (a == b and ms[a] < 2):
            continue
        rest = ms.copy()
        rest[a] -= 1
        rest[b] -= 1
        rest[a + b] += 1
        if max(k for k, v in rest.items() if v > 0) == smax_new:
            out.append((a, b))
    return out


def _split_candidates(ms: Counter, ab: int, smax_new: int) -> list[tuple[int, int]]:
    out = []
    for c in sorted(ms):
        disc = c * c - 4 * ab
        if disc < 0:
            continue
        r = math.isqrt(disc)
        if r * r != disc or (c - r) % 2:
            continue
        a, b = (c - r) // 2, (c + r) // 2
        if a < 1:
            continue
        rest = ms.copy()
        rest[c] -= 1
        rest[a] += 1
        rest[b] += 1
        if max(k for k, v in rest.items() if v > 0) == smax_new:
            out.append((a, b))
    return out


def analyse(stats: dict, start: list[int] | None, persist: int, tag: str | None = None) -> dict:
    d_tail = stats["params"]["d_tail"]
    d0 = float(d_tail[0] if isinstance(d_tail, list) else d_tail)
    c = int(round(100.0 * d0))
    tag = tag or (f"tail{c // 10:02d}" if c % 10 == 0 else f"tail{c:03d}")
    n = int(stats["topology"]["n_amph"])
    s = stats["series"]
    N = np.rint(np.asarray(s[f"{tag}_N_clusters"])).astype(int)
    S2 = np.rint(np.asarray(s[f"{tag}_N_agg_w"]) * n).astype(int)
    SM = np.rint(np.asarray(s[f"{tag}_s_max"])).astype(int)
    fm = np.asarray(s[f"{tag}_f_monomer"])
    t = np.asarray(stats["times_ps"], float) / 1000.0
    ms = Counter(start) if start is not None else None
    checks = []
    if ms is not None:
        checks.append(("start_matches_frame0", len(start) == N[0] and sum(v * v for v in start) == S2[0] and max(start) == SM[0]))
    changes, open_merges, episodes = [], [], []
    for f in range(1, len(N)):
        if N[f] == N[f - 1] and S2[f] == S2[f - 1] and SM[f] == SM[f - 1]:
            continue
        dN, dS2 = int(N[f] - N[f - 1]), int(S2[f] - S2[f - 1])
        ch = {"frame": f, "t_ns": float(t[f]), "dN": dN, "d_sum_n2": dS2, "s_max": int(SM[f])}
        if dN == -1 and dS2 > 0 and dS2 % 2 == 0:
            cand = _merge_candidates(ms, dS2 // 2, int(SM[f])) if ms is not None else []
            ch["type"], ch["candidates"] = "merge", cand
        elif dN == +1 and dS2 < 0 and (-dS2) % 2 == 0:
            cand = _split_candidates(ms, (-dS2) // 2, int(SM[f])) if ms is not None else []
            ch["type"], ch["candidates"] = "split", cand
        else:
            ch["type"], ch["candidates"] = "unresolved", []
        if ms is not None and len(ch["candidates"]) == 1:
            a, b = ch["candidates"][0]
            if ch["type"] == "merge":
                ms[a] -= 1
                ms[b] -= 1
                ms[a + b] += 1
                open_merges.append({"start_frame": f, "t_ns": float(t[f]), "a": a, "b": b})
            else:
                ms[a + b] -= 1
                ms[a] += 1
                ms[b] += 1
                m = next((o for o in reversed(open_merges) if sorted((o["a"], o["b"])) == sorted((a, b))), None)
                if m is None:  # the merged cluster split differently: close that merge, record the fission
                    m2 = next((o for o in reversed(open_merges) if o["a"] + o["b"] == a + b), None)
                    if m2 is not None:
                        open_merges.remove(m2)
                        dur = f - m2["start_frame"]
                        episodes.append({"kind": "fusion" if dur >= persist else "contact", "pair": [m2["a"], m2["b"]],
                                         "t_ns": m2["t_ns"], "frames": dur, "start_frame": m2["start_frame"],
                                         "reverted": False, "ended_by_restructuring_frame": f})
                    episodes.append({"kind": "fission", "pair": [a, b], "t_ns": float(t[f]), "start_frame": f})
                else:
                    open_merges.remove(m)
                    dur = f - m["start_frame"]
                    episodes.append({"kind": "fusion" if dur >= persist else "contact", "pair": [m["a"], m["b"]],
                                     "t_ns": m["t_ns"], "frames": dur, "start_frame": m["start_frame"],
                                     "reverted": True, "reverted_frame": f})
            ms = +ms
        elif ms is not None:
            ch["note"] = "not uniquely solvable against the tracked partition; tracking stopped"
            ms = None
        changes.append(ch)
    last = len(N) - 1
    for m in open_merges:
        dur = last - m["start_frame"] + 1
        episodes.append({"kind": "fusion" if dur >= persist else "contact_censored", "pair": [m["a"], m["b"]],
                         "t_ns": m["t_ns"], "frames": dur, "start_frame": m["start_frame"], "reverted": False})
    episodes.sort(key=lambda e: e["start_frame"])
    if ms is not None:
        checks.append(("final_partition_matches_last_frame",
                       sum(ms.values()) == N[-1] and sum(k * k * v for k, v in ms.items()) == S2[-1]
                       and max(ms) == SM[-1]))
    exposure = float(t[-1] - t[0])
    return {"source": stats.get("source"), "tag": tag, "nframes": int(len(N)), "exposure_ns": exposure,
            "spacing_ns": float(np.median(np.diff(t))), "monomers_seen": bool(np.any(fm > 0)),
            "start_partition": start, "final_partition": sorted(ms.elements()) if ms is not None else None,
            "changes": changes, "episodes": episodes,
            "n_fusion": sum(e["kind"] == "fusion" for e in episodes),
            "n_contact": sum(e["kind"] in ("contact", "contact_censored") for e in episodes),
            "n_fission": sum(e["kind"] == "fission" for e in episodes),
            "n_unresolved": sum(c["type"] == "unresolved" or len(c["candidates"]) != 1 for c in changes),
            "checks": {k: bool(v) for k, v in checks}}


def _binom_pmf(k: int, n: int, p: float) -> float:
    return math.comb(n, k) * p ** k * (1.0 - p) ** (n - k)


def _cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def compare_arms(arms: dict[str, list[dict]]) -> dict:
    if len(arms) != 2:
        return {"note": "rate test needs exactly two arms"}
    (na, ra), (nb, rb) = arms.items()
    ka, kb = sum(r["n_fusion"] for r in ra), sum(r["n_fusion"] for r in rb)
    ta, tb = sum(r["exposure_ns"] for r in ra), sum(r["exposure_ns"] for r in rb)
    n = ka + kb
    out = {"arms": {na: {"runs": len(ra), "fusions": ka, "exposure_ns": ta},
                    nb: {"runs": len(rb), "fusions": kb, "exposure_ns": tb}},
           "power_note": "exact test on rare events: with a few fusions only rate ratios far from 1 are detectable"}
    if n == 0:
        out["p_two_sided"] = 1.0
        out["rate_ratio_ci95"] = [0.0, math.inf]
        return out
    p0 = tb / (ta + tb)
    pobs = _binom_pmf(kb, n, p0)
    out["p_two_sided"] = float(min(1.0, sum(_binom_pmf(k, n, p0) for k in range(n + 1) if _binom_pmf(k, n, p0) <= pobs * (1 + 1e-7))))
    lo, hi = _cp_interval(kb, n)
    rr = lambda p: (p / (1 - p)) * (ta / tb) if p < 1 else math.inf  # noqa: E731 (rate_b / rate_a)
    out["rate_ratio_b_over_a"] = (kb / tb) / (ka / ta) if ka else math.inf
    out["rate_ratio_ci95"] = [rr(lo), rr(hi)]
    return out


def _self_test() -> int:
    """Synthetic partitions -> series -> analyse(); checks merge/split/contact/fusion/fission bookkeeping."""
    start = [8, 13, 16, 17, 18, 18, 19, 22, 22, 22, 22, 30, 31, 31]
    n = sum(start)
    frames = []
    p = list(start)
    def snap(p):  # noqa: E306
        frames.append(sorted(p))
    snap(p)
    for _ in range(5):
        snap(p)
    p2 = [x for x in p]; p2.remove(22); p2.remove(22); p2.append(44); snap(p2)       # 22+22 contact (1 frame)
    snap(p)                                                                          # reverted
    for _ in range(3):
        snap(p)
    p6 = list(p); p6.remove(13); p6.remove(17); p6.append(30)                        # 13+17 merged 6 frames, reverted
    for _ in range(6):
        snap(p6)
    snap(p)
    p3 = list(p); p3.remove(13); p3.remove(22); p3.append(35)                        # 13+22 fusion
    for _ in range(10):
        snap(p3)
    p4 = list(p3); p4.remove(30); p4 += [12, 18]                                     # fission of a start cluster
    for _ in range(3):
        snap(p4)
    p5 = list(p4); p5.remove(8); p5.remove(16); p5.append(24)                        # 8+16 merge at the end (2 frames)
    for _ in range(2):
        snap(p5)
    stats = {"params": {"d_tail": [0.6, 0.7]}, "topology": {"n_amph": n}, "times_ps": [200.0 * i for i in range(len(frames))],
             "series": {"tail06_N_clusters": [len(q) for q in frames],
                        "tail06_N_agg_w": [sum(v * v for v in q) / n for q in frames],
                        "tail06_s_max": [max(q) for q in frames], "tail06_f_monomer": [0.0] * len(frames)}}
    r = analyse(stats, start, persist=5)
    kinds = [(e["kind"], sorted(e["pair"]), e.get("frames")) for e in r["episodes"]]
    expect = [("contact", [22, 22], 1), ("fusion", [13, 17], 6), ("fusion", [13, 22], 15), ("fission", [12, 18], None),
              ("contact_censored", [8, 16], 2)]
    ok = kinds == expect and r["checks"].get("final_partition_matches_last_frame") and r["n_unresolved"] == 0
    ok = ok and r["episodes"][1]["reverted"] is True and r["n_fusion"] == 2
    # exact test against R binom.test values: 3 vs 0 fusions, equal exposure -> binom.test(3, 3, 0.5) p = 0.25;
    # 1 fusion in 60 ns vs 0 in 80 ns -> binom.test(1, 1, 3/7) p = 3/7
    c1 = compare_arms({"stock": [{"n_fusion": 0, "exposure_ns": 50.0}] * 3, "cand": [{"n_fusion": 1, "exposure_ns": 50.0}] * 3})
    c2 = compare_arms({"stock": [{"n_fusion": 0, "exposure_ns": 20.0}] * 4,
                       "cand": [{"n_fusion": 1, "exposure_ns": 20.0}] + [{"n_fusion": 0, "exposure_ns": 20.0}] * 2})
    ok = ok and abs(c1["p_two_sided"] - 0.25) < 1e-12 and abs(c2["p_two_sided"] - 3.0 / 7.0) < 1e-12
    cmp_ = c2
    print("[self-test]", "PASS" if ok else "FAIL", kinds, "| arms p =", round(cmp_["p_two_sided"], 4))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stats", type=Path, nargs="*", default=[])
    ap.add_argument("--start-gro", type=Path, default=None)
    ap.add_argument("--top", type=Path, default=Path("benchmarks/sp2_surf762_pme/system.top"))
    ap.add_argument("--persist", type=int, default=5, help="frames a merge must last to count as fusion (default 5)")
    ap.add_argument("--arm", action="append", default=[], help="name=stats1.json,stats2.json (exactly two arms)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return _self_test()
    if a.out is not None and a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    t0 = time.time()
    paths = list(a.stats)
    arms = {}
    for spec in a.arm:
        name, _, lst = spec.partition("=")
        arms[name] = [Path(p) for p in lst.split(",") if p]
        paths += [p for p in arms[name] if p not in paths]
    starts, results = {}, {}
    for p in paths:
        st = json.loads(Path(p).read_text())
        start = None
        if a.start_gro is not None:
            key = (int(st["natoms"]), st["params"]["tail_regex"], float(st["params"]["d_tail"][0]))
            if key not in starts:
                starts[key] = start_partition(a.start_gro, a.top, *key)
            start = starts[key]
        r = analyse(st, start, a.persist)
        results[str(p)] = r
        ev = "; ".join(f"{e['kind']} {e['pair'][0]}+{e['pair'][1]} @ {e['t_ns']:.1f} ns"
                       + (f" ({e['frames']} fr)" if e.get("frames") else "") for e in r["episodes"]) or "none"
        print(f"[events] {p}: fusions {r['n_fusion']} contacts {r['n_contact']} fissions {r['n_fission']} "
              f"unresolved {r['n_unresolved']} checks {r['checks']} | {ev}")
    out = {"tool": "src/opus_c_events.py", "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "persist_frames": a.persist,
           "start_gro": str(a.start_gro) if a.start_gro else None, "runs": results}
    if arms:
        out["arms"] = compare_arms({k: [results[str(p)] for p in v] for k, v in arms.items()})
        print("[arms]", json.dumps(out["arms"]))
    if a.out is not None:
        tmp = a.out.with_suffix(a.out.suffix + ".part")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.rename(a.out)
        print(f"[events] wrote {a.out} ({time.time() - t0:.1f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
