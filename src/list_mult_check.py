#!/usr/bin/env python3
"""list_mult_check/2 (LYRA): orientation- and multiplicity-aware re-check of engine spec-5.5 list dumps.

v2 (M5, additive + defect fix): water_mode quad4x8 (M5 Q4xW8 half lists: intra-quad + owned j-waters, one entry per
computed unordered pair) maps to the half check; unknown modes (cluster4x8 dumps carry no WW pairs) stay SKIPPED,
and a SKIPPED row now fails the batch (v1 let a batch of only SKIPPED rows print ALL_PASS); batch takes
--tags T... to scan <T>/<T>/g0_*, g1_*, g2_* (fixed depth). Checks and verdicts are otherwise identical to v1.

Why: aa_fp64_oracle.py check-list (d2795321) collapses list entries with np.unique on UNORDERED entity pairs, so it
cannot see (a) one-sided full-list misses or (b) duplicated entries; the engine's device audit is ordered (catches
(a)) but membership-only (blind to (b)). This tool counts entries per orientation for every entity pair that has an
atom pair at r < rc (aa_fp64_oracle.find_pairs, FP64 on the dump's float32 x, the G0-L pair definition of record):
  WW full : n(a->b) == 1 and n(b->a) == 1     (each water computes its own force from its own list)
  WW half : n(a->b) + n(b->a) == 1            (one owner per unordered pair, reaction applied)
  SW      : n(s->w) + n(w->s) == 1            (solute->water entries, reaction applied)
  SS      : every solute pair i<j listed exactly once (the dump lists all solute pairs)
Out-of-range duplicate entries are reported as structural counts (no physics effect: masked by r < rc).

Usage (worktree root):
  python3 -B .work/lyra/list_mult_check.py one --trr F [--frame K] --entity E --list L --mode full|half --rc 1.2 --out J
  python3 -B .work/lyra/list_mult_check.py batch <archive_root> <out_dir> [--tags m5w m5d g2e]
"""
import argparse
import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

RC = 1.2
TIE = 1e-6


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path("src") / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O = _load("aa_fp64_oracle")
G = _load("aa_gate_score")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _i32(p):
    b = gzip.open(p, "rb").read() if str(p).endswith(".gz") else Path(p).read_bytes()
    return np.frombuffer(b, dtype="<i4").astype(np.int64)


def check(trr, frame, entity, lst, mode, rc=RC):
    frs = G.read_trr_any(trr)
    fr = frs[frame]
    x = np.asarray(fr["x"], dtype=np.float64)
    H = np.asarray(fr["box"], dtype=np.float64)
    ent = _i32(entity)
    if len(ent) != len(x):
        raise SystemExit(f"entity map has {len(ent)} atoms, frame has {len(x)}")
    sizes = np.bincount(ent)
    nS = int((sizes == 1).sum())
    if not np.all(sizes[:nS] == 1) or not np.all(sizes[nS:] == 3):
        raise SystemExit("entity map is not [solute atoms 1:1][waters 3:1]")
    M = int(ent.max()) + 1
    L = _i32(lst)
    count = int(L[0])
    pairs = L[1:1 + 2 * count].reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    if a.min() < 0 or b.max() >= M:
        raise SystemExit("list entry outside the entity range")
    keys, cnts = np.unique(a * M + b, return_counts=True)

    def n_of(u, v):
        k = u * M + v
        pos = np.searchsorted(keys, k)
        pos = np.minimum(pos, len(keys) - 1)
        return np.where(keys[pos] == k, cnts[pos], 0)

    def need_pairs(r):
        i, j, _, _ = O.find_pairs(x, H, r)
        ei, ej = ent[i], ent[j]
        m = ei != ej
        lo, hi = np.minimum(ei[m], ej[m]), np.maximum(ei[m], ej[m])
        u = np.unique(lo * M + hi)
        return u // M, u % M

    lo, hi = need_pairs(rc)
    n_lo = len(need_pairs(rc - TIE)[0])
    n_hi = len(need_pairs(rc + TIE)[0])
    f, r = n_of(lo, hi), n_of(hi, lo)
    ww, sw, ss = lo >= nS, (lo < nS) & (hi >= nS), hi < nS
    out = dict(tool="list_mult_check/2", mode=mode, rc=rc, frame_step=int(fr.get("step", -1)), natoms=int(len(x)),
               n_solute=nS, n_entities=M, entries=count, required_entity_pairs=int(len(lo)),
               tie_band_pairs=int(n_hi - n_lo), self_entries=int((a == b).sum()))
    if mode == "full":
        miss_one = ww & ((f == 0) ^ (r == 0))
        miss_both = ww & (f == 0) & (r == 0)
        dup = ww & ((f > 1) | (r > 1))
        out["WW"] = dict(required=int(ww.sum()), one_sided_missing=int(miss_one.sum()), both_missing=int(miss_both.sum()),
                         duplicated=int(dup.sum()),
                         first=[[int(p), int(q), int(c1), int(c2)] for p, q, c1, c2 in
                                zip(lo[miss_one | miss_both | dup][:10], hi[miss_one | miss_both | dup][:10],
                                    f[miss_one | miss_both | dup][:10], r[miss_one | miss_both | dup][:10])])
        bad_ww = miss_one | miss_both | dup
    else:
        tot = f + r
        bad_ww = ww & (tot != 1)
        out["WW"] = dict(required=int(ww.sum()), missing=int((ww & (tot == 0)).sum()), duplicated=int((ww & (tot > 1)).sum()),
                         first=[[int(p), int(q), int(c1), int(c2)] for p, q, c1, c2 in
                                zip(lo[bad_ww][:10], hi[bad_ww][:10], f[bad_ww][:10], r[bad_ww][:10])])
    tot_sw = f + r
    bad_sw = sw & (tot_sw != 1)
    out["SW"] = dict(required=int(sw.sum()), missing=int((sw & (tot_sw == 0)).sum()), duplicated=int((sw & (tot_sw > 1)).sum()),
                     reverse_oriented=int((sw & (r > 0)).sum()))
    # SS: the dump lists every solute pair i<j; require each exactly once and no reverse/self entries
    ssm = (a < nS) & (b < nS)
    ss_keys, ss_cnt = np.unique(a[ssm] * M + b[ssm], return_counts=True)
    exp_ss = nS * (nS - 1) // 2
    out["SS"] = dict(expected_all_pairs=exp_ss, listed_unique=int(len(ss_keys)), duplicated=int((ss_cnt > 1).sum()),
                     reversed=int(((ss_keys // M) > (ss_keys % M)).sum()), required_in_range=int(ss.sum()),
                     in_range_missing=int((ss & (f + r == 0)).sum()))
    # structural duplicates among entries that are NOT required (out of range): harmless, reported
    req = set((lo * M + hi).tolist()) | set((hi * M + lo).tolist())
    dup_keys = keys[cnts > 1]
    out["structural_dup_entries_out_of_range"] = int(sum(1 for k in dup_keys.tolist() if k not in req))
    ok = (not bad_ww.any()) and (not bad_sw.any()) and out["SS"]["duplicated"] == 0 and out["SS"]["reversed"] == 0 \
        and out["SS"]["in_range_missing"] == 0 and out["self_entries"] == 0 \
        and (nS == 0 or out["SS"]["listed_unique"] == exp_ss)
    out["verdict"] = "PASS" if ok else "FAIL"
    return out


def cmd_one(a):
    res = check(a.trr, a.frame, a.entity, a.list, a.mode, a.rc)
    res["inputs"] = {k: dict(path=str(p), sha256=_sha(p)) for k, p in (("trr", a.trr), ("entity", a.entity), ("list", a.list))}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("verdict", "frame_step", "WW", "SW", "SS")}))
    return 0 if res["verdict"] == "PASS" else 2


_MODE_MAP = {"full": "full", "half": "half", "quad4x8": "half"}  # aa_md_cli waterModeName; cluster4x8 -> unknown


def _mode_of(d):
    s = d / "run_summary.json"
    if s.is_file():
        return _MODE_MAP.get(str(json.loads(s.read_text()).get("water_mode", "")).lower())
    n = d.name.lower()
    return "half" if "_half_" in n else ("full" if "_full_" in n else None)


def cmd_batch(root, out_dir, tags=None):
    root, out_dir = Path(root), Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    jobs = []
    if tags:
        dirs = [d for t in tags for g in ("g0_*", "g1_*", "g2_*") for d in root.glob(f"{t}/{t}/{g}") if d.is_dir()]
    else:
        dirs = list(root.glob("m3?/m3?/g0_*")) + list(root.glob("m3?/m3?/g1_*")) + list(root.glob("g2d/g2d/g2_nvt"))
    for d in sorted(set(dirs)):
        mode = _mode_of(d)
        if (d / "g0_list_inner.i32.gz").is_file():
            jobs.append((d, d / "g0_step01.trr.gz", 0, d / "g0_list_entity.i32", d / "g0_list_inner.i32.gz", mode, "g0"))
        for sj in sorted(d.glob("spot_*_list_inner.i32.gz")):
            n = sj.name.split("_")[1]
            jobs.append((d, d / f"spot_{n}.trr", 0, d / f"spot_{n}_list_entity.i32", sj, mode, f"spot_{n}"))
    rows, allok = [], True
    for d, trr, fi, ent, lst, mode, tag in jobs:
        rel = str(d.relative_to(root))
        if mode is None:
            rows.append(dict(run=rel, tag=tag, verdict="SKIPPED", why="water_mode unknown"))
            allok = False
            continue
        try:
            res = check(trr, fi, ent, lst, mode)
        except SystemExit as e:
            res = dict(verdict="ERROR", why=str(e))
        res["inputs"] = {k: dict(path=str(p), sha256=_sha(p)) for k, p in (("trr", trr), ("entity", ent), ("list", lst))}
        name = rel.replace("/", "__") + f"__{tag}.json"
        (out_dir / name).write_text(json.dumps(res, indent=1) + "\n")
        allok &= res["verdict"] == "PASS"
        ww = res.get("WW", {})
        rows.append(dict(run=rel, tag=tag, mode=mode, verdict=res["verdict"], step=res.get("frame_step"),
                         WW_required=ww.get("required"), WW_bad={k: v for k, v in ww.items() if k not in ("required", "first")},
                         SW=res.get("SW"), SS_dup=res.get("SS", {}).get("duplicated"),
                         structural_dup=res.get("structural_dup_entries_out_of_range"), tie_band=res.get("tie_band_pairs")))
        print(json.dumps(rows[-1]), flush=True)
    summ = dict(tool="list_mult_check/2", n=len(rows), all_pass=bool(allok and rows), rows=rows)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("ALL_PASS" if summ["all_pass"] else "NOT_ALL_PASS")
    return 0 if summ["all_pass"] else 2


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "batch":
        if len(sys.argv) == 4:
            return cmd_batch(sys.argv[2], sys.argv[3])
        if len(sys.argv) >= 6 and sys.argv[4] == "--tags":
            return cmd_batch(sys.argv[2], sys.argv[3], sys.argv[5:])
        raise SystemExit("usage: batch <archive_root> <out_dir> [--tags T ...]")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("one")
    s.add_argument("--trr", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--entity", required=True)
    s.add_argument("--list", required=True)
    s.add_argument("--mode", choices=("full", "half"), required=True)
    s.add_argument("--rc", type=float, default=RC)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    return cmd_one(a)


if __name__ == "__main__":
    sys.exit(main())
