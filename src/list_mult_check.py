#!/usr/bin/env python3
"""list_mult_check/4 (LYRA): orientation- and multiplicity-aware re-check of engine spec-5.5 list dumps.

v4 (AA-V2): lists and entity maps are read as strict little-endian uint32. A file that is no whole number of words, has
an even number of words, holds fewer pairs than its count, or names an entity outside the map is an error (v3 read
int32 and cut a short file silently). New water_mode shd_half (SHD brick half list): like cellslot, EVERY listed
water pair, in or out of range, must occur exactly once, because a pair listed twice beyond the cut-off is computed
twice as soon as it moves inside during the life of the list. File names .u32 are accepted next to .i32.

v3 (m5t, additive): water_mode cellslot (m5t CellSlot-PairHalf, one entry per unordered water pair, oriented by
cell-pair order) maps to mode "cellslot": the half check plus a strict check that EVERY listed WW entry, in or out
of range, occurs exactly once as an unordered pair (n(a->b) + n(b->a) == 1), as the engine format claims (NOVA
1434 sec 4). Every result also reports WW_all_entries (unordered multiplicity over all WW entries); it enters the
verdict only for cellslot, so full/half/quad4x8 verdicts are unchanged from v2. New subcommands: "dirs" (explicit
run directories, m5x layout g0/<name> and smoke/<name>: G0 inner + outer and spot inner lists; mode from
run_summary.json or g0_step0.json; unknown modes SKIPPED and fail the run) and "selftest" (synthetic cases).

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
  python3 -B src/list_mult_check.py one --trr F [--frame K] --entity E --list L --mode full|half|cellslot|shd_half --rc 1.2 --out J
  python3 -B src/list_mult_check.py dirs <out_dir> <run_dir> [<run_dir> ...]
  python3 -B src/list_mult_check.py selftest <out_json>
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
TOOL = "list_mult_check/4"
MODES = ("full", "half", "cellslot", "shd_half")
STRICT = ("cellslot", "shd_half")  # every listed WW pair exactly once, at any distance


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path("src") / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O = _load("aa_fp64_oracle")
G = _load("aa_gate_score")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _u32(p):
    b = gzip.open(p, "rb").read() if str(p).endswith(".gz") else Path(p).read_bytes()
    if len(b) % 4 or not b:
        raise SystemExit(f"{Path(p).name}: {len(b)} bytes is no whole, non-empty uint32 file")
    return np.frombuffer(b, dtype="<u4").astype(np.int64)


def check(trr, frame, entity, lst, mode, rc=RC):
    frs = G.read_trr_any(trr)
    fr = frs[frame]
    x = np.asarray(fr["x"], dtype=np.float64)
    H = np.asarray(fr["box"], dtype=np.float64)
    return check_arrays(x, H, _u32(entity), _u32(lst), mode, rc, int(fr.get("step", -1)))


def check_arrays(x, H, ent, L, mode, rc=RC, step=-1):
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode!r}")
    if len(ent) != len(x):
        raise SystemExit(f"entity map has {len(ent)} atoms, frame has {len(x)}")
    sizes = np.bincount(ent)
    nS = int((sizes == 1).sum())
    if not np.all(sizes[:nS] == 1) or not np.all(sizes[nS:] == 3):
        raise SystemExit("entity map is not [solute atoms 1:1][waters 3:1]")
    M = int(ent.max()) + 1
    if len(L) % 2 != 1:
        raise SystemExit(f"list has {len(L)} words: not [count][pairs]")
    count = int(L[0])
    if count < 1 or 1 + 2 * count > len(L):
        raise SystemExit(f"list count {count} does not fit a file with {(len(L) - 1) // 2} pairs")
    pairs = L[1:1 + 2 * count].reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    if pairs.min() < 0 or pairs.max() >= M:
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
    out = dict(tool=TOOL, mode=mode, rc=rc, frame_step=int(step), natoms=int(len(x)),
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
    wwm = (a >= nS) & (b >= nS)
    uk, uc = np.unique(np.minimum(a[wwm], b[wwm]) * M + np.maximum(a[wwm], b[wwm]), return_counts=True)
    multi = uc > 1
    out["WW_all_entries"] = dict(listed=int(wwm.sum()), unordered_pairs=int(len(uk)), multi_listed_pairs=int(multi.sum()),
                                 max_multiplicity=int(uc.max()) if len(uc) else 0,
                                 first=[[int(k // M), int(k % M), int(c)] for k, c in zip(uk[multi][:10], uc[multi][:10])],
                                 in_verdict=(mode in STRICT))
    ok = (not bad_ww.any()) and (not bad_sw.any()) and out["SS"]["duplicated"] == 0 and out["SS"]["reversed"] == 0 \
        and out["SS"]["in_range_missing"] == 0 and out["self_entries"] == 0 \
        and (nS == 0 or out["SS"]["listed_unique"] == exp_ss)
    if mode in STRICT:
        ok = ok and out["WW_all_entries"]["multi_listed_pairs"] == 0
    out["verdict"] = "PASS" if ok else "FAIL"
    return out


def cmd_one(a):
    res = check(a.trr, a.frame, a.entity, a.list, a.mode, a.rc)
    res["inputs"] = {k: dict(path=str(p), sha256=_sha(p)) for k, p in (("trr", a.trr), ("entity", a.entity), ("list", a.list))}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("verdict", "frame_step", "WW", "SW", "SS")}))
    return 0 if res["verdict"] == "PASS" else 2


_MODE_MAP = {"full": "full", "half": "half", "quad4x8": "half", "cellslot": "cellslot", "shd_half": "shd_half"}  # aa_md_cli waterModeName; cluster4x8 -> unknown


def _mode_of(d):
    s = d / "run_summary.json"
    if s.is_file():
        return _MODE_MAP.get(str(json.loads(s.read_text()).get("water_mode", "")).lower())
    g = d / "g0_step0.json"
    if g.is_file():
        return _MODE_MAP.get(str(G._load_json_lenient(g).get("water_mode", "")).lower())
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
    summ = dict(tool=TOOL, n=len(rows), all_pass=bool(allok and rows), rows=rows)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("ALL_PASS" if summ["all_pass"] else "NOT_ALL_PASS")
    return 0 if summ["all_pass"] else 2


def _first(d, *names):
    for n in names:
        if (d / n).is_file():
            return d / n
    return None


def cmd_dirs(out_dir, run_dirs):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite {out_dir}")
    jobs = []
    for d in map(Path, run_dirs):
        if not d.is_dir():
            raise SystemExit(f"not a directory: {d}")
        mode = _mode_of(d)
        trr, ent = _first(d, "g0_step01.trr", "g0_step01.trr.gz"), _first(d, "g0_list_entity.i32", "g0_list_entity.u32")
        for kind in ("inner", "outer"):
            lst = _first(d, *(f"g0_list_{kind}.{e}" for e in ("i32", "i32.gz", "u32", "u32.gz")))
            if lst is not None:
                jobs.append((d, trr, ent, lst, mode, f"g0_{kind}"))
        for sj in sorted(q for e in ("i32", "i32.gz", "u32", "u32.gz") for q in d.glob(f"spot_*_list_inner.{e}")):
            n = sj.name.split("_")[1]
            ent_n = _first(d, f"spot_{n}_list_entity.i32", f"spot_{n}_list_entity.u32")
            jobs.append((d, d / f"spot_{n}.trr", ent_n, sj, mode, f"spot_{n}"))
    if not jobs:
        raise SystemExit("no list dumps found in the given directories")
    out_dir.mkdir(parents=True)
    rows, allok = [], True
    for d, trr, ent, lst, mode, tag in jobs:
        name = f"{d.parent.name}__{d.name}__{tag}"
        if mode is None:
            rows.append(dict(job=name, verdict="SKIPPED", why="water_mode unknown"))
            allok = False
            continue
        try:
            if trr is None or ent is None:
                raise SystemExit("no frame or no entity map for this list")
            res = check(trr, 0, ent, lst, mode)
        except SystemExit as e:
            res = dict(verdict="ERROR", why=str(e))
        res["inputs"] = {k: dict(name=Path(p).name, sha256=_sha(p)) for k, p in (("trr", trr), ("entity", ent), ("list", lst))
                         if p is not None and Path(p).is_file()}
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        allok &= res["verdict"] == "PASS"
        ww = res.get("WW", {})
        rows.append(dict(job=name, mode=mode, verdict=res["verdict"], step=res.get("frame_step"), entries=res.get("entries"),
                         WW_required=ww.get("required"), WW_bad={k: v for k, v in ww.items() if k not in ("required", "first")},
                         WW_all_entries={k: v for k, v in res.get("WW_all_entries", {}).items() if k != "first"},
                         SW=res.get("SW"), SS_dup=res.get("SS", {}).get("duplicated"), self_entries=res.get("self_entries"),
                         structural_dup=res.get("structural_dup_entries_out_of_range"), tie_band=res.get("tie_band_pairs")))
        print(json.dumps(rows[-1]), flush=True)
    summ = dict(tool=TOOL, n=len(rows), all_pass=bool(allok and rows), rows=rows)
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("ALL_PASS" if summ["all_pass"] else "NOT_ALL_PASS")
    return 0 if summ["all_pass"] else 2


def _synthetic(seed=20261220, n_sol=3, n_w=64, box=3.2, rc=1.0):
    rng = np.random.default_rng(seed)
    H = np.diag([box, box, box]).astype(np.float64)
    sol = rng.uniform(0, box, size=(n_sol, 3))
    o = rng.uniform(0, box, size=(n_w, 3))
    u1 = rng.normal(size=(n_w, 3)); u1 /= np.linalg.norm(u1, axis=1)[:, None]
    u2 = rng.normal(size=(n_w, 3)); u2 /= np.linalg.norm(u2, axis=1)[:, None]
    w = np.stack([o, o + 0.09572 * u1, o + 0.09572 * u2], axis=1)
    x = np.concatenate([sol, w.reshape(-1, 3)])
    ent = np.concatenate([np.arange(n_sol), n_sol + np.repeat(np.arange(n_w), 3)]).astype(np.int64)
    M = n_sol + n_w

    def pairs_within(r):
        i, j, _, _ = O.find_pairs(x, H, r)
        ei, ej = ent[i], ent[j]
        m = ei != ej
        u = np.unique(np.minimum(ei[m], ej[m]) * M + np.maximum(ei[m], ej[m]))
        return set(u.tolist())
    near, far = pairs_within(rc), pairs_within(rc + 0.3)
    return x, H, ent, M, n_sol, near, far, rng


def _pack(entries):
    arr = np.asarray(entries, dtype=np.int64).reshape(-1)
    return np.concatenate([[len(entries)], arr]).astype(np.int64)


def _file_cases(out, x, H, ent, L, rc):
    """The uint32 file reader: a good file passes, every damaged one is an error."""
    good, n = L.astype("<u4"), int(L[0])
    bad_id, short, long_ = good.copy(), good[:-2], np.concatenate([good, np.zeros(2, "<u4")])
    bad_id[1] = 0xFFFFFFFF
    more = good.copy()
    more[0] = n + 1
    cases = {"F1_good_file": (good.tobytes(), "PASS"), "F2_spare_capacity": (long_.tobytes(), "PASS"),
             "F3_file_shorter_than_count": (short.tobytes(), "ERROR"), "F4_count_too_large": (more.tobytes(), "ERROR"),
             "F5_id_minus_one": (bad_id.tobytes(), "ERROR"), "F6_even_word_count": (good[:-1].tobytes(), "ERROR"),
             "F7_broken_word": (good.tobytes()[:-1], "ERROR"), "F8_empty_file": (b"", "ERROR")}
    rows, tmp = {}, Path(str(out) + ".tmp.u32")
    try:
        for name, (data, want) in cases.items():
            tmp.write_bytes(data)
            try:
                got = check_arrays(x, H, ent, _u32(tmp), "shd_half", rc, 0)["verdict"]
            except SystemExit:
                got = "ERROR"
            rows[name] = dict(want=want, got=got, ok=got == want)
    finally:
        tmp.unlink(missing_ok=True)
    return rows


def _wide_case(n_w=70000, box=60.0, rc=1.2):
    """More than 65,536 molecules: the right list passes, the same list with 16-bit ids does not."""
    rng = np.random.default_rng(4)
    o = rng.uniform(0, box, size=(n_w, 3))
    x = np.repeat(o, 3, axis=0) + np.tile([[0, 0, 0], [0.09572, 0, 0], [0, 0.09572, 0]], (n_w, 1))
    H, ent = np.diag([box] * 3), np.repeat(np.arange(n_w), 3)
    i, j, _, _ = O.find_pairs(x, H, rc)
    a, b = ent[i], ent[j]
    k = np.unique(np.minimum(a, b)[a != b] * n_w + np.maximum(a, b)[a != b])
    p = np.stack([k // n_w, k % n_w], 1)
    rows = {}
    for name, q, want in (("W1_ids_above_65535", p, "PASS"), ("W2_same_ids_cut_to_16_bits", p % 65536, "FAIL")):
        try:
            got = check_arrays(x, H, ent, _pack(q), "shd_half", rc, 0)["verdict"]
        except SystemExit:
            got = "ERROR"
        rows[name] = dict(want=want, got=got, ok=got == want, water_pairs=len(p), highest_id=int(q.max()))
    return rows


def cmd_selftest(out):
    out = Path(out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    rc = 1.0
    x, H, ent, M, nS, near, far, rng = _synthetic(rc=rc)
    ss = [(i, j) for i in range(nS) for j in range(i + 1, nS)]
    sw = [(k // M, k % M) for k in sorted(near) if k // M < nS <= k % M]
    ww_far = [(k // M, k % M) for k in sorted(far) if k // M >= nS]
    ww_near = [(k // M, k % M) for k in sorted(near) if k // M >= nS]
    out_of_range = [p for p in ww_far if (p[0] * M + p[1]) not in near]
    orient = [(p if rng.random() < 0.5 else (p[1], p[0])) for p in ww_far]
    base = ss + sw + orient
    near0 = ww_near[0]
    cases = {
        "C1_cellslot_exact_once": (base, "cellslot", "PASS"),
        "C1h_same_list_as_half": (base, "half", "PASS"),
        "C2_out_of_range_reverse_dup_cellslot": (base + [out_of_range[0][::-1]], "cellslot", "FAIL"),
        "C2h_same_list_as_half_v2_semantics": (base + [out_of_range[0][::-1]], "half", "PASS"),
        "C3_drop_in_range": ([p for p in base if p not in (near0, near0[::-1])], "cellslot", "FAIL"),
        "C4_same_orientation_dup_in_range": (base + [p for p in orient if {p[0], p[1]} == set(near0)], "cellslot", "FAIL"),
        "C5_reverse_dup_in_range": (base + [near0[::-1] if near0 in orient else near0], "cellslot", "FAIL"),
        "C6_self_entry": (base + [(nS, nS)], "cellslot", "FAIL"),
        "C7_full_list_mislabelled_cellslot": (ss + sw + ww_far + [p[::-1] for p in ww_far], "cellslot", "FAIL"),
        "C7f_full_list_as_full": (ss + sw + ww_far + [p[::-1] for p in ww_far], "full", "PASS"),
        "C8_out_of_range_same_orientation_dup_as_half": (base + [orient[[i for i, p in enumerate(ww_far) if p in out_of_range][0]]], "half", "PASS"),
        "C8c_same_as_cellslot": (base + [orient[[i for i, p in enumerate(ww_far) if p in out_of_range][0]]], "cellslot", "FAIL"),
        "C9_shd_exact_once": (base, "shd_half", "PASS"),
        "C9d_shd_out_of_range_reverse_dup": (base + [out_of_range[0][::-1]], "shd_half", "FAIL"),
        "C9m_shd_drop_in_range": ([p for p in base if p not in (near0, near0[::-1])], "shd_half", "FAIL"),
        "C9r_shd_reverse_dup_in_range": (base + [near0[::-1] if near0 in orient else near0], "shd_half", "FAIL"),
        "C9s_shd_drop_solute_water": ([p for p in base if p != sw[0]], "shd_half", "FAIL"),
    }
    rows, ok = {}, True
    for name, (entries, mode, want) in cases.items():
        r = check_arrays(x, H, ent, _pack(entries), mode, rc, 0)
        good = r["verdict"] == want
        ok &= good
        rows[name] = dict(mode=mode, want=want, got=r["verdict"], ok=good, WW=r["WW"].get("required"),
                          WW_all_entries={k: v for k, v in r["WW_all_entries"].items() if k != "first"})
    maps = {k: _MODE_MAP.get(k) for k in ("cellslot", "quad4x8", "cluster4x8", "shd_half")}
    map_ok = maps == {"cellslot": "cellslot", "quad4x8": "half", "cluster4x8": None, "shd_half": "shd_half"}
    files = _file_cases(out, x, H, ent, _pack(base), rc)
    wide = _wide_case()
    try:
        check_arrays(x, H, ent, _pack(base), "quad4x8", rc, 0)
        unknown_refused = False
    except SystemExit:
        unknown_refused = True
    res = dict(tool=TOOL + " selftest", synthetic=dict(n_solute=nS, n_waters=M - nS, rc=rc, ww_required=len(ww_near),
                                                               ww_listed=len(ww_far), sw=len(sw), ss=len(ss)),
               cases=rows, mode_map=maps, mode_map_ok=map_ok, raw_mode_string_refused=unknown_refused,
               file_cases=files, more_than_65536_molecules=wide,
               all_ok=bool(ok and map_ok and unknown_refused and len(ww_near) > 10 and len(out_of_range) > 10
                           and all(f["ok"] for f in files.values()) and all(w["ok"] for w in wide.values())))
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in rows.items():
        print(k, v["mode"], v["want"], v["got"], "ok" if v["ok"] else "MISMATCH")
    for k, v in {**files, **wide}.items():
        print(k, v["want"], v["got"], "ok" if v["ok"] else "MISMATCH")
    print("mode_map_ok", map_ok, "raw_mode_string_refused", unknown_refused)
    print("SELFTEST_PASS" if res["all_ok"] else "SELFTEST_FAIL")
    return 0 if res["all_ok"] else 2


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "dirs":
        if len(sys.argv) < 4:
            raise SystemExit("usage: dirs <out_dir> <run_dir> [<run_dir> ...]")
        return cmd_dirs(sys.argv[2], sys.argv[3:])
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        if len(sys.argv) != 3:
            raise SystemExit("usage: selftest <out_json>")
        return cmd_selftest(sys.argv[2])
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
    s.add_argument("--mode", choices=MODES, required=True)
    s.add_argument("--rc", type=float, default=RC)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    return cmd_one(a)


if __name__ == "__main__":
    sys.exit(main())
