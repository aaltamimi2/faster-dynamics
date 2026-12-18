#!/usr/bin/env python3
"""s6.6a / s6.6b reporter (OPUS). Formatting and cross-checks only; the locked src/opus_c_events.py is never modified.

Rule (A), the primary count (NEON ruling 2026-12-18 01:23 CST, s6.6b): read tail06_N_clusters from each run's
trajectory-stats.json and count a decrease that persists for >= 5 consecutive frames below its pre-decrease level as a
fusion. A drop of d counts as d units, closed last-in first-out as N rises again (a unit with base level b stays open
while N < b). A unit still open at the last frame with < 5 frames is contact_censored and never a fusion. Any frame with
N_clusters > N[0] is flagged separately. Rule (A) counts go to the locked compare_arms, imported read-only.
Rule (B), the verbatim companion: the locked tool's own output, with n_unresolved and any missing check flagged.
XTC identity companion (not a re-score): for each run with n_unresolved > 0 or a fusion under either rule, if its
NONWATER md.xtc exists, run src/opus_c_pair_audit.py and decompose every Rule (A) episode into per-frame pair identities.
Sanity check: Rule (A) must equal the locked episodes on every run with n_unresolved == 0.
Usage: TMPDIR=<scratch> python3 src/opus_c_s66b_report.py [--audit-dir DIR] <locked.json> [<locked.json> ...]
(the per-run table comes from the file with the most runs; arm = cand for run ids starting c01/c02/c03, else stock)
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import opus_c_events as ev  # noqa: E402  (locked; only compare_arms is called)

PERSIST = 5
RC = ROOT / "results" / "astra_sysC" / "main" / "C"


def arm(rid):
    return "cand" if rid.startswith(("c03", "c01", "c02")) else "stock"


def tag(rid):
    return " [TRIGGER]" if rid == "c03p10j16-1000000" else (" [other cand, sensitivity]" if rid.startswith(("c01", "c02")) else "")


def rid_of(key):
    return key.split("/C/")[-1].replace("/trajectory-stats.json", "")


def rule_a(N, spacing):
    F, out = len(N), []
    for f in range(1, F):
        if N[f] < N[f - 1]:
            for j in range(int(round(N[f - 1] - N[f]))):
                base, k = N[f - 1] - j, f
                while k < F and N[k] < base:
                    k += 1
                frames, to_end = k - f, k == F
                kind = "fusion" if frames >= PERSIST else ("contact_censored" if to_end else "contact")
                out.append({"kind": kind, "start_frame": f, "t_ns": round(f * spacing, 3), "frames": frames,
                            "persistent_to_end": to_end})
    above = [f for f in range(F) if N[f] > N[0]]
    return out, above


def load_series(rid):
    return json.load(open(RC / rid / "trajectory-stats.json"))["series"]["tail06_N_clusters"]


def locked_sig(r):
    return sorted((e["kind"], round(e["t_ns"], 3), e["frames"]) for e in r["episodes"] if e["kind"] != "fission")


def a_sig(events):
    return sorted((e["kind"], e["t_ns"], e["frames"]) for e in events)


def pair_audit(rid, audit_dir):
    xtc = RC / rid / "thermo" / "md.xtc"
    if audit_dir is None or not xtc.is_file():
        return None, "no local xtc" if not xtc.is_file() else "no --audit-dir"
    out = Path(audit_dir) / f"pairaudit_{rid}.json"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        # repo-relative inputs (cwd=ROOT) so the audit JSON records no host-specific absolute paths
        cmd = [sys.executable, "-B", "src/opus_c_pair_audit.py", "--xtc", str(xtc.relative_to(ROOT)), "--start-gro",
               "benchmarks/sp2_surf762_pme/prod.gro", "--out", str(out.resolve())]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
        if res.returncode != 0:
            return None, f"pair audit failed: {res.stderr[-300:]}"
    d = json.load(open(out))
    return list(d["runs"].values())[0], str(out)


def decompose(ep, audit, spacing):
    rows = {round(r["t_ns"], 3): r for r in audit["series"]}
    seq = []
    for f in range(ep["start_frame"], ep["start_frame"] + ep["frames"]):
        t = round(f * spacing, 3)
        r = rows.get(t)
        lab = "?" if r is None else (",".join("+".join(g) for g in r["merged"]) or "none")
        if seq and seq[-1][0] == lab:
            seq[-1][2] += 1
        else:
            seq.append([lab, t, 1])
    return "; ".join(f"{lab} {t:g} ns x{n}" for lab, t, n in seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", default=None)
    ap.add_argument("json", nargs="+")
    a = ap.parse_args()
    docs = [(p, json.load(open(p))) for p in a.json]
    path, d = max(docs, key=lambda t: len(t[1]["runs"]))
    A = {}
    print(f"== Per-run table from {Path(path).name}.")
    print("== RULE (A) is the primary count (s6.6b); RULE (B) is the locked tool, verbatim.")
    print("run_id | arm | duration_ns | (A) n_fusions | (A) fusion events (t_f_ns:frames[,end]) | (A) transient contacts "
          "(frames@t_ns) | (A) contact_censored | (A) N>N[0] frames || (B) n_fusions | (B) n_fissions | (B) events "
          "(t_f,a,b,persistent_to_end) | (B) contacts (a+b:frames@t) | (B) censored | (B) checks | (B) n_unresolved || final_N_clusters")
    sanity, flagged = [], []
    for key, r in d["runs"].items():
        rid = rid_of(key)
        N = load_series(rid)
        evA, above = rule_a(N, r["spacing_ns"])
        A[key] = evA
        fa = [e for e in evA if e["kind"] == "fusion"]
        sf = [f"{e['t_ns']:g}:{e['frames']}{',end' if e['persistent_to_end'] else ''}" for e in fa]
        sc = [f"{e['frames']}@{e['t_ns']:g}" for e in evA if e["kind"] == "contact"]
        sr = [f"{e['frames']}@{e['t_ns']:g}" for e in evA if e["kind"] == "contact_censored"]
        ab = f"{len(above)} (max {max(N[f] for f in above):g})" if above else "0"
        evB = [(e["t_ns"], e["pair"][0], e["pair"][1], not e.get("reverted", False)) for e in r["episodes"] if e["kind"] == "fusion"]
        tc = [f"{e['pair'][0]}+{e['pair'][1]}:{e['frames']}@{e['t_ns']:g}" for e in r["episodes"] if e["kind"] == "contact"]
        rc = [f"{e['pair'][0]}+{e['pair'][1]}:{e['frames']}@{e['t_ns']:g}" for e in r["episodes"] if e["kind"] == "contact_censored"]
        ck = dict(r["checks"])
        miss = [c for c in ("start_matches_frame0", "final_partition_matches_last_frame") if c not in ck]
        cks = ",".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in ck.items()) + "".join(f",{m}=MISSING" for m in miss)
        print(f"{rid}{tag(rid)} | {arm(rid)} | {r['exposure_ns']:.1f} | {len(fa)} | {sf or '-'} | {sc or '-'} | {sr or '-'} | {ab} || "
              f"{r['n_fusion']} | {r['n_fission']} | {evB or '-'} | {tc or '-'} | {rc or '-'} | {cks} | {r['n_unresolved']} || {int(N[-1])}")
        if r["n_unresolved"] == 0:
            sanity.append((rid, a_sig(evA) == locked_sig(r), a_sig(evA), locked_sig(r)))
        if r["n_unresolved"] > 0 or r["n_fusion"] > 0 or fa:
            flagged.append((rid, key, r))
    ok = all(s[1] for s in sanity)
    print(f"== SANITY: Rule (A) equals the locked episodes on {sum(s[1] for s in sanity)}/{len(sanity)} runs with n_unresolved == 0"
          f" -> {'PASS' if ok else 'FAIL'}")
    for rid, same, sa, sl in sanity:
        if not same:
            print(f"   MISMATCH {rid}: A {sa} vs locked {sl}")
    print("== XTC identity companion (not a re-score; src/opus_c_pair_audit.py 416d0edefee0):")
    for rid, key, r in flagged:
        audit, where = pair_audit(rid, a.audit_dir)
        why = f"n_unresolved {r['n_unresolved']}, (B) fusions {r['n_fusion']}, (A) fusions {sum(e['kind'] == 'fusion' for e in A[key])}"
        if audit is None:
            print(f"  {rid} ({why}): no identity breakdown ({where})")
            continue
        print(f"  {rid} ({why}); audit {Path(where).name}; any start-micelle split: {audit['any_start_micelle_split']}")
        for e in A[key]:
            print(f"    (A) {e['kind']} {e['frames']} fr @ {e['t_ns']:g} ns -> {decompose(e, audit, r['spacing_ns'])}")
    for p, dd in docs:
        print(f"== {Path(p).stem}")
        arms = {"stock": [], "cand": []}
        for key, r in dd["runs"].items():
            evA = A.get(key) or rule_a(load_series(rid_of(key)), r["spacing_ns"])[0]
            arms[arm(rid_of(key))].append({"n_fusion": sum(e["kind"] == "fusion" for e in evA), "exposure_ns": r["exposure_ns"]})
        print("  (A) PRIMARY [arms]", json.dumps(ev.compare_arms(arms)))
        print("  (B) LOCKED  [arms]", json.dumps(dd.get("arms")))


if __name__ == "__main__":
    main()
