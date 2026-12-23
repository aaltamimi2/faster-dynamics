#!/usr/bin/env python3
"""Release qualification gate of the all-atom engine AA-V2 (VERA 0.3).

  aa_v2_release_qual_gate.py MANIFEST.json [--write RECEIPT.json]
  aa_v2_release_qual_gate.py --template            an empty manifest with every field the gate reads

Exit code 0: every requirement holds for one and the same .sif. 1: something is missing or fails. 2: usage or unreadable manifest.

The manifest only points to files (path relative to the manifest's folder, plus SHA-256). The gate opens each file, compares its
hash and derives the verdict from the numbers inside. A bare "PASS" in the manifest counts for nothing.

  1 provenance   one .sif everywhere: local file, R:, Euler, Expanse; build manifest without fast math, for six architectures
  2 build        0 warnings and 0 register spills on sm_70 .. sm_90, from the same source tree as the .sif
  3 g0           step-0 forces, energies, virial and update against the FP64 oracle: 29 of 29 checks (DDAO), 27 of 27 (W7018)
  4 lists        list_mult_check: every pair within the cutoff exactly once
  5 parity       NVE, NVT, NPT, RDF and DDAO shape of all four modes against 2 fs stock, limits recomputed here
  6 split_step   LYRA's FP64 comparison and time reversal of the split PME step (Mode 2 and Mode 3), and her comparison of 12 steps of Mode 2 on each site
  7 timing       paired timing against same-card stock: integrity is enforced, the speedups are only reported
  8 sites        RTX 4080, Expanse V100 (sm_70), Euler RTX 4000 Ada (sm_89): runs, parallel lanes, Xid, stop and resume
  9 caveats      what the certificate has to say, such as the slower water in Mode 3
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ARCHES = ("sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90")
SITES = {"rtx4080": "sm_89", "expanse": "sm_70", "euler": "sm_89"}
SYSTEMS, MODES = ("ddao", "w7018"), ("m1", "m2", "m3a", "m3b")
G0_CHECKS = {"ddao": 29, "w7018": 27}
G0_NEED = [("ddao", "2fs", s) for s in SITES] + [("w7018", "2fs", "rtx4080"), ("ddao", "hmr", "rtx4080"), ("w7018", "hmr", "rtx4080")]
# the forward run of Mode 2 on every site: its plain steps run the shared launch, which G0 never does (NEON, 2026-12-23)
SPLIT_NEED = [(m, k, "rtx4080") for m in ("m2", "m3b") for k in ("follow", "reverse")] + [("m2", "follow", s) for s in SITES if s != "rtx4080"]
# LYRA's locked limits (docs/aa_verification_spec.md); a receipt with other limits is refused
AVERAGE_LIMITS = {"nvt": {"Potential": 83.6004, "Temperature": 0.25, "Pressure": 15.0, "Bond": 0.6, "Angle": 1.5, "Rg": 0.015, "trans": 0.08}}
PARITY_ROWS = {"nve": ("N1_drift", "N2_sigmaE", "N3_meanT", "R1", "R2", "R3"), "npt": ("T1_meanT", "P1_meanP", "P2_drift", "P3_volume", "density"),
               "nvt": ("T1_meanT", "T2_sigmaT", "T3_drift", "Potential", "Temperature", "Pressure", "Bond", "Angle", "Rg", "trans")}
SAME_STEP = ("Potential", "Bond", "Angle")  # Mode 3 is judged on these against stock at 4 fs (rulings of 2026-12-23, made before the runs)
DDAO_ONLY = ("Bond", "Angle", "Rg", "trans")
TARGETS = {"m1": "1.8-2.0", "m2": "2.1-2.3", "m3a": "3.5-4.4", "m3b": "3.5-4.4"}  # PI targets over 2 fs stock, for the report only
MIN_REPS, MIN_WINDOW_S, POWER_W = 3, 30.0, 320.0
STOCK_SIF = "5feaddc26a74a85f"  # released gmx5x V76.1b container; its GROMACS 2028.0-dev is stock on the clusters
STOCK_LIB = "889c"  # first digits of the pinned stock libgromacs, see aa_bench.STOCK
CAVEATS = ("mode3_water_dynamics", "mode3_bond_angle_shift")
TWICE = {"Rg": 20001, "trans": 20001}  # samples in 40 ns, twice the planned 20 ns: solute frames every 2 ps, energies every 0.2 ps
SHA = re.compile(r"^[0-9a-f]{64}$")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def two_iterations(s):
    """at 4 fs the solute heats up with a single LINCS iteration"""
    s = s or {}
    return (s.get("lincs_order") or 0) >= 6 and (s.get("lincs_iter") or 0) >= 2


class Gate:
    def __init__(self, man, root):
        self.m, self.root, self.good, self.bad, self.report, self.open_rows = man, Path(root), [], [], [], []
        self.sif = (man.get("provenance") or {}).get("sif_sha256")

    def need(self, ok, what, why=""):
        (self.good if ok else self.bad).append(what if ok else f"{what}: {why}" if why else what)
        return bool(ok)

    def open(self, ref, what):
        """A file named by the manifest, or None with the reason recorded."""
        if not isinstance(ref, dict) or not ref.get("path") or not SHA.match(str(ref.get("sha256"))):
            self.need(False, what, "no path and SHA-256 in the manifest")
            return None
        p = self.root / ref["path"]
        if not p.is_file():
            self.need(False, what, f"{ref['path']} not found")
            return None
        if sha256(p) != ref["sha256"]:
            self.need(False, what, f"{ref['path']} is not the file that was recorded")
            return None
        return p

    def json(self, ref, what):
        p = self.open(ref, what)
        try:
            return None if p is None else json.loads(p.read_text())
        except ValueError:
            self.need(False, what, "not readable as JSON")

    def same_sif(self, sha, what):
        return self.need(SHA.match(str(self.sif)) and sha == self.sif, f"{what} used the release .sif", f"it used {str(sha)[:12]}")

    # ---------------------------------------------------------------------------------------------------------
    def provenance(self):
        p = self.m.get("provenance") or {}
        self.need(SHA.match(str(self.sif)), "release .sif hash", "missing")
        self.open({"path": p.get("sif"), "sha256": self.sif}, "release .sif")
        for place in ("r_drive", "euler", "expanse"):
            c = (p.get("copies") or {}).get(place)
            self.need(c == self.sif, f"copy on {place}", f"hash read there is {str(c)[:12]}")
        f = self.open(p.get("build_manifest"), "build manifest")
        kv = dict(x.split("=", 1) for x in f.read_text().splitlines() if "=" in x) if f else {}
        self.need(kv.get("FAST_MATH") == "OFF", "fast math is off", f"FAST_MATH={kv.get('FAST_MATH')}")
        self.need(all(a[3:] in re.findall(r"\d+", kv.get("CUDA_ARCHES", "")) for a in ARCHES), "six architectures in the binary", kv.get("CUDA_ARCHES", "none listed"))
        for k in ("GIT_SHA", "SRC_TREE_SHA256", "GMX5X_AA_V2_SHA256"):
            self.need(bool(re.match(r"^[0-9a-f]{7,64}$", kv.get(k, ""))), f"build manifest names {k}", "missing")
        self.tree = kv.get("SRC_TREE_SHA256")

    def build(self):
        r = self.json(self.m.get("build"), "build report")
        if r is None:
            return
        self.need(r.get("src_tree_sha256") == self.tree and self.tree, "build report is for the released sources", f"src_tree_sha256 {str(r.get('src_tree_sha256'))[:12]}")
        t = r.get("targets") or {}
        self.need("aa_md_cli.cu" in t, "engine is in the build report", f"targets {list(t)}")
        for name, per in t.items():
            for a in ARCHES:
                x = per.get(a) or {}
                self.need(x.get("kernels", 0) > 0 and x.get("warnings") == 0 and x.get("spills") == 0 and not x.get("spill_details"), f"{name} {a}: 0 warnings, 0 spills",
                          f"kernels {x.get('kernels')}, warnings {x.get('warnings')}, spills {x.get('spills')}")

    def g0(self):
        rows = self.m.get("g0") or []
        for sysk, cfg, site in G0_NEED:
            what = f"G0 {sysk} {cfg} on {site}"
            hit = [r for r in rows if (r.get("system"), r.get("config"), r.get("site")) == (sysk, cfg, site)]
            if not self.need(len(hit) == 1, f"{what} present", f"{len(hit)} entries"):
                continue
            self.same_sif(hit[0].get("sif_sha256"), what)
            r = self.json(hit[0], what)
            if r is None:
                continue
            q, (dt, factor) = r.get("mode") or {}, {"2fs": (0.002, 1.0), "hmr": (0.004, 3.0)}[cfg]
            self.need(abs((q.get("dt") or 0) - dt) < 1e-8 and abs((q.get("hmr_factor") or 0) - factor) < 1e-6, f"{what} tested this configuration", f"the receipt says {q}")
            c = {k: v.get("ok") for k, v in (r.get("checks") or {}).items() if "ok" in v}
            n = sum(v is True for v in c.values())
            self.need(r.get("system") == sysk and r.get("verdict") == "PASS" and n == len(c) == G0_CHECKS[sysk] and not (r.get("failing") or r.get("not_run") or r.get("blocked_reasons")),
                      f"{what}: {G0_CHECKS[sysk]} of {G0_CHECKS[sysk]}", f"{n} of {len(c)} checks, verdict {r.get('verdict')}, failing {r.get('failing')}")

    def lists(self):
        rows = self.m.get("lists") or []
        self.need({r.get("system") for r in rows} >= set(SYSTEMS), "list checks for both systems", f"{len(rows)} entries")
        for ref in rows:
            what = f"lists {ref.get('system')} {ref.get('config')} {ref.get('site')} {ref.get('list')}"
            self.same_sif(ref.get("sif_sha256"), what)
            r = self.json(ref, what)
            if r is None:
                continue
            bad = {f"{s}.{k}": v for s in ("WW", "SW", "SS") for k, v in (r.get(s) or {}).items()
                   if k in ("one_sided_missing", "both_missing", "duplicated", "missing", "in_range_missing") and v}
            self.need(str(r.get("tool", "")).startswith("list_mult_check/") and r.get("verdict") == "PASS" and (r.get("WW") or {}).get("required", 0) > 0 and not bad,
                      f"{what}: every pair once", f"verdict {r.get('verdict')}, {bad}")
            used = {s.get("water_mode") for c in ((self.json(self.m.get("parity"), "parity receipt") or {}).get("configs") or {}).values() for s in c.get("settings") or []}
            self.need(used == {r.get("mode")}, f"{what}: the checked list is the one that the parity runs used", f"checked {r.get('mode')}, used {sorted(map(str, used))}")

    def may_stay_open(self, sysk, mode, ens, n, x):
        """Pre-registered ruling of 2026-12-23, 09:05, before the extended runs were read: follow the claim rule of LYRA's verification spec (section 4), DDAO needs
        G2 PASS "or INCONCLUSIVE with the extension rule exhausted, reported as such". An average may stay open only if its run has twice the planned length, the
        interval still touches the limits, and the certificate states it word for word as below. A FAIL anywhere fails the gate as before."""
        lim = AVERAGE_LIMITS["nvt"].get(n)
        if (sysk, ens) != ("ddao", "nvt") or lim is None or x["status"] != "INCONCLUSIVE" or "se" not in x or x.get("n", 0) < TWICE.get(n, 200001):
            return False
        d, se = x["mean"] - x["ref"], x["se"]
        if x.get("ref_arm") != ("s4" if mode in ("m3a", "m3b") and n in SAME_STEP else "s2") or abs(x["limit"] / lim - 1) > 1e-6 or abs(d) - 2 * se > lim:
            return False
        k = 3 if lim < 0.1 else 2
        say = f"DDAO {mode} {n}: engine {x['mean']:.{k}f}, stock {x['ref']:.{k}f}, difference {d:+.{k}f} ± {se:.{k}f}, interval {d - 2 * se:+.{k}f} to {d + 2 * se:+.{k}f}, limit ±{lim}"
        if self.need(say in str((self.m.get("caveats") or {}).get("open_rows")), "certificate names every open row with its numbers", f"caveats.open_rows has to contain '{say}'"):
            self.open_rows.append(say)
        return True

    def parity(self):
        r = self.json(self.m.get("parity"), "parity receipt")
        if r is None:
            return
        self.same_sif(r.get("engine_sha256"), "parity runs")
        for sysk in SYSTEMS:
            for mode in MODES:
                cfg = (r.get("configs") or {}).get(f"{sysk}/{mode}") or {}
                bad = []
                fail = any(x.get("status") == "FAIL" for e in PARITY_ROWS for x in ((cfg.get(e) or {}).get("rows") or {}).values())  # then no row of this mode may stay open
                for ens, names in PARITY_ROWS.items():
                    part = cfg.get(ens) or {}
                    if part.get("blocked"):
                        bad.append(f"{ens} blocked: {part['blocked'][:2]}")
                    for n in names:
                        if n in DDAO_ONLY and sysk != "ddao":
                            continue
                        x = (part.get("rows") or {}).get(n) or {"status": "missing"}
                        ok = x["status"] == "PASS"
                        if ok and "se" in x and x.get("ref_arm") != ("s4" if mode in ("m3a", "m3b") and n in SAME_STEP else "s2"):
                            ok = False  # everything else against stock at 2 fs
                        elif ok and "se" in x:  # recompute the averages with our own copy of the limits
                            lim = AVERAGE_LIMITS.get(ens, {}).get(n, 0.004 * abs(x["ref"]) if n == "density" else None)
                            ok = lim is not None and abs(x["limit"] / lim - 1) < 1e-6 and abs(x["mean"] - x["ref"]) + 2 * x["se"] <= lim * (1 + 1e-9)
                        elif ok and (n in AVERAGE_LIMITS.get(ens, {}) or n == "density"):
                            ok = False
                        if not ok and (fail or not self.may_stay_open(sysk, mode, ens, n, x)):
                            bad.append(f"{ens} {n} {x['status']}")
                self.need(not bad, f"parity {sysk} {mode}", "; ".join(bad[:6]))
                if mode in ("m3a", "m3b"):
                    st = cfg.get("settings") or []  # one entry per ensemble
                    self.need(bool(st) and all(two_iterations(x) for x in st), f"parity {sysk} {mode}: LINCS 6/2 at 4 fs", f"{[(x.get('lincs_order'), x.get('lincs_iter')) for x in st]}")

    def split_step(self):
        rows = self.m.get("split_step") or []
        seen = [r.get("sha256") for r in rows if r.get("sha256")]
        self.need(len(set(seen)) == len(seen), "every split step entry has its own receipt", "one receipt is entered twice")
        for mode, kind, site in SPLIT_NEED:
            hit = [r for r in rows if (r.get("mode"), r.get("kind"), r.get("site")) == (mode, kind, site)]
            what = f"split step {mode} {kind} on {site}"
            if self.need(len(hit) == 1, f"{what} present", f"{len(hit)} entries"):
                self.same_sif(hit[0].get("sif_sha256"), what)
                r = self.json(hit[0], what)
                self.need(r is not None and r.get("verdict") == "PASS", f"{what} passes", f"verdict {None if r is None else r.get('verdict')}")
                q = (r or {}).get("mode") or {}
                self.need((r or {}).get("kind") == kind and q.get("npme") == 2 and abs((q.get("dt") or 0) - (0.004 if mode == "m3b" else 0.002)) < 1e-8, f"{what} tested this mode", f"{(r or {}).get('kind')} {q}")

    def timing(self):
        t = self.m.get("timing") or {}
        r, legs = self.json(t.get("receipt"), "timing receipt"), self.open(t.get("legs"), "timing legs")
        if r is None or legs is None:
            return
        self.same_sif((r.get("engine") or {}).get("sha256"), "timing runs")
        self.need((r.get("engine") or {}).get("kind") == "sif", "timing ran the .sif itself", f"it ran a {(r.get('engine') or {}).get('kind')}")
        self.need(r.get("legs_sha256") == sha256(legs), "timing receipt belongs to these legs")
        self.need(str((r.get("stock") or {}).get("libgromacs", "")).startswith(STOCK_LIB), "stock is the pinned build")
        rows = [json.loads(x) for x in legs.read_text().splitlines()]
        timed = [x for x in rows if x["rep"] > 0]
        # the timed settings must be the ones whose physics was tested: a thinner list would be faster and wrong
        tested = (self.json(self.m.get("parity"), "parity receipt") or {}).get("configs") or {}
        for sysk in SYSTEMS:
            for mode in MODES:
                ran = [x.get("summary") or {} for x in timed if x["system"] == sysk and x["arm"] == mode and x.get("ok")]
                want = (tested.get(f"{sysk}/{mode}") or {}).get("settings") or []
                diff = sorted({k for a in ran for b in want for k in b if a.get(k) != b[k]})
                self.need(ran and len(want) == 3 and want[0].get("nstlist") and not diff, f"timing {sysk} {mode} used the settings of the parity runs", f"{len(ran)} timed, {len(want)} tested, different: {diff}")
        void = [f"{x['system']} {x['arm']} repeat {x['rep']}: {x.get('why')}" for x in timed if not x.get("ok") and not x.get("external")]
        for x in timed:  # another program on the card, or the card slowed down: recorded, and repeated at the same place
            if x.get("external"):
                self.report.append(f"repeated: {x['system']} {x['arm']} repeat {x['rep']}, {x['why']}")
        self.need(timed and not void, "no void timing run", "; ".join(void[:4]) or "no timed run")
        self.need(r.get("profile") == "cert" and r.get("reps", 0) >= MIN_REPS, f"at least {MIN_REPS} repeats in the certification profile", f"{r.get('profile')}, {r.get('reps')} repeats")
        caps = {w for x in timed for w in (x.get("gpu") or {}).get("power_limit_w", [])}
        self.need(caps == {POWER_W}, f"power limit {POWER_W:.0f} W throughout", f"{sorted(caps)}")
        for sysk in SYSTEMS:
            arms = [x["arm"] for x in timed if x["system"] == sysk and x["rep"] == 1 and x.get("ok")]
            self.need(arms and arms == arms[::-1] and {"s2", "s4", *MODES} <= set(arms), f"timing {sysk}: mirrored order with both stock arms and all modes", f"order {arms}")
            for mode in MODES:
                for ref in ("s2", "s4") if mode.startswith("m3") else ("s2",):
                    q, shortest = [], math.inf
                    for rep in range(1, r.get("reps", 0) + 1):
                        g = {a: [x for x in timed if x.get("ok") and (x["system"], x["arm"], x["rep"]) == (sysk, a, rep)] for a in (ref, mode)}
                        if any(len(v) != 2 for v in g.values()):
                            continue
                        dt = {"s2": .002, "s4": .004, "m1": .002, "m2": .002, "m3a": .004, "m3b": .004}
                        v = {a: sum(x["steps"] * dt[a] * 86.4 / x["wall_s"] for x in xs) / 2 for a, xs in g.items()}  # ns/day from steps and wall time
                        q.append(v[mode] / v[ref])
                        shortest = min([shortest] + [x["wall_s"] for xs in g.values() for x in xs])
                    key = f"{sysk}/{mode}" + ("" if ref == "s2" else "/s4")
                    said = ((r.get("configs") or {}).get(key) or {}).get("ratio")
                    med = sorted(q)[len(q) // 2] if len(q) % 2 else (sum(sorted(q)[len(q) // 2 - 1:len(q) // 2 + 1]) / 2 if q else math.nan)
                    self.need(len(q) == r.get("reps") and shortest >= MIN_WINDOW_S and said is not None and abs(said / med - 1) < 1e-3, f"timing {key} is complete and reproduces",
                              f"{len(q)} repeats, shortest {shortest:.0f} s, receipt says {said}, the legs give {med:.3f}")
                    if q:
                        self.report.append(f"{key:13s} {med:.2f}x ({min(q):.2f} to {max(q):.2f}) over stock at {'2 fs' if ref == 's2' else '4 fs'}" + (f", target {TARGETS[mode]}x" if ref == "s2" else ""))

    def site_timing(self):
        """Paired timing on the clusters. A site without it is allowed, but then no speedup may be quoted for that site."""
        for site in SITES:
            ref = (self.m.get("site_timing") or {}).get(site)
            if not (ref or {}).get("path"):
                if site != "rtx4080":
                    self.report.append(f"no paired timing on {site}: the certificate must not quote a speedup for it")
                continue
            r = self.json(ref, f"timing on {site}")
            if r is None:
                continue
            what = f"timing on {site}"
            self.need(r.get("site") == site, f"{what} is from this site", f"site {r.get('site')}")
            self.same_sif(r.get("sif_sha256"), what)
            self.need(str(r.get("stock_sif_sha256", "")).startswith(STOCK_SIF), f"{what}: stock is the released V76.1b container", str(r.get("stock_sif_sha256"))[:16])
            legs = r.get("legs") or []
            timed = [x for x in legs if x.get("rep", 0) > 0]
            void = [f"{x.get('system')} {x.get('arm')}: {x.get('why')}" for x in legs if not x.get("ok") and not x.get("external")]
            self.need(timed and not void, f"{what}: no void run", "; ".join(void[:3]) or "no timed run")
            tested = (self.json(self.m.get("parity"), "parity receipt") or {}).get("configs") or {} if self.m.get("parity") else {}
            for sysk in SYSTEMS:
                order = [x["arm"] for x in timed if x["system"] == sysk and x["rep"] == 1 and x.get("ok")]
                self.need(order and order == order[::-1] and set(order) == {"s2", "s4", *MODES}, f"{what} {sysk}: mirrored order with both stock arms and all modes", f"order {order}")
                for mode in MODES:
                    want = (tested.get(f"{sysk}/{mode}") or {}).get("settings") or []
                    ran = [x.get("summary") or {} for x in timed if x.get("ok") and (x["system"], x["arm"]) == (sysk, mode)]
                    diff = sorted({k for a in ran for b in want for k in b if a.get(k) != b[k]})
                    self.need(ran and not diff, f"{what} {sysk} {mode} used the settings of the parity runs", f"{len(ran)} timed, different: {diff}")
                    for ref_arm in ("s2", "s4") if mode.startswith("m3") else ("s2",):
                        v = {a: [x["steps"] * (.004 if a in ("s4", "m3a", "m3b") else .002) * 86.4 / x["wall_s"] for x in timed if x.get("ok") and (x["system"], x["arm"]) == (sysk, a)] for a in (mode, ref_arm)}
                        key = f"{sysk}/{mode}" + ("" if ref_arm == "s2" else "/s4")
                        said = ((r.get("configs") or {}).get(key) or {}).get("ratio")
                        full = all(len(x) == 2 * r.get("reps", 0) for x in v.values())
                        got = sum(v[mode]) / sum(v[ref_arm]) if full else math.nan
                        if self.need(full and said and abs(said / got - 1) < 0.02, f"{what} {key} is complete and reproduces", f"receipt says {said}, the runs give {got:.3f}"):
                            self.report.append(f"{key} on {site}: {got:.2f}x over stock 2028.0-dev at {'2 fs' if ref_arm == 's2' else '4 fs'} ({sum(v[mode]) / len(v[mode]):.0f} against {sum(v[ref_arm]) / len(v[ref_arm]):.0f} ns/day)")

    def sites(self):
        for site, sm in SITES.items():
            r = self.json((self.m.get("sites") or {}).get(site), f"site {site}")
            if r is None:
                continue
            self.same_sif(r.get("sif_sha256"), f"site {site}")
            self.need(r.get("arch") == sm, f"site {site} is {sm}", f"arch {r.get('arch')}")
            runs = r.get("runs") or []
            bad = [x.get("name") for x in runs if x.get("rc") != 0 or (x.get("mode") in ("m3a", "m3b") and not two_iterations(x)) or any(x.get(k) != 0 for k in ("missed_pairs", "overflow_flags", "constraint_warnings")
                                                                                        if k != "missed_pairs" or x.get("audited", True))]
            audited = {str(x.get("mode")) for x in runs if x.get("audited", True)}  # the simultaneous runs use the production graph, which has no pair audit
            self.need(audited >= set(MODES) and not bad, f"site {site}: all modes run clean", f"modes {sorted(audited)}, bad {bad}")
            together = [x for x in runs if not x.get("audited", True)]
            self.report.append(f"{site}: {len(together)} programs at once on one card for {sum(x.get('steps') or 0 for x in together) / 1e6:.2f} M steps, Xid events: {r.get('xid_events')}")
            blind = site == "rtx4080" and r.get("xid_events") is None and "not supported" in str(r.get("xid_watch"))  # WSL2 offers no Xid events
            self.need(r.get("xid_events") == 0 or blind, f"site {site}: no Xid", f"{r.get('xid_events')}")
            if site == "euler":
                self.need(r.get("parallel_lanes", 0) >= 3, "site euler: three lanes on one card", f"{r.get('parallel_lanes')}")
            s = r.get("resume") or {}
            self.need(s.get("stopped_rc") == 99 and s.get("resumed_rc") == 0 and 0 < s.get("checkpoint_step", 0) < s.get("final_step", 0) == s.get("target_step"),
                      f"site {site}: SIGTERM gives exit 99 and the run resumes to its target", f"{s}")

    def caveats(self):
        c = self.m.get("caveats") or {}
        for k in CAVEATS:
            self.need(len(str(c.get(k, ""))) > 20, f"caveat {k} is written", "missing")
        self.need("otential" in str(c.get("mode3_bond_angle_shift")), "caveat mode3_bond_angle_shift also names the potential energy", "it does not")

    def run(self):
        for part in ("provenance", "build", "g0", "lists", "parity", "split_step", "timing", "sites", "site_timing", "caveats"):
            try:
                getattr(self, part)()
            except (KeyError, TypeError, ValueError, AttributeError) as e:
                self.need(False, part, f"malformed: {type(e).__name__} {e}")
        return not self.bad


def template():
    f = {"path": "", "sha256": ""}
    s = {"sif_sha256": ""}
    return {"schema": "gmx5x.aa_v2.release/1", "tag": "", "provenance": {"sif": "", "sif_sha256": "", "copies": {"r_drive": "", "euler": "", "expanse": ""}, "build_manifest": dict(f)},
            "build": dict(f), "g0": [dict(system=a, config=b, site=c, **s, **f) for a, b, c in G0_NEED],
            "lists": [dict(system=a, config="2fs", site="rtx4080", list=x, **s, **f) for a in SYSTEMS for x in ("inner", "outer")], "parity": dict(f),
            "split_step": [dict(mode=m, kind=k, site=x, **s, **f) for m, k, x in SPLIT_NEED], "timing": {"receipt": dict(f), "legs": dict(f)}, "sites": {x: dict(f) for x in SITES},
            "site_timing": {x: dict(f) for x in ("euler", "expanse")},
            "caveats": {k: "" for k in CAVEATS}}


def fill(node, root, sif):
    """Hashes of all files that the manifest names by path only, and the .sif hash wherever it is still empty. Hashes that are there stay."""
    if isinstance(node, list):
        return [fill(v, root, sif) for v in node]
    if not isinstance(node, dict):
        return node
    node = {k: fill(v, root, sif) for k, v in node.items()}
    if node.get("path") and node.get("sha256") == "" and (root / node["path"]).is_file():
        node["sha256"] = sha256(root / node["path"])
    if node.get("sif_sha256") == "":
        node["sif_sha256"] = sif
    return node


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", nargs="?")
    p.add_argument("--write")
    p.add_argument("--root", help="folder that the paths in the manifest start from; default: the manifest's own folder")
    p.add_argument("--template", action="store_true")
    p.add_argument("--fill", metavar="NEW", help="write a copy of the manifest with the missing hashes and stop; the copies on R:, Euler and Expanse need hashes read there")
    a = p.parse_args(argv)
    if a.template:
        print(json.dumps(template(), indent=1))
        return 0
    try:
        man = json.loads(Path(a.manifest).read_text())
    except (OSError, ValueError, TypeError) as e:
        print(f"cannot read the manifest: {e}", file=sys.stderr)
        return 2
    root = Path(a.root).resolve() if a.root else Path(a.manifest).resolve().parent
    if a.fill:
        sif = root / str((man.get("provenance") or {}).get("sif"))
        new = Path(a.fill)
        if new.exists():
            print(f"{new} exists already", file=sys.stderr)
            return 2
        new.write_text(json.dumps(fill(man, root, sha256(sif) if sif.is_file() else ""), indent=1) + "\n")
        return 0
    g = Gate(man, root)
    ok = g.run()
    for x in g.bad:
        print("FAIL ", x)
    print(f"{len(g.good)} requirements hold, {len(g.bad)} do not")
    if g.report:
        print("Speed (reported, not judged)\n  " + "\n  ".join(g.report))
    for x in g.open_rows:
        print("OPEN ", x, "(neither PASS nor FAIL after the one extension)")
    print("RELEASE GATE", "PASS" if ok else "FAIL", str(g.sif)[:12], f"with {len(g.open_rows)} open row(s)" if g.open_rows else "")
    if a.write:
        Path(a.write).write_text(json.dumps(dict(schema="gmx5x.aa_v2.release_gate/1", verdict="PASS" if ok else "FAIL", sif_sha256=g.sif, manifest_sha256=sha256(a.manifest),
                                                 gate_sha256=sha256(__file__), holds=g.good, fails=g.bad, open_rows=g.open_rows, speed=g.report), indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
