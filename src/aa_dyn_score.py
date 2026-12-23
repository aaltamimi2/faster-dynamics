#!/usr/bin/env python3
"""aa_dyn_score.py -- G1 (short dynamics) and G2 (multi-ns parity) scorer, AA GPU kernel track (LYRA, independent).

Implements docs/aa_verification_spec.md v1.0 (LOCKED): section 6 (G1), section 7 (G2) and the section 9.2 rule that
physics references use only stock runs at the TPR's rc and PME grid. It reuses the frozen FP64 oracle (topology, trr,
SETTLE geometry) and the committed G0 scorer (independent EDR reader). Both are SHA-pinned at import.

Subcommands
  leg-check  section 9.2 qualification of one stock leg (md.log PME tuning lines) plus a summary of its EDR terms
  g1         G1-NVE (N1-N3), G1-NVT (T1-T5) or G1-NPT (P1-P4) verdict of one engine run vs the AA-M0 stock envelope
  g2-start   COM-scaled CHTC-box start (7.2): exact float32 trr, raw x/v/box dumps, x-only gro
  g2-nvt     G2-NVT TOST rows (thermo from the engine energy series, solute Rg/trans from its solute XTC)
  g2-npt     G2-NPT density TOST vs the first qualifying AA-M0 DDAO NPT leg
  g2-rdf     G2-RDF water O-O (engine G1-NVE frames vs stock AA-M0 NVE frames)
  selftest   synthetic positive/negative controls, plus exact reproduction of the pinned CHTC solute references

Conventions (fixed before any engine or AA-M0 result exists; recorded in every receipt)
  D1  Drift (6.1): D = the OLS slope of the named energy vs time over the whole run, divided by N_atoms, in
      kJ mol-1 ps-1 atom-1 (also x1000 per ns). The slope over the production window alone is descriptive.
  D2  Stock drift from several legs = the common within-leg OLS slope (per-leg intercepts); per-leg slopes are reported.
      sigma_E (N2) pools the residuals of that fit; <T> (N3) pools all frames.
  D3  Leg qualification (9.2): every upstream printGrid line in md.log ('timed with' / 'optimal' pme grid X Y Z, coulomb
      cutoff R) is at the TPR grid and rc (%.3f), and there is no 'PP/PME load balancing changed the cut-off' block.
      '-notunepme' guarantees this. Legs that do not qualify are reported, never used.
  D4  A stock leg whose 'Constr. rmsd' is 0.0 in every frame did not compute it (GPU update; upstream constr.cpp), so it
      gives no T4 value. With no computed stock value, T4 uses the spec fallback 2.92e-6, labelled. A system with no
      LINCS constraints (W7018) has no T4 (N/A).
  D5  Windows: the G1-NVT/NPT statistics T1, T2, T4, P1 and P3 use t >= t0 + 20 ps (also the stock T4 mean, per leg);
      G2 uses t >= t0 + 200 ps. Drift always uses the whole run (D1).
  D6  Block SE (7.1): 10 equal blocks of floor(N/10) consecutive samples (trailing remainder dropped);
      SE = SD(block means, ddof 1)/sqrt(10). It is valid iff floor(N/10) >= 5 g, where g is the statistical inefficiency
      (integrated autocorrelation summed while C(t) > 0 after 3 lags, Chodera 2007). This estimator reproduces the
      pinned CHTC SE_ref exactly.
  D7  SE_ref for the 7.2 log rows = sqrt((sigma_snap sqrt(g2/5001))^2 + (h/sqrt 3)^2). Here g2 is the engine's g
      with its series sub-sampled at 2 ps (min 1), and h is half the last digit of the 6-significant-digit pinned
      average.
  D8  Solute rows: each frame is made whole along the topology bonds and constraints (BFS from atom 0, minimum image).
      Rg is mass-weighted over all 35 atoms; trans = |phi| >= 120 deg over the 8 dihedrals (i, i+1, i+2, i+3), i = 0..7
      (the 11-carbon chain). These reproduce the pinned CHTC values from aa_mol.xtc exactly (selftest X2).
  D9  G2-NPT reference: rho = sum(topology masses) / Volume (kg m-3) on the reference leg's EDR frames with
      t >= t0 + 20 ps, and SE_ref from the D6 estimator. If floor(N/10) < 5 g the SE is still used, and flagged.
  D10 G2-RDF frames: 10 <= t - t_first < 100 ps (90 at 1 ps). O-O distances are minimum-image, via a periodic KD-tree.
      Per frame, g_k = 2 n_k V_f / (N_O (N_O - 1) 4/3 pi (r_k+1^3 - r_k^3)), averaged over frames. R1 is taken over
      the bins with centre in [0.24, 1.00]. R2 fits a least-squares parabola through the max bin of that range
      +/- 3 bins.
      R3: n(0.335) = 2 #pairs(r < 0.335) / (N_O n_frames).
  D11 Engine energy series: CSV with a header row, or JSON lines. Keys are the GROMACS EDR term names ('Total Energy',
      'Conserved En.', 'Temperature', 'Pressure', 'Volume', 'Constr. rmsd', 'Potential', 'Bond', 'Angle', ...) plus
      'Step' and 'Time' (ps). Every value must be finite (a 6.1 hard condition).
  D12 Engine run-summary JSON (the 6.1 hard conditions): 'ndof', 'missed_pairs', 'overflow_flags' (OR over the run,
      including kFlagListStale) and 'constraint_warnings'. A missing key is NOT-RUN (verdict INCOMPLETE), never a pass.
  D13 T5: the maximum over the engine trr frames of |d - d0| / d0, over every O-H and H-H distance (oracle SETTLE
      geometry, minimum image). The stock value is the maximum over the AA-M0 step-1 frames given, and the limit is
      min(1e-5, max(3 stock, 2e-6)). The float32 storage floor is reported (descriptive).
  D14 Verdicts: BLOCKED (protocol/identity) > FAIL > INCONCLUSIVE > INCOMPLETE (a NOT-RUN row) > PASS.
  D15 (Addendum 1 A1.4, 2026-12-20) g2-start writes its x-only .gro through aa_gate_score.write_gro_checked:
      10 decimals, then 12, 13, 14 and 15 when a float32 coordinate does not round-trip (|x| < 1e-3 nm). The receipt
      records the precision used, or that no .gro was written; the exact trr and raw x/v/box dumps are unaffected.
  D16 (2026-12-20, v1.2; written after v1.1 BLOCKED the AA-M1 W7018 G1-NVE and G1-NVT legs on protocol identity,
      before any engine G1 drift or temperature row was computed) G1 protocol identity: spans are counted in steps
      from the Step column (NVE exactly 50,000; NVT/NPT >= 260,000), with Time as the fallback to 1e-6 relative; dt
      must equal 0.002 at float32 (float32(dt) == float32(0.002)), the precision in which stock's update paths and
      the engine integrate. v1.1 compared a float32 dt with the double 0.002 to 1e-12 and the time span to 1e-6 ps.
      No physics row, limit or reference changes.
  D17 (Addendum 2 A2.1, v1.3) H6 audit coverage. kFlagListStale and missed_pairs come only from the engine's
      device list audit, so H4 and the stale part of H3 count only if the run summary has audit_enabled true and
      an integer audit_passes >= B, the run's list boundaries: B = floor(n/nstlist)*(floor((nstlist-1)/P)+1) +
      floor((n mod nstlist)/P), with n the D16 step span and P the prune stride (nstlist when there is no prune).
      The schedule comes from the summary (nstlist, prune_stride) or the engine log header (--engine-log). A log
      must have one header and one RUN COMPLETE line and agree with the series and the summary (mode, nsteps,
      missed, cwarn, ovf, audits, schedule), and a summary nsteps must equal n; otherwise BLOCKED. If H6 is not
      PASS, H3 and H4 rows that would pass become NOT-RUN; a measured failure stays FAIL.
  D18 (Addendum 2 A2.2, v1.3) H7 literal fields. The engine binary (--engine-bin, raw or gzip) is scanned for
      string constants that hard-code missed_pairs, constraint_warnings, overflow_flags or audit_passes (followed
      by a number) or audit_enabled (followed by true/false). The receipt records the file and binary SHA-256 and
      the literal fields; a literal makes the row it feeds (H2, H3, H4, H6) NOT-RUN if it would pass. H7 is
      NOT-RUN when literals are found or no binary is given.
  D19 (Addendum 3 A3.1, v1.4) T4/P4 LINCS evidence. With LINCS constraints the engine Constr. rmsd series counts
      only if it is not one value (for example identically 0) over the T4 window; otherwise that sub-check is
      NOT-RUN ("structural"). The oracle sub-check T4o is always required: on the engine trr frames with time >=
      series t0 + 20 ps (>= 3, else NOT-RUN) it computes d_c = |r_c/b_c - 1| (FP64, minimum image, topology
      lengths) and the per-frame RMS; the stock value is the same RMS on the AA-M0 step-1 frames (--stock-step1
      frame 1; fallback 2.92e-6); the limits are the spec T4 numbers (mean <= max(2 stock, 1e-5), max <= 3e-5).
      T4 is PASS iff T4o is PASS and the series sub-check is PASS or structural; any FAIL is FAIL; otherwise
      NOT-RUN. P4 inherits it. The per-constraint maximum is descriptive.
  D20 (Addendum 3 A3.1(d), v1.4) T5 frames. T5 needs >= 3 engine trr frames with step > 0 (the step-0 frame is
      the input); every frame, step 0 included, stays in the engine maximum.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
GATE_SCORE_SHA256 = "ea7d058273f78b67fe8cb917a026a6c9d517ae249a952ab46d0dd5bcd04e8fc3"


def _sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_GS = _HERE / "aa_gate_score.py"
if _sha256_file(_GS) != GATE_SCORE_SHA256:
    raise SystemExit(f"aa_gate_score.py sha256 mismatch: this scorer is pinned to {GATE_SCORE_SHA256[:16]}...")
_gspec = importlib.util.spec_from_file_location("aa_gate_score", _GS)
G = importlib.util.module_from_spec(_gspec)
_gspec.loader.exec_module(G)
O = G.O

SCORER_VERSION = "aa_dyn_score/2.0"
TMP_DIR = G.TMP_DIR
AMU_KG = 1.66053906660e-27
KB_J = 1.380649e-23
REF_T = 300.0
EXPECTED = {"ddao": dict(natoms=21089, ndof=42188), "w7018": dict(natoms=21054, ndof=42105)}
DRIFT_FALLBACK = 1.37e-4  # CHTC "Conserved energy drift", 2021.5 CPU, V-rescale, 10 ns (spec 6.2, 6.3)
RMSD_FALLBACK = 2.92e-6  # CHTC md.log snapshot mean of Constr. rmsd (spec 6.3 T4)
L_CHTC = 5.990379810333252  # nm, float32-exact (spec 7.2)
CHTC_LOG_SHA256 = "19c6426cfda6226a9cddd1655027fff21380e02fbaeb8991da9c94a550a07f79"
CHTC_AVG = {  # md.log "A V E R A G E S" (5001 frames, %15.5e); descriptive 7.2 rows. 2021.5 prints "Improper Dih."
    "Bond": 16.6013, "Angle": 69.0290, "Proper Dih.": 87.9562, "Per. Imp. Dih.": 0.763947, "LJ-14": 14.5164,
    "Coulomb-14": -183.106, "LJ (SR)": 43569.4, "Coulomb (SR)": -323191.0, "Coul. recip.": 948.599,
    "Potential": -278668.0, "Kinetic En.": 52606.1, "Total Energy": -226062.0, "Temperature": 299.946,
    "Pressure": 29.6828}
G2_LOG_ROWS = {  # spec 7.2 table (X_ref, sigma_snap, delta_X)
    "Potential": dict(ref=-278668.0, sigma_snap=499.18, delta=3e-4 * 278668.0),
    "Temperature": dict(ref=299.946, sigma_snap=1.9064, delta=0.25),
    "Pressure": dict(ref=29.6828, sigma_snap=141.4, delta=15.0),
    "Bond": dict(ref=16.6013, sigma_snap=7.879, delta=0.6),
    "Angle": dict(ref=69.0290, sigma_snap=13.18, delta=1.5)}
G2_XTC_ROWS = {"Rg": dict(ref=0.388651, se_ref=0.003225, delta=0.015),
               "trans": dict(ref=0.580634, se_ref=0.020302, delta=0.08)}
HEAVY_RG_CHTC = 0.384615
N_CHTC_FRAMES = 5001
BACKBONE = [(i, i + 1, i + 2, i + 3) for i in range(8)]
FLAG_NAMES = {0: "kFlagListOverflow", 1: "kFlagNonFinite", 2: "kFlagBoxTooSmall", 3: "kFlagCellOverflow",
              4: "kFlagListStale"}
# D18 (A2.2): string constants that hard-code a hard-condition value, and the row each one feeds
LITERAL_NUM_RE = re.compile(rb'"(missed_pairs|constraint_warnings|overflow_flags|audit_passes)"[ \t]*:[ \t]*-?[0-9]')
LITERAL_BOOL_RE = re.compile(rb'"(audit_enabled)"[ \t]*:[ \t]*(?:true|false)')
LITERAL_FEEDS = {"constraint_warnings": "H2_constraint_warnings", "overflow_flags": "H3_overflow_flags",
                 "missed_pairs": "H4_missed_pairs", "audit_passes": "H6_audit_coverage",
                 "audit_enabled": "H6_audit_coverage"}
# D17 (A2.1): engine log header and completion lines (only these fields are kept; nothing else is copied)
LOG_HEAD_RE = re.compile(r"^GMX5X_AA_TRACK=(\S+) \| mode=(\S+) \|.*\| nsteps=(\d+) nstlist=(\d+) prune=(\d+)")
LOG_DONE_RE = re.compile(r"^RUN COMPLETE \(([^)]*)\): meas_steps=(\d+)")
LOG_COUNT_RE = re.compile(r"\b(missed|cwarn|ovf|audits|overflow_flags)=(-?\d+)\b")
LOG_VS_SUMMARY = (("missed", "missed_pairs"), ("cwarn", "constraint_warnings"), ("ovf", "overflow_flags"),
                  ("overflow_flags", "overflow_flags"), ("audits", "audit_passes"))
EXIT = {"PASS": 0, "BLOCKED": 3, "FAIL": 4, "INCOMPLETE": 5, "INCONCLUSIVE": 6}
SERIES_ALIASES = {
    "Step": ["Step", "step"], "Time": ["Time", "time", "Time (ps)"],
    "Conserved En.": ["Conserved En.", "Conserved Energy", "conserved_energy"],
    "Total Energy": ["Total Energy", "total_energy"], "Temperature": ["Temperature", "temperature"],
    "Pressure": ["Pressure", "Pressure (bar)", "pressure"], "Volume": ["Volume", "volume"],
    "Constr. rmsd": ["Constr. rmsd", "constr_rmsd"], "Potential": ["Potential", "potential"],
    "Kinetic En.": ["Kinetic En.", "kinetic_energy"], "Bond": ["Bond", "bond"], "Angle": ["Angle", "angle"],
    "Proper Dih.": ["Proper Dih.", "dih_prop"], "Per. Imp. Dih.": ["Per. Imp. Dih.", "Improper Dih.", "dih_imp"],
    "LJ-14": ["LJ-14", "lj_14"], "Coulomb-14": ["Coulomb-14", "coul_14"], "LJ (SR)": ["LJ (SR)", "lj_sr"],
    "Coulomb (SR)": ["Coulomb (SR)", "gmx_coulomb_sr"], "Coul. recip.": ["Coul. recip.", "gmx_coul_recip"],
    "missed_pairs": ["missed_pairs"], "overflow_flags": ["overflow_flags"]}


def _conventions():
    doc = __doc__.split("Conventions", 1)[1]
    out, key = {}, None
    for line in doc.splitlines():
        m = re.match(r"^\s{2}(D\d+)\s+(.*)$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(2).strip()
        elif key and line.startswith("      "):
            out[key] += " " + line.strip()
    return out


CONVENTIONS = _conventions()


def meta(argv=None):
    return dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), gate_score_sha256=GATE_SCORE_SHA256,
                oracle_sha256=G.ORACLE_SHA256, spec_sha256=G.SPEC_SHA256, conventions=CONVENTIONS,
                argv=list(argv) if argv is not None else sys.argv[1:], utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime()))


def write_receipt(path, rec):
    path = Path(path)
    G._refuse(path)
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(G._jsonable(rec), indent=1) + "\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# Statistics (D1, D2, D6) and the 7.1 decision rule.
# ---------------------------------------------------------------------------------------------------------------
def ols(t, y):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    tm, ym = t.mean(), y.mean()
    b = float(np.sum((t - tm) * (y - ym)) / np.sum((t - tm) ** 2))
    r = (y - ym) - b * (t - tm)
    return b, float(np.sqrt(np.mean(r * r)))


def pooled_slope(series):
    num = den = 0.0
    for t, y in series:
        t = np.asarray(t, float)
        y = np.asarray(y, float)
        num += float(np.sum((t - t.mean()) * (y - y.mean())))
        den += float(np.sum((t - t.mean()) ** 2))
    b = num / den
    res = np.concatenate([(np.asarray(y, float) - np.mean(y)) - b * (np.asarray(t, float) - np.mean(t))
                          for t, y in series])
    return b, float(np.sqrt(np.mean(res * res)))


def stat_ineff(y, mintime=3):
    y = np.asarray(y, float)
    n = len(y)
    if n < 3:
        return 1.0
    d = y - y.mean()
    s2 = float(np.mean(d * d))
    if s2 == 0.0:
        return 1.0
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(d, nfft)
    acf = np.fft.irfft(f * np.conj(f), nfft)[:n]
    g = 1.0
    for t in range(1, n - 1):
        c = acf[t] / ((n - t) * s2)
        if c <= 0.0 and t > mintime:
            break
        g += 2.0 * c * (1.0 - t / n)
    return max(1.0, float(g))


def block_se(y, nblocks=10):
    y = np.asarray(y, float)
    n = len(y)
    L = n // nblocks
    g = stat_ineff(y)
    if L < 2:
        return dict(mean=float(y.mean()) if n else None, se=None, n=n, block_len=L, g=g, valid=False)
    bm = y[:L * nblocks].reshape(nblocks, L).mean(1)
    return dict(mean=float(y.mean()), se=float(bm.std(ddof=1) / math.sqrt(nblocks)), n=n, block_len=L, g=g,
                valid=bool(L >= 5.0 * g))


def tost(delta, se, lim):
    if abs(delta) + 2.0 * se <= lim:
        return "PASS"
    if abs(delta) - 2.0 * se > lim:
        return "FAIL"
    return "INCONCLUSIVE"


def half_last_digit6(x):
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(x))) - 5)


def verdict(rows, blocked):
    if blocked:
        return "BLOCKED"
    st = [r["status"] for r in rows.values()]
    for v in ("FAIL", "INCONCLUSIVE"):
        if v in st:
            return v
    return "INCOMPLETE" if "NOT-RUN" in st else "PASS"


# ---------------------------------------------------------------------------------------------------------------
# Inputs: engine energy series (D11), engine run summary (D12), stock EDR legs, md.log qualification (D3).
# ---------------------------------------------------------------------------------------------------------------
def read_series(path):
    raw = G._open_bytes(path).decode("utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path}: empty energy series")
    cols = {}
    if lines[0].lstrip().startswith("{"):
        rows = [json.loads(ln) for ln in lines]
        keys = list(rows[0])
        if any(set(r) != set(keys) for r in rows):
            raise ValueError(f"{path}: JSON lines with differing keys")
        for k in keys:
            vals = [r[k] for r in rows]
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                cols[k] = np.array(vals, dtype=float)
    else:
        rd = csv.reader(io.StringIO("\n".join(lines)))
        hdr = [h.strip() for h in next(rd)]
        data = list(rd)
        if any(len(r) != len(hdr) for r in data):
            raise ValueError(f"{path}: CSV rows with a different number of fields")
        for i, h in enumerate(hdr):
            cols[h] = np.array([float(r[i]) for r in data], dtype=float)
    return cols


def scol(cols, name):
    for cand in SERIES_ALIASES.get(name, [name]):
        if cand in cols:
            return cand, cols[cand]
    return None, None


def edr_series(path, names):
    e = G.read_edr(path)
    out = dict(Step=np.array([fr["step"] for fr in e["frames"]], float),
               Time=np.array([fr["t"] for fr in e["frames"]], float))
    for n in names:
        vals = [G.edr_term(e, fr, n) for fr in e["frames"]]
        out[n] = None if (not vals or any(v is None for v in vals)) else np.array(vals, float)
    return out, e


PG_RE = re.compile(r"(timed with|optimal) pme grid (\d+) (\d+) (\d+), coulomb cutoff ([0-9]+\.[0-9]+)")
CHANGED_TXT = "PP/PME load balancing changed the cut-off"
CMDLINE_RE = re.compile(r"Command line:\s*\n([^\n]*)")


def mesh3(g):
    """A mesh given as one number (cubic) or as three."""
    v = [int(k) for k in (g if isinstance(g, (list, tuple)) else str(g).replace("x", ",").split(","))]
    if len(v) not in (1, 3):
        raise argparse.ArgumentTypeError(f"mesh {g!r}: give N or NX,NY,NZ")
    return tuple(v * 3 if len(v) == 1 else v)


def stock_mode(txt):
    """dt, PME factor and mass factor of a stock run, from the parameter block of its md.log (None: not printed)."""
    def val(key):
        m = re.search(rf"^\s+{key}\s*=\s*(\S+)", txt, re.M)
        return m.group(1) if m else None

    dt, mts, f, mass = val("dt"), val("mts"), val("mts-level2-factor"), val("mass-repartition-factor")
    return dict(dt=None if dt is None else float(dt),
                npme=None if mts is None else (int(f or 0) if mts == "true" else 1),
                hmr_factor=None if mass is None else float(mass),
                lincs=None if val("lincs-order") is None else [int(val("lincs-order")), int(val("lincs-iter") or 0)])


def mode_mismatch(got, dt, npme, lincs=False):
    """AA-V2 R7: a stock leg may serve as reference only at the engine's own dt, PME interval and kind of masses.
    A value the log does not print counts as wrong, except in Mode 1 (logs older than these options)."""
    plain = npme == 1 and abs(dt - 0.002) < 1e-12
    want_heavy = dt > 0.003
    bad = []
    if got["dt"] is None and not plain or got["dt"] is not None and abs(got["dt"] - dt) > 1e-9:
        bad.append(f"dt {got['dt']} != {dt}")
    if got["npme"] is None and not plain or got["npme"] is not None and got["npme"] != npme:
        bad.append(f"PME every {got['npme']} steps, engine every {npme}")
    if got["hmr_factor"] is None and want_heavy or got["hmr_factor"] is not None and (got["hmr_factor"] > 1) != want_heavy:
        bad.append(f"mass factor {got['hmr_factor']}")
    if lincs and dt > 0.003 and (got["lincs"] is None or any(g < w for g, w in zip(got["lincs"], G.LINCS_4FS))):
        bad.append(f"LINCS {got['lincs']}, 4 fs needs at least {list(G.LINCS_4FS)}")
    return bad


def leg_qualification(log_path, grid=52, rc=1.2, dt=0.002, npme=1, lincs=False):
    grid = mesh3(grid)
    txt = G._open_bytes(log_path).decode("latin-1")
    m = CMDLINE_RE.search(txt)
    notune = bool(m and "-notunepme" in m.group(1).split())
    setups = [(k, int(a), int(b), int(c), r) for k, a, b, c, r in PG_RE.findall(txt)]
    off = [s for s in setups if (s[1], s[2], s[3]) != grid or s[4] != f"{rc:.3f}"]
    changed = CHANGED_TXT in txt
    got = stock_mode(txt)
    other = mode_mismatch(got, dt, npme, lincs)
    return dict(log=str(log_path), log_sha256=_sha256_file(log_path), notunepme=notune, n_pme_setup_lines=len(setups),
                off_tpr_setups=[list(s) for s in off[:20]], n_off_tpr=len(off), changed_block=changed,
                lincs_warnings=len(re.findall(r"LINCS WARNING", txt)),
                settle_warnings=len(re.findall(r"can ?not be settled", txt, re.I)),
                qualifies=bool(not off and not changed and not other), mode=got, mode_mismatch=other,
                tpr_grid=list(grid) if len(set(grid)) > 1 else grid[0], tpr_rc=rc)


LEG_IDX_RE = re.compile(r"^(\d{3})_")


def parse_legs(specs, grid, rc, dt=0.002, npme=1, lincs=False):
    """'EDR,LOG' items -> leg records sorted by execution order (the 3-digit id prefix of the leg directory when
    present, otherwise the order given)."""
    legs = []
    for k, s in enumerate(specs or []):
        parts = s.split(",")
        if len(parts) != 2:
            raise SystemExit(f"--stock-leg wants EDR,LOG: {s}")
        edr, log = parts
        m = LEG_IDX_RE.match(Path(edr).parent.name)
        q = leg_qualification(log, grid, rc, dt, npme, lincs)
        legs.append(dict(edr=edr, edr_sha256=_sha256_file(edr), log=log, leg_id=Path(edr).parent.name,
                         exec_idx=int(m.group(1)) if m else None, given_order=k, qualification=q))
    if legs and all(l["exec_idx"] is not None for l in legs):
        legs.sort(key=lambda l: l["exec_idx"])
    return legs


def ensemble_matches(ens, edr):
    names = edr["names"]
    has_cons = "Conserved En." in names
    has_vol = "Volume" in names
    return dict(nve=not has_cons, nvt=has_cons and not has_vol, npt=has_cons and has_vol)[ens]


# ---------------------------------------------------------------------------------------------------------------
# Hard conditions (6.1) and G1 protocol checks.
# ---------------------------------------------------------------------------------------------------------------
def hard_conditions(summary, cols, system):
    rows = {}
    bad = sorted(k for k, v in cols.items() if not np.all(np.isfinite(v)))
    nf = summary.get("nonfinite") if summary else None
    rows["H1_finite"] = dict(status="FAIL" if (bad or nf not in (None, 0, False)) else "PASS",
                             nonfinite_columns=bad, summary_nonfinite=nf)
    cw = summary.get("constraint_warnings") if summary else None
    rows["H2_constraint_warnings"] = dict(status="NOT-RUN" if cw is None else ("PASS" if int(cw) == 0 else "FAIL"),
                                          value=cw)
    flags = [int(summary["overflow_flags"])] if summary and summary.get("overflow_flags") is not None else []
    _, fc = scol(cols, "overflow_flags")
    if fc is not None and np.all(np.isfinite(fc)):
        flags.append(int(np.bitwise_or.reduce(fc.astype(np.int64))))
    of = None if not flags else int(np.bitwise_or.reduce(np.array(flags, dtype=np.int64)))
    rows["H3_overflow_flags"] = dict(status="NOT-RUN" if of is None else ("PASS" if of == 0 else "FAIL"), value=of,
                                     bits=[FLAG_NAMES.get(b, f"bit{b}") for b in range(32) if of and of >> b & 1])
    mp = [int(summary["missed_pairs"])] if summary and summary.get("missed_pairs") is not None else []
    _, mc = scol(cols, "missed_pairs")
    if mc is not None and np.all(np.isfinite(mc)):
        mp.append(int(mc.sum()))
    mpv = None if not mp else max(mp)
    rows["H4_missed_pairs"] = dict(status="NOT-RUN" if mpv is None else ("PASS" if mpv == 0 else "FAIL"), value=mpv)
    nd = summary.get("ndof") if summary else None
    want = EXPECTED[system]["ndof"]
    rows["H5_ndof"] = dict(status="NOT-RUN" if nd is None else ("PASS" if float(nd) == want else "FAIL"),
                           value=nd, required=want)
    return rows


def step_span(cols, dt=0.002):
    """D16 step span n: the Step column, else Time / float32(dt)."""
    _, st = scol(cols, "Step")
    if st is not None and len(st) >= 2:
        return int(round(float(st[-1] - st[0])))
    _, t = scol(cols, "Time")
    if t is not None and len(t) >= 2:
        return int(round(float(t[-1] - t[0]) / float(np.float32(dt))))
    return None


def boundary_count(n, nstlist, prune):
    """D17: pre-prune steps plus epoch tails in an n-step run (the engine audits at each)."""
    p = prune if 0 < prune < nstlist else nstlist
    return (n // nstlist) * ((nstlist - 1) // p + 1) + (n % nstlist) // p


def literal_scan(path):
    """D18: string constants in the engine binary that hard-code a hard-condition field."""
    raw = Path(path).read_bytes()
    data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
    found = {m.group(1).decode() for m in LITERAL_NUM_RE.finditer(data)}
    found |= {m.group(1).decode() for m in LITERAL_BOOL_RE.finditer(data)}
    return dict(file=Path(path).name, sha256_file=hashlib.sha256(raw).hexdigest(),
                sha256_binary=hashlib.sha256(data).hexdigest(), bytes=len(data), literal_fields=sorted(found))


def parse_engine_log(path):
    """D17: the header and RUN COMPLETE lines of an engine log, reduced to the fields A2.1 uses."""
    heads, dones = [], []
    with open(path, errors="replace") as f:
        for line in f:
            m = LOG_HEAD_RE.match(line)
            if m:
                heads.append(dict(track=m.group(1), mode=m.group(2), nsteps=int(m.group(3)), nstlist=int(m.group(4)),
                                  prune=int(m.group(5))))
                continue
            m = LOG_DONE_RE.match(line)
            if m:
                d = dict(mode=m.group(1), meas_steps=int(m.group(2)))
                d.update({k: int(v) for k, v in LOG_COUNT_RE.findall(line)})
                dones.append(d)
    return dict(file=Path(path).name, sha256=_sha256_file(path), headers=heads, completes=dones)


def _is_int(v):
    return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and float(v).is_integer()


def audit_evidence(summary, ens, n, log_path, bin_path):
    """Addendum 2: H6 (A2.1 audit coverage) and H7 (A2.2 literal fields), plus their BLOCKED identity checks."""
    blocked, info = [], {}
    if bin_path:
        sc = literal_scan(bin_path)
        info["engine_bin"] = sc
        lit = sc["literal_fields"]
        h7 = dict(status="PASS" if not lit else "NOT-RUN", literal_fields=lit,
                  why=None if not lit else "literal hard-condition fields in the engine binary (A2.2)")
    else:
        info["engine_bin"] = None
        lit = []
        h7 = dict(status="NOT-RUN", literal_fields=None, why="no engine binary scanned (A2.2)")
    sched = src = None
    if summary.get("nstlist") is not None and summary.get("prune_stride") is not None:
        if _is_int(summary["nstlist"]) and _is_int(summary["prune_stride"]):
            sched, src = (int(summary["nstlist"]), int(summary["prune_stride"])), "run_summary"
    info["engine_log"] = None
    if log_path:
        lg = parse_engine_log(log_path)
        info["engine_log"] = lg
        if len(lg["headers"]) != 1 or len(lg["completes"]) != 1:
            blocked.append(f"engine log has {len(lg['headers'])} header and {len(lg['completes'])} RUN COMPLETE "
                           f"lines; exactly one of each is required (A2.1)")
        else:
            h, c = lg["headers"][0], lg["completes"][0]
            if h["mode"] != f"g1-{ens}" or c["mode"] != f"g1-{ens}":
                blocked.append(f"engine log mode {h['mode']}/{c['mode']} is not g1-{ens} (A2.1)")
            if n is not None and h["nsteps"] != n:
                blocked.append(f"engine log nsteps {h['nsteps']} != series step span {n} (A2.1)")
            if c["meas_steps"] != h["nsteps"]:
                blocked.append(f"engine log meas_steps {c['meas_steps']} != nsteps {h['nsteps']} (A2.1)")
            if summary.get("GMX5X_AA_TRACK") is not None and h["track"] != str(summary["GMX5X_AA_TRACK"]):
                blocked.append(f"engine log track {h['track']} != run summary {summary['GMX5X_AA_TRACK']} (A2.1)")
            for lk, sk in LOG_VS_SUMMARY:
                if lk in c and summary.get(sk) is not None and (not _is_int(summary[sk]) or int(summary[sk]) != c[lk]):
                    blocked.append(f"engine log {lk}={c[lk]} != run summary {sk}={summary[sk]} (A2.1)")
            if sched is not None and (h["nstlist"], h["prune"]) != sched:
                blocked.append(f"engine log schedule nstlist={h['nstlist']} prune={h['prune']} != run summary "
                               f"nstlist={sched[0]} prune_stride={sched[1]} (A2.1)")
            if sched is None:
                sched, src = (h["nstlist"], h["prune"]), "engine_log"
    if summary.get("nsteps") is not None and n is not None and (not _is_int(summary["nsteps"])
                                                                or int(summary["nsteps"]) != n):
        blocked.append(f"run summary nsteps {summary['nsteps']} != series step span {n} (A2.1)")
    en, ap = summary.get("audit_enabled"), summary.get("audit_passes")
    why = []
    if en is not True:
        why.append(f"audit_enabled is {en!r}, not true")
    if not _is_int(ap):
        why.append(f"no integer audit_passes ({ap!r})")
    if sched is None:
        why.append("no declared list schedule (run summary nstlist/prune_stride or the --engine-log header)")
    elif sched[0] <= 0 or sched[1] < 0:
        why.append(f"invalid list schedule nstlist={sched[0]} prune={sched[1]}")
    if n is None:
        why.append("no step span")
    B = None
    if sched is not None and sched[0] > 0 and sched[1] >= 0 and n is not None:
        B = boundary_count(n, sched[0], sched[1])
        if _is_int(ap) and int(ap) < B:
            why.append(f"audit_passes {int(ap)} < {B} list boundaries (missing, thinned or partial audit)")
    lit6 = [f for f in lit if LITERAL_FEEDS[f] == "H6_audit_coverage"]
    if lit6:
        why.append(f"{lit6} hard-coded in the engine binary (A2.2)")
    h6 = dict(status="NOT-RUN" if why else "PASS", audit_enabled=en, audit_passes=ap, n_steps=n,
              nstlist=None if sched is None else sched[0], prune_stride=None if sched is None else sched[1],
              schedule_source=src, boundaries_required=B, why=why or None)
    return dict(blocked=blocked, rows={"H6_audit_coverage": h6, "H7_literal_fields": h7}, info=info, literal=lit)


def apply_a2(rows, a2):
    """D17/D18 demotions: a hard-condition row that would PASS becomes NOT-RUN; FAIL rows are never touched."""
    def demote(k, reason):
        r = rows.get(k)
        if r is not None and (r["status"] == "PASS" or r.get("a2_why")):
            r["status"] = "NOT-RUN"
            r.setdefault("a2_why", []).append(reason)
    if rows["H6_audit_coverage"]["status"] != "PASS":
        for k in ("H3_overflow_flags", "H4_missed_pairs"):
            demote(k, "A2.1: audit coverage (H6) not established; kFlagListStale and missed_pairs come only "
                      "from the engine's list audit")
    for f in a2["literal"]:
        if LITERAL_FEEDS[f] != "H6_audit_coverage":
            demote(LITERAL_FEEDS[f], f"A2.2: '{f}' is a string constant in the engine binary")


def series_window(cols, t_from):
    _, t = scol(cols, "Time")
    return t >= t[0] + t_from - 1e-9


G1_NVE_STEPS = 50000        # 6.2: 100 ps at dt 0.002; AA-V2: 25,000 at 0.004
G1_NVT_MIN_STEPS = 260000   # 6.3/6.4: 20 ps discard + 500 ps; AA-V2: 130,000 at 0.004


def g1_protocol(cols, ens, summary, dt=0.002, npme=1):
    """Run length, cadence and identity. AA-V2 (R6): the same physical times at dt 0.004, energies every 0.2 or 0.4 ps
    there; the run summary must name the PME interval (npme > 1) and the repartitioned masses (dt 0.004)."""
    blocked = []
    if npme not in (1, 2) or not any(abs(dt - d) < 1e-12 for d in (0.002, 0.004)):
        return [f"dt {dt} with npme {npme} is no AA-V2 mode"]
    n_nve, n_nvt = int(round(G1_NVE_STEPS * 0.002 / dt)), int(round(G1_NVT_MIN_STEPS * 0.002 / dt))
    if (npme > 1 or (summary or {}).get("npme") is not None) and (not _is_int((summary or {}).get("npme"))
                                                                  or int(summary["npme"]) != npme):
        blocked.append(f"run summary npme {(summary or {}).get('npme')} is not {npme}")
    hmr = (summary or {}).get("hmr")
    if dt > 0.003 and not (hmr is True or isinstance(hmr, (int, float)) and hmr > 1):
        blocked.append(f"run summary hmr {hmr!r}: dt 0.004 needs repartitioned masses")
    _, t = scol(cols, "Time")
    _, st = scol(cols, "Step")
    if t is None or len(t) < 3:
        return ["engine series lacks a Time column with >= 3 frames"]
    if st is not None:
        ds = np.diff(st)
        if not (np.all(ds == 100) or dt > 0.003 and np.all(ds == 50)):
            blocked.append(f"energy series cadence is not 100 steps (6.1): {sorted(set(ds.tolist()))[:5]}")
    elif np.any(np.abs(np.diff(t) - 0.2) > 1e-6):
        blocked.append("energy series cadence is not 0.2 ps = 100 steps (6.1)")
    # D16: spans are counted in steps (the Step column); Time is the fallback, to 1e-6 relative
    if st is not None:
        nst = int(round(float(st[-1] - st[0])))
        if ens == "nve" and nst != n_nve:
            blocked.append(f"G1-NVE must span {n_nve:,} steps = 100 ps (6.2): {nst} steps")
        if ens in ("nvt", "npt") and nst < n_nvt:
            blocked.append(f"G1-{ens.upper()} must run >= 500 ps after a 20 ps discard (6.3/6.4): {nst} steps")
    else:
        span = float(t[-1] - t[0])
        if ens == "nve" and abs(span - 100.0) > 1e-6 * 100.0:
            blocked.append(f"G1-NVE must span 50,000 steps = 100 ps (6.2): {span:.6f} ps")
        if ens in ("nvt", "npt") and span < 520.0 * (1.0 - 1e-6):
            blocked.append(f"G1-{ens.upper()} must run >= 500 ps after a 20 ps discard (6.3/6.4): {span:.3f} ps")
    # D16: dt identity at float32, the precision in which the engine and stock's update paths integrate
    if summary and summary.get("dt") is not None and np.float32(float(summary["dt"])) != np.float32(dt):
        blocked.append(f"dt {summary['dt']} is not {dt} at float32 (D16)")
    if dt > 0.003 and (not summary or summary.get("dt") is None):
        blocked.append("run summary has no dt")
    return blocked


def settle_dev(S, x, H):
    st = np.asarray(S["settles"])[:, 0]
    par = np.asarray(S["settle_par"], float)
    doh = par[:, 0] if len(par) == len(st) else np.full(len(st), par[0, 0])
    dhh = par[:, 1] if len(par) == len(st) else np.full(len(st), par[0, 1])
    Hinv = np.linalg.inv(H)
    d1 = np.linalg.norm(O.min_image(x[st + 1] - x[st], H, Hinv), axis=1)
    d2 = np.linalg.norm(O.min_image(x[st + 2] - x[st], H, Hinv), axis=1)
    d3 = np.linalg.norm(O.min_image(x[st + 2] - x[st + 1], H, Hinv), axis=1)
    r = np.concatenate([np.abs(d1 - doh) / doh, np.abs(d2 - doh) / doh, np.abs(d3 - dhh) / dhh])
    xmax = float(np.max(np.abs(x[np.concatenate([st, st + 1, st + 2])])))
    floor = float(2.0 * math.sqrt(3.0) * 0.5 * np.spacing(np.float32(xmax)) / float(np.min(doh)))
    return dict(max=float(r.max()), rms=float(np.sqrt(np.mean(r * r))), float32_floor=floor)


def lincs_dev(S, x, H):
    """D19: FP64 |r_c / b_c - 1| over the LINCS constraints (stock cconerr), minimum image; per-frame RMS and max."""
    c = np.asarray(S["cons"], int)
    b = np.asarray(S["cons_par"], float).reshape(len(c), -1)[:, 0]
    Hinv = np.linalg.inv(H)
    r = np.linalg.norm(O.min_image(x[c[:, 1]] - x[c[:, 0]], H, Hinv), axis=1)
    d = np.abs(r / b - 1.0)
    xmax = float(np.max(np.abs(x[c.ravel()])))
    floor = float(2.0 * math.sqrt(3.0) * 0.5 * np.spacing(np.float32(xmax)) / float(np.min(b)))
    return dict(rms=float(np.sqrt(np.mean(d * d))), max=float(d.max()), float32_floor=floor)


# ---------------------------------------------------------------------------------------------------------------
# G1 (section 6).
# ---------------------------------------------------------------------------------------------------------------
def cmd_g1(a):
    ens, system = a.ensemble, a.system
    dt, npme = float(getattr(a, "dt", None) or 0.002), int(getattr(a, "npme", None) or 1)
    S = G.load_system(a.top, a.water_only)
    blocked = []
    if S["natoms"] != EXPECTED[system]["natoms"]:
        blocked.append(f"topology natoms {S['natoms']} != {EXPECTED[system]['natoms']} ({system})")
    if O.ndof(S) != EXPECTED[system]["ndof"]:
        blocked.append(f"topology N_dof {O.ndof(S)} != {EXPECTED[system]['ndof']}")
    natoms = int(S["natoms"])
    n_lincs = len(S["cons"])
    cols = read_series(a.engine_series)
    summary = json.loads(Path(a.engine_summary).read_text()) if a.engine_summary else {}
    if summary.get("natoms") is not None and int(summary["natoms"]) != natoms:
        blocked.append(f"engine natoms {summary['natoms']} != {natoms}")
    blocked += g1_protocol(cols, ens, summary, dt, npme)
    rows = hard_conditions(summary, cols, system)
    a2 = audit_evidence(summary, ens, step_span(cols, dt), getattr(a, "engine_log", None),
                        getattr(a, "engine_bin", None))
    blocked += a2["blocked"]
    rows.update(a2["rows"])
    apply_a2(rows, a2)
    legs = parse_legs(a.stock_leg, a.grid, a.rc, dt, npme, n_lincs > 0)
    obs = "Total Energy" if ens == "nve" else "Conserved En."
    used, stock_info = [], []
    for leg in legs:
        s, e = edr_series(leg["edr"], [obs, "Temperature", "Constr. rmsd", "Pressure", "Volume"])
        info = dict(leg_id=leg["leg_id"], exec_idx=leg["exec_idx"], qualification=leg["qualification"],
                    edr_sha256=leg["edr_sha256"], n_frames=len(s["Time"]), ensemble_ok=ensemble_matches(ens, e))
        if not info["ensemble_ok"]:
            blocked.append(f"stock leg {leg['leg_id']} EDR terms do not match ensemble {ens}")
        elif s[obs] is None or len(s["Time"]) < 3:
            info["skipped"] = f"no '{obs}' series with >= 3 frames"
        elif leg["qualification"]["qualifies"]:
            b, rr = ols(s["Time"], s[obs])
            info.update(slope=b, D=b / natoms, resid_rms=rr)
            used.append((leg, s))
        else:
            info["skipped"] = "not at the TPR rc/grid (9.2, D3)" if not leg["qualification"]["mode_mismatch"] else \
                "another mode: " + "; ".join(leg["qualification"]["mode_mismatch"])
        stock_info.append(info)
    _, t = scol(cols, "Time")
    _, ys = scol(cols, obs)
    _, T = scol(cols, "Temperature")
    desc = {}
    if blocked or ys is None or T is None:
        if ys is None or T is None:
            blocked.append(f"engine series lacks '{obs}' or 'Temperature'")
        rec = dict(_meta=meta(a.argv), gate=f"G1-{ens.upper()}", system=system, blocked=blocked, rows=rows,
                   stock_legs=stock_info, verdict="BLOCKED")
        write_receipt(a.out, rec)
        print(json.dumps(dict(verdict="BLOCKED", blocked=blocked), indent=1))
        return EXIT["BLOCKED"]
    b_e, rms_e = ols(t, ys)
    D_e = b_e / natoms
    if used:
        b_s, rms_s = pooled_slope([(s["Time"], s[obs]) for _, s in used])
        D_s, d_label = b_s / natoms, "stock"
    else:
        rms_s, D_s, d_label = None, None, "fallback"
    if ens == "nve":
        Ds = D_s if D_s is not None else DRIFT_FALLBACK
        lim = max(2.0 * abs(Ds), 5e-5)
        rows["N1_drift"] = dict(status="PASS" if abs(D_e) <= lim and abs(D_e) <= 5e-4 else "FAIL", D_engine=D_e,
                                D_stock=Ds, label=d_label, limit=min(lim, 5e-4), per_ns_engine=D_e * 1e3)
        if rms_s is None:
            rows["N2_sigmaE"] = dict(status="NOT-RUN", why="no qualifying stock NVE leg (no fallback for N2)")
            rows["N3_meanT"] = dict(status="NOT-RUN", why="no qualifying stock NVE leg (no fallback for N3)")
        else:
            lim2 = 1.5 * rms_s + 0.5
            rows["N2_sigmaE"] = dict(status="PASS" if rms_e <= lim2 else "FAIL", sigma_engine=rms_e,
                                     sigma_stock=rms_s, limit=lim2)
            Ts = float(np.mean(np.concatenate([s["Temperature"] for _, s in used])))
            rows["N3_meanT"] = dict(status="PASS" if abs(float(np.mean(T)) - Ts) <= 1.0 else "FAIL",
                                    T_engine=float(np.mean(T)), T_stock=Ts, limit=1.0)
    else:
        w = series_window(cols, 20.0)
        Tp = T[w]
        rows["T1_meanT"] = dict(status="PASS" if abs(float(Tp.mean()) - REF_T) <= 0.5 else "FAIL",
                                T_mean=float(Tp.mean()), limit=0.5, n=int(w.sum()))
        if ens == "nvt":
            ratio = float(Tp.std(ddof=1)) / (REF_T * math.sqrt(2.0 / EXPECTED[system]["ndof"]))
            rows["T2_sigmaT"] = dict(status="PASS" if 0.85 <= ratio <= 1.15 else "FAIL", ratio=ratio,
                                     sigma_T=float(Tp.std(ddof=1)), band=[0.85, 1.15])
            Ds = D_s if D_s is not None else DRIFT_FALLBACK
            lim = max(2.0 * abs(Ds), 5e-5)
            rows["T3_drift"] = dict(status="PASS" if abs(D_e) <= lim and abs(D_e) <= 5e-4 else "FAIL",
                                    D_engine=D_e, D_stock=Ds, label=d_label, limit=min(lim, 5e-4))
        else:
            _, P = scol(cols, "Pressure")
            _, V = scol(cols, "Volume")
            if P is None or V is None:
                rows["P1_meanP"] = dict(status="NOT-RUN", why="engine series lacks Pressure/Volume")
            else:
                Pm = float(P[w].mean())
                rows["P1_meanP"] = dict(status="PASS" if abs(Pm - 1.0) <= 15.0 else "FAIL", P_mean=Pm, limit=15.0)
                Vp = V[w]
                h = len(Vp) // 2
                drift_v = abs(float(Vp[h:].mean() - Vp[:h].mean())) / float(Vp.mean())
                rows["P3_volume"] = dict(status="PASS" if drift_v <= 0.005 else "FAIL", rel_change=drift_v,
                                         limit=0.005)
                kap = a.compressibility * 1e-5
                vm = float(Vp.mean()) * 1e-27
                desc["volume_fluct_ratio"] = (float(Vp.std(ddof=1)) / float(Vp.mean())) / math.sqrt(
                    KB_J * float(Tp.mean()) * kap / vm)
            if D_s is None:
                rows["P2_drift"] = dict(status="INCONCLUSIVE", D_engine=D_e,
                                        why="no qualifying stock NPT leg (spec 6.4: no fallback)")
            else:
                lim = max(2.0 * abs(D_s), 1e-4)
                rows["P2_drift"] = dict(status="PASS" if abs(D_e) <= lim and abs(D_e) <= 1e-3 else "FAIL",
                                        D_engine=D_e, D_stock=D_s, limit=min(lim, 1e-3))
        # T4 (D4, D19) and T5 (D13, D20), also for NPT (P4)
        eng_frames = []
        if a.engine_trr:
            eng_frames = [fr for fr in G.read_trr_any(a.engine_trr) if fr["natoms"] == natoms]
        stock_frames = []
        for p in a.stock_step1 or []:
            frs = G.read_trr_any(p)
            if len(frs) >= 2 and frs[1]["natoms"] == natoms:
                stock_frames.append((p, _sha256_file(p), frs[1]))
        if n_lincs == 0:
            rows["T4_lincs"] = dict(status="N/A", why="no LINCS constraints")
        else:
            _, R = scol(cols, "Constr. rmsd")
            vals = []
            for leg, s in used:
                if s["Constr. rmsd"] is not None and np.any(s["Constr. rmsd"] != 0.0):
                    ws = s["Time"] >= s["Time"][0] + 20.0 - 1e-9
                    vals.append(s["Constr. rmsd"][ws])
            rs, rlabel = (float(np.mean(np.concatenate(vals))), "stock") if vals else (RMSD_FALLBACK, "fallback")
            if R is None:
                ser = dict(status="NOT-RUN", why="engine series lacks Constr. rmsd")
            elif float(np.ptp(R[w])) == 0.0:
                ser = dict(status="NOT-RUN", structural=True, value=float(R[w][0]),
                           why="engine Constr. rmsd is one value over the T4 window (D19 structural)")
            else:
                lim = max(2.0 * rs, 1e-5)
                rm, rx = float(R[w].mean()), float(R[w].max())
                ser = dict(status="PASS" if rm <= lim and rx <= 3e-5 else "FAIL", mean_engine=rm, max_engine=rx,
                           stock=rs, label=rlabel, limit_mean=lim, limit_max=3e-5)
            t_lo = float(t[0]) + 20.0 - 1e-6
            o_eng = [dict(step=int(fr["step"]), time=float(fr["time"]), **lincs_dev(S, fr["x"], fr["box"]))
                     for fr in eng_frames if float(fr["time"]) >= t_lo]
            o_stk = [dict(trr=p, trr_sha256=h, step=int(fr["step"]), **lincs_dev(S, fr["x"], fr["box"]))
                     for p, h, fr in stock_frames]
            ors, olabel = (float(np.mean([d["rms"] for d in o_stk])), "stock_step1") if o_stk else (RMSD_FALLBACK,
                                                                                                   "fallback")
            if len(o_eng) < 3:
                orc = dict(status="NOT-RUN", why=f"{len(o_eng)} engine trr frames at t >= t0 + 20 ps (>= 3 required,"
                                                 f" D19)", frames=o_eng, stock=ors, label=olabel)
            else:
                olim = max(2.0 * ors, 1e-5)
                om, ox = float(np.mean([d["rms"] for d in o_eng])), float(max(d["rms"] for d in o_eng))
                orc = dict(status="PASS" if om <= olim and ox <= 3e-5 else "FAIL", mean_rms=om, max_rms=ox, stock=ors,
                           label=olabel, limit_mean=olim, limit_max=3e-5,
                           max_constraint_dev=float(max(d["max"] for d in o_eng)), frames=o_eng, stock_frames=o_stk)
            if "FAIL" in (ser["status"], orc["status"]):
                st4 = "FAIL"
            elif orc["status"] == "PASS" and (ser["status"] == "PASS" or ser.get("structural")):
                st4 = "PASS"
            else:
                st4 = "NOT-RUN"
            rows["T4_lincs"] = dict(status=st4, basis="oracle+series" if ser["status"] == "PASS" else "oracle",
                                    series=ser, oracle=orc, **{k: ser[k] for k in ("mean_engine", "max_engine", "stock",
                                                                                   "label", "limit_mean", "limit_max")
                                                                if k in ser})
        stock_dev = [dict(trr=p, trr_sha256=h, step=fr["step"], **settle_dev(S, fr["x"], fr["box"]))
                     for p, h, fr in stock_frames]
        eng_dev = [dict(step=fr["step"], **settle_dev(S, fr["x"], fr["box"])) for fr in eng_frames]
        n_pos = sum(1 for d in eng_dev if int(d["step"]) > 0)
        if n_pos < 3:
            rows["T5_settle"] = dict(status="NOT-RUN", why=f"{n_pos} engine trr frames with step > 0 (>= 3 required,"
                                                           f" D20)", engine_frames=eng_dev)
        elif not stock_dev:
            rows["T5_settle"] = dict(status="NOT-RUN", why="no AA-M0 step-1 frames (no fallback for T5)")
        else:
            sv = max(d["max"] for d in stock_dev)
            lim = min(1e-5, max(3.0 * sv, 2e-6))
            ev = max(d["max"] for d in eng_dev)
            rows["T5_settle"] = dict(status="PASS" if ev <= lim else "FAIL", engine_max=ev, stock_max=sv, limit=lim,
                                     engine_frames=eng_dev, stock_frames=stock_dev)
    desc["D_engine_production_window"] = ols(t[series_window(cols, 20.0)], ys[series_window(cols, 20.0)])[0] / natoms
    if ens != "nve":
        desc["T_sigma"] = float(T[series_window(cols, 20.0)].std(ddof=1))
    if ens == "nvt" and len(used) > 0:
        desc["stock_per_leg_D"] = [i.get("D") for i in stock_info if "D" in i]
    v = verdict(rows, blocked)
    rec = dict(_meta=meta(a.argv), gate=f"G1-{ens.upper()}", system=system, observable=obs, natoms=natoms,
               mode=dict(dt=dt, npme=npme),
               engine_series=dict(path=str(a.engine_series), sha256=_sha256_file(a.engine_series), n=len(t),
                                  t0=float(t[0]), t1=float(t[-1])),
               engine_summary=dict(path=a.engine_summary, sha256=_sha256_file(a.engine_summary)
                                   if a.engine_summary else None, track=summary.get("GMX5X_AA_TRACK")),
               stock_legs=stock_info, addendum2=a2["info"], rows=rows, descriptive=desc, blocked=blocked,
               verdict=v)
    write_receipt(a.out, rec)
    print(json.dumps(dict(verdict=v, rows={k: r["status"] for k, r in rows.items()}), indent=1))
    return EXIT[v]


# ---------------------------------------------------------------------------------------------------------------
# Molecules: whole along bonds (D8), COM scaling (7.2 start), solute Rg / trans.
# ---------------------------------------------------------------------------------------------------------------
def bond_edges(S, atoms=None):
    e = [tuple(map(int, p)) for p in np.asarray(S["bonds"]).reshape(-1, 2)]
    e += [tuple(map(int, p)) for p in np.asarray(S["cons"]).reshape(-1, 2)]
    for o in np.asarray(S["settles"])[:, 0]:
        e += [(int(o), int(o) + 1), (int(o), int(o) + 2)]
    if atoms is not None:
        keep = set(int(i) for i in atoms)
        e = [p for p in e if p[0] in keep and p[1] in keep]
    return e


def bfs_tree(n, edges, roots):
    """(child, parent) pairs in BFS order from each root; raises if a molecule is not connected."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    seen = np.zeros(n, bool)
    order = []
    for r in roots:
        if seen[r]:
            continue
        seen[r] = True
        q = [r]
        while q:
            i = q.pop(0)
            for j in adj[i]:
                if not seen[j]:
                    seen[j] = True
                    order.append((j, i))
                    q.append(j)
    if not seen.all():
        raise ValueError(f"{int((~seen).sum())} atoms not reached along bonds")
    return order


def make_whole(x, box_diag, order):
    """x (..., n, 3) with a rectangular box (..., 3): each child placed at the minimum image of its parent."""
    xw = np.array(x, dtype=np.float64, copy=True)
    L = np.asarray(box_diag, float)[..., None, :]
    for j, i in order:
        d = xw[..., j, :] - xw[..., i, :]
        d -= L[..., 0, :] * np.round(d / L[..., 0, :])
        xw[..., j, :] = xw[..., i, :] + d
    return xw


def _rect(H):
    H = np.asarray(H, float)
    if np.any(H[~np.eye(3, dtype=bool)] != 0.0):
        raise ValueError("triclinic box: this tool handles rectangular boxes only")
    return np.diag(H).copy()


def dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(-1), (v * w).sum(-1)))


def solute_observables(xs, boxes, mass, order):
    """xs (F, 35, 3): per-frame Rg (35 atoms, mass-weighted), heavy-atom Rg, pooled trans fraction and per-dihedral
    trans indicators, after making each frame whole (D8)."""
    xw = make_whole(xs, np.array([_rect(b) for b in boxes]), order)
    m = np.asarray(mass, float)

    def rg(sel):
        mm = m[sel]
        c = (xw[:, sel] * mm[None, :, None]).sum(1) / mm.sum()
        return np.sqrt(((xw[:, sel] - c[:, None]) ** 2 * mm[None, :, None]).sum((1, 2)) / mm.sum())

    allat = np.arange(xw.shape[1])
    heavy = np.array([i for i in allat if m[i] > 2.0])
    phi = np.stack([dihedral(xw[:, i], xw[:, j], xw[:, k], xw[:, l]) for i, j, k, l in BACKBONE], 1)
    tr = np.abs(phi) >= 120.0
    return dict(rg=rg(allat), rg_heavy=rg(heavy), trans_frame=tr.mean(1), trans_per_dihedral=tr.mean(0))


def read_xtc(path, keep=None):
    sys.modules.setdefault("rdkit", None)  # MDAnalysis treats rdkit as optional; the local build targets NumPy 1.x
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile  # noqa: E402
    xs, boxes, ts, steps, prec = [], [], [], [], None
    with XTCFile(str(path), "r") as f:
        for fr in f:
            x = np.asarray(fr.x, dtype=np.float32)
            xs.append(x if keep is None else x[keep])
            boxes.append(np.asarray(fr.box, dtype=np.float32))
            ts.append(float(fr.time))
            steps.append(int(fr.step))
            prec = float(fr.prec)
    return dict(x=np.array(xs), box=np.array(boxes), t=np.array(ts), step=np.array(steps), prec=prec)


def mdanalysis_version():
    sys.modules.setdefault("rdkit", None)
    import MDAnalysis  # noqa: E402
    return MDAnalysis.__version__


def cmd_g2_start(a):
    frs = G.read_trr_any(a.trr)
    fr = frs[a.frame]
    if fr["precision"] != 4 or fr.get("v") is None:
        raise SystemExit("need a float32 trr frame with velocities (the M0 NVT start state, s0.trr frame 0)")
    S = G.load_system(a.top, False)
    if fr["natoms"] != S["natoms"] or S["natoms"] != EXPECTED["ddao"]["natoms"]:
        raise SystemExit("G2-NVT start is DDAO (21,089 atoms)")
    x32 = np.asarray(fr["x"], np.float32)
    v32 = np.asarray(fr["v"], np.float32)
    H32 = np.asarray(fr["box"], np.float32)
    Lm0 = _rect(H32.astype(np.float64))
    s = L_CHTC / Lm0
    molid = np.asarray(S["molid"])
    roots = [int(np.where(molid == k)[0][0]) for k in np.unique(molid)]
    order = bfs_tree(S["natoms"], bond_edges(S), roots)
    xw = make_whole(x32.astype(np.float64), Lm0, order)
    m = np.asarray(S["mass"], float)
    nm = int(molid.max()) + 1
    msum = np.bincount(molid, weights=m, minlength=nm)
    com = np.stack([np.bincount(molid, weights=m * xw[:, d], minlength=nm) for d in range(3)], 1) / msum[:, None]
    shift = (s[None, :] - 1.0) * com
    xn = (xw + shift[molid]).astype(np.float32)
    Hn = np.diag(np.full(3, L_CHTC)).astype(np.float32)
    if not np.all(np.diag(Hn).astype(np.float64) == L_CHTC):
        raise SystemExit("L_CHTC is not float32-exact")
    # intramolecular geometry change from the float32 rounding of the new positions (descriptive)
    dev = []
    for i, j in order:
        d0 = np.linalg.norm(xw[i] - xw[j])
        d1 = np.linalg.norm(xn[i].astype(np.float64) - xn[j].astype(np.float64))
        dev.append(abs(d1 - d0) / d0)
    com_n = np.stack([np.bincount(molid, weights=m * xn[:, d].astype(np.float64), minlength=nm)
                      for d in range(3)], 1) / msum[:, None]
    com_err = float(np.max(np.abs(com_n - s[None, :] * com)))
    prefix = Path(a.out_prefix)
    outs = {}
    trr = Path(f"{prefix}.trr")
    G._refuse(trr)
    O.write_trr(trr, xn, Hn, v=v32, step=0, t=0.0)
    back = O.read_trr(trr)[0]
    if not (np.array_equal(back["x"], xn.astype(np.float64)) and np.array_equal(back["v"], v32.astype(np.float64))
            and np.array_equal(back["box"], Hn.astype(np.float64))):
        raise SystemExit("trr float32 round trip failed")
    outs["trr"] = dict(path=str(trr), sha256=_sha256_file(trr))
    for key, arr in (("x", xn), ("v", v32), ("box", Hn)):
        p = Path(f"{prefix}_{key}.f32")
        G._refuse(p)
        O.write_raw(p, arr, "<f4")
        outs[key] = dict(path=str(p), sha256=_sha256_file(p))
    gro = Path(f"{prefix}.gro")
    tmpl = [f"{(int(molid[k]) + 1) % 100000:5d}{S['resnames'][k]:<5s}{S['names'][k]:>5s}" for k in range(S["natoms"])]
    G._refuse(gro)
    # D15 (Addendum 1 A1.4): checked write; the exact trr and raw dumps above are the engine inputs either way
    outs["gro"] = G.write_gro_checked(gro, xn, Hn, tmpl,
                                      title="aa_dyn_score g2-start (COM-scaled to the CHTC box; x only)")
    rec = dict(_meta=meta(a.argv), input=dict(trr=str(a.trr), trr_sha256=_sha256_file(a.trr), frame=a.frame,
                                             step=fr["step"], frame_x32_sha256=G.frame_sha(x32, H32)),
               L_M0=Lm0, L_CHTC=L_CHTC, scale=s, n_molecules=nm, max_com_shift_nm=float(np.abs(shift).max()),
               com_scaling_max_err_nm=com_err, intramolecular_rel_change_max=float(max(dev)),
               velocities_bitwise_unchanged=True, frame_x32_sha256=G.frame_sha(xn, Hn), outputs=outs)
    write_receipt(Path(f"{prefix}_receipt.json"), rec)
    print(json.dumps(G._jsonable(dict(scale=s, com_err=com_err, rel_change_max=max(dev),
                                      frame_x32_sha256=rec["frame_x32_sha256"], gro_written=outs["gro"]["written"],
                                      gro_prec=outs["gro"]["prec"])), indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# G2 (section 7).
# ---------------------------------------------------------------------------------------------------------------
def _prior(a):
    if not getattr(a, "prior_receipt", None):
        return None
    p = json.loads(Path(a.prior_receipt).read_text())
    if p.get("attempt", 1) >= 2:
        raise SystemExit("7.1: an INCONCLUSIVE observable may be extended once only")
    return p


def _apply_prior(rows, prior, prod_ps, blocked):
    """7.1 extension rule: rows decided in attempt 1 keep that verdict; INCONCLUSIVE rows are re-scored once."""
    if prior is None:
        return 1
    for k, r in rows.items():
        pr = prior["rows"].get(k)
        if pr is None:
            continue
        r["attempt1"] = dict(status=pr["status"], production_ps=prior.get("production_ps", {}).get(k))
        p1 = prior.get("production_ps", {}).get(k)
        if pr["status"] in ("PASS", "FAIL"):
            r["status"] = pr["status"]
            r["kept_from_attempt1"] = True
        elif p1 and prod_ps.get(k) and prod_ps[k] > 2.0 * p1 + 1e-6:
            blocked.append(f"{k}: extension {prod_ps[k]:.1f} ps > 2x attempt 1 ({p1:.1f} ps)")
    return 2


def cmd_g2_nvt(a):
    S = G.load_system(a.top, False)
    blocked, rows, prod_ps, desc = [], {}, {}, {}
    if S["natoms"] != EXPECTED["ddao"]["natoms"]:
        blocked.append("G2-NVT is DDAO only")
    prior = _prior(a)
    cols = read_series(a.engine_series)
    summary = json.loads(Path(a.engine_summary).read_text()) if a.engine_summary else {}
    hc = hard_conditions(summary, cols, "ddao")
    for k, r in hc.items():
        if r["status"] == "FAIL":
            blocked.append(f"hard condition {k} failed")
    box = summary.get("box")
    if box is None:
        rows["Z_box_identity"] = dict(status="NOT-RUN", why="engine summary lacks 'box' (must be the CHTC box)")
    elif not np.all(np.float32(np.asarray(box, float)) == np.float32(L_CHTC)):
        blocked.append(f"engine box {box} is not the CHTC box {L_CHTC}")
    if a.start_receipt and summary.get("start_frame_x32_sha256") != json.loads(
            Path(a.start_receipt).read_text())["frame_x32_sha256"]:
        blocked.append("engine start frame is not the g2-start frame (start_frame_x32_sha256)")
    _, t = scol(cols, "Time")
    _, st = scol(cols, "Step")
    if st is not None and (np.any(np.diff(st) > 1000) or len(set(np.diff(st).tolist())) != 1):
        blocked.append("engine energy series must be written at a fixed interval of <= 1000 steps (7.2)")
    w = series_window(cols, a.discard_ps)
    span = float(t[w][-1] - t[w][0]) if w.sum() > 1 else 0.0
    dts = float(np.median(np.diff(t)))
    k2 = int(round(2.0 / dts)) if dts > 0 else 0
    for name, ref in G2_LOG_ROWS.items():
        _, y = scol(cols, name)
        prod_ps[name] = span
        if y is None:
            rows[name] = dict(status="NOT-RUN", why=f"engine series lacks '{name}'")
            continue
        if span < 2000.0 - 1e-6:
            rows[name] = dict(status="NOT-RUN", why=f"production {span:.1f} ps < 2 ns (7.2)")
            continue
        yp = y[w]
        bs = block_se(yp)
        g2 = max(1.0, stat_ineff(yp[::k2])) if k2 >= 1 and abs(k2 * dts - 2.0) < 1e-6 else None
        if g2 is None:
            rows[name] = dict(status="NOT-RUN", why=f"series interval {dts} ps does not divide 2 ps")
            continue
        h = half_last_digit6(ref["ref"])
        se_ref = math.sqrt((ref["sigma_snap"] * math.sqrt(g2 / N_CHTC_FRAMES)) ** 2 + (h / math.sqrt(3.0)) ** 2)
        dlt = bs["mean"] - ref["ref"]
        row = dict(engine_mean=bs["mean"], ref=ref["ref"], delta=dlt, se_engine=bs["se"], se_ref=se_ref, g=bs["g"],
                   g2=g2, block_len=bs["block_len"], n=bs["n"], limit=ref["delta"])
        if not bs["valid"]:
            row.update(status="INCONCLUSIVE", why="block rule 10 x >= 5g not met (7.1: extend once)")
        else:
            se = math.sqrt(bs["se"] ** 2 + se_ref ** 2)
            row.update(status=tost(dlt, se, ref["delta"]), se_comb=se)
        rows[name] = row
    for name, ref in CHTC_AVG.items():
        _, y = scol(cols, name)
        if y is not None and name not in G2_LOG_ROWS and w.sum() > 0:
            desc[name] = dict(engine_mean=float(y[w].mean()), chtc=ref, delta=float(y[w].mean()) - ref)
    _, T = scol(cols, "Temperature")
    if T is not None and w.sum() > 1:
        desc["sigma_T"] = float(T[w].std(ddof=1))
    # solute rows (D8)
    if a.engine_solute_xtc:
        xt = read_xtc(a.engine_solute_xtc)
        if xt["x"].shape[1] != 35:
            blocked.append(f"solute XTC has {xt['x'].shape[1]} atoms (K7 DT2_SOLUTE = 35)")
        else:
            if len(xt["step"]) > 1 and np.any(np.diff(xt["step"]) != 1000):
                blocked.append("solute XTC must be written every 1000 steps (7.2)")
            if not np.all(xt["box"][:, [0, 1, 2], [0, 1, 2]] == np.float32(L_CHTC)):
                blocked.append("solute XTC box is not the CHTC box")
            wx = xt["t"] >= xt["t"][0] + a.discard_ps - 1e-9
            spx = float(xt["t"][wx][-1] - xt["t"][wx][0]) if wx.sum() > 1 else 0.0
            order = bfs_tree(35, bond_edges(S, range(35)), [0])
            ob = solute_observables(xt["x"][wx].astype(np.float64), xt["box"][wx].astype(np.float64),
                                    S["mass"][:35], order)
            for name, series in (("Rg", ob["rg"]), ("trans", ob["trans_frame"])):
                ref = G2_XTC_ROWS[name]
                prod_ps[name] = spx
                if spx < 10000.0 - 1e-6:
                    rows[name] = dict(status="NOT-RUN", why=f"solute production {spx:.1f} ps < 10 ns (7.2)")
                    continue
                bs = block_se(series)
                dlt = bs["mean"] - ref["ref"]
                row = dict(engine_mean=bs["mean"], ref=ref["ref"], delta=dlt, se_engine=bs["se"],
                           se_ref=ref["se_ref"], g=bs["g"], block_len=bs["block_len"], n=bs["n"], limit=ref["delta"])
                if not bs["valid"]:
                    row.update(status="INCONCLUSIVE", why="block rule 10 x >= 5g not met (7.1: extend once)")
                else:
                    se = math.sqrt(bs["se"] ** 2 + ref["se_ref"] ** 2)
                    row.update(status=tost(dlt, se, ref["delta"]), se_comb=se)
                rows[name] = row
            desc["rg_heavy"] = dict(engine_mean=float(ob["rg_heavy"].mean()), chtc=HEAVY_RG_CHTC)
            desc["trans_per_dihedral"] = ob["trans_per_dihedral"].tolist()
            desc["solute_xtc"] = dict(path=str(a.engine_solute_xtc), sha256=_sha256_file(a.engine_solute_xtc),
                                      frames=int(wx.sum()), precision=xt["prec"], mdanalysis=mdanalysis_version())
    else:
        for name in G2_XTC_ROWS:
            rows[name] = dict(status="NOT-RUN", why="no engine solute XTC")
    attempt = _apply_prior(rows, prior, prod_ps, blocked)
    v = verdict(rows, blocked)
    rec = dict(_meta=meta(a.argv), gate="G2-NVT", attempt=attempt, discard_ps=a.discard_ps, production_ps=prod_ps,
               engine_series=dict(path=str(a.engine_series), sha256=_sha256_file(a.engine_series)),
               hard_conditions=hc, rows=rows, descriptive=desc, blocked=blocked, verdict=v)
    write_receipt(a.out, rec)
    print(json.dumps(dict(verdict=v, rows={k: r["status"] for k, r in rows.items()}), indent=1))
    return EXIT[v]


def cmd_g2_npt(a):
    S = G.load_system(a.top, False)
    blocked, rows = [], {}
    if S["natoms"] != EXPECTED["ddao"]["natoms"]:
        blocked.append("G2-NPT is DDAO only (spec 7.3: W7018 has no G2-NPT gate)")
    prior = _prior(a)
    mtot = float(np.sum(S["mass"]))
    cols = read_series(a.engine_series)
    summary = json.loads(Path(a.engine_summary).read_text()) if a.engine_summary else {}
    hc = hard_conditions(summary, cols, "ddao")
    for k, r in hc.items():
        if r["status"] == "FAIL":
            blocked.append(f"hard condition {k} failed")
    legs = parse_legs(a.stock_leg, a.grid, a.rc)
    ref, others = None, []
    for leg in legs:
        s, e = edr_series(leg["edr"], ["Volume"])
        info = dict(leg_id=leg["leg_id"], exec_idx=leg["exec_idx"], qualification=leg["qualification"],
                    edr_sha256=leg["edr_sha256"])
        if s["Volume"] is None or not ensemble_matches("npt", e):
            info["skipped"] = "not an NPT EDR with Volume"
            others.append(info)
            continue
        ws = s["Time"] >= s["Time"][0] + 20.0 - 1e-9
        rho = mtot * AMU_KG / (s["Volume"][ws] * 1e-27)
        bs = block_se(rho)
        info.update(rho_mean=bs["mean"], se=bs["se"], g=bs["g"], n=bs["n"], block_rule_met=bs["valid"])
        if ref is None and leg["qualification"]["qualifies"]:
            ref = info
        else:
            others.append(info)
    _, t = scol(cols, "Time")
    _, V = scol(cols, "Volume")
    w = series_window(cols, a.discard_ps)
    span = float(t[w][-1] - t[w][0]) if w.sum() > 1 else 0.0
    if V is None:
        rows["density"] = dict(status="NOT-RUN", why="engine series lacks Volume")
    elif ref is None:
        rows["density"] = dict(status="NOT-RUN", why="no qualifying AA-M0 DDAO NPT leg (9.2)")
    elif span < 2000.0 - 1e-6:
        rows["density"] = dict(status="NOT-RUN", why=f"production {span:.1f} ps < 2 ns (7.3)")
    else:
        rho_e = mtot * AMU_KG / (V[w] * 1e-27)
        bs = block_se(rho_e)
        dlt = bs["mean"] - ref["rho_mean"]
        lim = 0.004 * ref["rho_mean"]
        row = dict(engine_mean=bs["mean"], ref=ref["rho_mean"], delta=dlt, se_engine=bs["se"], se_ref=ref["se"],
                   g=bs["g"], n=bs["n"], limit=lim, ref_leg=ref["leg_id"], ref_block_rule_met=ref["block_rule_met"])
        if not bs["valid"]:
            row.update(status="INCONCLUSIVE", why="block rule 10 x >= 5g not met (7.1: extend once)")
        else:
            se = math.sqrt(bs["se"] ** 2 + ref["se"] ** 2)
            row.update(status=tost(dlt, se, lim), se_comb=se)
        rows["density"] = row
    attempt = _apply_prior(rows, prior, {"density": span}, blocked)
    v = verdict(rows, blocked)
    rec = dict(_meta=meta(a.argv), gate="G2-NPT", attempt=attempt, discard_ps=a.discard_ps,
               production_ps={"density": span}, total_mass_amu=mtot, reference_leg=ref, other_legs_descriptive=others,
               engine_series=dict(path=str(a.engine_series), sha256=_sha256_file(a.engine_series)),
               hard_conditions=hc, rows=rows, blocked=blocked, verdict=v)
    write_receipt(a.out, rec)
    print(json.dumps(dict(verdict=v, rows={k: r["status"] for k, r in rows.items()}), indent=1))
    return EXIT[v]


RDF_EDGES = np.round(np.arange(0.200, 1.000 + 1e-9, 0.002), 6)


def rdf_from_xtc(path, oidx, t_lo=10.0, t_hi=100.0):
    from scipy.spatial import cKDTree
    xt = read_xtc(path, keep=oidx)
    sel = (xt["t"] - xt["t"][0] >= t_lo - 1e-6) & (xt["t"] - xt["t"][0] < t_hi - 1e-6)
    no = len(oidx)
    shell = 4.0 / 3.0 * math.pi * (RDF_EDGES[1:] ** 3 - RDF_EDGES[:-1] ** 3)
    gsum = np.zeros(len(RDF_EDGES) - 1)
    half = [np.zeros(len(RDF_EDGES) - 1), np.zeros(len(RDF_EDGES) - 1)]
    nhalf = [0, 0]
    t_mid = 0.5 * (t_lo + t_hi)
    n335 = 0
    for k in np.where(sel)[0]:
        L = _rect(xt["box"][k].astype(np.float64))
        xo = np.mod(xt["x"][k].astype(np.float64), L)
        xo[xo >= L] -= np.broadcast_to(L, xo.shape)[xo >= L]
        tree = cKDTree(xo, boxsize=L)
        pr = tree.query_pairs(r=RDF_EDGES[-1], output_type="ndarray")
        d = xo[pr[:, 1]] - xo[pr[:, 0]]
        d -= L * np.round(d / L)
        r = np.sqrt((d * d).sum(1))
        cnt, _ = np.histogram(r, bins=RDF_EDGES)
        gk = 2.0 * cnt * float(np.prod(L)) / (no * (no - 1) * shell)
        gsum += gk
        hk = int(xt["t"][k] - xt["t"][0] >= t_mid - 1e-6)
        half[hk] += gk
        nhalf[hk] += 1
        n335 += int(np.sum(r < 0.335))
    nf = int(sel.sum())
    c = 0.5 * (RDF_EDGES[1:] + RDF_EDGES[:-1])
    rng_ = (c >= 0.24 - 1e-9) & (c <= 1.00 + 1e-9)
    null = None
    if min(nhalf) > 0:
        dh = half[0] / nhalf[0] - half[1] / nhalf[1]
        null = float(np.max(np.abs(dh[rng_])) / math.sqrt(2.0))
    return dict(g=gsum / max(nf, 1), n335=2.0 * n335 / (no * max(nf, 1)), frames=nf, prec=xt["prec"],
                r1_null_half_split=null,
                times=[float(xt["t"][sel][0] - xt["t"][0]), float(xt["t"][sel][-1] - xt["t"][0])] if nf else None)


def first_peak(g):
    c = 0.5 * (RDF_EDGES[1:] + RDF_EDGES[:-1])
    rng = np.where((c >= 0.24 - 1e-9) & (c <= 1.00 + 1e-9))[0]
    k = int(rng[np.argmax(g[rng])])
    idx = np.arange(k - 3, k + 4)
    a2, a1, a0 = np.polyfit(c[idx], g[idx], 2)
    return float(-a1 / (2 * a2)), float(a0 - a1 * a1 / (4 * a2)), float(c[k])


def cmd_g2_rdf(a):
    S = G.load_system(a.top, a.water_only)
    oidx = np.asarray(S["settles"])[:, 0]
    rows, blocked = {}, []
    eng = rdf_from_xtc(a.engine_xtc, oidx)
    if eng["frames"] != 90:
        blocked.append(f"engine frames in [10, 100) ps: {eng['frames']} (90 required at 1 ps)")
    if not a.stock_xtc:
        for k in ("R1", "R2", "R3"):
            rows[k] = dict(status="NOT-RUN", why="stock AA-M0 NVE frames missing (7.4; literature never used)")
        stk = None
    else:
        stk = rdf_from_xtc(a.stock_xtc, oidx)
        if stk["frames"] != 90:
            blocked.append(f"stock frames in [10, 100) ps: {stk['frames']} (90 required)")
        c = 0.5 * (RDF_EDGES[1:] + RDF_EDGES[:-1])
        rng = (c >= 0.24 - 1e-9) & (c <= 1.00 + 1e-9)
        dmax = float(np.max(np.abs(eng["g"][rng] - stk["g"][rng])))
        rows["R1"] = dict(status="PASS" if dmax <= 0.05 else "FAIL", max_abs_dg=dmax, limit=0.05,
                          at_r=float(c[rng][np.argmax(np.abs(eng["g"][rng] - stk["g"][rng]))]))
        re_, ge_, _ = first_peak(eng["g"])
        rs_, gs_, _ = first_peak(stk["g"])
        rows["R2"] = dict(status="PASS" if abs(re_ - rs_) <= 0.003 and abs(ge_ - gs_) <= 0.05 else "FAIL",
                          r_engine=re_, r_stock=rs_, g_engine=ge_, g_stock=gs_, limit_r=0.003, limit_g=0.05)
        rows["R3"] = dict(status="PASS" if abs(eng["n335"] - stk["n335"]) <= 0.05 else "FAIL",
                          n_engine=eng["n335"], n_stock=stk["n335"], limit=0.05)
        if eng["prec"] != stk["prec"]:
            rows["R1"]["note"] = f"XTC precision differs: engine {eng['prec']} vs stock {stk['prec']}"
        rows["R1"]["null_estimate_descriptive"] = dict(
            engine=eng["r1_null_half_split"], stock=stk["r1_null_half_split"],
            how="max over the R1 bins of |g(10-55 ps) - g(55-100 ps)| / sqrt 2, within one run (not gated)")
    v = verdict(rows, blocked)
    rec = dict(_meta=meta(a.argv), gate="G2-RDF", n_oxygen=len(oidx), mdanalysis=mdanalysis_version(),
               engine=dict(path=str(a.engine_xtc), sha256=_sha256_file(a.engine_xtc), frames=eng["frames"],
                           times=eng["times"], prec=eng["prec"]),
               stock=None if stk is None else dict(path=str(a.stock_xtc), sha256=_sha256_file(a.stock_xtc),
                                                    frames=stk["frames"], times=stk["times"], prec=stk["prec"]),
               g_engine=eng["g"], g_stock=None if stk is None else stk["g"], rows=rows, blocked=blocked, verdict=v)
    write_receipt(a.out, rec)
    print(json.dumps(dict(verdict=v, rows={k: r["status"] for k, r in rows.items()}), indent=1))
    return EXIT[v]


def cmd_leg_check(a):
    q = leg_qualification(a.log, a.grid, a.rc, getattr(a, "dt", None) or 0.002, getattr(a, "npme", None) or 1)
    s, e = edr_series(a.edr, ["Total Energy", "Conserved En.", "Temperature", "Pressure", "Volume", "Constr. rmsd"])
    out = dict(qualification=q, edr_sha256=_sha256_file(a.edr), n_frames=len(s["Time"]),
               t=[float(s["Time"][0]), float(s["Time"][-1])] if len(s["Time"]) else None,
               ensemble={k: ensemble_matches(k, e) for k in ("nve", "nvt", "npt")}, terms={})
    for k in ("Total Energy", "Conserved En.", "Temperature", "Pressure", "Volume", "Constr. rmsd"):
        if s[k] is not None and len(s[k]) >= 3:
            out["terms"][k] = dict(mean=float(np.mean(s[k])), sd=float(np.std(s[k], ddof=1)),
                                   slope_per_ps=ols(s["Time"], s[k])[0], all_zero=bool(np.all(s[k] == 0.0)))
    print(json.dumps(G._jsonable(out), indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Self-test.
# ---------------------------------------------------------------------------------------------------------------
def _csv(path, cols):
    keys = list(cols)
    n = len(cols[keys[0]])
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for i in range(n):
            f.write(",".join(repr(float(cols[k][i])) for k in keys) + "\n")


def _log(path, cmd, lines):
    Path(path).write_text("Log file opened\nCommand line:\n  gmx mdrun " + cmd + "\n\n" + "\n".join(lines) + "\n")


def _pg(step, grid, rc, kind="timed with"):
    pre = f"step {step:4d}: " if step is not None else ""
    return f"{pre:<11s}{kind:>10s} pme grid {grid} {grid} {grid}, coulomb cutoff {rc:.3f}" + (
        ": 12.3 M-cycles" if step is not None else "")


def _write_trr_steps(path, H32, frames, steps, dt=0.002):
    """Selftest frames at explicit steps, time = step * float32(dt) (an engine's D16 time stamps)."""
    parts = []
    for k, (xk, st) in enumerate(zip(frames, steps)):
        tmp = Path(str(path) + f".s{k}")
        O.write_trr(tmp, xk, H32, step=int(st), t=float(st * np.float32(dt)))
        parts.append(tmp.read_bytes())
        tmp.unlink()
    Path(path).write_bytes(b"".join(parts))


def _hbond_project(S, x, H):
    """Selftest geometry: the LINCS constraints put exactly at their lengths (oracle shake_exact, FP64)."""
    c = np.asarray(S["cons"], int)
    b = np.asarray(S["cons_par"], float).reshape(len(c), -1)[:, 0]
    xn = O.shake_exact(x, x.copy(), np.asarray(S["mass"], float), c[:, 0], c[:, 1], b, H)[0]
    return xn


def cmd_selftest(a):
    out_dir = Path(a.out)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    res = {}
    rng = np.random.default_rng(20261220)

    def rec(k, ok, **kw):
        res[k] = dict(ok=bool(ok), **kw)
        print(f"[{'PASS' if ok else 'FAIL'}] {k} {json.dumps(G._jsonable(kw))[:300]}")

    inp = Path(a.inputs)
    top = str(inp / "SURF74__q0__pH4p8-AA.top")
    S = G.load_system(top, False)
    Sw = G.load_system(top, True)
    # X1/X2: XTC reader and D8 reproduce the pinned CHTC solute references exactly
    xtc = Path(a.chtc_xtc)
    if xtc.is_file():
        xt = read_xtc(xtc)
        npy = xtc.parent / "aa_mol_xyz.npy"
        if npy.is_file():
            rec("X1_xtc_reader_bitwise", np.array_equal(xt["x"].astype(np.float64), np.load(npy)),
                frames=len(xt["t"]))
        order = bfs_tree(35, bond_edges(S, range(35)), [0])
        ob = solute_observables(xt["x"].astype(np.float64), xt["box"].astype(np.float64), S["mass"][:35], order)
        b1, b2 = block_se(ob["rg"]), block_se(ob["trans_frame"])
        got = [round(b1["mean"], 6), round(b1["se"], 6), round(b2["mean"], 6), round(b2["se"], 6),
               round(float(ob["rg_heavy"].mean()), 6)]
        rec("X2_chtc_solute_refs_exact", got == [0.388651, 0.003225, 0.580634, 0.020302, 0.384615], got=got)
        # X3: making whole is invariant to box-vector moves of single atoms
        xb = xt["x"][:50].astype(np.float64).copy()
        xb[:, 7, 0] += L_CHTC
        xb[:, 30, 1] -= L_CHTC
        ob2 = solute_observables(xb, xt["box"][:50].astype(np.float64), S["mass"][:35], order)
        rec("X3_make_whole_pbc", np.allclose(ob2["rg"], ob["rg"][:50], rtol=0, atol=1e-12)
            and np.array_equal(ob2["trans_frame"], ob["trans_frame"][:50]))
    else:
        rec("X1_X2_chtc_xtc_missing", False, path=str(xtc))
    chtc_log = Path(a.chtc_log)
    if chtc_log.is_file() and _sha256_file(chtc_log) == CHTC_LOG_SHA256:
        txt = chtc_log.read_text(errors="replace")
        blk = txt[txt.index("A V E R A G E S"):]
        ends = [blk.index(k) for k in ("Box-X", "Total Virial") if k in blk]
        blk = blk[:min(ends) if ends else len(blk)]
        vals = {}
        lines = blk.splitlines()
        for i in range(len(lines) - 1):
            nl, vl = lines[i], lines[i + 1]
            if re.match(r"^\s+-?\d\.\d{5}e[+-]\d\d", vl) and not re.search(r"\d\.\d{5}e", nl):
                names = [nl[k:k + 15].strip() for k in range(0, len(nl), 15)]
                nums = [float(vl[k:k + 15]) for k in range(0, len(vl.rstrip()), 15)]
                vals.update({n: v for n, v in zip(names, nums) if n})
        vals["Per. Imp. Dih."] = vals.pop("Improper Dih.", None)
        vals["Pressure"] = vals.pop("Pressure (bar)", None)
        bad = {k: (v, vals.get(k)) for k, v in CHTC_AVG.items() if vals.get(k) is None or abs(vals[k] - v) > 1e-9}
        rec("X4_chtc_averages_pinned", not bad, bad=bad)
    # S1: statistics
    tt = np.arange(0, 100.0001, 0.2)
    y = 3.0 + 0.25 * tt
    b, r = ols(tt, y)
    bp, _ = pooled_slope([(tt, y), (tt + 50, y + 7.0 + 0.25 * 50)])
    ar = np.zeros(200000)
    e = rng.standard_normal(len(ar))
    for i in range(1, len(ar)):
        ar[i] = 0.8 * ar[i - 1] + e[i]
    g = stat_ineff(ar)
    wn = rng.standard_normal(20000)
    bs = block_se(wn)
    rec("S1_stats", abs(b - 0.25) < 1e-12 and r < 1e-9 and abs(bp - 0.25) < 1e-12 and 7.5 < g < 10.5
        and 0.5 < bs["se"] / (1 / math.sqrt(20000)) < 1.6 and bs["valid"]
        and tost(0.1, 0.1, 0.5) == "PASS" and tost(1.0, 0.1, 0.5) == "FAIL" and tost(0.45, 0.1, 0.5) == "INCONCLUSIVE",
        g_ar1=g, g_theory=9.0, se_ratio=bs["se"] * math.sqrt(20000))
    # S2: leg qualification (D3) on upstream printGrid formats
    cases = {
        "notunepme": ("-deffnm leg -notunepme", [], True),
        "timed_at_tpr": ("-deffnm leg", [_pg(400, 52, 1.2), _pg(None, 52, 1.2, "optimal")], True),
        "trial_then_back": ("-deffnm leg", [_pg(400, 52, 1.2), _pg(800, 48, 1.287),
                                            _pg(None, 52, 1.2, "optimal")], False),
        "changed_block": ("-deffnm leg", [_pg(400, 52, 1.2), " PP/PME load balancing changed the cut-off and PME "
                                                             "settings:"], False),
        "no_lines": ("-deffnm leg", [], True)}
    okq = {}
    for k, (cmd, lines, want) in cases.items():
        p = out_dir / f"q_{k}.log"
        _log(p, cmd, lines)
        okq[k] = leg_qualification(p)["qualifies"] == want
    rec("S2_leg_qualification", all(okq.values()), cases=okq)
    # S3: G1-NVE
    natoms = EXPECTED["ddao"]["natoms"]

    def series(path, t, extra):
        cols = {"Step": np.round(t / 0.002), "Time": t}
        cols.update(extra)
        _csv(path, cols)

    def summ(path, _n=50000, **kw):
        d = dict(GMX5X_AA_TRACK="A", ndof=42188, natoms=natoms, dt=0.002, missed_pairs=0, overflow_flags=0,
                 constraint_warnings=0, nsteps=_n, nstlist=25, prune_stride=5, audit_enabled=True,
                 audit_passes=1 + boundary_count(_n, 25, 5))
        d.update(kw)
        Path(path).write_text(json.dumps(d))

    bin_clean = out_dir / "bin_clean"  # m1c-like writer: every hard-condition value is appended at runtime
    bin_clean.write_bytes(b"\x7fELF\x00  \"missed_pairs\": \x00, \"constraint_warnings\": \x00, \"audit_passes\": "
                          b"\x00, \"overflow_flags\": \x00  \"audit_enabled\": \x00true\x00false\x00")

    t_nve = np.round(np.arange(0, 50001, 100) * 0.002, 6)

    def nve_engine(tag, drift, noise=1.0, **sk):
        E = -226000.0 + drift * natoms * t_nve + noise * rng.standard_normal(len(t_nve))
        Tq = 300.0 + 2.0 * rng.standard_normal(len(t_nve))
        series(out_dir / f"{tag}.csv", t_nve, {"Total Energy": E, "Temperature": Tq})
        summ(out_dir / f"{tag}.json", **sk)
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    def stock_leg(tag, t, terms, logcmd="-notunepme", lines=()):
        d = out_dir / tag
        d.mkdir()
        names = list(terms)
        rows_ = [(int(round(tq / 0.002)), float(tq), [float(terms[n][i]) for n in names]) for i, tq in enumerate(t)]
        G._write_edr_test(d / "leg.edr", names, rows_)
        _log(d / "leg.log", logcmd, list(lines))
        return f"{d / 'leg.edr'},{d / 'leg.log'}"

    E_s = -226000.0 + 2e-5 * natoms * t_nve + 1.0 * rng.standard_normal(len(t_nve))
    leg_nve = stock_leg("000_nve_ddao", t_nve, {"Total Energy": E_s, "Temperature": 300 + 2 * rng.standard_normal(
        len(t_nve))})

    def run_g1(tag, ens, ser, sm, legs=(), trr=None, s1=(), system="ddao", water=False, bin_=str(bin_clean),
               log_=None, **mode):
        ns = argparse.Namespace(ensemble=ens, system=system, top=top, water_only=water, engine_series=ser,
                                engine_summary=sm, engine_trr=trr, stock_leg=list(legs), stock_step1=list(s1),
                                grid=52, rc=1.2, compressibility=4.5e-5, out=str(out_dir / f"g1_{tag}.json"), argv=[],
                                engine_log=log_, engine_bin=bin_, **mode)
        rc_ = cmd_g1(ns)
        return rc_, json.loads((out_dir / f"g1_{tag}.json").read_text())

    e_, l_ = leg_nve.split(",")
    rec("S2b_leg_check_runs", cmd_leg_check(argparse.Namespace(edr=e_, log=l_, grid=52, rc=1.2)) == 0)
    _, r = run_g1("nve_pass", "nve", *nve_engine("e_nve_ok", 3e-5), legs=[leg_nve])
    rec("S3a_g1_nve_pass", r["verdict"] == "PASS", rows={k: v["status"] for k, v in r["rows"].items()},
        D_engine=r["rows"]["N1_drift"]["D_engine"])
    _, r = run_g1("nve_drift", "nve", *nve_engine("e_nve_drift", 3e-4), legs=[leg_nve])
    rec("S3b_g1_nve_drift_FAIL", r["verdict"] == "FAIL" and r["rows"]["N1_drift"]["status"] == "FAIL")
    _, r = run_g1("nve_fallback", "nve", *nve_engine("e_nve_fb", 3e-5))
    rec("S3c_g1_nve_fallback_INCOMPLETE", r["rows"]["N1_drift"]["label"] == "fallback"
        and r["rows"]["N1_drift"]["status"] == "PASS" and r["verdict"] == "INCOMPLETE")
    # S12: AA-V2 modes (R6, R7): 4 fs with repartitioned masses, PME every second step
    def par(dt, mts, fac, li):
        return [f"   {k:<30s} = {v}" for k, v in (("dt", dt), ("mts", "true" if mts else "false"),
                                                  ("mts-level2-factor", 2), ("mass-repartition-factor", fac),
                                                  ("lincs-order", li[0]), ("lincs-iter", li[1]))]

    def leg4(tag, dt, mts, fac, li=(6, 2)):
        n = int(round(100.0 / dt))
        t = np.round(np.arange(0, n + 1, 50) * dt, 6)
        d = out_dir / tag
        d.mkdir()
        rows_ = [(50 * k, float(q), [-226000.0 + 2e-5 * natoms * q + rng.standard_normal(),
                                     300 + 2 * rng.standard_normal()]) for k, q in enumerate(t)]
        G._write_edr_test(d / "leg.edr", ["Total Energy", "Temperature"], rows_)
        _log(d / "leg.log", "-notunepme", par(dt, mts, fac, li))
        return f"{d / 'leg.edr'},{d / 'leg.log'}"

    def eng4(tag, n=25000, dt=0.004, drift=3e-5, drop=(), **kw):
        st = np.arange(0, n + 1, 50)
        t = np.round(st * dt, 6)
        _csv(out_dir / f"{tag}.csv", {"Step": st, "Time": t, "Temperature": 300 + 2 * rng.standard_normal(len(t)),
                                      "Total Energy": -226000.0 + drift * natoms * t + rng.standard_normal(len(t))})
        summ(out_dir / f"{tag}.json", _n=n, **dict(dict(dt=float(np.float32(dt)), npme=2, hmr=True), **kw))
        if drop:
            js = json.loads((out_dir / f"{tag}.json").read_text())
            (out_dir / f"{tag}.json").write_text(json.dumps({k: v for k, v in js.items() if k not in drop}))
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    m4, same, two = dict(dt=0.004, npme=2), leg4("001_s4m", 0.004, True, 3), leg4("002_s2p", 0.002, False, 1)
    cases = {
        "right": (eng4("v2_ok"), [same], m4, "PASS"),
        "drift": (eng4("v2_drift", drift=3e-4), [same], m4, "FAIL"),
        "stock_of_another_mode": (eng4("v2_leg"), [two, leg_nve, leg4("003_s4", 0.004, False, 3)], m4, "INCOMPLETE"),
        "stock_with_light_hydrogens": (eng4("v2_leg2"), [leg4("004_s4l", 0.004, True, 1)], m4, "INCOMPLETE"),
        "stock_with_one_lincs_iteration": (eng4("v2_leg3"), [leg4("005_s4x", 0.004, True, 3, (4, 1))], m4,
                                           "INCOMPLETE"),
        "no_npme_in_summary": (eng4("v2_a", drop=("npme",)), [same], m4, "BLOCKED"),
        "npme_1_in_summary": (eng4("v2_b", npme=1), [same], m4, "BLOCKED"),
        "no_dt_in_summary": (eng4("v2_c", drop=("dt",)), [same], m4, "BLOCKED"),
        "masses_not_repartitioned": (eng4("v2_d", hmr=False), [same], m4, "BLOCKED"),
        "wrong_length": (eng4("v2_e", n=50000), [same], m4, "BLOCKED"),
        "scored_as_mode_1": (eng4("v2_f"), [same], {}, "BLOCKED"),
        "two_fs_run_scored_at_4": (nve_engine("v2_g", 3e-5, npme=2, hmr=True), [same], m4, "BLOCKED")}
    got = {k: run_g1(f"v2_{k}", "nve", *ej_, legs=lg, **md)[1]["verdict"] for k, (ej_, lg, md, _) in cases.items()}
    rec("S12_aa_v2_modes", all(got[k] == c[3] for k, c in cases.items()), got=got)
    ser, sm = nve_engine("e_nve_nan", 3e-5)
    txt = Path(ser).read_text().splitlines()
    txt[100] = ",".join(txt[100].split(",")[:2] + ["nan"] + txt[100].split(",")[3:])
    Path(ser).write_text("\n".join(txt) + "\n")
    _, r = run_g1("nve_nan", "nve", ser, sm, legs=[leg_nve])
    rec("S3d_g1_nve_nan_FAIL", r["verdict"] == "FAIL" and r["rows"]["H1_finite"]["status"] == "FAIL")
    ser, sm = nve_engine("e_nve_nokeys", 3e-5)
    d = json.loads(Path(sm).read_text())
    d.pop("constraint_warnings")
    Path(sm).write_text(json.dumps(d))
    _, r = run_g1("nve_nokeys", "nve", ser, sm, legs=[leg_nve])
    rec("S3e_g1_missing_summary_key_INCOMPLETE", r["verdict"] == "INCOMPLETE")
    ser, sm = nve_engine("e_nve_flags", 3e-5, overflow_flags=16)
    _, r = run_g1("nve_flags", "nve", ser, sm, legs=[leg_nve])
    rec("S3f_g1_stale_flag_FAIL", r["verdict"] == "FAIL" and r["rows"]["H3_overflow_flags"]["bits"] == [
        "kFlagListStale"])
    t_bad = np.round(np.arange(0, 50001, 200) * 0.002, 6)
    series(out_dir / "e_nve_cad.csv", t_bad, {"Total Energy": -226000.0 + 0 * t_bad, "Temperature": 300 + 0 * t_bad})
    summ(out_dir / "e_nve_cad.json")
    _, r = run_g1("nve_cadence", "nve", str(out_dir / "e_nve_cad.csv"), str(out_dir / "e_nve_cad.json"), legs=[leg_nve])
    rec("S3g_g1_cadence_BLOCKED", r["verdict"] == "BLOCKED")
    # S3h-S3l (D16): an engine that integrates with float32 dt and writes Time = step * float32(0.002)
    f32dt = float(np.float32(0.002))
    t_f32 = np.arange(0, 50001, 100) * f32dt
    series(out_dir / "e_nve_f32.csv", t_f32, {"Total Energy": -226000.0 + 3e-5 * natoms * t_f32
                                              + rng.standard_normal(len(t_f32)),
                                              "Temperature": 300.0 + 2.0 * rng.standard_normal(len(t_f32))})
    summ(out_dir / "e_nve_f32.json", dt=f32dt)
    _, r = run_g1("nve_f32dt", "nve", str(out_dir / "e_nve_f32.csv"), str(out_dir / "e_nve_f32.json"), legs=[leg_nve])
    rec("S3h_g1_float32_dt_positive", r["verdict"] == "PASS" and not r["blocked"], blocked=r["blocked"])
    summ(out_dir / "e_nve_dt25.json", dt=float(np.float32(0.0025)))
    _, r = run_g1("nve_dt25", "nve", str(out_dir / "e_nve_f32.csv"), str(out_dir / "e_nve_dt25.json"), legs=[leg_nve])
    rec("S3i_g1_dt_mismatch_BLOCKED", r["verdict"] == "BLOCKED" and any("float32 (D16)" in b for b in r["blocked"]),
        blocked=r["blocked"])
    summ(out_dir / "e_nve_dtulp.json", dt=float(np.nextafter(np.float32(0.002), np.float32(1.0))))
    _, r = run_g1("nve_dtulp", "nve", str(out_dir / "e_nve_f32.csv"), str(out_dir / "e_nve_dtulp.json"),
                  legs=[leg_nve])
    rec("S3j_g1_dt_one_float32_ulp_BLOCKED", r["verdict"] == "BLOCKED" and any("float32 (D16)" in b
                                                                              for b in r["blocked"]))
    t_sh = np.arange(0, 49901, 100) * f32dt
    series(out_dir / "e_nve_short.csv", t_sh, {"Total Energy": -226000.0 + 0 * t_sh, "Temperature": 300 + 0 * t_sh})
    _, r = run_g1("nve_short", "nve", str(out_dir / "e_nve_short.csv"), str(out_dir / "e_nve_f32.json"),
                  legs=[leg_nve])
    rec("S3k_g1_nve_49900_steps_BLOCKED", r["verdict"] == "BLOCKED" and any("49900 steps" in b for b in r["blocked"]),
        blocked=r["blocked"])
    t_lg = np.arange(0, 50101, 100) * f32dt
    series(out_dir / "e_nve_long.csv", t_lg, {"Total Energy": -226000.0 + 0 * t_lg, "Temperature": 300 + 0 * t_lg})
    _, r = run_g1("nve_long", "nve", str(out_dir / "e_nve_long.csv"), str(out_dir / "e_nve_f32.json"), legs=[leg_nve])
    rec("S3l_g1_nve_50100_steps_BLOCKED", r["verdict"] == "BLOCKED" and any("50100 steps" in b for b in r["blocked"]),
        blocked=r["blocked"])
    # S4: G1-NVT (T1-T5) with real SETTLE geometry for T5
    x, H, _, _ = O.read_gro(str(inp / "pre_em.gro"))
    xp = _hbond_project(S, O.settle_project(S, x, H), H)
    H32 = H.astype(np.float32)
    frames = [(xp + 0.01 * k).astype(np.float32) for k in range(4)]
    steps4 = [0, 50000, 100000, 150000]
    _write_trr_steps(out_dir / "eng_t5.trr", H32, frames, steps4)
    G._write_trr_frames(out_dir / "stk_s1.trr", H32, [(frames[0], None, None), (frames[1], None, None)])
    bad = [f.copy() for f in frames]
    o0 = int(np.asarray(S["settles"])[0, 0])
    vb = bad[1][o0 + 1].astype(np.float64) - bad[1][o0].astype(np.float64)
    bad[1][o0 + 1] = (bad[1][o0].astype(np.float64) + vb * (1 + 3e-5)).astype(np.float32)
    _write_trr_steps(out_dir / "eng_t5_bad.trr", H32, bad, steps4)
    t_nvt = np.round(np.arange(0, 260001, 100) * 0.002, 6)
    sdT = REF_T * math.sqrt(2.0 / 42188)

    def nvt_engine(tag, cdrift=1e-5, Tmean=300.0, sT=sdT, rmsd=4e-6, **sk):
        n = len(t_nvt)
        series(out_dir / f"{tag}.csv", t_nvt, {
            "Conserved En.": -211600.0 + cdrift * natoms * t_nvt + 2.0 * rng.standard_normal(n),
            "Temperature": Tmean + sT * rng.standard_normal(n), "Constr. rmsd": rmsd * (1 + 0.1 * rng.random(n))})
        summ(out_dir / f"{tag}.json", _n=260000, **sk)
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    t_leg = np.round(np.arange(0, 330001, 5000) * 0.002, 6)
    leg_nvt = stock_leg("001_formal_ddao_nvt_g0_r1", t_leg, {
        "Conserved En.": -211600.0 + 2e-5 * natoms * t_leg + 3.0 * rng.standard_normal(len(t_leg)),
        "Temperature": 300 + 2 * rng.standard_normal(len(t_leg)), "Constr. rmsd": 0.0 * t_leg},
        logcmd="-deffnm leg", lines=[_pg(400, 52, 1.2), _pg(None, 52, 1.2, "optimal")])
    leg_nvt_tuned = stock_leg("002_formal_ddao_nvt_g1_r1", t_leg, {
        "Conserved En.": -211600.0 + 9e-4 * natoms * t_leg, "Temperature": 300 + 0 * t_leg,
        "Constr. rmsd": 0.0 * t_leg}, logcmd="-deffnm leg", lines=[_pg(400, 52, 1.2), _pg(800, 48, 1.287)])
    s1 = [str(out_dir / "stk_s1.trr")]
    _, r = run_g1("nvt_pass", "nvt", *nvt_engine("e_nvt_ok"), legs=[leg_nvt, leg_nvt_tuned],
                  trr=str(out_dir / "eng_t5.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S4a_g1_nvt_pass", r["verdict"] == "PASS" and r["rows"]["T4_lincs"]["label"] == "fallback"
        and r["rows"]["T3_drift"]["label"] == "stock" and len([l for l in r["stock_legs"] if "D" in l]) == 1,
        rows=st, T5=(r["rows"]["T5_settle"].get("engine_max"), r["rows"]["T5_settle"].get("limit")))
    _, r = run_g1("nvt_bad", "nvt", *nvt_engine("e_nvt_bad", Tmean=300.8, sT=1.5 * sdT, rmsd=2e-5),
                  legs=[leg_nvt], trr=str(out_dir / "eng_t5_bad.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S4b_g1_nvt_negatives", st["T1_meanT"] == "FAIL" and st["T2_sigmaT"] == "FAIL" and st["T4_lincs"] == "FAIL"
        and st["T5_settle"] == "FAIL", rows=st)
    t_ns = np.arange(0, 259901, 100) * f32dt
    series(out_dir / "e_nvt_short.csv", t_ns, {"Conserved En.": -211600.0 + 0 * t_ns, "Temperature": 300 + 0 * t_ns,
                                               "Constr. rmsd": 4e-6 + 0 * t_ns})
    summ(out_dir / "e_nvt_short.json", _n=259900, dt=f32dt)
    _, r = run_g1("nvt_short", "nvt", str(out_dir / "e_nvt_short.csv"), str(out_dir / "e_nvt_short.json"),
                  legs=[leg_nvt])
    rec("S4c_g1_nvt_259900_steps_BLOCKED", r["verdict"] == "BLOCKED"
        and any("259900 steps" in b for b in r["blocked"]), blocked=r["blocked"])
    # S5: G1-NPT
    t_npt = t_nvt

    def npt_engine(tag, Pm=1.0, vrun=0.0):
        n = len(t_npt)
        V = 216.0 * (1 + vrun * t_npt / t_npt[-1]) + 0.3 * rng.standard_normal(n)
        series(out_dir / f"{tag}.csv", t_npt, {
            "Conserved En.": -211600.0 + 1e-5 * natoms * t_npt + 2.0 * rng.standard_normal(n),
            "Temperature": 300.0 + sdT * rng.standard_normal(n), "Constr. rmsd": 4e-6 + 0 * t_npt,
            "Pressure": Pm + 140.0 * rng.standard_normal(n), "Volume": V})
        summ(out_dir / f"{tag}.json", _n=260000)
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    _, r = run_g1("npt_nostock", "npt", *npt_engine("e_npt_ok"), trr=str(out_dir / "eng_t5.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S5a_g1_npt_P2_INCONCLUSIVE", r["verdict"] == "INCONCLUSIVE" and st["P2_drift"] == "INCONCLUSIVE"
        and st["P1_meanP"] == "PASS" and st["P3_volume"] == "PASS", rows=st,
        vfr=r["descriptive"].get("volume_fluct_ratio"))
    leg_npt = stock_leg("003_formal_ddao_npt_g0_r1", t_leg, {
        "Conserved En.": -211600.0 + 5e-5 * natoms * t_leg + 3.0 * rng.standard_normal(len(t_leg)),
        "Temperature": 300 + 2 * rng.standard_normal(len(t_leg)), "Constr. rmsd": 0.0 * t_leg,
        "Pressure": 1 + 140 * rng.standard_normal(len(t_leg)), "Volume": 216.0 + 0.3 * rng.standard_normal(len(t_leg))})
    _, r = run_g1("npt_bad", "npt", *npt_engine("e_npt_bad", Pm=40.0, vrun=0.02), legs=[leg_npt],
                  trr=str(out_dir / "eng_t5.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S5b_g1_npt_negatives", st["P1_meanP"] == "FAIL" and st["P3_volume"] == "FAIL" and st["P2_drift"] == "PASS",
        rows=st)
    _, r = run_g1("nvt_wrong_leg", "nvt", *nvt_engine("e_nvt_wl"), legs=[leg_npt])
    rec("S5c_g1_wrong_ensemble_leg_BLOCKED", r["verdict"] == "BLOCKED")
    # S6: g2-start
    vv = (0.3 * rng.standard_normal(x.shape)).astype(np.float32)
    Lf = float(np.float32(6.012345))
    Hs = (np.eye(3) * Lf).astype(np.float32)
    xs32 = np.mod(xp, Lf).astype(np.float32)  # wrapped atoms: molecules split across the box
    G._write_trr_frames(out_dir / "s0_like.trr", Hs, [(xs32, vv, None)])
    ns = argparse.Namespace(trr=str(out_dir / "s0_like.trr"), frame=0, top=top, out_prefix=str(out_dir / "g2s"),
                            argv=[])
    cmd_g2_start(ns)
    gs = json.loads((out_dir / "g2s_receipt.json").read_text())
    fr = O.read_trr(out_dir / "g2s.trr")[0]
    rec("S6_g2_start", np.array_equal(fr["v"], vv.astype(np.float64)) and np.all(np.diag(fr["box"]) == L_CHTC)
        and gs["intramolecular_rel_change_max"] < 1e-5 and gs["com_scaling_max_err_nm"] < 1e-6
        and gs["outputs"]["gro"]["written"] is True,
        rel=gs["intramolecular_rel_change_max"], com_err=gs["com_scaling_max_err_nm"], scale=gs["scale"],
        gro=gs["outputs"]["gro"]["prec"])
    # S6b/S6c (Addendum 1 A1.4): a near-zero coordinate needs > 10 decimals; an unrepresentable one is recorded
    Hc = (np.eye(3) * np.float32(L_CHTC)).astype(np.float32)  # scale 1: atom 0 (BFS root) keeps its coordinate
    gro_recs = {}
    for tag, val in (("near0", 9.579531e-05), ("tiny", 1e-20)):
        xt = np.mod(xp, L_CHTC).astype(np.float32)
        xt[0, 0] = np.float32(val)
        G._write_trr_frames(out_dir / f"s0_{tag}.trr", Hc, [(xt, vv, None)])
        nst = argparse.Namespace(trr=str(out_dir / f"s0_{tag}.trr"), frame=0, top=top,
                                 out_prefix=str(out_dir / f"g2s_{tag}"), argv=[])
        rc_t = cmd_g2_start(nst)
        gro_recs[tag] = (rc_t, json.loads((out_dir / f"g2s_{tag}_receipt.json").read_text())["outputs"]["gro"],
                         O.read_trr(out_dir / f"g2s_{tag}.trr")[0]["x"][0, 0])
    rc_n, gn, x0n = gro_recs["near0"]
    back = (O.read_gro(out_dir / "g2s_near0.gro")[0].astype(np.float32) if gn["written"] else None)
    rec("S6b_g2_start_gro_retry", rc_n == 0 and gn["written"] and gn["prec"] in (12, 13, 14, 15)
        and gn["tried"][0]["roundtrip_failures"] >= 1 and x0n == np.float32(9.579531e-05)
        and back is not None and float(back[0, 0]) == float(np.float32(9.579531e-05)), tried=gn["tried"])
    rc_t, gt, _ = gro_recs["tiny"]
    rec("S6c_g2_start_gro_unwritable_recorded", rc_t == 0 and gt["written"] is False
        and not (out_dir / "g2s_tiny.gro").exists() and len(gt["tried"]) == 5, tried=gt["tried"])
    # S7: G2-NVT (thermo rows synthetic; solute rows from the CHTC XTC with discard 0)
    t2 = np.round(np.arange(0, 1100001, 500) * 0.002, 6)
    n2 = len(t2)

    def g2_series(tag, offU=0.0):
        cols = {}
        for name, ref in G2_LOG_ROWS.items():
            sig = 0.1 * ref["sigma_snap"]
            z = np.zeros(n2)
            ee = rng.standard_normal(n2)
            for i in range(1, n2):
                z[i] = 0.6 * z[i - 1] + math.sqrt(1 - 0.36) * ee[i]
            cols[name] = ref["ref"] + (offU if name == "Potential" else 0.0) + sig * z
        series(out_dir / f"{tag}.csv", t2, cols)
        summ(out_dir / f"{tag}.json", box=[L_CHTC] * 3)
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    def run_g2(tag, ser, sm, xtc_=None, discard=200.0, prior=None):
        ns = argparse.Namespace(top=top, engine_series=ser, engine_summary=sm, engine_solute_xtc=xtc_,
                                start_receipt=None, prior_receipt=prior, discard_ps=discard,
                                out=str(out_dir / f"g2_{tag}.json"), argv=[])
        cmd_g2_nvt(ns)
        return json.loads((out_dir / f"g2_{tag}.json").read_text())

    r = run_g2("thermo_ok", *g2_series("g2_ok"))
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S7a_g2_thermo_pass_solute_notrun", all(st[k] == "PASS" for k in G2_LOG_ROWS) and st["Rg"] == "NOT-RUN"
        and r["verdict"] == "INCOMPLETE", rows=st)
    # S7d/S7e: 7.1 extension rule (decided rows keep attempt 1; INCONCLUSIVE rows re-scored once; no third attempt)
    pr = json.loads((out_dir / "g2_thermo_ok.json").read_text())
    pr["rows"]["Pressure"]["status"] = "INCONCLUSIVE"
    pr["rows"]["Bond"]["status"] = "FAIL"
    (out_dir / "prior1.json").write_text(json.dumps(pr))
    r2 = run_g2("ext", *g2_series("s_ext"), prior=str(out_dir / "prior1.json"))
    rec("S7d_extension_rule", r2["attempt"] == 2 and r2["rows"]["Pressure"]["status"] == "PASS"
        and r2["rows"]["Bond"]["status"] == "FAIL" and r2["rows"]["Bond"].get("kept_from_attempt1") is True
        and r2["verdict"] == "FAIL", rows={k: v["status"] for k, v in r2["rows"].items()})
    try:
        run_g2("ext3", *g2_series("s_ext3"), prior=str(out_dir / "g2_ext.json"))
        third = False
    except SystemExit:
        third = True
    rec("S7e_no_third_attempt", third)
    r = run_g2("thermo_bad", *g2_series("g2_bad", offU=400.0))
    rec("S7b_g2_potential_FAIL", r["rows"]["Potential"]["status"] == "FAIL" and r["verdict"] == "FAIL",
        delta=r["rows"]["Potential"]["delta"])
    if xtc.is_file():
        r = run_g2("solute_chtc", *g2_series("g2_ok2"), xtc_=str(xtc), discard=0.0)
        rec("S7c_g2_solute_rows_on_chtc_PASS", r["rows"]["Rg"]["status"] == "PASS"
            and r["rows"]["trans"]["status"] == "PASS" and abs(r["rows"]["Rg"]["delta"]) <= 5e-7
            and abs(r["rows"]["trans"]["delta"]) <= 5e-7,
            rg=r["rows"]["Rg"].get("engine_mean"), trans=r["rows"]["trans"].get("engine_mean"))
    # S8: G2-NPT (first qualifying leg in execution order)
    t3 = np.round(np.arange(0, 1100001, 500) * 0.002, 6)
    mtot = float(np.sum(S["mass"]))
    V0 = mtot * AMU_KG / (1000.0 * 1e-27)
    tl = np.round(np.arange(0, 330001, 5000) * 0.002, 6)
    l_tuned = stock_leg("010_formal_ddao_npt_g0_r1", tl, {"Conserved En.": 0 * tl, "Volume": 1.02 * V0 + 0 * tl},
                        logcmd="-deffnm leg", lines=[_pg(400, 52, 1.2), _pg(800, 48, 1.287)])
    l_ok = stock_leg("012_formal_ddao_npt_nt_r1", tl, {"Conserved En.": 0 * tl,
                                                       "Volume": V0 * (1 + 0.002 * rng.standard_normal(len(tl)))})

    def run_npt(tag, scale):
        Vv = V0 * scale * (1 + 0.002 * rng.standard_normal(len(t3)))
        series(out_dir / f"{tag}.csv", t3, {"Volume": Vv})
        summ(out_dir / f"{tag}.json")
        ns = argparse.Namespace(top=top, engine_series=str(out_dir / f"{tag}.csv"),
                                engine_summary=str(out_dir / f"{tag}.json"), stock_leg=[l_ok, l_tuned], grid=52,
                                rc=1.2, prior_receipt=None, discard_ps=200.0, out=str(out_dir / f"g2n_{tag}.json"),
                                argv=[])
        cmd_g2_npt(ns)
        return json.loads((out_dir / f"g2n_{tag}.json").read_text())

    r = run_npt("npt_ok", 1.0)
    rec("S8a_g2_npt_pass_first_qualifying", r["verdict"] == "PASS"
        and r["reference_leg"]["leg_id"] == "012_formal_ddao_npt_nt_r1", ref=r["reference_leg"]["leg_id"])
    r = run_npt("npt_bad", 1.01)
    rec("S8b_g2_npt_density_FAIL", r["verdict"] == "FAIL")
    # S9: G2-RDF on synthetic W7018 frames written as XTC (precision 1000)
    sys.modules.setdefault("rdkit", None)
    from MDAnalysis.lib.formats.libmdaxdr import XTCFile  # noqa: E402
    xw0 = O.settle_project(Sw, x[35:], H)

    def write_xtc(path, sigma, seed):
        rr = np.random.default_rng(seed)
        with XTCFile(str(path), "w") as f:
            for k in range(101):
                xx = (xw0 + sigma * rr.standard_normal(xw0.shape)).astype(np.float32)
                f.write(xx, H32, 500 * k, float(k), 1000.0)

    write_xtc(out_dir / "rdf_stock.xtc", 0.010, 1)
    write_xtc(out_dir / "rdf_eng_ok.xtc", 0.010, 2)
    write_xtc(out_dir / "rdf_eng_bad.xtc", 0.040, 3)

    def run_rdf(tag, eng_):
        ns = argparse.Namespace(top=top, water_only=True, engine_xtc=str(out_dir / eng_),
                                stock_xtc=str(out_dir / "rdf_stock.xtc"), out=str(out_dir / f"rdf_{tag}.json"), argv=[])
        cmd_g2_rdf(ns)
        return json.loads((out_dir / f"rdf_{tag}.json").read_text())

    r = run_rdf("ok", "rdf_eng_ok.xtc")
    rec("S9a_g2_rdf_pass", r["verdict"] == "PASS" and r["rows"]["R1"]["null_estimate_descriptive"]["stock"] is not None,
        R1=r["rows"]["R1"]["max_abs_dg"], null=r["rows"]["R1"]["null_estimate_descriptive"],
        R2=(r["rows"]["R2"]["r_engine"], r["rows"]["R2"]["r_stock"]), R3=r["rows"]["R3"]["n_engine"])
    r = run_rdf("bad", "rdf_eng_bad.xtc")
    rec("S9b_g2_rdf_FAIL", r["verdict"] == "FAIL", rows={k: v["status"] for k, v in r["rows"].items()})
    # S10: Addendum 2 (D17 H6 audit coverage, D18 H7 literal fields)
    bc = {(50000, 25, 5): 10000, (50000, 100, 10): 5000, (260000, 25, 5): 52000, (1010000, 25, 5): 202000,
          (50000, 25, 0): 2000, (50000, 25, 25): 2000, (50010, 25, 5): 10002, (50000, 24, 5): 10416}
    got = {k: boundary_count(*k) for k in bc}
    rec("S10a_boundary_count_examples", got == bc, got={str(k): v for k, v in got.items()})
    _, r = run_g1("a2_full", "nve", *nve_engine("e_a2_full", 3e-5), legs=[leg_nve])
    h6 = r["rows"]["H6_audit_coverage"]
    rec("S10b_full_coverage_PASS", r["verdict"] == "PASS" and h6["status"] == "PASS" and h6["boundaries_required"]
        == 10000 and h6["schedule_source"] == "run_summary" and r["rows"]["H7_literal_fields"]["status"] == "PASS",
        H6=h6)

    def log_file(tag, mode="g1-nve", nsteps=50000, nstlist=25, prune=5, done=None):
        done = "missed=0 cwarn=0 ovf=0 audits=10001 dMaxOut=0.1094 dMaxIn=0.0198 nm" if done is None else done
        p_ = out_dir / f"{tag}.log"
        p_.write_text(f"GMX5X_AA_TRACK=A | mode={mode} | GPU=synthetic | nSol=35 nWat=7018 ndof=42188 | waterMode=0 "
                      f"pmeMode=1 overlap=1 | nsteps={nsteps} nstlist={nstlist} prune={prune} nstcalc=100\n"
                      f"step lines ...\nRUN COMPLETE ({mode}): meas_steps={nsteps} wall=17.4 s | 348.79 us/step | "
                      f"495.43 ns/day | {done}\n")
        return str(p_)

    # S10c: the M1 case (NEON's requested negative control): no audit fields, schedule only in the log, missed/cwarn literal in the binary
    bin_m1 = out_dir / "bin_m1"
    bin_m1.write_bytes(b"\x7fELF\x00  \"missed_pairs\": 0, \"overflow_flags\": \x00, \"constraint_warnings\": 0,\x00")
    ser, sm = nve_engine("e_a2_m1", 3e-5)
    d = json.loads(Path(sm).read_text())
    for k in ("nstlist", "prune_stride", "audit_enabled", "audit_passes"):
        d.pop(k)
    Path(sm).write_text(json.dumps(d))
    lm1 = log_file("log_m1", nstlist=100, prune=10, done="overflow_flags=0")
    _, r = run_g1("a2_m1", "nve", ser, sm, legs=[leg_nve], bin_=str(bin_m1), log_=lm1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S10c_m1_literal_zero_INCOMPLETE", r["verdict"] == "INCOMPLETE" and not r["blocked"]
        and st["H2_constraint_warnings"] == st["H3_overflow_flags"] == st["H4_missed_pairs"] == "NOT-RUN"
        and st["H6_audit_coverage"] == st["H7_literal_fields"] == "NOT-RUN"
        and r["rows"]["H7_literal_fields"]["literal_fields"] == ["constraint_warnings", "missed_pairs"]
        and st["N1_drift"] == st["N2_sigmaE"] == st["N3_meanT"] == "PASS", rows=st)
    ser, sm = nve_engine("e_a2_thin", 3e-5, audit_passes=501)
    _, r = run_g1("a2_thin", "nve", ser, sm, legs=[leg_nve])
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S10d_thinned_audit_every_100_INCOMPLETE", r["verdict"] == "INCOMPLETE" and st["H6_audit_coverage"] ==
        st["H3_overflow_flags"] == st["H4_missed_pairs"] == "NOT-RUN", why=r["rows"]["H6_audit_coverage"]["why"])
    ser, sm = nve_engine("e_a2_off", 3e-5, audit_enabled=False)
    _, r = run_g1("a2_off", "nve", ser, sm, legs=[leg_nve])
    rec("S10e_audit_disabled_INCOMPLETE", r["verdict"] == "INCOMPLETE"
        and r["rows"]["H4_missed_pairs"]["status"] == "NOT-RUN")
    ser, sm = nve_engine("e_a2_nosched", 3e-5)
    d = json.loads(Path(sm).read_text())
    d.pop("nstlist")
    d.pop("prune_stride")
    Path(sm).write_text(json.dumps(d))
    _, r = run_g1("a2_nosched", "nve", ser, sm, legs=[leg_nve])
    rec("S10f_no_schedule_INCOMPLETE", r["verdict"] == "INCOMPLETE"
        and r["rows"]["H6_audit_coverage"]["status"] == "NOT-RUN")
    _, r = run_g1("a2_logsched", "nve", ser, sm, legs=[leg_nve], log_=log_file("log_m1c"))
    h6 = r["rows"]["H6_audit_coverage"]
    rec("S10g_schedule_from_engine_log_PASS", r["verdict"] == "PASS" and h6["schedule_source"] == "engine_log"
        and h6["boundaries_required"] == 10000 and r["addendum2"]["engine_log"]["sha256"] is not None, H6=h6)
    _, r = run_g1("a2_logcount", "nve", ser, sm, legs=[leg_nve], log_=log_file(
        "log_cnt", done="missed=0 cwarn=0 ovf=0 audits=10002 dMaxOut=0.1094 dMaxIn=0.0198 nm"))
    rec("S10h_log_count_mismatch_BLOCKED", r["verdict"] == "BLOCKED" and any("audits=10002" in b for b in
                                                                           r["blocked"]), blocked=r["blocked"])
    _, r = run_g1("a2_logmode", "nve", ser, sm, legs=[leg_nve], log_=log_file("log_mode", mode="g1-nvt"))
    rec("S10i_log_wrong_mode_BLOCKED", r["verdict"] == "BLOCKED" and any("is not g1-nve" in b for b in r["blocked"]))
    _, r = run_g1("a2_logsch2", "nve", *nve_engine("e_a2_sch2", 3e-5), legs=[leg_nve], log_=log_file(
        "log_sch2", nstlist=100, prune=10))
    rec("S10j_log_schedule_disagrees_BLOCKED", r["verdict"] == "BLOCKED" and any("schedule" in b for b in r["blocked"]))
    ser, sm = nve_engine("e_a2_nsteps", 3e-5, nsteps=50100)
    _, r = run_g1("a2_nsteps", "nve", ser, sm, legs=[leg_nve])
    rec("S10k_summary_nsteps_mismatch_BLOCKED", r["verdict"] == "BLOCKED"
        and any("run summary nsteps 50100" in b for b in r["blocked"]))
    ser, sm = nve_engine("e_a2_missthin", 3e-5, missed_pairs=5, overflow_flags=16, audit_passes=501)
    _, r = run_g1("a2_missthin", "nve", ser, sm, legs=[leg_nve])
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S10l_measured_miss_thin_audit_stays_FAIL", r["verdict"] == "FAIL" and st["H3_overflow_flags"] == "FAIL"
        and st["H4_missed_pairs"] == "FAIL" and st["H6_audit_coverage"] == "NOT-RUN", rows=st)
    ser, sm = nve_engine("e_a2_m1b", 3e-5, nstlist=100, prune_stride=10, audit_passes=5003, missed_pairs=31256,
                         overflow_flags=16)
    _, r = run_g1("a2_m1b", "nve", ser, sm, legs=[leg_nve])
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S10m_m1b_like_full_coverage_FAIL", r["verdict"] == "FAIL" and st["H6_audit_coverage"] == "PASS"
        and st["H3_overflow_flags"] == st["H4_missed_pairs"] == "FAIL", rows=st)
    _, r = run_g1("a2_nobin", "nve", *nve_engine("e_a2_nobin", 3e-5), legs=[leg_nve], bin_=None)
    rec("S10n_no_binary_INCOMPLETE", r["verdict"] == "INCOMPLETE"
        and r["rows"]["H7_literal_fields"]["status"] == "NOT-RUN" and r["rows"]["H4_missed_pairs"]["status"] == "PASS")
    bin_m1_gz = out_dir / "bin_m1.gz"
    bin_m1_gz.write_bytes(gzip.compress(bin_m1.read_bytes()))
    s_raw, s_gz, s_clean = literal_scan(bin_m1), literal_scan(bin_m1_gz), literal_scan(bin_clean)
    rec("S10o_literal_scan_gzip_and_clean", s_gz["literal_fields"] == s_raw["literal_fields"] == [
        "constraint_warnings", "missed_pairs"] and s_gz["sha256_binary"] == s_raw["sha256_file"] and
        s_gz["sha256_file"] != s_raw["sha256_file"] and s_clean["literal_fields"] == [])
    bin_aud = out_dir / "bin_audit_literal"
    bin_aud.write_bytes(bin_clean.read_bytes() + b"\x00  \"audit_passes\": 10001,\x00\"audit_enabled\": true\x00")
    _, r = run_g1("a2_audlit", "nve", *nve_engine("e_a2_audlit", 3e-5), legs=[leg_nve], bin_=str(bin_aud))
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S10p_literal_audit_fields_INCOMPLETE", r["verdict"] == "INCOMPLETE" and st["H6_audit_coverage"] == "NOT-RUN"
        and st["H4_missed_pairs"] == "NOT-RUN" and r["rows"]["H7_literal_fields"]["literal_fields"] == [
            "audit_enabled", "audit_passes"], rows=st)
    _, r = run_g1("a2_npt", "npt", *npt_engine("e_a2_npt"), legs=[leg_npt], trr=str(out_dir / "eng_t5.trr"), s1=s1)
    h6 = r["rows"]["H6_audit_coverage"]
    rec("S10q_npt_full_coverage_H6_PASS", h6["status"] == "PASS" and h6["boundaries_required"] == 52000
        and r["rows"]["H4_missed_pairs"]["status"] == "PASS", H6=h6, verdict=r["verdict"])
    # S11: Addendum 3 A3.1 (D19 T4/P4 LINCS evidence, D20 T5 frame count)
    cfr = np.asarray(S["cons"], int)
    rec("S11a_fixture_hbonds_at_length", max(lincs_dev(S, f.astype(np.float64), H)["rms"] for f in frames) < 5e-6,
        rms=[lincs_dev(S, f.astype(np.float64), H)["rms"] for f in frames])
    n_t = len(t_nvt)

    def nvt_series(tag, rmsd_col):
        series(out_dir / f"{tag}.csv", t_nvt, {
            "Conserved En.": -211600.0 + 1e-5 * natoms * t_nvt + 2.0 * rng.standard_normal(n_t),
            "Temperature": 300.0 + sdT * rng.standard_normal(n_t), "Constr. rmsd": rmsd_col})
        summ(out_dir / f"{tag}.json", _n=260000)
        return str(out_dir / f"{tag}.csv"), str(out_dir / f"{tag}.json")

    zero, live = 0.0 * t_nvt, 4e-6 * (1 + 0.1 * rng.random(n_t))
    _, r = run_g1("a3_zero_ok", "nvt", *nvt_series("e_a3_zero_ok", zero), legs=[leg_nvt],
                  trr=str(out_dir / "eng_t5.trr"), s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11b_zero_series_oracle_PASS", t4["status"] == "PASS" and t4["basis"] == "oracle"
        and t4["series"].get("structural") is True and len(t4["oracle"]["frames"]) == 3
        and t4["oracle"]["label"] == "stock_step1" and r["verdict"] == "PASS", T4=dict(
            status=t4["status"], mean=t4["oracle"].get("mean_rms"), max=t4["oracle"].get("max_rms"),
            limit=t4["oracle"].get("limit_mean")), verdict=r["verdict"])
    _, r = run_g1("a3_zero_notrr", "nvt", *nvt_series("e_a3_zero_notrr", zero), legs=[leg_nvt], s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S11c_zero_series_no_frames_NOT_RUN", st["T4_lincs"] == "NOT-RUN" and st["T5_settle"] == "NOT-RUN"
        and r["verdict"] == "INCOMPLETE", rows=st)
    stretch = [f.copy() for f in frames]
    for f in stretch[1:]:
        for i, j in cfr[:4]:
            dv = f[j].astype(np.float64) - f[i].astype(np.float64)
            f[j] = (f[i].astype(np.float64) + dv * (1 + 1e-4)).astype(np.float32)
    _write_trr_steps(out_dir / "eng_a3_stretch.trr", H32, stretch, steps4)
    _, r = run_g1("a3_zero_stretch", "nvt", *nvt_series("e_a3_zero_stretch", zero), legs=[leg_nvt],
                  trr=str(out_dir / "eng_a3_stretch.trr"), s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11d_zero_series_stretched_FAIL", t4["status"] == "FAIL" and t4["oracle"]["status"] == "FAIL"
        and r["verdict"] == "FAIL", oracle=dict(mean=t4["oracle"].get("mean_rms"), max=t4["oracle"].get("max_rms")))
    _, r = run_g1("a3_live_stretch", "nvt", *nvt_series("e_a3_live_stretch", live), legs=[leg_nvt],
                  trr=str(out_dir / "eng_a3_stretch.trr"), s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11e_live_series_PASS_oracle_FAIL_is_FAIL", t4["series"]["status"] == "PASS" and t4["status"] == "FAIL",
        series=t4["series"]["status"], oracle=t4["oracle"]["status"])
    _, r = run_g1("a3_const", "nvt", *nvt_series("e_a3_const", 2.6439761313667987e-06 + 0.0 * t_nvt),
                  legs=[leg_nvt], trr=str(out_dir / "eng_t5.trr"), s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11f_stale_constant_series_structural", t4["series"].get("structural") is True and t4["status"] == "PASS"
        and t4["basis"] == "oracle", series=t4["series"])
    _, r = run_g1("a3_live_ok", "nvt", *nvt_series("e_a3_live_ok", live), legs=[leg_nvt],
                  trr=str(out_dir / "eng_t5.trr"), s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11g_live_series_and_oracle_PASS", t4["status"] == "PASS" and t4["basis"] == "oracle+series"
        and t4["label"] == "fallback", basis=t4["basis"])
    G._write_trr_frames(out_dir / "eng_a3_early.trr", H32, [(f, None, None) for f in frames[:3]])
    _, r = run_g1("a3_early", "nvt", *nvt_series("e_a3_early", live), legs=[leg_nvt],
                  trr=str(out_dir / "eng_a3_early.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S11h_frames_inside_20ps_T4o_and_T5_NOT_RUN", st["T4_lincs"] == "NOT-RUN" and st["T5_settle"] == "NOT-RUN"
        and r["rows"]["T4_lincs"]["series"]["status"] == "PASS" and r["verdict"] == "INCOMPLETE", rows=st)
    _write_trr_steps(out_dir / "eng_a3_t5_3.trr", H32, frames[:3], [0, 50000, 100000])
    _, r = run_g1("a3_t5_two", "nvt", *nvt_series("e_a3_t5_two", live), legs=[leg_nvt],
                  trr=str(out_dir / "eng_a3_t5_3.trr"), s1=s1)
    st = {k: v["status"] for k, v in r["rows"].items()}
    rec("S11i_T5_two_frames_after_step0_NOT_RUN", st["T5_settle"] == "NOT-RUN" and st["T4_lincs"] == "NOT-RUN",
        rows=st, why=r["rows"]["T5_settle"]["why"])
    bad0 = [f.copy() for f in frames]
    vb0 = bad0[0][o0 + 1].astype(np.float64) - bad0[0][o0].astype(np.float64)
    bad0[0][o0 + 1] = (bad0[0][o0].astype(np.float64) + vb0 * (1 + 3e-5)).astype(np.float32)
    _write_trr_steps(out_dir / "eng_a3_bad0.trr", H32, bad0, steps4)
    _, r = run_g1("a3_bad_step0", "nvt", *nvt_series("e_a3_bad0", live), legs=[leg_nvt],
                  trr=str(out_dir / "eng_a3_bad0.trr"), s1=s1)
    rec("S11j_T5_step0_stays_in_max", r["rows"]["T5_settle"]["status"] == "FAIL",
        T5=dict(max=r["rows"]["T5_settle"].get("engine_max"), limit=r["rows"]["T5_settle"].get("limit")))
    _, r = run_g1("a3_npt_zero", "npt", *npt_engine("e_a3_npt"), legs=[leg_npt], trr=str(out_dir / "eng_t5.trr"),
                  s1=s1)
    t4 = r["rows"]["T4_lincs"]
    rec("S11k_npt_P4_inherits", t4["status"] == "PASS" and t4["series"].get("structural") is True
        and r["rows"]["T5_settle"]["status"] == "PASS", T4=t4["status"], basis=t4["basis"])
    for pat in ("*.trr", "*.xtc", "*.f32", "*.edr", "*.csv"):
        for p in out_dir.rglob(pat):
            p.unlink()
    n_fail = sum(1 for v in res.values() if not v["ok"])
    summary = dict(_meta=meta([]), results=res, n_pass=len(res) - n_fail, n_fail=n_fail)
    write_receipt(out_dir / "selftest.json", summary)
    print(json.dumps(dict(scorer=SCORER_VERSION, scorer_sha256=_sha256_file(__file__), n_pass=len(res) - n_fail,
                          n_fail=n_fail)))
    return 0 if n_fail == 0 else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(description=__doc__.split("Conventions")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("leg-check")
    s.add_argument("--edr", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--grid", type=mesh3, default=52, help="PME mesh of the stock legs: N or NX,NY,NZ")
    s.add_argument("--rc", type=float, default=1.2)
    s.add_argument("--dt", type=float, default=0.002)
    s.add_argument("--npme", type=int, default=1)
    s.set_defaults(fn=cmd_leg_check)
    s = sp.add_parser("g1")
    s.add_argument("--ensemble", choices=["nve", "nvt", "npt"], required=True)
    s.add_argument("--system", choices=["ddao", "w7018"], required=True)
    s.add_argument("--top", required=True)
    s.add_argument("--water-only", action="store_true", help="W7018 as the water subset of the DDAO topology")
    s.add_argument("--engine-series", required=True)
    s.add_argument("--engine-summary", required=True)
    s.add_argument("--engine-trr", help="engine trr with >= 3 frames (T5)")
    s.add_argument("--engine-log", help="engine stdout log of this run (D17: schedule source and cross-check)")
    s.add_argument("--engine-bin", help="engine binary that produced the run, raw or .gz (D18 literal scan)")
    s.add_argument("--stock-leg", action="append", help="EDR,LOG of an AA-M0 stock leg (repeat)")
    s.add_argument("--stock-step1", action="append", help="AA-M0 step-0 run trr[.gz]; frame 1 is used (T5)")
    s.add_argument("--grid", type=mesh3, default=52, help="PME mesh of the stock legs: N or NX,NY,NZ")
    s.add_argument("--rc", type=float, default=1.2)
    s.add_argument("--dt", type=float, default=0.002, help="0.004 for AA-V2 Mode 3 (repartitioned masses)")
    s.add_argument("--npme", type=int, default=1, help="2 for AA-V2 Mode 2 (PME every second step)")
    s.add_argument("--compressibility", type=float, default=4.5e-5, help="bar^-1 (descriptive volume fluctuations)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g1)
    s = sp.add_parser("g2-start")
    s.add_argument("--trr", required=True, help="M0 DDAO NVT start state: an AA-M0 step-0 s0.trr[.gz]")
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--top", required=True)
    s.add_argument("--out-prefix", required=True)
    s.set_defaults(fn=cmd_g2_start)
    s = sp.add_parser("g2-nvt")
    s.add_argument("--top", required=True)
    s.add_argument("--engine-series", required=True)
    s.add_argument("--engine-summary", required=True)
    s.add_argument("--engine-solute-xtc")
    s.add_argument("--start-receipt", help="g2-start receipt; the engine summary must cite its frame SHA")
    s.add_argument("--prior-receipt", help="attempt-1 receipt when an INCONCLUSIVE row is extended (7.1)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g2_nvt, discard_ps=200.0)
    s = sp.add_parser("g2-npt")
    s.add_argument("--top", required=True)
    s.add_argument("--engine-series", required=True)
    s.add_argument("--engine-summary", required=True)
    s.add_argument("--stock-leg", action="append", help="EDR,LOG of an AA-M0 DDAO NPT leg (repeat)")
    s.add_argument("--grid", type=mesh3, default=52, help="PME mesh of the stock legs: N or NX,NY,NZ")
    s.add_argument("--rc", type=float, default=1.2)
    s.add_argument("--prior-receipt")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g2_npt, discard_ps=200.0)
    s = sp.add_parser("g2-rdf")
    s.add_argument("--top", required=True)
    s.add_argument("--water-only", action="store_true")
    s.add_argument("--engine-xtc", required=True)
    s.add_argument("--stock-xtc")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g2_rdf)
    s = sp.add_parser("selftest")
    s.add_argument("--inputs", required=True, help="AA input folder (topology, pre_em.gro)")
    s.add_argument("--chtc-xtc", required=True, help="CHTC aa_mol.xtc (with aa_mol_xyz.npy beside it)")
    s.add_argument("--chtc-log", required=True, help="CHTC md.log (sha256 pinned)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_selftest)
    a = p.parse_args(argv)
    a.argv = list(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
