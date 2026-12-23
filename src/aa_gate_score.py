#!/usr/bin/env python3
"""aa_gate_score.py: LYRA's G0 gate scorer for the AA GPU kernel.

It implements docs/aa_verification_spec.md v1.0 (LOCKED), section 5: G0, G0-CAL and G0-L, with Addendum 1
(2026-12-20 04:40 CST, AA-SPEC-ADDENDUM-1: gating frame modulo lattice, Coulomb (SR)/Potential CPU validity waiver,
V2 FLOOR/CAP on the non-constraint basis, checked .gro writes). v1.2 (AA-SPEC-ADDENDUM-2, G1 hard-condition
evidence) changes only the spec pins: Addendum 2 adds G1 rows to aa_dyn_score and no G0 rule.
- Limits come only from the spec's FLOOR/CAP table and the formula in section 5.3. They are never taken from arguments.
- Physics comes only from the frozen oracle src/aa_fp64_oracle.py v1.0. It is imported read-only; both the oracle and
  spec SHA-256 pins are checked at import.
- Receipts never overwrite an existing file.

Subcommands
  edr-dump    terms and frames of a binary GROMACS .edr (independent XDR reader, float or double; enxio.cpp v5)
  edr-check   validate the reader against a `gmx energy` .xvg of the same .edr
  tpr-params  parameters parsed from `gmx dump -s` text, with the section-2 Track-A identity checks
  g0-cal      section 5.3 G0-CAL: oracle vs the four stock step-0 runs -> e_s(m), repeat floors, L(m), validity
  g0-list     section 5.5 G0-L: pair-list completeness (only k < count; the (e,e) rule; L0 non-excluded pairs,
              L1/L2/L3 every pair)
  g0-engine   section 5.4 engine verdict at the gating frame, using a g0-cal receipt and G0-L receipts
  frame-dump  exact float32 x, v, f and box raw dumps of a trr frame (engine input with v(-dt/2))
  selftest    EDR reader on real lab files + synthetic positive and negative controls of every command

Implementation choices (recorded in every receipt under "conventions"; no engine results existed when written):
 C1  Oracle side of the post-update metrics (V2, P1, K1, U1-U3, C1): leap-frog step 0 from x(0), v(-dt/2) with the
     ORACLE's FP64 forces, then exact SETTLE (= exact SHAKE on the waters, oracle T10) and GROMACS LINCS(order,
     iter) from the TPR. This is the oracle `step0` case "oracle_forces". The same replay driven by the stock trr
     forces is recorded as a descriptive decomposition only.
 C2  Stock leap-frog bookkeeping (upstream md.cpp, vcm.cpp): the step-0 KE and T use v(dt/2) BEFORE COM removal,
     because compute_globals precedes process_and_stopcm_grp. The frame-1 v is AFTER Linear COM removal, which runs
     at step 0 because do_per_step(0, nstcomm) holds. Linear mode corrects v only. The replay mirrors both.
 C3  A stock "Constr. rmsd" of exactly 0.0 when LINCS constraints exist means CPU LINCS did not run: on the GPU
     update path Constraints::rmsd() returns lincs_rmsd() of never-filled data (md.cpp, constr.cpp). e_s(C1) for
     that run is "not computed" (neither 0 nor a failure) and is recorded per run.
 C4  T-coupling at step 0 (tcoupl != No and nsttcouple == 1) or a non-md integrator makes the post-update metrics
     UNCALIBRATED, because the replay has no stochastic lambda. This never happens for the AA-M0 TPRs
     (nsttcouple = 10).
 C5  The V1 and V2 floor/cap both use ||Xi_o||_F of the oracle's non-constraint virial (Addendum 1 A1.3; v1.0 used
     the total virial for V2, a 6.9-7.8x cancellation of float-computed parts). V2 still measures the total virial.
 C6  e_s(P1) = max(max_ab |dP_ab|, |dP_scalar|).
 C7  A metric that is applicable but has no stock value in any run is UNCALIBRATED. The engine metric is then NOT-RUN,
     so G0 can be at best INCOMPLETE. G0 is BLOCKED only when stock exceeds a CAP (section 5.3), or when an
     input-identity check fails (wrong Hamiltonian, frame or pins).
 C8  The "Constr. rmsd" of x(dt) rounded to float32 (stock measures it on stored float coordinates) is recorded as
     the diagnostic rmsd_f32. The gating C1 uses the frozen oracle's FP64 value (section 5.2).
 C9  "Q = 0" for the slot-11 rule means |sum of charges| <= 1e-4, stock's own uncharged cut-off (forcerec.cpp
     set_chargesum). Slot 11 must then be exactly 0.0, the literal section 5.2 rule. Stock itself evaluates
     -V*vc of about -2e-18 kJ/mol for DDAO from its float charges, which no E_T limit can see.
 C10 Gating-frame identity (Addendum 1 A1.1): the stock frames must have bitwise-equal boxes and float32 x equal
     modulo lattice translations, with every per-component residual (after removing the nearest lattice vector)
     <= 1 float32 ULP of max(|x_a|, |x_b|, L). The gating frame is the first run's in the order gpu_a, gpu_b, cpu_a,
     cpu_b. Each run is still compared with the oracle on its own frame. Per-run shifts and residuals are recorded.
 C11 Validity waiver (Addendum 1 A1.2): e_s > CAP on E:Coulomb (SR) or E:Potential does not block when the run is a
     CPU leg (cpu_a, cpu_b) and e_s <= 3 CAP; it is recorded under waived_cap_exceedances. A GPU leg, e_s > 3 CAP or
     any other row still blocks. Limits are unchanged; GPU-only maxima and formula values are recorded descriptively.
 C12 Every write_gro call checks the returned round-trip failure count and retries with 12, 13, 14 and 15 decimals
     (Addendum 1 A1.4); the precision used, or the failure, is recorded. C10-C12 were written after LYRA saw one W7018
     engine step-0 energy row (no virial, no DDAO; spec Addendum 1).

AA-V2 (v2.0), fixed 2026-12-23 before any AA-V2 engine output was read; the locked spec stays in force:
  R1  Same limits for every mode: those of the G0 calibration of record (29 checks for DDAO, 27 for W7018).
  R2  Split PME step (npme N): the kick of an absolute step s is F_short + w F_pme with w = N if s % N == 0, else 0.
      Reported forces, energies and virials are full and unscaled; the constraint virial belongs to the unscaled force
      (separate pass, as in stock). The engine JSON must name npme.
  R3  Repartitioned masses: stock's rule on solute and water; masses come from the topology. dt 0.004 only when no atom is
      lighter than 3.0, with LINCS 6/2 or better; the JSON must name dt, hmr and the LINCS setting. The start frame may
      be another one than the calibration's (--start-trr); its velocities must give 285 to 315 K with the new masses.
      In every mode the engine's frame 0 may differ from the file given with --start-trr by whole box vectors (the engine
      folds waters into the box; rule of Addendum 1 A1.1, one float32 step). Velocities must be bitwise the file's.
  R4  Mesh: the .tpr's, or one at least as fine as stock's choice for the box, with factors 2, 3 and 5 only.
  R5  Step-by-step comparison and time reversal of the integrator: aa_fp64_md.py, limits given there.
  R6  Runs at 4 fs span the same physical time as at 2 fs; energies are sampled at PME steps (aa_dyn_score).
  R7  A stock run is a reference only at the engine's own dt, PME interval and kind of masses (aa_dyn_score).
  R8  C1 (added 2026-12-23 AFTER the first AA-V2 cards; seen: 6.4e-8, 5.1e-8, 8.1e-7, 6.2e-7 for m1, m2, m3a, m3b): engine
      and stock measure the LINCS deviation on stored float32 positions, the oracle on FP64 ones. A perfect engine then
      misses the old limit of 2e-7 in 36, 44, 99.8 and 99.7 % of cases. Limit = the spec's own formula
      min(cap, max(floor, 3 e)) with e = the larger of stock's value and the rms rounding error of a perfect engine on
      this frame (rmsd_rounding). Floor and cap are unchanged. The receipt also gives limit and result of the old rule.
"""
from __future__ import annotations

import argparse
import io
import contextlib
import gzip
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
ORACLE_PATH = _HERE / "aa_fp64_oracle.py"
SPEC_PATH = _ROOT / "docs" / "aa_verification_spec.md"
ORACLE_SHA256 = "7071551fdcc6e942c66cc01b0f8d612eb3782aba83a40de4d7ae5976f553e09f"  # v2.0
SPEC_SHA256 = "07d1afdf451af47f4e0bfcf6ffd28af37b8c76cb8c07f760b336fe26b679ca0f"  # v1.0 + Addenda 1-3
SPEC_A1_SHA256 = "cd4df3ef1e4912fdf1a24cccd9177b331ab0fd44b07419af7d644704f1d91650"  # the v1.0 + Addendum 1 prefix
SPEC_A1_BYTES = 38245
SPEC_A2_SHA256 = "ab56f3c6f730fa0928f662fa80ca89fe96c0f7a5e7855cb08273997f21754573"  # the v1.0 + Addenda 1-2 prefix
SPEC_A2_BYTES = 44364
SPEC_V10_SHA256 = "b4f99b74f6505cdc6ff0cf385d0e0c3d3dbaf2f8766596b4a473b617e40bda1c"  # the locked v1.0 prefix
SPEC_V10_BYTES = 33486
ADDENDUM = "AA-SPEC-ADDENDUM-1 (2026-12-20 04:40 CST)"  # the G0-CAL addendum; Addendum 2 changes no G0-CAL rule
SCORER_VERSION = "aa_gate_score/2.3"
TMP_DIR = _ROOT / ".work" / "lyra" / "tmp"


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


if sha256_file(ORACLE_PATH) != ORACLE_SHA256:
    raise SystemExit("aa_gate_score: oracle SHA-256 differs from the pinned v2.0; refusing (a new oracle version "
                     "needs a spec addendum and a new scorer pin)")
if not SPEC_PATH.is_file() or sha256_file(SPEC_PATH) != SPEC_SHA256:
    raise SystemExit("aa_gate_score: docs/aa_verification_spec.md is missing or differs from the LOCKED v1.0 + "
                     "Addenda 1-3; refusing")
if sha256_bytes(SPEC_PATH.read_bytes()[:SPEC_V10_BYTES]) != SPEC_V10_SHA256:
    raise SystemExit("aa_gate_score: the LOCKED v1.0 text above Addendum 1 was altered; refusing")
if sha256_bytes(SPEC_PATH.read_bytes()[:SPEC_A1_BYTES]) != SPEC_A1_SHA256:
    raise SystemExit("aa_gate_score: the v1.0 + Addendum 1 text above Addendum 2 was altered; refusing")
if sha256_bytes(SPEC_PATH.read_bytes()[:SPEC_A2_BYTES]) != SPEC_A2_SHA256:
    raise SystemExit("aa_gate_score: the v1.0 + Addenda 1-2 text above Addendum 3 was altered; refusing")
_spec = importlib.util.spec_from_file_location("aa_fp64_oracle", ORACLE_PATH)
O = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(O)


def _conventions():
    items, cur = {}, None
    for line in __doc__.split("Implementation choices", 1)[1].splitlines():
        m = re.match(r"^ (C\d+)\s+(.*)$", line)
        if m:
            cur = m.group(1)
            items[cur] = m.group(2).strip()
        elif cur and line.strip():
            items[cur] += " " + line.strip()
    return items


CONVENTIONS = _conventions()

# ---------------------------------------------------------------------------------------------------------------
# Spec 5.3 FLOOR / CAP table (verbatim)
# ---------------------------------------------------------------------------------------------------------------
FLOOR_CAP = {"F1": (5e-6, 2e-5), "F2": (2e-4, 1e-3), "P1": (0.05, 0.5), "K1": (2e-4, 2e-3), "U1": (2e-6, 1e-5),
             "U2": (5e-7, 3e-6), "U3": (1e-3, 5e-3), "C1": (2e-7, 2e-6)}
SLOT10_REL = 1e-6
UNCHARGED_Q = 1e-4  # stock forcerec.cpp set_chargesum cut-off (C9)


def energy_floor_cap(e_ref):
    a = abs(e_ref)
    return max(3e-6 * a, 2e-3), max(3e-5 * a, 2e-2)


def virial_floor_cap(fro):
    return max(3e-6 * fro, 0.05), max(3e-5 * fro, 0.5)


def limit_formula(floor, cap, stock_max):
    return min(cap, max(floor, 3.0 * stock_max))


GMX_EDR_TERMS = ["Bond", "Angle", "Proper Dih.", "Per. Imp. Dih.", "LJ-14", "Coulomb-14", "LJ (SR)", "Coulomb (SR)",
                 "Coul. recip.", "Potential"]
EDR_ALIASES = {"Per. Imp. Dih.": ["Per. Imp. Dih.", "Improper Dih."]}  # 2021.5 printed type 4 as "Improper Dih."
BONDED_TERMS = ["Bond", "Angle", "Proper Dih.", "Per. Imp. Dih.", "LJ-14", "Coulomb-14"]
BONDED_SLOTS = ["Bond", "Angle", "Dih_Prop", "Dih_Imp", "LJ_14", "Coul_14"]
POST_UPDATE = ("V2", "P1", "K1", "U1", "U2", "U3", "C1")
VIR9 = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"]
STOCK_LABELS = ("gpu_a", "gpu_b", "cpu_a", "cpu_b")
REPEAT_PAIRS = (("gpu_a", "gpu_b"), ("cpu_a", "cpu_b"))
ENGINE_FLAGS = {0: "kFlagListOverflow", 1: "kFlagNonFinite", 2: "kFlagBoxTooSmall", 3: "kFlagCellOverflow",
                4: "kFlagListStale"}
NOVA_JSON_TO_SLOT = {"lj_sr": "LJ_SR", "coul_sr": "Coul_SR", "coul_excl": "Coul_Excl", "pme_recip": "PME_Recip",
                     "lj_14": "LJ_14", "coul_14": "Coul_14", "bond": "Bond", "angle": "Angle", "dih_prop": "Dih_Prop",
                     "dih_imp": "Dih_Imp", "coul_self": "Coul_Self", "coul_bg": "Coul_Bg"}


# ---------------------------------------------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------------------------------------------
def _open_bytes(path):
    path = str(path)
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return f.read()
    return Path(path).read_bytes()


def _refuse(path):
    if path and Path(path).exists():
        raise SystemExit(f"refusing to overwrite {path}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        o = float(o)
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    return o


def _write_json(path, obj):
    _refuse(path)
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(_jsonable(obj), indent=1) + "\n")
    os.replace(tmp, path)


def _load_json_lenient(path):
    """Engine JSON written by C++ iostreams may contain nan/inf tokens; map them to JSON NaN/Infinity."""
    txt = Path(path).read_text()
    txt = re.sub(r"(?<![A-Za-z\"])-?nan(?![A-Za-z\"])", "NaN", txt, flags=re.I)
    txt = re.sub(r"(?<![A-Za-z\"])(-?)inf(inity)?(?![A-Za-z\"])", r"\1Infinity", txt, flags=re.I)
    return json.loads(txt)


def read_trr_any(path):
    """All frames of a .trr or .trr.gz. A .gz is gunzipped into the worktree's .work/lyra/tmp, read, and removed."""
    p = str(path)
    if not p.endswith(".gz"):
        return O.read_trr(p)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tp = TMP_DIR / (sha256_bytes(p.encode())[:16] + f".{os.getpid()}.trr")
    try:
        tp.write_bytes(_open_bytes(p))
        return O.read_trr(tp)
    finally:
        if tp.exists():
            tp.unlink()


def frame_sha(x32, H32):
    return sha256_bytes(np.ascontiguousarray(x32, "<f4").tobytes() + np.ascontiguousarray(H32, "<f4").tobytes())


def load_frame(path, frame=0):
    """(x32, H32, all_trr_frames_or_None) from an exact-float32 .gro or a .trr[.gz] frame."""
    p = str(path)
    if p.endswith(".gro"):
        x, H, _, _ = O.read_gro(p)
        return x.astype(np.float32), H.astype(np.float32), None
    frs = read_trr_any(p)
    return frs[frame]["x"].astype(np.float32), frs[frame]["box"].astype(np.float32), frs


# ---------------------------------------------------------------------------------------------------------------
# Binary .edr reader (upstream fileio/enxio.cpp, file_version <= 5; XDR big-endian)
# ---------------------------------------------------------------------------------------------------------------
class _Xdr:
    def __init__(self, b):
        self.b, self.p = b, 0

    def left(self):
        return len(self.b) - self.p

    def _u(self, fmt, n):
        v = struct.unpack_from(fmt, self.b, self.p)[0]
        self.p += n
        return v

    def i32(self):
        return self._u(">i", 4)

    def i64(self):
        return self._u(">q", 8)

    def f32(self):
        return self._u(">f", 4)

    def f64(self):
        return self._u(">d", 8)

    def string(self):
        n = self._u(">I", 4)
        s = self.b[self.p:self.p + n].split(b"\0", 1)[0].decode("latin-1")
        self.p += ((n + 3) // 4) * 4
        return s


def read_edr(path):
    """dict(version, names, units, precision, frames=[dict(step, t, nsum, nsteps, dt, e, blocks)]).

    Per frame: real first_real (-2e10 sentinel), int magic -7777777, int file_version, double t, int64 step, int nsum
    (a single-step sum is written as 0), int64 nsteps (v>=3), double dt (v>=5), int nre, int reserved, int nblock,
    block headers (id, nsub, (type, nr) per subblock), int e_size, 2 ints, then per term real e (+ real eav, real esum
    when nsum > 0), then block data by type (0 int, 1 float, 2 double, 3 int64)."""
    x = _Xdr(_open_bytes(path))
    magic = x.i32()
    if magic > 0:
        raise ValueError("pre-version-2 (old format) .edr is not supported")
    if magic != -55555:
        raise ValueError("not a GROMACS .edr (energy-names magic mismatch)")
    version = x.i32()
    if version > 5:
        raise ValueError(f"edr file_version {version} > 5")
    nre = x.i32()
    names, units = [], []
    for _ in range(nre):
        names.append(x.string())
        units.append(x.string() if version >= 2 else "kJ/mol")
    frames, prec = [], None
    while x.left() > 0:
        start = x.p
        real = None
        cands = ((4, x.f32), (8, x.f64)) if prec is None else ((prec, x.f32 if prec == 4 else x.f64),)
        for size, fn in cands:
            x.p = start
            if fn() > -1e10:
                continue
            if x.left() >= 4 and struct.unpack_from(">i", x.b, x.p)[0] == -7777777:
                prec, real = size, fn
                break
        if real is None:
            raise ValueError(f"energy frame header not recognised at byte {start}")
        x.i32()
        fver = x.i32()
        t = x.f64()
        step = x.i64()
        nsum = x.i32()
        nsteps = x.i64() if fver >= 3 else max(1, nsum)
        dt = x.f64() if fver >= 5 else 0.0
        nre_f = x.i32()
        x.i32()
        nblock = x.i32()
        if nblock < 0 or (nre_f > 0 and nre_f != nre):
            raise ValueError(f"inconsistent frame header at byte {start}")
        bh = []
        for _ in range(nblock):
            bid = x.i32()
            nsub = x.i32()
            bh.append((bid, [(x.i32(), x.i32()) for _ in range(nsub)]))
        x.i32()
        x.i32()
        x.i32()
        e = np.empty(nre_f)
        for i in range(nre_f):
            e[i] = real()
            if nsum > 0:
                real()
                real()
        blocks = []
        for bid, subs in bh:
            data = []
            for typ, nr in subs:
                rd = {0: x.i32, 1: x.f32, 2: x.f64, 3: x.i64}.get(typ)
                if rd is None:
                    raise ValueError(f"edr block sub-type {typ} (char/string) not supported")
                data.append(np.array([rd() for _ in range(nr)]))
            blocks.append(dict(id=bid, data=data))
        frames.append(dict(step=step, t=t, nsum=nsum, nsteps=nsteps, dt=dt, e=e, blocks=blocks))
    return dict(version=version, names=names, units=units, precision=prec, frames=frames)


def edr_term(edr, frame, name):
    for cand in EDR_ALIASES.get(name, [name]):
        if cand in edr["names"]:
            return float(frame["e"][edr["names"].index(cand)])
    return None


def edr_tensor(edr, frame, prefix):
    vals = [edr_term(edr, frame, f"{prefix}-{c}") for c in VIR9]
    return None if any(v is None for v in vals) else np.array(vals).reshape(3, 3)


def read_xvg(path):
    legends, rows = [], []
    for line in Path(path).read_text().splitlines():
        m = re.match(r'^@\s*s(\d+)\s+legend\s+"(.*)"', line)
        if m:
            legends.append(m.group(2))
        elif line.strip() and line[0] not in "@#":
            rows.append([float(t) for t in line.split()])
    return legends, np.array(rows)


def edr_vs_xvg(edr_path, xvg_path, decimals):
    """Worst |edr - xvg| over all values, in units of half the xvg print ULP (<= 1.0 means exact to the print)."""
    edr = read_edr(edr_path)
    leg, rows = read_xvg(xvg_path)
    if len(rows) != len(edr["frames"]):
        return dict(ok=False, why=f"frame count edr {len(edr['frames'])} xvg {len(rows)}")
    tol = 0.5 * 10.0 ** (-decimals) * 1.000001
    worst, n = 0.0, 0
    for k, fr in enumerate(edr["frames"]):
        if abs(fr["t"] - rows[k, 0]) > 1e-6 * max(1.0, abs(fr["t"])):
            return dict(ok=False, why=f"time mismatch at frame {k}")
        for c, name in enumerate(leg):
            v = edr_term(edr, fr, name)
            if v is None:
                return dict(ok=False, why=f"term {name} missing")
            worst = max(worst, abs(v - rows[k, c + 1]) / tol)
            n += 1
    return dict(ok=bool(worst <= 1.0), frames=len(rows), terms=len(leg), values_compared=n,
                worst_over_half_print_ulp=float(worst), precision_bytes=edr["precision"])


def cmd_edr_dump(a):
    edr = read_edr(a.edr)
    sel = edr["frames"] if a.all_frames else edr["frames"][:1] + edr["frames"][-1:]
    out = dict(file=str(a.edr), sha256=sha256_file(a.edr), version=edr["version"], precision_bytes=edr["precision"],
               nre=len(edr["names"]), nframes=len(edr["frames"]), names=edr["names"],
               frames=[dict(step=f["step"], t=f["t"], nsum=f["nsum"],
                            values={n: repr(float(v)) for n, v in zip(edr["names"], f["e"])}) for f in sel])
    print(json.dumps(_jsonable(out), indent=1))
    return 0


def cmd_edr_check(a):
    r = edr_vs_xvg(a.edr, a.xvg, a.decimals)
    r.update(edr_sha256=sha256_file(a.edr), xvg_sha256=sha256_file(a.xvg))
    print(json.dumps(_jsonable(r)))
    return 0 if r["ok"] else 2


# ---------------------------------------------------------------------------------------------------------------
# `gmx dump -s` parameters and the section-2 Track-A identity checks
# ---------------------------------------------------------------------------------------------------------------
TPR_KEYS = ["integrator", "tinit", "dt", "nsteps", "init-step", "comm-mode", "nstcomm", "nstxout", "nstvout",
            "nstfout", "nstlog", "nstcalcenergy", "nstenergy", "cutoff-scheme", "nstlist", "verlet-buffer-tolerance",
            "rlist", "coulombtype", "coulomb-modifier", "rcoulomb", "epsilon-r", "vdw-type", "vdw-modifier",
            "rvdw-switch", "rvdw", "DispCorr", "fourierspacing", "fourier-nx", "fourier-ny", "fourier-nz", "pme-order",
            "ewald-rtol", "ewald-geometry", "epsilon-surface", "tcoupl", "nsttcouple", "pcoupl", "nstpcouple", "tau-p",
            "constraint-algorithm", "continuation", "shake-tol", "lincs-order", "lincs-iter", "lincs-warnangle",
            "ld-seed"]
# (key, accepted values) as `gmx dump` prints them; 2021 prints ewald-geometry as the enum int 0
TPR_IDENTITY_STR = [("integrator", {"md"}), ("cutoff-scheme", {"Verlet"}), ("coulombtype", {"PME"}),
                    ("coulomb-modifier", {"Potential-shift", "Potential-shift-Verlet"}), ("vdw-type", {"Cut-off"}),
                    ("vdw-modifier", {"Force-switch"}), ("DispCorr", {"No"}), ("ewald-geometry", {"3d", "0"}),
                    ("constraint-algorithm", {"Lincs"}), ("comm-mode", {"Linear"})]
TPR_IDENTITY_NUM = [("rcoulomb", 1.2), ("rvdw", 1.2), ("rvdw-switch", 1.0), ("ewald-rtol", 1e-5), ("epsilon-r", 1.0),
                    ("epsilon-surface", 0.0), ("pme-order", 4), ("lincs-order", 4), ("lincs-iter", 1), ("dt", 0.002)]


def parse_tpr_dump(path):
    txt = _open_bytes(path).decode("latin-1")
    out = {}
    for line in txt.splitlines():
        m = re.match(r"^\s{3}([A-Za-z][A-Za-z0-9_\-]*)\s*=\s*(\S.*)$", line)
        if m and m.group(1) in TPR_KEYS and m.group(1) not in out:
            out[m.group(1)] = m.group(2).strip()
    m = re.search(r"^\s*nrdf:\s*(.+)$", txt, re.M)
    if m:
        out["nrdf"] = [float(v) for v in m.group(1).split()]
    return out


def tpr_identity(tp, S):
    """Section-2 Track-A Hamiltonian identity of a TPR dump: (ok, failures, details)."""
    bad = []
    for k, ok_vals in TPR_IDENTITY_STR:
        if tp.get(k) not in ok_vals:
            bad.append(f"{k}={tp.get(k)!r} (Track A: {sorted(ok_vals)})")
    for k, ref in TPR_IDENTITY_NUM:
        try:
            v = float(tp[k])
        except (KeyError, ValueError):
            bad.append(f"{k} missing")
            continue
        if abs(v - ref) > 1e-9 * max(1.0, abs(ref)):
            bad.append(f"{k}={v} (Track A: {ref})")
    det = dict(ndof_oracle=O.ndof(S, comm_removal=True), nrdf_tpr=sum(tp["nrdf"]) if "nrdf" in tp else None)
    if det["nrdf_tpr"] is None:
        bad.append("nrdf missing in the TPR dump")
    elif abs(det["nrdf_tpr"] - det["ndof_oracle"]) > 0.5:
        bad.append(f"N_dof parity: TPR nrdf {det['nrdf_tpr']} vs oracle {det['ndof_oracle']}")
    return not bad, bad, det


def params_from_tpr(tp):
    need = ["rcoulomb", "rvdw", "rvdw-switch", "ewald-rtol", "vdw-modifier", "dt", "pme-order", "fourier-nx",
            "fourier-ny", "fourier-nz"]
    miss = [k for k in need if k not in tp]
    if miss:
        raise SystemExit(f"TPR dump lacks {miss}")
    mdp = {"rcoulomb": tp["rcoulomb"], "rvdw": tp["rvdw"], "rvdw-switch": tp["rvdw-switch"],
           "ewald-rtol": tp["ewald-rtol"], "vdw-modifier": tp["vdw-modifier"], "dt": tp["dt"],
           "pme-order": tp["pme-order"], "epsilon-r": tp.get("epsilon-r", "1"), "dispcorr": tp.get("DispCorr", "No")}
    grid = [int(tp["fourier-nx"]), int(tp["fourier-ny"]), int(tp["fourier-nz"])]
    return O.run_params(mdp, grid=grid, order=int(tp["pme-order"])), grid


def replay_config(tp, S):
    """How stock step 0 must be replayed (C2, C4)."""
    G = O.constraint_groups(S)
    cfg = dict(lincs=(int(tp.get("lincs-order", 4)), int(tp.get("lincs-iter", 1))),
               n_lincs=int((G[3] == 0).sum()) if G is not None else 0,
               com_linear=tp.get("comm-mode", "Linear") == "Linear", ok=True, why=[])
    if tp.get("integrator", "md") != "md":
        cfg["ok"] = False
        cfg["why"].append(f"integrator {tp.get('integrator')} is not leap-frog md")
    if tp.get("tcoupl", "No") not in ("No", "no") and int(tp.get("nsttcouple", 10)) == 1:
        cfg["ok"] = False
        cfg["why"].append("T-coupling at step 0 (nsttcouple = 1)")
    if tp.get("comm-mode", "Linear") not in ("Linear", "None"):
        cfg["ok"] = False
        cfg["why"].append(f"comm-mode {tp.get('comm-mode')} is not replayed")
    cfg["ndof"] = O.ndof(S, comm_removal=tp.get("comm-mode", "Linear") != "None")
    return cfg


def load_system(top, water_only=False):
    S = O.build_system(O.parse_topology(top))
    if water_only:
        S = O.subset_system(S, np.where(np.array(S["moltype"]) == "SOL")[0])
    return S


def system_counts(S):
    G = O.constraint_groups(S)
    return dict(natoms=int(S["natoms"]), n_solute=int((np.array(S["moltype"]) != "SOL").sum()),
                n_settle=int(len(S["settles"])), n_lincs=int((G[3] == 0).sum()) if G is not None else 0,
                n_excl=int(len(S["excl"])), ndof=int(O.ndof(S)))


# ---------------------------------------------------------------------------------------------------------------
# Oracle frame evaluation and the stock-algorithm step-0 replay
# ---------------------------------------------------------------------------------------------------------------
_ORACLE_CACHE = {}


def oracle_frame(S, x32, H32, P):
    key = (frame_sha(x32, H32), S["natoms"], P["beta"], tuple(P["grid"]), P["order"], P["rc"], P["rsw"])
    if key not in _ORACLE_CACHE:
        R = O.evaluate(S, x32.astype(np.float64), H32.astype(np.float64), P, True)
        F = sum(R["F"][k] for k in O.TERMS)
        _ORACLE_CACHE[key] = (R, F, O.grouped_virials(R["V"]))
    return _ORACLE_CACHE[key]


def rmsd_rounding(x, ci, cj, cd, H, n=20000):
    """R8: rms difference between the LINCS deviation measured on float32 positions and its FP64 value, for the FP64
    solution x at n random rigid offsets of a few float32 steps (fixed generator): the error of a perfect engine."""
    rng, L, sq = np.random.default_rng(8), np.diag(H), 0.0

    def rms(y):
        r = y[..., ci, :] - y[..., cj, :]
        r = r - np.rint(r / L) * L
        return np.sqrt(np.mean(((np.linalg.norm(r, axis=-1) - cd) / cd) ** 2, axis=-1))

    ref = rms(x)
    for _ in range(0, n, 5000):
        y = (x + rng.uniform(-1e-6, 1e-6, (5000, 1, 3))).astype(np.float32).astype(np.float64)
        sq += float(np.sum((rms(y) - ref) ** 2))
    return float(np.sqrt(sq / n))


def replay_step0(S, x0, v0, H, P, F, cfg, F_slow=None):
    """Leap-frog step 0 (C1, C2): stock-algorithm constraints; KE before, frame-1 v after COM removal.

    With cfg["npme"] = N > 1 (AA-V2 Mode 2) step 0 is a PME step: the update uses F + (N-1) F_slow, F_slow being the PME
    mesh force, and the constraint virial comes from a second pass with the plain force F, as stock does."""
    npme = int(cfg.get("npme", 1))
    if npme > 1:
        if F_slow is None:
            raise ValueError("a split PME kick needs the mesh force")
        out = replay_step0(S, x0, v0, H, P, F + (npme - 1) * F_slow, dict(cfg, npme=1))
        out["vir_c"] = replay_step0(S, x0, v0, H, P, F, dict(cfg, npme=1))["vir_c"]
        return out
    dt = P["dt"]
    m = S["mass"]
    vu = v0 + dt * F / m[:, None]
    xu = x0 + dt * vu
    G = O.constraint_groups(S)
    out = dict(rmsd=None, rmsd_f32=None, rmsd_rounding=None, lincs_max_rel_dev=None, newton_iters=None)
    if G is None:
        xn = xu
    else:
        ci, cj, cd, kind = G
        xn, _, info = O.shake_exact(x0, xu, m, ci, cj, cd, H)
        out["newton_iters"] = info.get("newton_iters")
        lm = kind == 0
        if lm.any():
            sol = np.unique(np.concatenate([ci[lm], cj[lm]]))
            xl, _, _, _, rmsd, mx = O.lincs_gmx(x0, xu, m, ci[lm], cj[lm], cd[lm], H, *cfg["lincs"])
            xn = xn.copy()
            xn[sol] = xl[sol]
            x32r = xn.astype(np.float32).astype(np.float64)
            d = np.linalg.norm(O.min_image(x32r[ci[lm]] - x32r[cj[lm]], H, np.linalg.inv(H)), axis=1)
            dev = (d - cd[lm]) / cd[lm]
            out.update(rmsd=float(rmsd), lincs_max_rel_dev=float(mx), rmsd_f32=float(np.sqrt(np.mean(dev * dev))),
                       rmsd_rounding=rmsd_rounding(xl[:sol.max() + 1], ci[lm], cj[lm], cd[lm], H))
    v_new = (xn - x0) / dt
    ekh_old = 0.5 * np.einsum("i,ia,ib->ab", m, v0, v0)
    ekh_new = 0.5 * np.einsum("i,ia,ib->ab", m, v_new, v_new)
    ek = 0.5 * (ekh_old + ekh_new)
    v_out = v_new - (m[:, None] * v_new).sum(0) / m.sum() if cfg["com_linear"] else v_new
    out.update(x_new=xn, v_new=v_new, v_out=v_out, ekin=ek, T=2.0 * float(np.trace(ek)) / (cfg["ndof"] * O.BOLTZ),
               vir_c=O.constraint_virial(S, x0, xn - xu, H, dt))
    return out


def oracle_raw(S, x32, H32, v32, P, cfg, forces=None):
    """Oracle-side raw quantities at the gating frame (post-update ones need v and a valid replay)."""
    R, F_o, gv = oracle_frame(S, x32, H32, P)
    raw = dict(F=F_o, E=O.gmx_energies(R["E"]), vir_nc=gv["total_no_constraint"])
    if v32 is not None and cfg["ok"]:
        H = H32.astype(np.float64)
        rp = replay_step0(S, x32.astype(np.float64), v32.astype(np.float64), H, P,
                          F_o if forces is None else forces, cfg, R["F"]["PME_Recip"])
        vir_tot = raw["vir_nc"] + rp["vir_c"]
        Pt = 2.0 / abs(np.linalg.det(H)) * (rp["ekin"] - vir_tot) * O.PRESFAC
        raw.update(vir_tot=vir_tot, P=Pt, Ps=float(np.trace(Pt) / 3.0), T=rp["T"], x1=rp["x_new"], v1=rp["v_out"],
                   rmsd_f32=rp["rmsd_f32"], lincs_max_rel_dev=rp["lincs_max_rel_dev"], newton_iters=rp["newton_iters"])
        if rp["rmsd"] is not None:
            raw["rmsd"], raw["rmsd_rounding"] = rp["rmsd"], rp["rmsd_rounding"]
    return raw, R, gv


def stock_raw(frs, edr, has_lincs):
    """Stock-side raw quantities from trr frames 0/1 and the step-0 EDR frame (C3)."""
    e0 = next((fr for fr in edr["frames"] if fr["step"] == 0), None)
    if e0 is None:
        raise SystemExit("EDR has no step-0 frame")
    notes = {}
    E = {}
    for n in GMX_EDR_TERMS:
        v = edr_term(edr, e0, n)
        if v is not None:
            E[n] = v
    raw = dict(F=frs[0]["f"], E=E)
    for key, pre in (("vir_tot", "Vir"), ("P", "Pres")):
        t = edr_tensor(edr, e0, pre)
        if t is not None:
            raw[key] = t
    for key, name in (("Ps", "Pressure"), ("T", "Temperature")):
        v = edr_term(edr, e0, name)
        if v is not None:
            raw[key] = v
    cr = edr_term(edr, e0, "Constr. rmsd")
    if has_lincs:
        if cr is None:
            notes["C1"] = "EDR lacks Constr. rmsd"
        elif cr == 0.0:
            notes["C1"] = "Constr. rmsd = 0.0: CPU LINCS did not run (GPU update path); not computed (C3)"
        else:
            raw["rmsd"] = cr
    if len(frs) > 1:
        if frs[1]["step"] != 1:
            notes["U"] = f"trr frame 1 is step {frs[1]['step']}, not 1"
        else:
            raw["x1"] = frs[1]["x"]
            if "v" in frs[1]:
                raw["v1"] = frs[1]["v"]
            else:
                notes["U"] = "trr frame 1 has no v"
    else:
        notes["U"] = "trr has no frame 1"
    return raw, notes


# ---------------------------------------------------------------------------------------------------------------
# Metrics (section 5.2) and limits (section 5.3)
# ---------------------------------------------------------------------------------------------------------------
def force_metrics(Ft, Fo, solute_mask):
    m = {}
    d = Ft - Fo
    for tag, sel in (("all", np.ones(len(Fo), bool)), ("solute", solute_mask), ("water", ~solute_mask)):
        if not sel.any():
            continue
        den = float(np.sqrt((Fo[sel] ** 2).sum()))
        m[f"F1_{tag}"] = float(np.sqrt((d[sel] ** 2).sum())) / den if den > 0 else float("inf")
    rms = float(np.sqrt((Fo ** 2).sum(1).mean()))
    m["F2"] = float(np.linalg.norm(d, axis=1).max() / rms)
    return m


def compare(t, r, solute_mask, H):
    """Metric values of test raw t against reference raw r (a missing input leaves the metric absent).
    Non-finite values become +inf, so they fail every limit."""
    m = {}
    if "F" in t and "F" in r:
        m.update(force_metrics(np.asarray(t["F"], float), np.asarray(r["F"], float), solute_mask))
    for name in GMX_EDR_TERMS:
        if name in t.get("E", {}) and name in r.get("E", {}):
            m[f"E:{name}"] = abs(t["E"][name] - r["E"][name])
    for key, mk in (("vir_nc", "V1"), ("vir_tot", "V2")):
        if key in t and key in r:
            m[mk] = float(np.abs(np.asarray(t[key]) - np.asarray(r[key])).max())
    if "P" in t and "P" in r:
        v = float(np.abs(np.asarray(t["P"]) - np.asarray(r["P"])).max())
        if "Ps" in t and "Ps" in r:
            v = max(v, abs(t["Ps"] - r["Ps"]))
        m["P1"] = v
    if "T" in t and "T" in r:
        m["K1"] = abs(t["T"] - r["T"])
    if "x1" in t and "x1" in r:
        dx = np.linalg.norm(O.min_image(np.asarray(t["x1"]) - np.asarray(r["x1"]), H, np.linalg.inv(H)), axis=1)
        m["U1"] = float(dx.max())
        m["U2"] = float(np.sqrt((dx ** 2).mean()))
    if "v1" in t and "v1" in r:
        m["U3"] = float(np.linalg.norm(np.asarray(t["v1"]) - np.asarray(r["v1"]), axis=1).max())
    if "rmsd" in t and "rmsd" in r:
        m["C1"] = abs(t["rmsd"] - r["rmsd"])
    return {k: (float(v) if math.isfinite(v) else float("inf")) for k, v in m.items()}


def applicable_metrics(counts):
    ms = ["F1_all"] + (["F1_solute"] if counts["n_solute"] else []) + (["F1_water"] if counts["n_settle"] else [])
    ms += ["F2"]
    terms = GMX_EDR_TERMS if counts["n_solute"] else [t for t in GMX_EDR_TERMS if t not in BONDED_TERMS]
    ms += [f"E:{t}" for t in terms]
    ms += ["V1", "V2", "P1", "K1", "U1", "U2", "U3"] + (["C1"] if counts["n_lincs"] else [])
    return ms


def floor_cap(mname, oraw):
    if mname.startswith("E:"):
        return energy_floor_cap(oraw["E"][mname[2:]])
    if mname == "V1":
        return virial_floor_cap(float(np.linalg.norm(oraw["vir_nc"])))
    if mname == "V2":  # Addendum 1 A1.3 (C5): the non-constraint basis; available only with the replay's total
        return virial_floor_cap(float(np.linalg.norm(oraw["vir_nc"]))) if "vir_tot" in oraw else (None, None)
    return FLOOR_CAP["F1" if mname.startswith("F1_") else mname]


# Addendum 1 A1.2 (C11): rows whose CPU-leg CAP exceedance is a stock float32 accumulation artifact
CAP_WAIVER_ROWS = ("E:Coulomb (SR)", "E:Potential")
CAP_WAIVER_LEGS = ("cpu_a", "cpu_b")
CAP_WAIVER_MAX_FACTOR = 3.0
GPU_LABELS = ("gpu_a", "gpu_b")


def lattice_identity(xa, Ha, xb, Hb):
    """Addendum 1 A1.1 (C10): are float32 frames a and b equal modulo lattice translations?
    Boxes must be bitwise equal. For every atom and component the residual after removing the nearest lattice vector
    must be <= 1 float32 ULP of max(|x_a|, |x_b|, L) (the scale of the put-in-box shift arithmetic)."""
    xa = np.asarray(xa, np.float32)
    xb = np.asarray(xb, np.float32)
    Ha = np.asarray(Ha, np.float32)
    Hb = np.asarray(Hb, np.float32)
    if xa.shape != xb.shape:
        return dict(ok=False, why="atom counts differ")
    if not np.array_equal(Ha, Hb):
        return dict(ok=False, why="boxes differ")
    H = Ha.astype(np.float64)
    d = xb.astype(np.float64) - xa.astype(np.float64)
    k = np.rint(d @ np.linalg.inv(H))  # GROMACS rows are the box vectors: a lattice vector is k @ H
    r = d - k @ H
    Ld = np.abs(np.diag(H))[None, :]
    scale = np.maximum(np.maximum(np.abs(xa), np.abs(xb)).astype(np.float64), Ld)
    ulp = np.spacing(scale.astype(np.float32)).astype(np.float64)
    ratio = np.abs(r) / ulp
    shifted = np.any(k != 0, axis=1)
    ok = bool(np.all(ratio <= 1.0))
    return dict(ok=ok, bitwise=bool(np.array_equal(xa, xb)), n_atoms_lattice_shifted=int(shifted.sum()),
                n_atoms_rounding_only=int((~shifted & np.any(d != 0, axis=1)).sum()),
                max_abs_shift_vectors=int(np.abs(k).max()) if k.size else 0, max_residual_nm=float(np.abs(r).max()),
                max_residual_over_ulp=float(ratio.max()),
                n_components_over_1ulp=int((ratio > 1.0).sum()))


def write_gro_checked(path, x32, H32, template_lines, title="aa_gate_score frame", precs=(10, 12, 13, 14, 15)):
    """Addendum 1 A1.4 (C12): oracle write_gro with its return checked; retry 12-15 decimals. Returns a record."""
    tried = []
    for prec in precs:
        bad = O.write_gro(path, x32, H32, template_lines, title=title, prec=prec)
        tried.append(dict(prec=prec, roundtrip_failures=int(bad)))
        if bad == 0:
            return dict(path=str(path), written=True, prec=prec, tried=tried, sha256=sha256_file(path))
    return dict(path=str(path), written=False, prec=None, tried=tried, sha256=None)


# ---------------------------------------------------------------------------------------------------------------
# G0-CAL (section 5.3)
# ---------------------------------------------------------------------------------------------------------------
def cmd_g0_cal(a):
    _refuse(a.out)
    S = load_system(a.top, a.water_only)
    counts = system_counts(S)
    tp = parse_tpr_dump(a.tpr_dump)
    ident_ok, ident_bad, ident_det = tpr_identity(tp, S)
    P, grid = params_from_tpr(tp)
    cfg = replay_config(tp, S)
    solute = np.array(S["moltype"]) != "SOL"
    blocked = [f"TPR identity: {b}" for b in ident_bad]
    runs = {}
    for spec in a.run:
        label, trr, edr_path = spec.split(",")
        if label not in STOCK_LABELS or label in runs:
            raise SystemExit(f"run label {label!r}: expected each of {STOCK_LABELS} once")
        runs[label] = (trr, edr_path)
    missing_runs = [s for s in STOCK_LABELS if s not in runs]
    if missing_runs:
        blocked.append(f"calibration needs all four stock runs; missing {missing_runs}")
    frames, raw_s, notes_s, starts = {}, {}, {}, {}
    for label, (trr, edr_path) in runs.items():
        frs = read_trr_any(trr)
        if frs[0]["natoms"] != S["natoms"]:
            raise SystemExit(f"{label}: trr natoms {frs[0]['natoms']} != topology {S['natoms']}")
        if "f" not in frs[0] or "v" not in frs[0] or frs[0]["step"] != 0:
            raise SystemExit(f"{label}: trr frame 0 must be step 0 with x, v and f")
        x32, H32, v32 = (frs[0]["x"].astype(np.float32), frs[0]["box"].astype(np.float32),
                         frs[0]["v"].astype(np.float32))
        frames[label] = (frame_sha(x32, H32), sha256_bytes(np.ascontiguousarray(v32, "<f4").tobytes()))
        edr = read_edr(edr_path)
        raw_s[label], notes_s[label] = stock_raw(frs, edr, counts["n_lincs"] > 0)
        notes_s[label]["files"] = dict(trr=str(trr), trr_sha256=sha256_file(trr), edr=str(edr_path),
                                       edr_sha256=sha256_file(edr_path), edr_precision_bytes=edr["precision"])
        starts.setdefault(frames[label], (x32, H32, v32))
    # Each run is compared with the oracle replay from its own frame-0 x and v(-dt/2). The v are identical for the
    # AA-M0 TPRs (continuation = yes: no startup COM removal, md.cpp); a thread-order ULP difference would not block.
    first = next(lab for lab in STOCK_LABELS + tuple(runs) if lab in runs)
    fsha, vsha = frames[first]
    x32, H32, v32 = starts[frames[first]]
    # Addendum 1 A1.1 (C10): one gating frame modulo lattice translations (stock DD update groups re-image waters)
    frame_identity = {lab: lattice_identity(x32, H32, *starts[frames[lab]][:2]) for lab in runs}
    if not all(fi["ok"] for fi in frame_identity.values()):
        bad_fi = sorted(lab for lab, fi in frame_identity.items() if not fi["ok"])
        blocked.append("the stock runs do not share one gating frame (frame-0 x/box differ beyond lattice translations "
                       f"<= 1 float32 ULP; Addendum 1 A1.1): {bad_fi}")
    H = H32.astype(np.float64)
    oraw_by_start = {k: oracle_raw(S, *st, P, cfg) for k, st in starts.items()}
    oraw, R, gv = oraw_by_start[frames[first]]
    e_s = {lab: compare(raw_s[lab], oraw_by_start[frames[lab]][0], solute, H) for lab in runs}
    trr_force_replay = {}
    if cfg["ok"]:
        for lab in runs:
            o2, _, _ = oracle_raw(S, *starts[frames[lab]], P, cfg, forces=np.asarray(raw_s[lab]["F"], float))
            trr_force_replay[lab] = {k: v for k, v in compare(raw_s[lab], o2, solute, H).items() if k in POST_UPDATE}
    repeat = {f"{p}_vs_{q}": compare(raw_s[p], raw_s[q], solute, H) for p, q in REPEAT_PAIRS
              if p in raw_s and q in raw_s}
    limits, invalid, waived = {}, [], []
    for mname in applicable_metrics(counts):
        if mname == "V1":
            continue
        fl, cp = floor_cap(mname, oraw)
        vals = {lab: e_s[lab][mname] for lab in runs if mname in e_s[lab]}
        nk = "U" if mname[0] == "U" else mname
        absent = {lab: notes_s[lab].get(nk, "stock value absent") for lab in runs if mname not in e_s[lab]}
        if fl is None or not vals:
            why = "; ".join(sorted(set(absent.values()))) or "oracle side unavailable"
            if not cfg["ok"] and mname in POST_UPDATE:
                why = "replay invalid: " + "; ".join(cfg["why"])
            limits[mname] = dict(status="UNCALIBRATED", why=why, per_run_absent=absent)
            continue
        smax = max(vals.values())
        gvals = [v for lab, v in vals.items() if lab in GPU_LABELS]
        gpu_only = (dict(stock_max=max(gvals), limit_formula=limit_formula(fl, cp, max(gvals)),
                         note="descriptive (Addendum 1 A1.2); the gating limit is 'limit'") if gvals else None)
        limits[mname] = dict(floor=fl, cap=cp, stock_max=smax, limit=limit_formula(fl, cp, smax), stock=vals,
                             per_run_absent=absent or None, repeat={k: r.get(mname) for k, r in repeat.items()},
                             gpu_only_descriptive=gpu_only)
        for lab, v in vals.items():
            if not v <= cp:
                msg = f"{mname}: {lab} e_s={v:.6g} > CAP {cp:.6g}"
                if (mname in CAP_WAIVER_ROWS and lab in CAP_WAIVER_LEGS
                        and math.isfinite(v) and v <= CAP_WAIVER_MAX_FACTOR * cp):
                    waived.append(msg + f" (<= {CAP_WAIVER_MAX_FACTOR:g} CAP; waived by Addendum 1 A1.2)")
                else:
                    invalid.append(msg)
    fl, cp = floor_cap("V1", oraw)
    if limits.get("V2", {}).get("limit") is not None:
        limits["V1"] = dict(floor=fl, cap=cp, stock_max_from_V2=limits["V2"]["stock_max"],
                            limit=limit_formula(fl, cp, limits["V2"]["stock_max"]))
    else:
        limits["V1"] = dict(status="UNCALIBRATED", why="V2 is uncalibrated (V1 uses max_s e_s(V2))")
    blocked += [f"stock exceeds CAP: {s}" for s in invalid]
    valid = not blocked
    orec = dict(gmx_energies=oraw["E"], slots={k: R["E"][k] for k in O.TERMS}, vir_nc=oraw["vir_nc"],
                vir_nc_fro=float(np.linalg.norm(oraw["vir_nc"])), excl_beyond_rc=R["counts"].get("excl_beyond_rc"),
                net_charge=R["counts"].get("net_charge"))
    orec.update({k: oraw[k] for k in ("vir_tot", "P", "Ps", "T", "rmsd", "rmsd_f32", "lincs_max_rel_dev",
                                      "newton_iters") if k in oraw})
    out = dict(scorer=SCORER_VERSION, scorer_sha256=sha256_file(__file__), oracle_sha256=ORACLE_SHA256,
               spec_sha256=SPEC_SHA256, conventions=CONVENTIONS, system=a.system, water_only=a.water_only,
               counts=counts, top_sha256=sha256_file(a.top), tpr_dump_sha256=sha256_file(a.tpr_dump),
               tpr_params=tp, tpr_identity=dict(ok=ident_ok, failures=ident_bad, **ident_det),
               grid=grid, grid_matches_calcgrid=bool([int(g) for g in O.gmx_fft_grid(H)] == grid), beta=P["beta"],
               sh_ewald=P["sh_ewald"], replay=dict(cfg, lincs=list(cfg["lincs"])), frame_x32_sha256=fsha,
               frame_v32_sha256=sorted({f[1] for f in frames.values()}),
               v_identical_across_runs=len({f[1] for f in frames.values()}) == 1,
               run_frame_v32_sha256={lab: frames[lab][1] for lab in runs}, box=H32, oracle=orec,
               oracle_post_update_by_v={k[1]: {q: o[0].get(q) for q in ("T", "Ps", "rmsd", "rmsd_f32")}
                                        for k, o in oraw_by_start.items()},
               runs={lab: dict(e_s=e_s[lab], notes=notes_s[lab], stock_rmsd=raw_s[lab].get("rmsd"),
                               stock_T=raw_s[lab].get("T")) for lab in runs},
               trr_force_replay_descriptive=trr_force_replay, repeat_floors_descriptive=repeat, limits=limits,
               addendum=ADDENDUM, frame_identity=frame_identity, gating_frame_run=first,
               waived_cap_exceedances=waived, calibration_valid=valid, blocked_reasons=blocked,
               verdict="CALIBRATION VALID" if valid else "G0 BLOCKED")
    _write_json(a.out, out)
    print(json.dumps(_jsonable(dict(system=a.system, verdict=out["verdict"], blocked=blocked, waived=waived,
                                    limits={k: v.get("limit", v.get("status")) for k, v in limits.items()})), indent=1))
    return 0 if valid else 3


# ---------------------------------------------------------------------------------------------------------------
# G0-L (section 5.5)
# ---------------------------------------------------------------------------------------------------------------
def list_check(S, x32, H32, ent, lst, radius, kind):
    """Completeness of an entity-pair list. L0: every non-excluded atom pair with r < radius. L1/L2/L3: every atom
    pair. Inter-entity pairs need (e_i, e_j) in either order; intra-entity non-excluded pairs need (e, e)."""
    N = S["natoms"]
    fmt = []
    if len(ent) != N:
        fmt.append(f"entity map length {len(ent)} != natoms {N}")
    if len(lst) < 1:
        fmt.append("empty list file")
    if fmt:
        return dict(ok=False, format_errors=fmt)
    if ent.min() < 0:
        fmt.append("negative entity id")
    o = S["settles"][:, 0] if len(S["settles"]) else np.zeros(0, np.int64)
    if len(o):
        if not (np.all(ent[o] == ent[o + 1]) and np.all(ent[o] == ent[o + 2])):
            fmt.append("a water's atoms map to different entities")
        if len(np.unique(ent[o])) != len(o):
            fmt.append("two waters share an entity")
        sol = np.setdiff1d(np.arange(N), np.concatenate([o, o + 1, o + 2]))
        if len(np.intersect1d(ent[sol], ent[o])):
            fmt.append("a solute entity id collides with a water entity id")
    ne = int(ent.max()) + 1
    count = int(lst[0])
    cap = (len(lst) - 1) // 2
    if not 0 <= count <= cap:
        fmt.append(f"count {count} outside [0, capacity {cap}]")
        count = max(0, min(count, cap))
    pairs = lst[1:1 + 2 * count].reshape(-1, 2)
    if len(pairs) and (pairs.min() < 0 or pairs.max() >= ne):
        fmt.append("list entry outside the entity id range")
        pairs = pairs[(pairs.min(1) >= 0) & (pairs.max(1) < ne)]
    have = np.unique(np.minimum(pairs[:, 0], pairs[:, 1]) * ne + np.maximum(pairs[:, 0], pairs[:, 1]))
    ekeys = np.unique(S["excl_keys"])
    # The pairs come in parts, in the order of O.find_pairs; only entity keys are kept (holding all pairs took 2.6 GB at 1.70 nm).
    n_pairs = n_excl_inter = 0
    need, miss, lost_excl = ([], []), ([], []), []  # [0] inter-entity, [1] intra-entity
    for i, j, r2 in pairs_in_parts(x32.astype(np.float64), H32.astype(np.float64), float(radius)):
        n_pairs += len(i)
        excl = _in_sorted(i * N + j, ekeys)
        ei, ej = ent[i], ent[j]
        inter = ei != ej
        key = np.minimum(ei, ej) * ne + np.maximum(ei, ej)  # intra-entity: e * ne + e
        for w, req in enumerate((inter & ~excl if kind == "L0" else inter, ~inter & ~excl)):
            q = np.flatnonzero(req)
            k, first_at = np.unique(key[q], return_index=True)
            need[w].append(k)
            lost = ~_in_sorted(k, have)
            s = q[first_at[lost]]
            miss[w].append((k[lost], i[s], j[s], r2[s]))
        excl_inter = inter & excl
        n_excl_inter += int(excl_inter.sum())
        k = np.unique(key[excl_inter])
        lost_excl.append(k[~_in_sorted(k, have)])
    need_inter, need_intra = (np.unique(np.concatenate(q)) if q else np.zeros(0, np.int64) for q in need)
    n_miss, first = [], []
    for q in miss:
        k, i, j, r2 = (np.concatenate(c) for c in zip(*q)) if q else (np.zeros(0, np.int64),) * 4
        k, first_at = np.unique(k, return_index=True)  # the first pair of each missing key, in the order of the parts
        n_miss.append(len(k))
        for kk, s in zip(k[:10], first_at[:10]):
            first.append(dict(entities=[int(kk // ne), int(kk % ne)], atoms=[int(i[s]), int(j[s])],
                              r=float(np.sqrt(r2[s]))))
    return dict(ok=not fmt and n_miss == [0, 0], format_errors=fmt, count=count,
                capacity=cap, n_entities=ne, atom_pairs_within_radius=n_pairs,
                required_inter_entity_pairs=int(len(need_inter)), required_intra_ee_entries=int(len(need_intra)),
                missing_inter=n_miss[0], missing_intra_ee=n_miss[1], first_missing=first,
                excluded_inter_entity_atom_pairs=n_excl_inter,
                excluded_inter_entity_uncovered=int(len(np.unique(np.concatenate(lost_excl)))) if lost_excl else 0)


def _in_sorted(k, ref):
    """k in ref, for a sorted ref."""
    if not len(ref):
        return np.zeros(len(k), bool)
    return ref[np.minimum(np.searchsorted(ref, k), len(ref) - 1)] == k


def pairs_in_parts(x, H, rcut, part=1 << 19):
    """The pairs of O.find_pairs, same rule and same order, as parts (i, j, r2). Its limits on the box apply."""
    Hinv = np.linalg.inv(H)
    diag = np.diag(H).copy()
    off = float(np.abs(H - np.diag(diag)).sum())
    if off > 1e-3 * diag.min():
        raise ValueError("general triclinic boxes are not supported")
    margin = 2.0 * off + 1e-7
    if rcut + margin >= 0.5 * diag.min():
        raise ValueError("cut-off exceeds half the box")
    s = x @ Hinv
    s -= np.floor(s)
    xw = s * diag
    xw = np.where(xw >= diag, xw - diag, xw)
    xw = np.where(xw < 0.0, 0.0, xw)
    P = O.cKDTree(xw, boxsize=diag).query_pairs(rcut + margin, output_type="ndarray")
    for a in range(0, len(P), part):
        i, j = P[a:a + part].min(1).astype(np.int64), P[a:a + part].max(1).astype(np.int64)
        dr = O.min_image(x[j] - x[i], H, Hinv)
        r2 = np.einsum("ij,ij->i", dr, dr)
        k = r2 < rcut * rcut
        yield i[k], j[k], r2[k]


def read_u32(path):
    """Strict little-endian uint32 dump (AA-V2 lists and entity maps)."""
    b = _open_bytes(path)
    if not b or len(b) % 4:
        raise SystemExit(f"{Path(path).name}: {len(b)} bytes is no whole, non-empty uint32 file")
    return np.frombuffer(b, dtype="<u4").astype(np.int64)


def cmd_g0_list(a):
    _refuse(a.out)
    S = load_system(a.top, a.water_only)
    x32, H32, _ = load_frame(a.coords, a.frame)
    if len(x32) != S["natoms"]:
        raise SystemExit("coordinates and topology differ in atom count")
    ent, lst = read_u32(a.entity), read_u32(a.list)
    res = list_check(S, x32, H32, ent, lst, a.radius, a.kind)
    out = dict(scorer=SCORER_VERSION, scorer_sha256=sha256_file(__file__), oracle_sha256=ORACLE_SHA256,
               spec_sha256=SPEC_SHA256, kind=a.kind, radius=float(a.radius), step=a.step,
               frame_x32_sha256=frame_sha(x32, H32), coords_sha256=sha256_file(a.coords),
               entity_sha256=sha256_file(a.entity), list_sha256=sha256_file(a.list),
               verdict="PASS" if res["ok"] else "FAIL", **res)
    _write_json(a.out, out)
    print(json.dumps(_jsonable({k: out.get(k) for k in ("kind", "radius", "verdict", "count", "missing_inter",
                                                        "missing_intra_ee", "format_errors")})))
    return 0 if res["ok"] else 2


# ---------------------------------------------------------------------------------------------------------------
# G0 engine verdict (section 5.4)
# ---------------------------------------------------------------------------------------------------------------
def engine_slots(ej):
    return {NOVA_JSON_TO_SLOT[k]: float(v) for k, v in ej.get("energy", {}).items() if k in NOVA_JSON_TO_SLOT}


def slots_to_gmx(sl):
    g = {"Bond": sl["Bond"], "Angle": sl["Angle"], "Proper Dih.": sl["Dih_Prop"], "Per. Imp. Dih.": sl["Dih_Imp"],
         "LJ-14": sl["LJ_14"], "Coulomb-14": sl["Coul_14"], "LJ (SR)": sl["LJ_SR"],
         "Coulomb (SR)": sl["Coul_SR"] + sl["Coul_Excl"] + sl["Coul_Self"],
         "Coul. recip.": sl["PME_Recip"] + sl["Coul_Bg"]}
    g["Potential"] = sum(g.values())
    return g


def _vir6_to_33(v6):
    v = np.asarray(v6, float)
    T = np.zeros((3, 3))
    for k, (p, q) in enumerate(O.VIR6):
        T[p, q] = T[q, p] = v[k]
    return T


LINCS_4FS = (6, 2)  # PI rule for 4 fs: order and iterations at least these (one iteration leaves 9e-5 instead of 2e-6)


def g0_mode(a, tp, P, cfg, H32, lightest):
    """AA-V2 modes on top of the TPR's settings (rules R2-R4 above): what was asked for, plus the
    reasons to refuse it. Changes P and cfg in place. Without the new options nothing changes."""
    npme, factor = int(getattr(a, "npme", None) or 1), float(getattr(a, "hmr_factor", None) or 1.0)
    tpr_grid, tpr_dt, why = list(P["grid"]), float(P["dt"]), []
    if getattr(a, "dt", None):
        P["dt"] = float(a.dt)
    if getattr(a, "grid", None):
        P["grid"] = [int(g) for g in a.grid]
    if getattr(a, "lincs", None):
        cfg["lincs"] = tuple(int(v) for v in a.lincs)
    elif P["dt"] > 0.003:
        cfg["lincs"] = LINCS_4FS
    if P["dt"] > 0.003 and cfg["n_lincs"] and any(g < w for g, w in zip(cfg["lincs"], LINCS_4FS)):
        why.append(f"dt 0.004 needs LINCS order >= 6 and >= 2 iterations, not {cfg['lincs']}")
    cfg["npme"] = npme
    stock = O.gmx_fft_grid(H32)
    if npme not in (1, 2):
        why.append(f"npme {npme} is not a qualified mode")
    if not any(abs(P["dt"] - d) < 1e-12 for d in (0.002, 0.004, tpr_dt)):
        why.append(f"dt {P['dt']} is not 0.002 or 0.004")
    if P["dt"] > 0.003 and lightest * factor < 3.0 - 1e-6:
        why.append(f"dt 0.004 needs repartitioned masses: the lightest atom has {lightest * factor:.3f}")
    why += mesh_rule(P["grid"], tpr_grid, H32)
    return dict(npme=npme, dt=P["dt"], hmr_factor=factor, grid=list(P["grid"]), tpr_grid=tpr_grid, stock_grid=stock,
                lincs=list(cfg["lincs"])), why


def mesh_rule(grid, tpr_grid, H32):
    """R4: the .tpr's own mesh is always right; any other mesh must be at least as fine as stock's choice for the box in
    every direction, with prime factors 2, 3 and 5 only."""
    if list(grid) == list(tpr_grid):
        return []
    stock, why = O.gmx_fft_grid(H32), []
    if any(g < s for g, s in zip(grid, stock)):
        why.append(f"mesh {list(grid)} is coarser than stock's choice {stock} for this box")
    if any(set(_factors(g)) - {2, 3, 5} for g in grid):
        why.append(f"mesh {list(grid)} has prime factors above 5")
    return why


def _factors(n):
    out, d = [], 2
    while n > 1:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    return out


def cmd_g0_engine(a):
    _refuse(a.out)
    cal = json.loads(Path(a.cal).read_text())
    ej = _load_json_lenient(a.json)
    track = ej.get("GMX5X_AA_TRACK", ej.get("track", "UNLABELLED"))
    if str(track).upper() not in ("A", "TRACK_A"):
        raise SystemExit(f"engine dump is labelled Track {track!r}: G0 scores Track A only (Track B is B0, section 8)")
    S = load_system(a.top, cal.get("water_only", False))
    counts = system_counts(S)
    tp = parse_tpr_dump(a.tpr_dump)
    P, grid = params_from_tpr(tp)
    cfg = replay_config(tp, S)
    solute = np.array(S["moltype"]) != "SOL"
    x32, H32, _ = load_frame(a.coords)
    H = H32.astype(np.float64)
    lightest = float(S["mass"].min())
    mode, blocked = g0_mode(a, tp, P, cfg, H32, lightest)
    S = O.repartition_masses(S, mode["hmr_factor"])
    grid, checks = P["grid"], {}
    if not cal.get("calibration_valid"):
        blocked.append("G0-CAL invalid: " + "; ".join(cal.get("blocked_reasons", [])))
    if sha256_file(a.tpr_dump) != cal["tpr_dump_sha256"]:
        blocked.append("TPR dump differs from the calibration's")
    heavy = lightest * mode["hmr_factor"] >= 3.0 - 1e-6
    frame, frame_v, own_start, lat = cal["frame_x32_sha256"], cal["frame_v32_sha256"], False, None
    here = frame_sha(x32, H32)
    if getattr(a, "start_trr", None):  # rule R3
        st = read_trr_any(a.start_trr)[0]
        sx, sH = st["x"].astype(np.float32), st["box"].astype(np.float32)
        given, mode["start_trr_sha256"] = frame_sha(sx, sH), sha256_file(a.start_trr)
        own_start = heavy or given != frame
        if given != frame and not heavy:
            blocked.append("a start frame other than the calibration's is for repartitioned masses only")
        if own_start:
            frame, frame_v = given, [sha256_bytes(np.ascontiguousarray(st["v"].astype(np.float32), "<f4").tobytes())]
        if here != given:  # the engine folds waters into the box when it builds its lists: Addendum 1 A1.1
            lat = mode["start_frame_modulo_box"] = lattice_identity(sx, sH, x32, H32)
    if here != frame and not (lat and lat["ok"]):
        blocked.append("engine coordinates are not the " + ("given start frame" if own_start else
                       "calibration's gating frame") + " (float32 x/box differ" +
                       (", also modulo box vectors)" if lat else ")"))
    if counts != cal["counts"]:
        blocked.append("topology counts differ from the calibration's")
    v32, frs = None, None
    if a.trr01:
        frs = read_trr_any(a.trr01)
        if frame_sha(frs[0]["x"].astype(np.float32), frs[0]["box"].astype(np.float32)) != here:
            blocked.append("engine trr frame 0 is not the frame of --coords")
        if int(frs[0]["step"]) % mode["npme"]:
            blocked.append(f"engine trr starts at step {frs[0]['step']}, not a PME step")
        if "v" in frs[0]:
            v32 = frs[0]["v"].astype(np.float32)
            same_v = sha256_bytes(np.ascontiguousarray(v32, "<f4").tobytes()) in frame_v
            if heavy:  # velocities of a run with normal masses would mean 580 K here
                T0 = float(np.sum(S["mass"][:, None] * v32.astype(float) ** 2)) / (O.ndof(S) * O.BOLTZ)
                mode["start_T"] = T0
                if not 285.0 < T0 < 315.0:
                    blocked.append(f"start velocities are {T0:.0f} K with the repartitioned masses")
            if not same_v and (own_start or not heavy):
                blocked.append("engine trr frame-0 v differs from the " + ("given start frame's" if own_start else
                               "calibration's v(-dt/2)"))
    oraw, R, gv = oracle_raw(S, x32, H32, v32, P, cfg)
    for k, v in cal["oracle"]["gmx_energies"].items():
        if own_start or lat or grid != mode["tpr_grid"] and k in ("Coul. recip.", "Potential"):
            continue  # another frame, or another mesh: these two differ from the record by the mesh error
        if abs(oraw["E"][k] - v) > 1e-12 * max(1.0, abs(v)):
            blocked.append(f"oracle re-evaluation differs from the calibration record ({k})")
            break
    ident = {}
    eb = ej.get("beta")
    ident["beta_float_equal"] = bool(eb is not None and np.float32(eb) == np.float32(P["beta"]))
    ident["grid_equal"] = [int(g) for g in ej.get("grid", [])] == grid
    bx = ej.get("box")
    ident["box_float_equal"] = bool(bx is not None and len(bx) == 3
                                    and all(np.float32(bx[k]) == H32[k, k] for k in range(3))
                                    and not np.any(H32 - np.diag(np.diag(H32))))
    ident["natoms_equal"] = int(ej.get("n_solute", -1)) + 3 * int(ej.get("n_waters", -1)) == S["natoms"]
    ident["ndof_equal"] = int(ej.get("ndof", -1)) == O.ndof(S)
    if "npme" in ej or mode["npme"] > 1:
        ident["npme_equal"] = int(ej.get("npme", -1)) == mode["npme"]
    if "dt" in ej or mode["dt"] > 0.003:
        ident["dt_float_equal"] = np.float32(ej.get("dt", -1)) == np.float32(mode["dt"])
    if counts["n_lincs"] and ("lincs_order" in ej or mode["dt"] > 0.003):
        ident["lincs_equal"] = [ej.get("lincs_order"), ej.get("lincs_iter")] == mode["lincs"]
    if "hmr" in ej or mode["dt"] > 0.003:
        ident["hmr_equal"] = ej.get("hmr") is (lightest * mode["hmr_factor"] >= 2.0)
    blocked += [f"engine input identity: {k} is false" for k, v in ident.items() if not v]
    Fe = np.fromfile(a.forces, dtype="<f8")
    if Fe.size != 3 * S["natoms"]:
        raise SystemExit("engine force dump has the wrong size")
    eraw = dict(F=Fe.reshape(-1, 3))
    sl = engine_slots(ej)
    miss_slots = [s for s in O.NOVA_SLOTS if s not in sl]
    if not miss_slots:
        eraw["E"] = slots_to_gmx(sl)
    if "virial_force" in ej and "virial_pme" in ej:
        eraw["vir_nc"] = _vir6_to_33(ej["virial_force"]) + _vir6_to_33(ej["virial_pme"])
        if "step0_virial_constraint" in ej:
            eraw["vir_tot"] = eraw["vir_nc"] + _vir6_to_33(ej["step0_virial_constraint"])
    if ej.get("step0_pressure_tensor") is not None:
        eraw["P"] = np.asarray(ej["step0_pressure_tensor"], float).reshape(3, 3)
        eraw["Ps"] = float(ej.get("step0_pressure", np.trace(eraw["P"]) / 3.0))
    if ej.get("step0_temperature") is not None:
        eraw["T"] = float(ej["step0_temperature"])
    if ej.get("step0_constr_rmsd") is not None:
        eraw["rmsd"] = float(ej["step0_constr_rmsd"])
    if frs is not None and len(frs) > 1 and frs[1]["step"] == frs[0]["step"] + 1:
        eraw["x1"] = frs[1]["x"]
        if "v" in frs[1]:
            eraw["v1"] = frs[1]["v"]
    em = compare(eraw, oraw, solute, H)
    lim = {k: dict(v) for k, v in cal["limits"].items()}
    for mname in applicable_metrics(counts):
        L, old = lim.get(mname, {}), None
        if mname == "C1" and "limit" in L and oraw.get("rmsd_rounding") is not None:  # rule R8
            old = L["limit"]
            L = dict(L, limit=limit_formula(L["floor"], L["cap"], max(L["stock_max"], oraw["rmsd_rounding"])))
        if "limit" not in L:
            checks[mname] = dict(status="NOT-RUN", why=f"limit {L.get('status', 'absent')}: {L.get('why', '')}")
        elif mname not in em:
            why = "engine JSON lacks slots" if mname.startswith("E:") and miss_slots else \
                "engine did not provide this quantity (post-update metrics need --trr01 and step0_* JSON fields)"
            checks[mname] = dict(status="NOT-RUN", why=why, limit=L["limit"])
        else:
            checks[mname] = dict(value=em[mname], limit=L["limit"], ok=bool(em[mname] <= L["limit"]))
            if old is not None:
                checks[mname].update(rounding=oraw["rmsd_rounding"], engine=eraw["rmsd"], oracle=oraw["rmsd"],
                                     old_rule=dict(limit=old, ok=bool(em[mname] <= old)))
    if not miss_slots:
        es = R["E"]["Coul_Self"]
        d = abs(sl["Coul_Self"] - es)
        checks["slot10_self"] = dict(engine=sl["Coul_Self"], oracle=es, rel=d / abs(es),
                                     ok=bool(d <= SLOT10_REL * abs(es)))
        q = float(np.sum(S["q"]))
        if abs(q) <= UNCHARGED_Q:
            checks["slot11_zero"] = dict(engine=sl["Coul_Bg"], net_charge=q, ok=sl["Coul_Bg"] == 0.0)
        for s in BONDED_SLOTS:
            if R["E"][s] == 0.0:
                checks[f"structural_zero_{s}"] = dict(engine=sl[s], ok=sl[s] == 0.0)
        for k, ref in (("gmx_coulomb_sr", "Coulomb (SR)"), ("gmx_coul_recip", "Coul. recip."), ("total", "Potential")):
            if k in ej.get("energy", {}):
                v = float(ej["energy"][k])
                checks[f"json_consistency_{k}"] = dict(json=v, from_slots=eraw["E"][ref], descriptive=True,
                                                       rel=abs(v - eraw["E"][ref]) / max(1.0, abs(eraw["E"][ref])))
    else:
        checks["slots"] = dict(status="NOT-RUN", why=f"engine JSON lacks slots {miss_slots}")
    for k in ("missed_pairs", "overflow_flags"):
        if k in ej:
            v = int(ej[k])
            c = dict(value=v, ok=v == 0)
            if k == "overflow_flags":
                c["bits"] = [nm for b, nm in ENGINE_FLAGS.items() if v >> b & 1]
            checks[k] = c
        else:
            checks[k] = dict(status="NOT-RUN", why=f"engine JSON lacks {k}")
    rc = float(tp["rcoulomb"])
    gl = {}
    for path in a.g0l:
        r = json.loads(Path(path).read_text())
        gl.setdefault(r["kind"], []).append((path, r))
    declared = {"L1": ej.get("rlist_outer"), "L2": ej.get("rlist_inner")}
    for kind in ("L0", "L1", "L2"):
        if kind not in gl:
            checks[f"G0L_{kind}"] = dict(status="NOT-RUN", why=f"no {kind} receipt")
            continue
        oks, why = [], []
        for path, r in gl[kind]:
            good = r["verdict"] == "PASS"
            if r["frame_x32_sha256"] != frame:
                good = False
                why.append(f"{path}: receipt frame is not the gating frame")
            if kind == "L0" and abs(r["radius"] - rc) > 1e-9:
                good = False
                why.append(f"{path}: L0 radius {r['radius']} != rc {rc}")
            if kind != "L0" and not r["radius"] > rc:
                good = False
                why.append(f"{path}: {kind} radius {r['radius']} <= rc")
            oks.append(good)
        if declared.get(kind) is not None and not any(abs(r["radius"] - float(declared[kind])) < 1e-6
                                                      for _, r in gl[kind]):
            oks.append(False)
            why.append(f"no {kind} receipt at the engine-declared radius {declared[kind]}")
        checks[f"G0L_{kind}"] = dict(ok=all(oks), receipts=[p for p, _ in gl[kind]], why=why or None)
    failing = [k for k, c in checks.items() if c.get("ok") is False]
    not_run = [k for k, c in checks.items() if c.get("status") == "NOT-RUN"]
    verdict = "BLOCKED" if blocked else "FAIL" if failing else "INCOMPLETE" if not_run else "PASS"
    out = dict(scorer=SCORER_VERSION, scorer_sha256=sha256_file(__file__), oracle_sha256=ORACLE_SHA256,
               spec_sha256=SPEC_SHA256, conventions=CONVENTIONS, system=cal["system"], track="A", mode=mode,
               n_checks=sum(1 for c in checks.values() if not c.get("descriptive")),
               n_ok=sum(1 for c in checks.values() if c.get("ok") is True),
               cal_sha256=sha256_file(a.cal), engine_json_sha256=sha256_file(a.json),
               engine_forces_sha256=sha256_file(a.forces), coords_sha256=sha256_file(a.coords),
               trr01_sha256=sha256_file(a.trr01) if a.trr01 else None, input_identity=ident, metrics=em,
               checks=checks, blocked_reasons=blocked, failing=failing, not_run=not_run, verdict=verdict)
    _write_json(a.out, out)
    print(json.dumps(_jsonable(dict(system=cal["system"], mode=mode, verdict=verdict,
                                    checks=f"{out['n_ok']}/{out['n_checks']}", blocked=blocked, failing=failing,
                                    not_run=not_run)), indent=1))
    return {"PASS": 0, "INCOMPLETE": 5, "FAIL": 4, "BLOCKED": 3}[verdict]


def cmd_selftest_modes(a):
    """AA-V2 controls on the real gating frame: synthetic engine dumps for every mode, written by the separate FP64
    integrator (aa_fp64_md) in float32, must pass all checks (only the three list receipts are missing); planted errors
    must fail or be refused."""
    import aa_fp64_md as M
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite")
    out.mkdir(parents=True)
    cal = json.loads(Path(a.cal).read_text())
    S = load_system(a.top, cal.get("water_only", False))
    tp = parse_tpr_dump(a.tpr_dump)
    P, grid = params_from_tpr(tp)
    fr = read_trr_any(a.trr)[0]
    x32, v32, H32 = (fr[k].astype(np.float32) for k in ("x", "v", "box"))
    n_sol = int(np.sum(np.array(S["moltype"]) != "SOL"))
    memo, plain = {}, O.evaluate

    def cached(S_, x_, H_, P_, *q, **kw):  # forces and energies do not depend on the mode: only x and the mesh count
        key = (sha256_bytes(np.ascontiguousarray(x_).tobytes()), tuple(P_["grid"]), repr(q), repr(sorted(kw)))
        if key not in memo:
            memo[key] = plain(S_, x_, H_, P_, *q, **kw)
        return memo[key]

    S3 = O.repartition_masses(S, 3.0)
    dry = dict(S3, mass=np.where(np.array(S["moltype"]) == "SOL", S["mass"], S3["mass"]))
    heavyO = dict(S3, mass=np.where((np.array(S["moltype"]) == "SOL") & (S["mass"] > 2), S["mass"], S3["mass"]))
    v3 = M.maxwell_start(S3, x32.astype(float), H32.astype(float), 300.0, np.random.default_rng(5)).astype(np.float32)
    res = {}

    def case(name, want, npme=1, dt=0.002, K=None, Se=None, factor=1.0, lincs=None, v0=None, scaled=False, kick=None,
             js_edit=None, ask=None, x32=x32, step=0):
        """Engine side: masses Se, kick factor kick, virial pass or not. Scorer side: npme, dt, factor, K."""
        Se, K, v0 = S if Se is None else Se, list(K or grid), v32 if v0 is None else v0
        lincs = lincs or (LINCS_4FS if dt > 0.003 else (4, 1))
        FF = M.Forces(Se, H32.astype(float), dict(P, dt=dt, grid=K), threads=a.threads)
        f = list(M.run(FF, x32.astype(float), v0.astype(float), 1, kick or npme, lincs, nstcomm=100, ev_every=1,
                       f32=True, scaled_virial=scaled))
        R = cached(S, x32.astype(np.float64), H32.astype(np.float64), dict(P, grid=K), True)
        gv, inv = O.grouped_virials(R["V"]), {q: k for k, q in NOVA_JSON_TO_SLOT.items()}
        rmsd = f[0]["rmsd"]
        if rmsd is not None:
            q = O.constraint_groups(Se)
            q = [z[q[3] == 0] for z in q[:3]]
            r = O.min_image(f[1]["x"][q[0]].astype(np.float32).astype(float) - f[1]["x"][q[1]].astype(np.float32),
                            H32.astype(float), np.linalg.inv(H32.astype(float)))
            rmsd = float(np.sqrt(np.mean((np.linalg.norm(r, axis=1) / q[2] - 1.0) ** 2)))
        E = {inv[k]: float(R["E"][k]) for k in O.NOVA_SLOTS}
        if abs(float(np.sum(S["q"]))) <= UNCHARGED_Q:
            E[inv["Coul_Bg"]] = 0.0
        js = dict(GMX5X_AA_TRACK="A", n_solute=n_sol, n_waters=(S["natoms"] - n_sol) // 3, ndof=O.ndof(S), npme=npme,
                  dt=float(np.float32(dt)), beta=float(np.float32(P["beta"])), grid=K, missed_pairs=0, overflow_flags=0,
                  box=[float(H32[k, k]) for k in range(3)], energy=E, virial_force=O.vir6(gv["virialForce"]),
                  virial_pme=O.vir6(gv["virialPme"]), step0_temperature=f[0]["T"], step0_constr_rmsd=rmsd,
                  step0_pressure_tensor=list(np.asarray(f[0]["P"]).reshape(-1)),
                  step0_pressure=float(np.trace(f[0]["P"]) / 3.0), step0_virial_constraint=O.vir6(f[0]["vir_c"]),
                  hmr=bool(Se["mass"].min() >= 2.0), lincs_order=lincs[0], lincs_iter=lincs[1])
        for k, q in (js_edit or {}).items():
            js[k] = q
            if q is None:
                del js[k]
        t = out / name
        t.mkdir()
        (t / "e.json").write_text(json.dumps(_jsonable(js)))
        Fo = sum(R["F"][k] for k in O.TERMS)
        np.asarray(Fo).astype(np.float32).astype("<f8").tofile(t / "f.f64")
        for n_, q in enumerate(((x32, v0), (f[1]["x"], f[1]["v"]))):
            O.write_trr(t / f"{n_}.trr", q[0], H32, v=q[1], step=step + n_, t=(step + n_) * dt)
        (t / "x.trr").write_bytes((t / "0.trr").read_bytes() + (t / "1.trr").read_bytes())
        ns = dict(cal=a.cal, top=a.top, tpr_dump=a.tpr_dump, coords=str(t / "0.trr"), json=str(t / "e.json"),
                  forces=str(t / "f.f64"), trr01=str(t / "x.trr"), g0l=[], out=str(t / "score.json"), npme=npme, dt=dt,
                  hmr_factor=factor, grid=K, lincs=None)
        ns.update(ask or {})
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_g0_engine(argparse.Namespace(**ns))
        r = json.loads((t / "score.json").read_text())
        lists = ["G0L_L0", "G0L_L1", "G0L_L2"]
        good = r["verdict"] == "INCOMPLETE" and not r["failing"] and sorted(r["not_run"]) == lists
        got = "OK" if good else r["verdict"]
        ok = got == want if want in ("OK", "BLOCKED") else r["verdict"] == "FAIL" and set(want) <= set(r["failing"])
        res[name] = dict(ok=ok, got=got, checks=f"{r['n_ok']}/{r['n_checks']}", failing=r["failing"],
                         blocked=r["blocked_reasons"])
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {got} {r['n_ok']}/{r['n_checks']} "
              f"{', '.join(r['failing'][:6] or r['blocked_reasons'][:2])}"[:260], flush=True)
        for q in ("x.trr", "f.f64", "0.trr", "1.trr"):
            (t / q).unlink()

    O.evaluate = cached
    try:
        m3 = dict(dt=0.004, factor=3.0, Se=S3, v0=v3)
        case("mode1", "OK")
        case("mode2", "OK", npme=2)
        case("mode3", "OK", **m3)
        if system_counts(S)["n_lincs"]:
            case("mode3_lincs_8_2", "OK", lincs=(8, 2), ask=dict(lincs=[8, 2]), **m3)
            case("bad_lincs_4_1", "BLOCKED", lincs=(4, 1), ask=dict(lincs=[4, 1]), **m3)
            case("bad_lincs_4_1_in_json", "BLOCKED", lincs=(4, 1), **m3)
            case("bad_lincs_4_1_not_told", ["U1", "C1"], lincs=(4, 1), js_edit=dict(lincs_order=6, lincs_iter=2), **m3)
            case("bad_json_without_lincs", "BLOCKED", js_edit=dict(lincs_order=None), **m3)
        case("mode3_npme2", "OK", npme=2, **m3)
        two = list(M.run(M.Forces(S3, H32.astype(float), dict(P, dt=0.004), threads=a.threads), x32.astype(float),
                         v3.astype(float), 2, 2))[-1]
        x4 = two["x"].astype(np.float32)
        v4 = (two["v"] * math.sqrt(300.0 / M.temperature(S3, two["v"]))).astype(np.float32)
        O.write_trr(out / "start4.trr", x4, H32, v=v4, step=6250, t=25.0)
        O.write_trr(out / "hot.trr", x4, H32, v=v32, step=6250, t=25.0)
        own = dict(m3, npme=2, x32=x4, v0=v4, step=6250, ask=dict(start_trr=str(out / "start4.trr")))
        case("mode3_own_start_frame", "OK", **own)
        L = np.diag(H32)
        far = x4.copy()  # as stock writes it: some waters outside the box, some split across a face
        w = far[n_sol:].reshape(-1, 3, 3)
        w[:25] -= np.array([L[0], 0, 0], np.float32)
        w[25:50] += np.array([0, L[1], 0], np.float32)
        w[50:60, 2] -= np.array([0, 0, L[2]], np.float32)
        O.write_trr(out / "far.trr", far, H32, v=v4, step=6250, t=25.0)
        fold = M.fold_waters(far, H32, n_sol)
        off = fold.copy()
        off[n_sol + 4, 1] += np.float32(2e-6)
        told = dict(own, ask=dict(start_trr=str(out / "far.trr")))
        case("mode3_start_folded", "OK", **dict(told, x32=fold))
        case("bad_start_one_atom_moved_2e-6nm", "BLOCKED", **dict(told, x32=off))
        case("bad_start_folded_other_velocities", "BLOCKED", **dict(told, x32=fold, v0=v3))
        O.write_trr(out / "gating.trr", x32, H32, v=v32, step=0, t=0.0)
        there = x32.copy()
        there[n_sol:n_sol + 90] += np.array([0, 0, L[2]], np.float32)
        case("mode2_other_image", "OK", npme=2, x32=there, ask=dict(start_trr=str(out / "gating.trr")))
        case("bad_other_image_not_told", "BLOCKED", npme=2, x32=there)
        case("bad_start_not_told", "BLOCKED", **dict(own, ask=None))
        case("bad_start_other_frame", "BLOCKED", **dict(own, x32=x32))
        case("bad_start_other_velocities", "BLOCKED", **dict(own, v0=v3))
        case("bad_start_580K", "BLOCKED", **dict(own, v0=v32, ask=dict(start_trr=str(out / "hot.trr"))))
        case("bad_start_odd_step", "BLOCKED", **dict(own, step=6251))
        case("bad_start_in_mode1", "BLOCKED", x32=x4, v0=v4, ask=dict(start_trr=str(out / "start4.trr")))
        case("bad_gating_frame_580K", "BLOCKED", **dict(m3, v0=v32))
        fine = [54, 54, 54]
        case("mesh_54", "OK", npme=2, K=fine)
        case("bad_single_kick", ["U2", "U3"], npme=2, kick=1)
        case("bad_double_kick_in_mode1", ["U2", "U3"], npme=1, kick=2)
        case("bad_scaled_virial", ["V2", "P1"], npme=2, scaled=True)
        case("bad_water_not_repartitioned", ["U3", "K1"], js_edit=dict(hmr=True), **dict(m3, Se=dry))
        case("bad_oxygen_mass_kept", ["U3", "K1"], **dict(m3, Se=heavyO))
        case("bad_json_without_npme", "BLOCKED", npme=2, js_edit=dict(npme=None))
        case("bad_json_npme1", "BLOCKED", npme=2, js_edit=dict(npme=1))
        case("bad_json_dt", "BLOCKED", js_edit=dict(dt=0.002), **m3)
        case("bad_json_without_hmr", "BLOCKED", js_edit=dict(hmr=None), **m3)
        case("bad_4fs_light_hydrogens", "BLOCKED", dt=0.004)
        case("bad_mesh_48", "BLOCKED", K=[48, 48, 48])
        case("bad_mesh_56", "BLOCKED", K=[56, 56, 56])
        case("bad_mesh_not_told", "BLOCKED", K=fine, ask=dict(grid=None))
    finally:
        O.evaluate = plain
    for q in ("start4.trr", "hot.trr", "far.trr", "gating.trr"):
        (out / q).unlink()
    n = sum(r["ok"] for r in res.values())
    _write_json(out / "selftest_modes.json", dict(scorer=SCORER_VERSION, scorer_sha256=sha256_file(__file__),
                                                  oracle_sha256=ORACLE_SHA256, system=cal["system"], n_pass=n,
                                                  n_fail=len(res) - n, results=res))
    print(f"SELFTEST-MODES {'PASS' if n == len(res) else 'FAIL'} {n}/{len(res)}")
    return 0 if n == len(res) else 1


def cmd_frame_dump(a):
    """Exact float32 raw dumps (<f4, row-major) of a trr frame: <prefix>_x.f32, _v.f32, _f.f32 (when present) and
    _box.f32 (3x3), for an engine that needs the gating frame's x AND v(-dt/2) (to-gro writes x only)."""
    frs = read_trr_any(a.trr)
    fr = frs[a.frame]
    if fr["precision"] != 4:
        raise SystemExit("double-precision trr: refusing (the gating frame is the float32 stock trr)")
    out = dict(trr=str(a.trr), trr_sha256=sha256_file(a.trr), frame=a.frame, step=fr["step"], natoms=fr["natoms"],
               frame_x32_sha256=frame_sha(fr["x"].astype(np.float32), fr["box"].astype(np.float32)), files={})
    for key, arr in (("x", fr.get("x")), ("v", fr.get("v")), ("f", fr.get("f")), ("box", fr.get("box"))):
        if arr is None:
            continue
        p = Path(f"{a.prefix}_{key}.f32")
        _refuse(p)
        tmp = Path(str(p) + ".part")
        np.ascontiguousarray(arr, dtype="<f4").tofile(tmp)
        os.replace(tmp, p)
        back = np.fromfile(p, dtype="<f4").reshape(arr.shape)
        if not np.array_equal(back.astype(np.float64), arr):
            raise SystemExit(f"{p}: float32 round trip failed")
        out["files"][key] = dict(path=str(p), sha256=sha256_file(p))
    if "v" in fr:
        out["frame_v32_sha256"] = sha256_bytes(np.ascontiguousarray(fr["v"], "<f4").tobytes())
    print(json.dumps(_jsonable(out), indent=1))
    return 0


def cmd_tpr_params(a):
    tp = parse_tpr_dump(a.dump)
    out = dict(params=tp)
    if a.top:
        S = load_system(a.top, a.water_only)
        ok, bad, det = tpr_identity(tp, S)
        out.update(identity_ok=ok, identity_failures=bad, **det, replay=replay_config(tp, S))
    print(json.dumps(_jsonable(out), indent=1))
    return 0


# ---------------------------------------------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------------------------------------------
def _xdr_str(s):
    b = s.encode() + b"\0"
    return struct.pack(">I", len(b)) + b + b"\0" * ((-len(b)) % 4)


def _write_edr_test(path, names, frames):
    """Minimal enx v5 float .edr writer (a self-test vehicle only; the reader is validated on real files in E1)."""
    out = struct.pack(">iii", -55555, 5, len(names))
    for n in names:
        out += _xdr_str(n) + _xdr_str("kJ/mol")
    for step, t, vals in frames:
        out += struct.pack(">fiid", -2e10, -7777777, 5, t) + struct.pack(">qiqd", step, 0, 1, 0.0)
        out += struct.pack(">iiiiii", len(names), 0, 0, 0, 0, 0)
        out += struct.pack(">" + "f" * len(vals), *vals)
    Path(path).write_bytes(out)


def _write_trr_frames(path, H32, frames):
    parts = []
    for k, (x, v, f) in enumerate(frames):
        tmp = Path(str(path) + f".f{k}")
        O.write_trr(tmp, x, H32, v=v, f=f, step=k, t=0.0001 * k)
        parts.append(tmp.read_bytes())
        tmp.unlink()
    Path(path).write_bytes(b"".join(parts))


def _tpr_dump_text(grid, nrdf, overrides=None):
    kv = {"integrator": "md", "dt": "0.002", "nsteps": "1", "comm-mode": "Linear", "nstcomm": "100",
          "nstcalcenergy": "1", "cutoff-scheme": "Verlet", "rlist": "1.224", "coulombtype": "PME",
          "coulomb-modifier": "Potential-shift", "rcoulomb": "1.2", "epsilon-r": "1", "vdw-type": "Cut-off",
          "vdw-modifier": "Force-switch", "rvdw-switch": "1", "rvdw": "1.2", "DispCorr": "No",
          "fourier-nx": str(grid[0]), "fourier-ny": str(grid[1]), "fourier-nz": str(grid[2]), "pme-order": "4",
          "ewald-rtol": "1e-05", "ewald-geometry": "3d", "epsilon-surface": "0", "tcoupl": "V-rescale",
          "nsttcouple": "10", "pcoupl": "No", "constraint-algorithm": "Lincs", "continuation": "true",
          "lincs-order": "4", "lincs-iter": "1"}
    kv.update(overrides or {})
    lines = ["inputrec:"] + [f"   {k:<30} = {v}" for k, v in kv.items()] + ["   grpopts:", f"      nrdf:  {nrdf:10g}"]
    return "\n".join(lines) + "\n"


def cmd_selftest(a):
    out_dir = Path(a.out)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True)
    res = {}

    def rec(name, ok, **kw):
        res[name] = dict(ok=ok, **kw)
        tag = "PASS" if ok else ("NOT-RUN" if ok is None else "FAIL")
        print(f"[{tag}] {name} {json.dumps(_jsonable(kw))[:300]}", flush=True)

    # E1: the EDR reader against real lab xvg files (full-precision columns)
    root = Path(a.lab_edr_root) if a.lab_edr_root else None
    pairs = [] if root is None else [(root / "gates/A2W/gate.edr", root / "gates/A2W/energy.xvg", 12),
             (root / "gates/A2S/gate.edr", root / "gates/A2S/energy.xvg", 12),
             (root / "legs/core.A1.D01.NPT.20fs.P4/seg1.edr", root / "legs/core.A1.D01.NPT.20fs.P4/seg1.energy.xvg", 6)]
    if pairs and all(p.is_file() and q.is_file() for p, q, _ in pairs):
        rs = [edr_vs_xvg(p, q, d) for p, q, d in pairs]
        rec("E1_edr_reader_vs_lab_xvg", all(r["ok"] for r in rs), files=len(rs),
            values=sum(r.get("values_compared", 0) for r in rs),
            worst=max(r.get("worst_over_half_print_ulp", 9.9) for r in rs))
    else:
        rec("E1_edr_reader_vs_lab_xvg", None, note="lab files not readable here")
    names = ["Potential", "Temperature"]
    _write_edr_test(out_dir / "rt.edr", names, [(0, 0.0, [-1.5, 300.25]), (1, 0.002, [-2.5, 301.0])])
    e = read_edr(out_dir / "rt.edr")
    rec("E2_edr_writer_reader_roundtrip", e["names"] == names and float(e["frames"][1]["e"][1]) == 301.0
        and e["precision"] == 4 and len(e["frames"]) == 2)
    rec("E3_conventions_parsed", sorted(CONVENTIONS, key=lambda c: int(c[1:])) == [f"C{k}" for k in range(1, 13)],
        n=len(CONVENTIONS))
    # T1: TPR dump parsing + identity, positive and negative
    T = O.parse_topology(Path(a.inputs) / "SURF74__q0__pH4p8-AA.top")
    S = O.build_system(T)
    counts = system_counts(S)
    x, H, _, _ = O.read_gro(Path(a.inputs) / "pre_em.gro")
    x32 = O.settle_project(S, x, H).astype(np.float32)
    H32 = H.astype(np.float32)
    grid = [52, 52, 52]
    (out_dir / "tpr_ok.txt").write_text(_tpr_dump_text(grid, counts["ndof"]))
    ok_a, bad_a, _ = tpr_identity(parse_tpr_dump(out_dir / "tpr_ok.txt"), S)
    td = out_dir / "tpr_dump_dt1e-4.txt"
    td.write_text(_tpr_dump_text(grid, counts["ndof"], {"dt": "0.0001"}))
    tp = parse_tpr_dump(td)
    ok_b, bad_b, _ = tpr_identity(tp, S)
    (out_dir / "tpr_bad.txt").write_text(_tpr_dump_text(grid, counts["ndof"] + 3, {"vdw-modifier": "Potential-shift"}))
    ok_c, bad_c, _ = tpr_identity(parse_tpr_dump(out_dir / "tpr_bad.txt"), S)
    (out_dir / "tpr_tc1.txt").write_text(_tpr_dump_text(grid, counts["ndof"], {"nsttcouple": "1"}))
    cfg_tc1 = replay_config(parse_tpr_dump(out_dir / "tpr_tc1.txt"), S)
    rec("T1_tpr_parse_identity", ok_a and not bad_a and (not ok_b) and bad_b == ["dt=0.0001 (Track A: 0.002)"]
        and (not ok_c) and len(bad_c) == 2 and not cfg_tc1["ok"], negative=bad_c, tc1=cfg_tc1["why"])
    # synthetic stock runs at dt = 1e-4 ps (pre_em forces then give small displacements; identity flags dt only)
    P, _ = params_from_tpr(tp)
    cfg = replay_config(tp, S)
    R, Fo, gv = oracle_frame(S, x32, H32, P)
    rng = np.random.default_rng(810456)
    x64, H64 = x32.astype(np.float64), H32.astype(np.float64)
    vr = rng.normal(size=x32.shape) * np.sqrt(O.BOLTZ * 300.0 / S["mass"])[:, None]
    ci, cj, cd, _ = O.constraint_groups(S)
    xp, _, _ = O.shake_exact(x64, x64 + 1e-6 * vr, S["mass"], ci, cj, cd, H64)
    v32 = ((xp - x64) / 1e-6).astype(np.float32)  # velocities tangent to the constraint manifold
    v64 = v32.astype(np.float64)
    names = GMX_EDR_TERMS + ["Kinetic En.", "Temperature", "Pressure", "Constr. rmsd"] + \
        [f"Vir-{c}" for c in VIR9] + [f"Pres-{c}" for c in VIR9]
    top = str(Path(a.inputs) / "SURF74__q0__pH4p8-AA.top")

    def synth_run(tag, noise=2e-7, solute_scale=1.0, gpu=False, term_shift=None, v_ulp=False, lattice=None,
                  x0_delta=None, nudge=None, vir_xx_shift=0.0):
        F = Fo * (1.0 + noise * rng.standard_normal(Fo.shape))
        F[:35] *= solute_scale
        F32 = F.astype(np.float32)
        vr32 = v32.copy()
        if v_ulp:
            vr32[100, 0] = np.nextafter(vr32[100, 0], np.float32(np.inf))
        rp = replay_step0(S, x64, vr32.astype(np.float64), H64, P, F32.astype(np.float64), cfg)
        g = dict(O.gmx_energies(R["E"]))
        for k, dv in (term_shift or {}).items():
            g[k] += dv
        vir = gv["total_no_constraint"] + rp["vir_c"]
        Pt = 2.0 / abs(np.linalg.det(H64)) * (rp["ekin"] - vir) * O.PRESFAC
        vals = [g[n] for n in GMX_EDR_TERMS] + [float(np.trace(rp["ekin"])), rp["T"], float(np.trace(Pt) / 3.0),
                                                 0.0 if gpu else rp["rmsd"]]
        vir_w = vir.copy()
        vir_w[0, 0] += vir_xx_shift  # V2-only perturbation (the Pres-* terms keep the unshifted virial)
        vals += list(vir_w.reshape(-1)) + list(Pt.reshape(-1))
        trr, edr = out_dir / f"{tag}.trr", out_dir / f"{tag}.edr"
        x0w, x1w = x32.copy(), rp["x_new"].astype(np.float32)
        for at, kv in (lattice or []):  # Addendum 1 A1.1: exact float32 lattice moves of frames 0 and 1 alike
            sh = (np.asarray(kv, np.float64) @ H64).astype(np.float32)
            x0w[at] = (x0w[at] + sh).astype(np.float32)
            x1w[at] = (x1w[at] + sh).astype(np.float32)
        for at, dv in (x0_delta or []):
            x0w[at] = (x0w[at] + np.asarray(dv, np.float32)).astype(np.float32)
        for at, c, n_ulp in (nudge or []):
            for _ in range(n_ulp):
                x0w[at, c] = np.nextafter(x0w[at, c], np.float32(np.inf))
        _write_trr_frames(trr, H32, [(x0w, vr32, F32), (x1w, rp["v_out"].astype(np.float32), F32)])
        _write_edr_test(edr, names, [(0, 0.0, vals), (1, 0.0001, vals)])
        return f"{tag.split('.')[0]},{trr},{edr}"

    good = [synth_run(t, gpu=t.startswith("gpu")) for t in STOCK_LABELS]
    ns = dict(system="ddao_synth", top=top, tpr_dump=str(td), water_only=False)
    rc = cmd_g0_cal(argparse.Namespace(run=good, out=str(out_dir / "cal_good.json"), **ns))
    cal = json.loads((out_dir / "cal_good.json").read_text())
    other = [b for b in cal["blocked_reasons"] if not b.startswith("TPR identity: dt=")]
    lims = cal["limits"]
    rec("S1_cal_positive", rc == 3 and not other and all("limit" in lims[m] for m in applicable_metrics(counts))
        and sorted(lims["C1"]["stock"]) == ["cpu_a", "cpu_b"],
        blocked_other=other, F1_limit=lims["F1_all"].get("limit"), C1_runs=sorted(lims["C1"].get("stock", {})),
        C1_gpu_note=cal["runs"]["gpu_a"]["notes"].get("C1"))
    # engine tests need a valid calibration: mask only the synthetic dt identity flag, in a separate file
    cal_ok = dict(cal, calibration_valid=not other, blocked_reasons=other)
    (out_dir / "cal_good_dtmasked.json").write_text(json.dumps(_jsonable(cal_ok)))
    bad = good[:3] + [synth_run("cpu_b.bad", solute_scale=1.0 + 2e-3)]
    rc2 = cmd_g0_cal(argparse.Namespace(run=bad, out=str(out_dir / "cal_bad_force.json"), **ns))
    cb = json.loads((out_dir / "cal_bad_force.json").read_text())
    rec("S2_cal_negative_force", rc2 == 3 and any("F1_solute" in b for b in cb["blocked_reasons"]),
        reasons=[b for b in cb["blocked_reasons"] if "dt=" not in b][:3])
    vul = good[:3] + [synth_run("cpu_b.vulp", v_ulp=True)]
    cmd_g0_cal(argparse.Namespace(run=vul, out=str(out_dir / "cal_v_ulp.json"), **ns))
    cv = json.loads((out_dir / "cal_v_ulp.json").read_text())
    rec("S2b_cal_per_run_v", not [b for b in cv["blocked_reasons"] if "dt=" not in b]
        and cv["v_identical_across_runs"] is False and len(cv["frame_v32_sha256"]) == 2
        and cv["runs"]["cpu_b"]["e_s"]["U3"] < 1e-5)
    fd = cmd_frame_dump(argparse.Namespace(trr=good[0].split(",")[1], frame=0, prefix=str(out_dir / "fd")))
    xb = np.fromfile(out_dir / "fd_x.f32", dtype="<f4").reshape(-1, 3)
    vb = np.fromfile(out_dir / "fd_v.f32", dtype="<f4").reshape(-1, 3)
    rec("S2c_frame_dump_exact", fd == 0 and np.array_equal(xb, x32) and np.array_equal(vb, v32))
    selfE = R["E"]["Coul_Self"]
    bad2 = good[:3] + [synth_run("cpu_b.map", term_shift={"Coulomb (SR)": -selfE, "Coul. recip.": selfE})]
    cmd_g0_cal(argparse.Namespace(run=bad2, out=str(out_dir / "cal_bad_map.json"), **ns))
    cm = json.loads((out_dir / "cal_bad_map.json").read_text())
    rec("S3_cal_negative_term_map", any("E:Coulomb (SR)" in b for b in cm["blocked_reasons"])
        and any("E:Coul. recip." in b for b in cm["blocked_reasons"]))
    # G0-L lists from the oracle pair search (canonical entities: solute atom k -> k, water w -> 35 + w)
    N = S["natoms"]
    o = S["settles"][:, 0]
    ent = np.arange(N, dtype=np.int64)
    for k in range(3):
        ent[o + k] = 35 + np.arange(len(o))
    i, j, _, _ = O.find_pairs(x64, H64, 1.3)
    ne = int(ent.max()) + 1
    ei, ej = ent[i], ent[j]
    kk = np.unique(np.minimum(ei, ej)[ei != ej] * ne + np.maximum(ei, ej)[ei != ej])
    full = np.stack([kk // ne, kk % ne], 1)
    pad = np.full((50, 2), 999999)

    def wlist(name, pairs_, count=None, entity=ent):
        arr = np.concatenate([[len(pairs_) if count is None else count], np.concatenate([pairs_, pad]).reshape(-1)])
        arr.astype("<i4").tofile(out_dir / f"{name}.i32")
        entity.astype("<i4").tofile(out_dir / f"{name}_entity.i32")
        return str(out_dir / f"{name}.i32"), str(out_dir / f"{name}_entity.i32")

    gro_rec = write_gro_checked(out_dir / "frame.gro", x32, H32,
                                (Path(a.inputs) / "pre_em.gro").read_text().splitlines()[2:2 + N])
    if not gro_rec["written"]:
        raise SystemExit(f"selftest frame.gro could not be written exactly: {gro_rec['tried']}")

    def g0l(tag, files, kind, radius):
        lp, ep = files
        r = cmd_g0_list(argparse.Namespace(top=top, water_only=False, coords=str(out_dir / "frame.gro"), frame=0,
                                           entity=ep, list=lp, radius=radius, kind=kind, step=0,
                                           out=str(out_dir / f"g0l_{tag}.json")))
        return r, json.loads((out_dir / f"g0l_{tag}.json").read_text())

    full_files = wlist("list_full", full)
    r_l0, _ = g0l("L0", full_files, "L0", 1.2)
    r_l1, j_l1 = g0l("L1", full_files, "L1", 1.3)
    r_l2, _ = g0l("L2", full_files, "L2", 1.25)
    rec("S4_g0l_positive", r_l0 == 0 and r_l1 == 0 and r_l2 == 0, required=j_l1["required_inter_entity_pairs"],
        excluded_inter=j_l1["excluded_inter_entity_atom_pairs"])
    drop = int(np.where((full[:, 0] < 35) & (full[:, 1] >= 35))[0][0])
    r_d, j_d = g0l("drop1", wlist("list_drop1", np.delete(full, drop, 0)), "L1", 1.3)
    rec("S5_g0l_negative_drop_one", r_d == 2 and j_d["missing_inter"] == 1, first=j_d["first_missing"][:1])
    ent_c = ent.copy()
    ent_c[:35] = 0
    ent_c[35:] = ent[35:] - 34
    ne_c = int(ent_c.max()) + 1
    eci, ecj = ent_c[i], ent_c[j]
    kc = np.unique(np.minimum(eci, ecj)[eci != ecj] * ne_c + np.maximum(eci, ecj)[eci != ecj])
    clus = np.stack([kc // ne_c, kc % ne_c], 1)
    r_c1, j_c1 = g0l("ee_missing", wlist("list_cluster", clus, entity=ent_c), "L1", 1.3)
    r_c2, _ = g0l("ee_present", wlist("list_cluster_ee", np.concatenate([clus, [[0, 0]]]), entity=ent_c), "L1", 1.3)
    rec("S6_g0l_ee_rule", r_c1 == 2 and j_c1["missing_intra_ee"] == 1 and r_c2 == 0,
        intra_required=j_c1["required_intra_ee_entries"])
    r_o, j_o = g0l("count_over", wlist("list_over", full, count=len(full) + 51), "L1", 1.3)
    rec("S7_g0l_count_semantics", r_o == 2 and any("capacity" in s for s in j_o["format_errors"]))
    # engine dumps in NOVA's exact JSON layout (aa_standalone_bench.cu --dump-json)
    E = R["E"]
    rp_o = replay_step0(S, x64, v64, H64, P, Fo, cfg)
    vtot = gv["total_no_constraint"] + rp_o["vir_c"]
    Pt_o = 2.0 / abs(np.linalg.det(H64)) * (rp_o["ekin"] - vtot) * O.PRESFAC
    _write_trr_frames(out_dir / "eng.trr", H32, [(x32, v32, Fo.astype(np.float32)),
                                                 (rp_o["x_new"].astype(np.float32), rp_o["v_out"].astype(np.float32),
                                                  Fo.astype(np.float32))])

    def eng(tag, dE_self=0.0, fscale=1.0, nan=False, step0=True, g0l_list=None, track="A", flags=0, bg=0.0):
        en = {"lj_sr": E["LJ_SR"], "coul_sr": E["Coul_SR"], "coul_excl": E["Coul_Excl"],
              "coul_self": E["Coul_Self"] + dE_self, "pme_recip": E["PME_Recip"], "coul_bg": bg,
              "lj_14": E["LJ_14"], "coul_14": E["Coul_14"], "bond": E["Bond"], "angle": E["Angle"],
              "dih_prop": E["Dih_Prop"], "dih_imp": E["Dih_Imp"]}
        en["gmx_coulomb_sr"] = en["coul_sr"] + en["coul_excl"] + en["coul_self"]
        en["gmx_coul_recip"] = en["pme_recip"] + en["coul_bg"]
        en["total"] = sum(v for k, v in en.items() if k in NOVA_JSON_TO_SLOT)
        js = {"GMX5X_AA_TRACK": track, "n_solute": 35, "n_waters": int(len(o)), "ndof": counts["ndof"],
              "beta": float(np.float32(P["beta"])), "sh_ewald": P["sh_ewald"], "grid": grid,
              "box": [float(H32[k, k]) for k in range(3)], "missed_pairs": 0, "overflow_flags": flags, "energy": en,
              "virial_force": O.vir6(gv["virialForce"]), "virial_pme": O.vir6(gv["virialPme"]),
              "rlist_outer": 1.3, "rlist_inner": 1.25}
        if step0:
            js.update(step0_temperature=rp_o["T"], step0_pressure_tensor=list(Pt_o.reshape(-1)),
                      step0_pressure=float(np.trace(Pt_o) / 3.0), step0_constr_rmsd=rp_o["rmsd"],
                      step0_virial_constraint=O.vir6(rp_o["vir_c"]))
        txt = json.dumps(_jsonable(js), indent=1)
        if nan:
            txt = re.sub(r'"lj_sr": [^,]+', '"lj_sr": nan', txt)
        jp = out_dir / f"eng_{tag}.json"
        jp.write_text(txt)
        fp = out_dir / f"eng_{tag}.f64"
        (Fo * fscale).astype(np.float32).astype("<f8").tofile(fp)
        nsx = argparse.Namespace(cal=str(out_dir / "cal_good_dtmasked.json"), top=top, tpr_dump=str(td),
                                 coords=str(out_dir / "frame.gro"), json=str(jp), forces=str(fp),
                                 trr01=str(out_dir / "eng.trr") if step0 else "",
                                 g0l=g0l_list if g0l_list is not None else [str(out_dir / f"g0l_{k}.json")
                                                                            for k in ("L0", "L1", "L2")],
                                 out=str(out_dir / f"score_{tag}.json"))
        try:
            rcx = cmd_g0_engine(nsx)
        except SystemExit as ex:
            return None, dict(verdict=f"REFUSED: {ex}")
        return rcx, json.loads((out_dir / f"score_{tag}.json").read_text())

    r_ok, s_ok = eng("ok")
    rec("S8_engine_positive_PASS", r_ok == 0 and s_ok["verdict"] == "PASS", verdict=s_ok["verdict"],
        blocked=s_ok.get("blocked_reasons"), not_run=s_ok.get("not_run"), failing=s_ok.get("failing"))
    _, s0 = eng("self_in_bound", dE_self=1.0)  # 6.7e-7 relative: inside the 1e-6 slot-10 bound
    rec("S9a_engine_slot10_inside_bound", "slot10_self" not in s0["failing"]
        and "E:Coulomb (SR)" in s0["failing"], failing=s0["failing"])
    _, s1 = eng("self_off", dE_self=10.0)  # 6.7e-6 relative: outside
    rec("S9_engine_slot10_FAIL", s1["verdict"] == "FAIL" and "slot10_self" in s1["failing"], failing=s1["failing"])
    _, s2 = eng("force_off", fscale=1.0 + 1e-4)
    rec("S10_engine_force_FAIL", s2["verdict"] == "FAIL" and "F1_all" in s2["failing"], failing=s2["failing"][:4])
    _, s3 = eng("nan", nan=True)
    rec("S11_engine_nan_FAIL", s3["verdict"] == "FAIL" and "E:LJ (SR)" in s3["failing"], failing=s3["failing"][:4])
    _, s4 = eng("forces_only", step0=False)
    rec("S12_engine_forces_only_INCOMPLETE", s4["verdict"] == "INCOMPLETE"
        and set(s4["not_run"]) == {"V2", "P1", "K1", "U1", "U2", "U3", "C1"}, not_run=s4["not_run"])
    _, s5 = eng("no_g0l", g0l_list=[str(out_dir / "g0l_L0.json")])
    rec("S13_engine_missing_G0L_INCOMPLETE", s5["verdict"] == "INCOMPLETE" and "G0L_L1" in s5["not_run"])
    _, s6 = eng("stale", flags=1 << 4)
    rec("S14_engine_stale_flag_FAIL", s6["verdict"] == "FAIL" and "overflow_flags" in s6["failing"])
    _, s7 = eng("trackB", track="B")
    rec("S15_engine_trackB_refused", str(s7["verdict"]).startswith("REFUSED"))
    _, s8 = eng("bg_tiny", bg=-2e-18)
    rec("S16_engine_slot11_exact_zero", s8["verdict"] == "FAIL" and "slot11_zero" in s8["failing"])
    # ---- Addendum 1 controls (A1.1 lattice identity, A1.2 waiver, A1.3 V2 basis, A1.4 checked .gro) ----
    gE = O.gmx_energies(E)
    cap_c = energy_floor_cap(gE["Coulomb (SR)"])[1]
    cap_p = energy_floor_cap(gE["Potential"])[1]
    cap_lj = energy_floor_cap(gE["LJ (SR)"])[1]
    vnc = gv["total_no_constraint"]
    cap_v_old = virial_floor_cap(float(np.linalg.norm(vnc + rp_o["vir_c"])))[1]
    cap_v_new = virial_floor_cap(float(np.linalg.norm(vnc)))[1]
    wo = int(o[60])  # one whole water (O, H, H) and one lone H of another water
    lat = [(wo, (1, 0, 0)), (wo + 1, (1, 0, 0)), (wo + 2, (1, 0, 0)), (int(o[80]) + 1, (0, -1, 0))]
    L0 = np.float32(H32[0, 0])

    def one_binade(v):
        return v.min() > 0.5 and np.all(np.frexp(v)[1] == np.frexp(v)[1][0])

    # a water whose three x (and x + L) share one float32 binade: an n-ULP nudge of all three is a rigid move, so
    # the dt = 1e-4 synthetic SETTLE replay sees no distortion and only the identity check can fire
    wn = next(int(ow) for ow in o[100:] if one_binade(x32[ow:ow + 3, 0]) and one_binade(x32[ow:ow + 3, 0] + L0))
    lat_n = [(wn + q, (1, 0, 0)) for q in range(3)]

    def cal_case(tag, runs4):
        rcx = cmd_g0_cal(argparse.Namespace(run=runs4, out=str(out_dir / f"cal_{tag}.json"), **ns))
        cj = json.loads((out_dir / f"cal_{tag}.json").read_text())
        return rcx, cj, [b for b in cj["blocked_reasons"] if not b.startswith("TPR identity: dt=")]

    pos_runs = good[:2] + [synth_run("cpu_a.lat", lattice=lat),
                           synth_run("cpu_b.b1", term_shift={"Coulomb (SR)": 1.5 * cap_c, "Potential": 1.5 * cap_p})]
    _, cp_, oth = cal_case("add1_pos", pos_runs)
    fi = cp_["frame_identity"]["cpu_a"]
    rec("S17_A1_lattice_and_waiver_positive", not oth and fi["ok"] and not fi["bitwise"]
        and fi["n_atoms_lattice_shifted"] == 4 and len(cp_["waived_cap_exceedances"]) == 2
        and all("cpu_b" in w for w in cp_["waived_cap_exceedances"])
        and cp_["limits"]["E:Coulomb (SR)"]["limit"] == cp_["limits"]["E:Coulomb (SR)"]["cap"]
        and cp_["limits"]["E:Coulomb (SR)"]["gpu_only_descriptive"]["stock_max"] < cap_c
        and cp_["runs"]["cpu_a"]["e_s"]["U1"] < 1e-5 and cp_["addendum"] == ADDENDUM,
        blocked_other=oth, frame_identity=fi, waived=cp_["waived_cap_exceedances"])
    # A1.3: a V2-only stock deviation half-way between the v1.0 CAP (total basis) and the A1.3 CAP (non-constraint
    # basis) blocks iff the A1.3 CAP is the smaller one (the synthetic pre_em replay need not cancel like real water)
    dv_mid = 0.5 * (cap_v_old + cap_v_new)
    _, cv2, ov2 = cal_case("add1_v2mid", good[:3] + [synth_run("cpu_b.v2mid", vir_xx_shift=dv_mid)])
    v2_blocked = any(b.startswith("stock exceeds CAP: V2: cpu_b") for b in ov2)
    rec("S18_A1_V2_basis_nonconstraint", abs(cap_v_new - cap_v_old) > 0.05 * cap_v_new
        and abs(cv2["limits"]["V2"]["cap"] - cap_v_new) <= 1e-9 * cap_v_new
        and abs(cv2["limits"]["V1"]["cap"] - cv2["limits"]["V2"]["cap"]) <= 1e-9 * cap_v_new
        and v2_blocked == (cap_v_new < cap_v_old) and all(b.startswith("stock exceeds CAP: V2") for b in ov2),
        cap_old=cap_v_old, cap_new=cap_v_new, e_s_V2=cv2["runs"]["cpu_b"]["e_s"]["V2"], blocked=ov2)
    # 8 ULPs at the C10 tolerance scale (max(|x|, L)): a float32-exact rigid move of the whole water
    u_tol = float(np.spacing(np.float32(max(float(L0), float(np.abs(x32[wn:wn + 3, 0]).max())))))
    _, c1, o1 = cal_case("add1_perturbed", good[:3] + [synth_run("cpu_b.pert",
                                                                 x0_delta=[(wn + q, (8 * u_tol, 0.0, 0.0))
                                                                           for q in range(3)])])
    rec("S19_A1_negative_rigid_8ulp_move", len(o1) == 1 and "beyond lattice" in o1[0] and "['cpu_b']" in o1[0]
        and c1["frame_identity"]["cpu_b"]["n_components_over_1ulp"] == 3, blocked=o1,
        over=c1["frame_identity"]["cpu_b"]["max_residual_over_ulp"])
    _, c2, o2 = cal_case("add1_offlattice", good[:3] + [synth_run("cpu_b.off", lattice=lat_n,
                                                                  nudge=[(wn + q, 0, 3) for q in range(3)])])
    rec("S20_A1_negative_off_lattice_3ulp", len(o2) == 1 and "beyond lattice" in o2[0]
        and c2["frame_identity"]["cpu_b"]["n_components_over_1ulp"] == 3, blocked=o2,
        over=c2["frame_identity"]["cpu_b"]["max_residual_over_ulp"])
    _, _, o3 = cal_case("add1_gpu_leg", [good[0], synth_run("gpu_b.b1", gpu=True,
                                                            term_shift={"Coulomb (SR)": 1.5 * cap_c})] + good[2:])
    rec("S21_A1_negative_waiver_not_for_gpu_legs", len(o3) == 1 and "E:Coulomb (SR): gpu_b" in o3[0], blocked=o3)
    _, _, o4 = cal_case("add1_mag", good[:3] + [synth_run("cpu_b.mag", term_shift={"Coulomb (SR)": 3.5 * cap_c})])
    rec("S22_A1_negative_waiver_above_3cap", len(o4) == 1 and "E:Coulomb (SR): cpu_b" in o4[0], blocked=o4)
    _, _, o5 = cal_case("add1_row", good[:3] + [synth_run("cpu_b.lj", term_shift={"LJ (SR)": 1.5 * cap_lj})])
    rec("S23_A1_negative_waiver_other_row", len(o5) == 1 and "E:LJ (SR): cpu_b" in o5[0], blocked=o5)
    _, _, o6 = cal_case("add1_v2", good[:3] + [synth_run("cpu_b.v2", vir_xx_shift=1.2 * cap_v_new)])
    rec("S24_A1_negative_V2_above_new_cap", any(b.startswith("stock exceeds CAP: V2: cpu_b") for b in o6), blocked=o6)
    rec("S25_A1_term_map_still_blocks", any("E:Coulomb (SR): cpu_b" in b for b in cm["blocked_reasons"])
        and not cm["waived_cap_exceedances"])
    tl = (Path(a.inputs) / "pre_em.gro").read_text().splitlines()[2:2 + N]
    xz = x32.copy()
    xz[0, 0] = np.float32(9.579531e-05)  # the DDAO S0 case: 10 decimals cannot round-trip it
    g1 = write_gro_checked(out_dir / "near_zero.gro", xz, H32, tl)
    back = O.read_gro(out_dir / "near_zero.gro")[0].astype(np.float32) if g1["written"] else None
    rec("S26_A1_gro_retry_positive", g1["written"] and g1["prec"] in (12, 13, 14, 15)
        and g1["tried"][0]["roundtrip_failures"] >= 1 and back is not None and np.array_equal(back, xz),
        tried=g1["tried"])
    xz[0, 0] = np.float32(1e-20)
    g2 = write_gro_checked(out_dir / "tiny.gro", xz, H32, tl)
    rec("S27_A1_gro_retry_negative", not g2["written"] and not (out_dir / "tiny.gro").exists()
        and len(g2["tried"]) == 5, tried=g2["tried"])
    meta = dict(scorer=SCORER_VERSION, scorer_sha256=sha256_file(__file__), oracle_sha256=ORACLE_SHA256,
                spec_sha256=SPEC_SHA256, n_pass=sum(1 for v in res.values() if v["ok"] is True),
                n_fail=sum(1 for v in res.values() if v["ok"] is False),
                n_not_run=sum(1 for v in res.values() if v["ok"] is None))
    res["_meta"] = meta
    _write_json(out_dir / "selftest.json", res)
    for pat in ("*.trr", "*.f64", "*.i32", "*.edr", "*.f32"):
        for f in out_dir.glob(pat):
            f.unlink()
    print(json.dumps(meta))
    return 0 if meta["n_fail"] == 0 else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("edr-dump")
    s.add_argument("--edr", required=True)
    s.add_argument("--all-frames", action="store_true")
    s.set_defaults(fn=cmd_edr_dump)
    s = sp.add_parser("edr-check")
    s.add_argument("--edr", required=True)
    s.add_argument("--xvg", required=True)
    s.add_argument("--decimals", type=int, default=6, help="decimals printed in the xvg columns")
    s.set_defaults(fn=cmd_edr_check)
    s = sp.add_parser("tpr-params")
    s.add_argument("--dump", required=True)
    s.add_argument("--top", default="")
    s.add_argument("--water-only", action="store_true")
    s.set_defaults(fn=cmd_tpr_params)
    s = sp.add_parser("frame-dump")
    s.add_argument("--trr", required=True)
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--prefix", required=True)
    s.set_defaults(fn=cmd_frame_dump)
    s = sp.add_parser("g0-cal")
    s.add_argument("--system", required=True)
    s.add_argument("--top", required=True)
    s.add_argument("--water-only", action="store_true", help="W7018: the DDAO topology's waters only")
    s.add_argument("--tpr-dump", required=True, help="`gmx dump -s` text of the output-only NVT TPR")
    s.add_argument("--run", action="append", required=True, help="label,trr[.gz],edr for gpu_a gpu_b cpu_a cpu_b")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g0_cal)
    s = sp.add_parser("g0-list")
    s.add_argument("--top", required=True)
    s.add_argument("--water-only", action="store_true")
    s.add_argument("--coords", required=True, help="exact-float32 .gro or a .trr[.gz]")
    s.add_argument("--frame", type=int, default=0)
    s.add_argument("--entity", required=True)
    s.add_argument("--list", required=True)
    s.add_argument("--radius", type=float, required=True, help="L0: rc; L1: rc + b_outer; L2: rc + b_inner")
    s.add_argument("--kind", required=True, choices=["L0", "L1", "L2", "L3"])
    s.add_argument("--step", type=int, default=0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g0_list)
    s = sp.add_parser("g0-engine")
    s.add_argument("--cal", required=True)
    s.add_argument("--top", required=True)
    s.add_argument("--tpr-dump", required=True)
    s.add_argument("--coords", required=True, help="the exact-float32 .gro of the gating frame (to-gro)")
    s.add_argument("--json", required=True)
    s.add_argument("--forces", required=True, help="<f8 (N,3) total forces in canonical atom order")
    s.add_argument("--trr01", default="", help="engine trr with step 0 (x, v) and step 1 (x, v) for U1-U3")
    s.add_argument("--g0l", action="append", default=[], help="g0-list receipt (L0, L1 and L2 are required)")
    s.add_argument("--npme", type=int, default=1, help="AA-V2 Mode 2: PME every N-th step with N times its kick")
    s.add_argument("--dt", type=float, default=None, help="time step in ps if it differs from the .tpr (0.004: Mode 3)")
    s.add_argument("--hmr-factor", type=float, default=1.0,
                   help="stock's mass-repartition-factor, applied to the masses of --top (solute and water); leave it at "
                        "1 when --top already holds repartitioned masses")
    s.add_argument("--grid", type=int, nargs=3, default=None, help="PME mesh of the engine if it differs from the .tpr")
    s.add_argument("--lincs", type=int, nargs=2, default=None, help="LINCS order and iterations of the engine")
    s.add_argument("--start-trr", default=None, help="repartitioned masses: the start frame given to the engine")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_g0_engine)
    s = sp.add_parser("selftest-modes", help="AA-V2: synthetic engines of every mode and planted errors")
    s.add_argument("--cal", required=True)
    s.add_argument("--top", required=True)
    s.add_argument("--tpr-dump", required=True)
    s.add_argument("--trr", required=True, help="the calibration's gating frame")
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_selftest_modes)
    s = sp.add_parser("selftest")
    s.add_argument("--inputs", required=True, help="directory with the SURF74 top/itp files and pre_em.gro")
    s.add_argument("--lab-edr-root", default="",
                   help="read-only lab folder holding gates/A2W, gates/A2S and legs/core.A1.D01.NPT.20fs.P4 "
                        "edr+xvg pairs (E1 is NOT-RUN without it)")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
