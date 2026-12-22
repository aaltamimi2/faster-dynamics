#!/usr/bin/env python3
"""OPUS V73 gate scorer v1.8: section 8.11 (ratified by the PI, 2026-12-21) on top of the sealed scorer v1.5.

Change against v1.7: one more phase. No limit and no scoring function changes.
  - Phase 0D is Phase 0C with SURF674 in place of SURF1033 (contract of Phase 0B and 0C, rule 6.7). V73 stopped on SURF1033 in Phase 0C, which
    stays failed. SURF1137 is again tested in G-0 only.

Changes of v1.7 against v1.6. No limit and no scoring function changes.
  - g3 command line: v1.5 drift rows have a field named "rows" (two row counts), which v1.6 took for a list of items and stopped with a
    TypeError. Results that stand for several items are now marked with the private key MANY.
  - run_params reads run inputs without pressure coupling: gmx dump leaves out the five pressure-coupling fields when pcoupl = No.
  - Phase 0B is split. 0B: the charged core and MEM_POPC_DOPE. 0C: the imidazolium geminis SURF1033 and SURF1137. A stop caused by one of
    these molecules then does not touch the other rows.
  - SURF1137 is tested in G-0 only (no G-1 arms, no drift rows). Its dihedrals act on nearly straight angles, so the molecule is unstable
    at 20 fs even in an FP64 integration without any engine code, and a run of 200 steps can already fail.

The sealed v1.5 scorer, the sealed FP64 oracle and the drift tool are loaded by SHA-256 and never edited. v1.5 functions are
called as they are; the only v1.5 name replaced at run time is listed in OVERRIDES. Manifests use schema /2, so data collected
under the old rules cannot be scored here, and the reverse.

What changes against v1.5
  D1  G-2.2 v2 (8.11.1): box bitwise (K1), positions within one float32 spacing (K2), velocities (K3), and min(D15, D2) <= 1
      for the forces, where D2 removes the FP64 oracle's response to the observed coordinate changes. The v1.5 energy, pressure
      and virial gates are unchanged. The v1.5 G-2.2 result is kept as G-2.2_v15 and not gated.
      Reciprocal space is left out of the response only above RECIP_M_MAX charged sites (GEMINI_M16384 alone).
  D2  G-3.1 v2 / G-3.2 v2 (8.11.2): same Hamiltonian in NPT and NVT, three replicas, standard error between replicas:
        3.1      |mean R_NVT| <= 15 N/1000 kJ/mol/ns
        3.2 (a)  |mean R_NPT - mean R_NVT| <= 72.6 N/1000
        3.2 (b)  on every recorded pressure-coupling event: |W_engine - W_FP64| <= 1e-6 kJ/mol; |P - 2 PRESFAC (K - tr Xi)/3V|
                 <= 1e-3 bar; |slope(Etot + therm - jump) - R| <= 0.1 kJ/mol/ns
        3.2 (c)  oracle frames at the planned segment ends: pressure within 0.05 bar, energy terms within the G-0 limits
      Different step-0 list plans make a pair INVALID. 3 SE > limit makes a row UNDECIDABLE; it gets one extension of three more
      replicas of the noisier kind, and that result is final. Neither INVALID nor UNDECIDABLE ever counts as PASS.
      C11 (the 25 % bookkeeping prediction) is reported, and gated only when every pressure-coupling event is recorded.
  D3  C22b v2: the force-printer fingerprint follows values through the whole control-flow graph (plf_flow.py).
  D4  Live-vs-guard binding: the G-1 and G-2 builds must reproduce the release library, at step 0 (rule of G-0.5) and after
      BIND_STEPS ordinary steps (mean rms dx to the live repeats <= 3 x the live repeats' own envelope).
  D5  Coverage per phase: 0A neutral fast track, 0B charged core and POPC:DOPE, 0C imidazolium geminis, 0D the same
      with SURF674.

Segments. A run may consist of planned segments (-cpi state.cpt -append). Every segment keeps its own mdrun output. At a seam both
segments print a row; the later one is used for the series (it is the one in the energy file), the earlier one for the oracle frame
(it belongs to the run that wrote the checkpoint).

Gate (c) convention: x(t), v(t-dt/2), box from the checkpoint; v(t+dt/2) = v + dt F/m without velocity scaling, which holds unless a
thermostat step falls on t + 1; K = [K(t-dt/2) + K(t+dt/2)]/2; constraints solved to machine precision along the bonds at t.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

VERSION = "opus_v73_scorer 1.8 (2026-12-21)"
SCHEMA = "opus_v73_scorer_manifest/2"
HERE = Path(__file__).resolve().parent
PINS = {"opus_v73_scorer.py": "38cc4d3efecc6bc5124cda61a9f00d2c02966226c4320f23e6836e909f7c2469", "constr_fp64.py": "1a88cf98ebca9e1a6f0bdf37e1b97e4e778c4e2894c32f8567dcd14f451203b2", "plf_flow.py": "6b94ba922b9dee88f0f6c7b3929a46e78d47ee18bd0a397c7ff7b71a2d572ac8", "cresc_event.cpp": "f72349ce5fcbd7d0a861e56f039513cacb4328a6ca120c9dfaa5dcdf4aa04e72",
        "neon_coupling_kernels.cuh": "dbe29b4ca36e7f438cba9a31b04efdcedd611c30637a7b9232913483e3717edb"}
OVERRIDES = {"plf_fingerprint": "C22b v2, value-flow fingerprint (plf_flow.py); called by the unchanged score_zero_regression"}

# 8.11.1
RECIP_M_MAX = 8192
G22V2_RULE = "section 8.11.1 G-2.2 v2"
# 8.11.2
A_SC13, I_SC13, F2 = 3.68, 24.2, 5.0
DRIFT_V2_K = 3.0
LIM31 = DRIFT_V2_K * max(A_SC13, F2)          # 15.0 kJ/mol/ns per 1,000 beads
LIM32 = DRIFT_V2_K * max(I_SC13, F2)          # 72.6
W_TOL, P_ID_TOL, SLOPE_TOL, P_ORACLE_TOL = 1e-6, 1e-3, 0.1, 0.05
OUTER_SHARE_TOL = 1e-3
SEAM_BAROS_TOL = 0.01                         # a pressure-coupling event counted twice is of order 1-20 kJ/mol
WORK0_TOL = 0.01                              # the step-0 event: proves that seed and coupling parameters are those of the run
REPLICAS = 3
SEGMENTS = {"GEMINI_M16384": 1}               # NPT production runs; every other system has 4
NPT_MIN_PS, NVT_MIN_PS = 9998.0, 1998.0
# binding
BIND_K, BIND_STEPS, BIND_LIVE = 3.0, 100, 3
SOLVER_MAX_DEV = 1e-12

CORE = ("Q1_PURE_PLUS", "MEM_POPC_POPG_Q4", "GEMINI_Q4_PURE", "GEMINI_M16384")
DRIFT_V2_CORE = {"Q1_PURE_PLUS": ("rf", "pme-direct", "pme-spme"), "MEM_POPC_POPG_Q4": ("rf", "pme-direct", "pme-spme"),
                 "GEMINI_Q4_PURE": ("rf", "pme-direct", "pme-spme"), "GEMINI_M16384": ("rf", "pme-spme")}
DRIFT_V2_ADDED = {"SURF1033": ("rf", "pme-*"), "SURF674": ("rf", "pme-*"), "MEM_POPC_DOPE": ("rf", "pme-*")}


def _arms(*ids: str) -> tuple:
    return tuple((i, m, t) for i in ids for m, t in (("rf", "rf"), ("pme", "direct"), ("pme", "spme")))


PHASES = {
    "0A": {"census": True, "g0": (("NEUT_BULK_B", "rf", "none"), ("SWARM_SURF74", "rf", "none")),
           "g1": (("NEUT_BULK_B", "rf", "none"),),        # the guard refuses to trace the Swarm-CG schedule (NEON 1640)
           "binding": (("NEUT_BULK_B", "rf", "none"), ("SWARM_SURF74", "rf", "none"), ("MEM_NEUT_SC13", "rf", "none"),
                       ("Q1_PURE_PLUS", "rf", "rf"), ("MEM_POPC_POPG_Q4", "pme", "direct"), ("GEMINI_Q4_PURE", "pme", "spme")),
           "g2": (("NEUT_BULK_B", "rf", 7, True), ("NEUT_BULK_B", "rf", 50, True)), "g2_census": False,
           "zero": ("V71.4-sc13", "V71.5-swarmcg", "V71.4-bulkB"), "drift_v15": (("MEM_NEUT_SC13", "rf", "npt"),),
           "drift_v2": {}, "g3_census": False},
    "0B": {"census": False, "g0": _arms("MEM_POPC_DOPE"), "g1": _arms("MEM_POPC_DOPE"), "binding": (),
           "g2": (("MEM_POPC_DOPE", "pme", 50, True),), "g2_census": True,
           "zero": (), "drift_v15": (), "drift_v2": {**DRIFT_V2_CORE, "MEM_POPC_DOPE": DRIFT_V2_ADDED["MEM_POPC_DOPE"]}, "g3_census": True},
    "0C": {"census": False, "g0": _arms("SURF1033", "SURF1137"), "g1": _arms("SURF1033"), "binding": (),
           "g2": (("SURF1033", "pme", 50, True),), "g2_census": False,
           "zero": (), "drift_v15": (), "drift_v2": {"SURF1033": DRIFT_V2_ADDED["SURF1033"]}, "g3_census": False},
    "0D": {"census": False, "g0": _arms("SURF674", "SURF1137"), "g1": _arms("SURF674"), "binding": (),
           "g2": (("SURF674", "pme", 50, True),), "g2_census": False,
           "zero": (), "drift_v15": (), "drift_v2": {"SURF674": DRIFT_V2_ADDED["SURF674"]}, "g3_census": False},
}

SC2EDR = {"conserved": "Conserved En.", "total": "Total Energy", "potential": "Potential", "kinetic": "Kinetic En.",
          "temperature": "Temperature", "pressure": "Pressure", "pxx": "Pres-XX", "pyy": "Pres-YY", "pzz": "Pres-ZZ",
          "vxx": "Vir-XX", "vyy": "Vir-YY", "vzz": "Vir-ZZ", "Lx": "Box-X", "Ly": "Box-Y", "Lz": "Box-Z", "volume": "Volume"}
SC_KEYS = tuple(SC2EDR) + ("lj", "sr", "recip")
BOX_KEYS = ("Lx", "Ly", "Lz", "volume")
PLAN_EXACT = ("nstlist", "prune", "outer", "inner", "fraction", "tolerance", "lifetime", "tier", "k_half", "k", "grid")


# =================================================================================================
# Sealed parts
# =================================================================================================
def find(name: str) -> Path:
    for d in (HERE, HERE.parent / "scorer_v15"):
        if (d / name).exists():
            return d / name
    raise SystemExit(f"{name} not found next to {Path(__file__).name} or in ../scorer_v15")


def load_pinned(name: str, mod: str):
    p = find(name)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != PINS[name]:
        raise SystemExit(f"{name} sha256 {h} != pinned {PINS[name]}")
    spec = importlib.util.spec_from_file_location(mod, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod] = m
    spec.loader.exec_module(m)
    return m


J = load_pinned("opus_v73_scorer.py", "opus_v73_scorer")
C = load_pinned("constr_fp64.py", "opus_v73_constr_fp64")
FLOW = load_pinned("plf_flow.py", "opus_v73_plf_flow")
V15_FINGERPRINT = J.plf_fingerprint
J.plf_fingerprint = lambda lib, disasm=None, cstr=None: FLOW.fingerprint(J, lib, disasm, cstr)
need, sha256, ScoreError = J.need, J.sha256, J.ScoreError
U32F = J.U32F
BOLTZ = 1.380649e-23 * 6.02214076e23 / 1000.0             # kJ/(mol K), CODATA 2018 as in GROMACS
PRESFAC = 1.66053906660e-27 / (1e5 * 1e-9 * 1e-12 * 1e-12)   # bar / (kJ/mol/nm^3), CODATA 2018 as in GROMACS


def norms(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", a, a))


# =================================================================================================
# D1: G-2.2 v2
# =================================================================================================
_SYS: Dict[tuple, object] = {}


def system(o, dump: Path, top: Path):
    key = (sha256(dump), sha256(top))
    if key not in _SYS:
        _SYS[key] = J.build_sysm(o, dump, top)
    return _SYS[key]


def oracle_force(o, sysm, x: np.ndarray, box: np.ndarray) -> Tuple[np.ndarray, str]:
    """FP64 force of the V73 Hamiltonian at exact float32 coordinates (exact Ewald for PME tiers)."""
    full = int(np.count_nonzero(sysm.q)) <= RECIP_M_MAX
    keep = o.ewald
    if not full:
        o.ewald = lambda *a, **kw: {}
    try:
        _, arr = o.evaluate(sysm, x.astype(np.float64), box.astype(np.float64), {"stock_acc": False})
    finally:
        o.ewald = keep
    return np.asarray(arr["F_target_total"] if "F_target_total" in arr else arr["F"], np.float64), "full" if full else "short_range"


class Seam:
    """Step N+1 frames of one restart seam: runs 0..nn-1 are the in-memory continuations, nn append, nn+1 noappend."""

    def __init__(self, X, V, F, B, nn: int, fhat):
        self.X, self.V, self.B, self.nn = X, V, B, nn
        self.F = [np.asarray(f, np.float64) for f in F]
        self.key = [hashlib.sha256(x.tobytes() + b.tobytes()).hexdigest() for x, b in zip(X, B)]
        self.H, self.response = {}, None
        for k, x, b in zip(self.key, X, B):
            if k not in self.H:
                self.H[k], self.response = fhat(x, b)
        self.floor = J.ENV_ULP * U32F * float(norms(self.F[0]).max()) + 1e-5
        self._e: Dict[tuple, tuple] = {}

    def residual(self, i: int, j: int, F_i=None, sign: float = 1.0) -> np.ndarray:
        dF = (self.F[i] if F_i is None else F_i) - self.F[j]
        return dF if self.key[i] == self.key[j] else dF - sign * (self.H[self.key[i]] - self.H[self.key[j]])

    def pair(self, i: int, j: int) -> tuple:
        if (i, j) not in self._e:
            self._e[(i, j)] = (float(norms(self.F[i] - self.F[j]).max()), float(norms(self.residual(i, j)).max()),
                               float(np.abs(self.V[i].astype(np.float64) - self.V[j]).max()))
        return self._e[(i, j)]

    def envelopes(self, without: Optional[int] = None) -> dict:
        ps = [(i, j) for i in range(self.nn) for j in range(i + 1, self.nn) if without not in (i, j)]
        need(len(ps) >= 3, "G-2.2 v2 needs a null of at least 3 pairs")
        e = [max(self.pair(*p)[k] for p in ps) for k in range(3)]
        return {"E15": e[0], "E2": e[1], "E_v": e[2], "pairs": len(ps)}

    def judge(self, i: int, env: dict, F_i=None, x_i=None, v_i=None, b_i=None, sign: float = 1.0) -> dict:
        """Run i against null 0; the keyword arguments replace single arrays (controls only)."""
        x0, v0, b0 = self.X[0], self.V[0], self.B[0]
        x, v, b = (d if a is None else a for a, d in ((x_i, self.X[i]), (v_i, self.V[i]), (b_i, self.B[i])))
        F = self.F[i] if F_i is None else np.asarray(F_i, np.float64)
        L = np.diag(b0)[None, :]
        dx = np.abs(x.astype(np.float64) - x0)
        lim_x = np.spacing(np.maximum(np.abs(x0), L).astype(np.float32)).astype(np.float64)
        dv = float(np.abs(v.astype(np.float64) - v0).max())
        lim_v = J.ENV_K * max(env["E_v"], J.ENV_ULP * U32F * float(np.abs(v0).max()))
        d15 = norms(F - self.F[0])
        d2 = norms(self.residual(i, 0, F, sign))
        l15, l2 = (J.ENV_K * max(e, self.floor) for e in (env["E15"], env["E2"]))
        D15, D2 = float(d15.max()) / l15, float(d2.max()) / l2
        moved = np.flatnonzero(np.any(x != x0, axis=1))
        out = {"K1_box": {"pass": bool(np.array_equal(b, b0))},
               "K2_positions": {"pass": bool(np.all(dx <= lim_x)), "max_ratio": float((dx / lim_x).max()), "max_dx_nm": float(dx.max())},
               "K3_velocities": {"pass": dv <= lim_v, "max_dv": dv, "limit": lim_v, "E_v": env["E_v"]},
               "forces": {"pass": min(D15, D2) <= 1.0, "ratio": min(D15, D2), "D15": D15, "D2": D2, "E15": env["E15"], "E2": env["E2"],
                          "floor": self.floor, "limit_D15": l15, "limit_D2": l2, "max_dev": float(d15.max()),
                          "max_residual": float(d2.max()), "argmax_D15": int(d15.argmax()), "argmax_D2": int(d2.argmax())},
               "reported": {"atoms_moved": int(moved.size), "components_changed": int(np.count_nonzero(x != x0)),
                            "ulp_max": int(ulps(x, x0).max()), "distinct_coordinate_sets": len(self.H),
                            "oracle_response": self.response, "moved_atoms": moved[:20].tolist()}}
        out["pass"] = all(out[k]["pass"] for k in ("K1_box", "K2_positions", "K3_velocities", "forces"))
        return out


def ulps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    def order(v):
        i = np.ascontiguousarray(v, np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return np.abs(order(a) - order(b))


def cutoff_crossers(sysm, xa: np.ndarray, x0: np.ndarray, box: np.ndarray, moved: List[int]) -> int:
    """FP64 pairs of a moved atom whose minimum-image distance crosses the cutoff between the two frames (reported)."""
    L, n = np.diag(box).astype(np.float64), 0
    xa, x0 = xa.astype(np.float64), x0.astype(np.float64)
    for i in moved:
        for rc in {float(sysm.ir["rcoulomb"]), float(sysm.ir["rvdw"])}:
            r = []
            for x in (xa, x0):
                d = x - x[i]
                d -= np.round(d / L) * L
                q = norms(d)
                q[i] = np.inf
                r.append(q < rc)
            n += int(np.count_nonzero(r[0] != r[1]))
    return n


def load_seam(o, a: dict, ctx: dict) -> Tuple[Seam, object]:
    res, N = ctx["res"], int(a["N"])
    trrs = [res(p) for p in a["null"]["trrs"]]
    paths = trrs + [res(a["restarts"][w]["trr"]) for w in ("append", "noappend")]
    fr = [J.frame_at(o, p, N + 1, ("x", "v", "f", "box")) for p in paths]
    dump, top = J.arm_dump_top(a, ctx)
    sysm = system(o, dump, top)
    need(sysm.natoms == len(fr[0].x), f"{a['id']}: the dump has {sysm.natoms} atoms, the frames {len(fr[0].x)}")
    f32 = lambda v: np.ascontiguousarray(v, np.float32)  # noqa: E731
    return Seam([f32(f.x) for f in fr], [f32(f.v) for f in fr], [f.f for f in fr], [f32(f.box) for f in fr], len(trrs),
                lambda x, b: oracle_force(o, sysm, x, b)), sysm


def score_g2_arm_v2(o, a: dict, ctx: dict) -> dict:
    """v1.5 score_g2_arm unchanged, then the G-2.2 decision of every R1 branch is replaced by section 8.11.1."""
    out = J.score_g2_arm(o, a, ctx)
    if not a.get("r1"):
        return out
    S, sysm = load_seam(o, a, ctx)
    need(S.nn >= J.NULL_MIN, f"{out['tag']}: R1 arms need {J.NULL_MIN} in-memory continuations")
    env = S.envelopes()
    for k, which in enumerate(("append", "noappend")):
        i, br = S.nn + k, out[which]
        v2 = S.judge(i, env)
        v2["reported"]["cutoff_crossers"] = (cutoff_crossers(sysm, S.X[i], S.X[0], S.B[0], v2["reported"]["moved_atoms"])
                                             if v2["reported"]["atoms_moved"] <= 20 else "not computed (more than 20 atoms moved)")
        old = br["G-2.2"]
        terms = old["energies"]
        ok_terms = bool(terms) and all(t["pass"] for t in terms.values())
        br["G-2.2_v15"] = {"label": "REPORTED_V15_NOT_GATED (section 8.11.1)", "pass": old["pass"], "forces": old["forces"]}
        br["G-2.2"] = dict(v2, rule=G22V2_RULE, gated=True, energies=terms, **{"pass": bool(v2["pass"] and ok_terms)})
        br["pass"] = bool(br["G-2.4"]["pass"] and br["G-2.2"]["pass"])
    out["pass"] = bool(out["G-2.1"]["pass"] and out["append"]["pass"] and out["noappend"]["pass"])
    return out


# =================================================================================================
# D2: runs, segments, list plans
# =================================================================================================
_TOK = re.compile(r"(\w+)=(\S+)")


def read_part(path: Path) -> dict:
    """SCALAR and CHARGE rows of one mdrun output (step -> fields, in file order) and the parsed GMX5X entries."""
    text = Path(path).read_text(errors="replace")
    sc, ch = {}, {}
    for line in text.splitlines():
        s = line.lstrip()
        d = sc if s.startswith("GMX5X_SCALAR ") else ch if s.startswith("GMX5X_CHARGE ") else None
        if d is None:
            continue
        kv = dict(_TOK.findall(s))
        st = int(kv["step"])
        need(st not in d, f"{path.name}: step {st} is printed twice")
        d[st] = kv
    need(bool(sc), f"{path.name}: no GMX5X_SCALAR rows (GMX5X_SCALARS=1 is required)")
    need(list(sc) == sorted(sc) and list(sc) == list(ch), f"{path.name}: SCALAR and CHARGE rows must cover the same rising steps")
    m = re.search(r"(?m)^\s*GMX5X_PLAN\s+(.*)$", text)
    plan = dict(_TOK.findall(m.group(1))) if m else {}
    return {"path": path, "sc": sc, "ch": ch, "entries": J.parse_gmx5x(text), "plan": plan, "first": min(sc), "last": max(sc)}


PCOUPL_FIELDS = ("pcoupltype", "nstpcouple", "tau-p", "compressibility", "ref-p")


def run_params(dump: Path) -> dict:
    """Run parameters from the inputrec block of the TPR dump (nothing about a run is taken from the manifest).

    gmx dump prints PCOUPL_FIELDS only when pressure coupling is on. With pcoupl = No the result has none of them, and a dump that shows
    one anyway is refused. In every other case all of them are required."""
    with open(dump, "r", errors="replace") as fh:
        head = fh.read(1 << 18)
    need("\nheader:" in head and "inputrec:" in head, f"{Path(dump).name}: not a gmx dump of a TPR")
    head, tail = head.split("\nheader:", 1)
    m = re.search(r"(?m)^\s*natoms\s*=\s*(\d+)\s*$", tail)
    need(m is not None, f"{Path(dump).name}: the dump has no natoms")
    natoms = int(m.group(1))

    def val(key):
        m = re.search(r"(?m)^\s*" + re.escape(key) + r"\s*[=:]\s*(.*?)\s*$", head)
        need(m is not None and m.group(1) != "", f"{Path(dump).name}: the dump has no {key}")
        return m.group(1)
    out = {k: int(val(k)) for k in ("ld-seed", "nstlist", "nstcalcenergy", "nstenergy", "nsttcouple", "nstcomm")}
    out.update({"dt": float(val("dt")), "pcoupl": val("pcoupl"), "tcoupl": val("tcoupl"), "ref_t": [float(v) for v in val("ref-t").split()],
                "natoms": natoms})
    if out["pcoupl"].lower() == "no":
        shown = [k for k in PCOUPL_FIELDS if re.search(r"(?m)^\s*" + re.escape(k) + r"(?![\w-])", head)]
        need(not shown, f"{Path(dump).name}: pcoupl is No, but the dump shows {', '.join(shown)}")
        return out
    out.update({"nstpcouple": int(val("nstpcouple")), "tau-p": float(val("tau-p")), "pcoupltype": val("pcoupltype")})
    for name, key in (("compress", "compressibility"), ("ref_p", "ref-p")):
        rows = [[float(v) for v in m.split(",")] for m in re.findall(r"(?m)^\s*" + key + r"\[\s*\d+\]=\{(.*?)\}", head)]
        need(len(rows) == 3 and all(len(r) == 3 for r in rows), f"{Path(dump).name}: {key} matrix")
        need(not any(rows[i][j] for i in range(3) for j in range(3) if i != j), f"{Path(dump).name}: off-diagonal {key}")
        out[name] = [rows[i][i] for i in range(3)]
    return out


def therm_sum(kv: Dict[str, str]) -> float:
    return sum(float(v) for v in kv["therm_integral"].split(","))


def seam_row(old: tuple, new: tuple, step: int, name: str) -> dict:
    """The two rows printed at a planned seam describe one state: same box, and the coupling event is counted once."""
    (so, co), (sn, cn) = old, new
    g = lambda kv, k: float.fromhex(kv[k])  # noqa: E731
    cons = g(so, "conserved")
    metric = [g(s, "conserved") - float(c["baros_integral"]) - float(c["cutoff_jump_integral"]) for s, c in (old, new)]
    r = {"step": step, "box_bitwise": all(so[k] == sn[k] for k in ("Lx", "Ly", "Lz")),
         "d_baros": float(cn["baros_integral"]) - float(co["baros_integral"]), "d_therm": therm_sum(cn) - therm_sum(co),
         "d_pressure": g(sn, "pressure") - g(so, "pressure"), "d_conserved": g(sn, "conserved") - cons, "d_metric": metric[1] - metric[0]}
    lim = 8.0 * float(np.spacing(np.float32(abs(cons)))) + SEAM_BAROS_TOL
    r["pass"] = bool(r["box_bitwise"] and abs(r["d_baros"]) <= SEAM_BAROS_TOL and abs(r["d_metric"]) <= lim)
    need(r["pass"], f"{name}: the two rows at seam step {step} are not one state (a restart lost or repeated something): {r}")
    return r


def merged_run(o, leg: dict, ctx: dict, npt: bool) -> dict:
    """One run from its raw segment outputs, checked for coverage, seams, flags and agreement with the energy file."""
    res = ctx["res"]
    outs = [res(p) for p in leg["mdrun_out"]]
    prm, N = run_params(res(leg["dump"])), int(leg["steps"])
    dt, stride = prm["dt"], prm["nstcalcenergy"]
    name = str(leg.get("label") or outs[0].parent.name)
    need(prm["pcoupl"].lower() == ("c-rescale" if npt else "no") and prm["tcoupl"].lower() == "v-rescale",
         f"{name}: {'NPT' if npt else 'NVT'} run with pcoupl {prm['pcoupl']}, tcoupl {prm['tcoupl']}")
    need(len({sha256(p) for p in outs}) == len(outs), f"{name}: the same segment output is listed twice")
    parts = [read_part(p) for p in outs]
    rows, seams = {}, []
    for k, p in enumerate(parts):
        want = 0 if k == 0 else parts[k - 1]["last"]
        need(p["first"] == want, f"{name}: segment {k + 1} starts at step {p['first']}, not {want}")
        need(list(p["sc"]) == list(range(p["first"], p["last"] + 1, stride)), f"{name}: segment {k + 1} has missing or extra rows")
        fl = J.flags_check(p["entries"], ctx["counter_bits"])
        need(fl["pass"], f"{name}: segment {k + 1} failure flags {fl['failures']} or no single summary line ({fl['n_summary']})")
        if k:
            seams.append(seam_row(rows[want], (p["sc"][want], p["ch"][want]), want, name))
        for st in p["sc"]:
            rows[st] = (p["sc"][st], p["ch"][st])
    need(parts[-1]["last"] == N, f"{name}: the run ends at step {parts[-1]['last']}, not {N}")
    steps = np.array(sorted(rows), np.int64)
    a = {k: np.array([float.fromhex(rows[s][0][k]) for s in steps.tolist()]) for k in SC_KEYS}
    ch = [rows[s][1] for s in steps.tolist()]
    a["therm"] = np.array([therm_sum(c) for c in ch])
    a["baros"] = np.array([float(c["baros_integral"]) for c in ch])
    cji, cjs = (np.array([float(c[k]) for c in ch]) for k in ("cutoff_jump_integral", "cutoff_jump_state"))
    need(bool(np.all(np.abs((cji - cji[0]) - (cjs - cjs[0])) <= 1e-6 * np.maximum(1.0, np.abs(cjs)))), f"{name}: cutoff_jump telescoping")
    need(all(bool(np.isfinite(v).all()) for v in a.values()), f"{name}: non-finite values")
    need(npt or not np.any(a["baros"]), f"{name}: an NVT run has barostat work")
    need(npt or all(bool(np.all(a[k] == a[k][0])) for k in BOX_KEYS), f"{name}: the box of an NVT run changes")
    a["jump"] = cjs - cjs[0]
    t = steps * dt
    cols = {SC2EDR[k]: a[k] for k in SC2EDR}
    # the energy file must hold the same numbers (v1.5 overlap rule)
    e = J.read_xvg(o, res(leg["edr_xvg"]))
    es = np.rint(e["time"] / dt).astype(np.int64)
    want = np.arange(0, N + 1, prm["nstenergy"])
    need(np.array_equal(es, want), f"{name}: the energy file must hold every nstenergy step from 0 to {N} once")
    idx = np.searchsorted(steps, es)
    for nm, w in cols.items():
        if not npt and nm not in e and nm in [SC2EDR[k] for k in BOX_KEYS]:
            continue                                # GROMACS writes no box terms at constant volume
        need(nm in e, f"{name}: the energy file lacks {nm}")
        d, m = np.abs(e[nm] - w[idx]), np.maximum(np.abs(e[nm]), np.abs(w[idx]))
        need(bool(np.all(d <= 1e-6 * m + 1e-5)), f"{name}: {nm} in the energy file differs from the printed rows")
    metric = a["conserved"] - a["baros"] - a["jump"]
    return {"name": name, "parts": parts, "steps": steps, "t": t, "a": a, "cols": cols, "edr": e, "dt": dt, "N": N, "prm": prm, "seams": seams,
            "metric": metric, "span_ps": float(t[-1] - t[0]), "R": theil_sen(t, metric), "seed": prm["ld-seed"], "npt": npt,
            "plan": list_plan(res(leg["log"]), parts, name), "sha256": [sha256(p) for p in outs]}


def theil_sen(t: np.ndarray, y: np.ndarray) -> float:
    """Median of all pairwise slopes per ns: the v1.5 estimator without its n x n temporaries (10,001 rows need 0.4 GB, not 2.5)."""
    n = len(t)
    need(n >= 10, "drift fit needs >= 10 points")
    need(bool(np.all(np.diff(t) > 0)), "drift fit needs rising times")
    s = np.empty(n * (n - 1) // 2)
    k = 0
    for lag in range(1, n):
        s[k:k + n - lag] = (y[lag:] - y[:-lag]) / (t[lag:] - t[:-lag])
        k += n - lag
    return float(np.median(s, overwrite_input=True)) * 1000.0


def list_plan(log: Path, parts: List[dict], name: str) -> dict:
    """Step-0 list plan: first plan lines of md.log and of the first segment. Later ones (one per restart) are reported."""
    text = Path(log).read_text(errors="replace")
    act = [dict(_TOK.findall(m)) for m in re.findall(r"(?m)^\s*GMX5X_NATIVE active (.*)$", text)]
    bud = [dict(_TOK.findall(m)) for m in re.findall(r"(?m)^\s*GMX5X_NATIVE budget (.*)$", text)]
    need(len(act) == len(parts), f"{name}: md.log shows {len(act)} engine starts for {len(parts)} segments (an unplanned restart?)")
    need(len(bud) in (0, len(act)), f"{name}: md.log has {len(bud)} budget lines for {len(act)} starts")
    c0 = parts[0]["ch"][parts[0]["first"]]

    def one(k):
        p = {q: act[k].get(q) for q in ("nstlist", "prune", "outer", "inner", "rho", "p_loss", "cells", "ci", "full", "geometry", "mask")}
        p.update({q: bud[k].get(q) if bud else None for q in ("fraction", "tolerance", "lifetime", "inner_loss")})
        p["outer_share"] = 1.0 - float(p["inner_loss"]) / float(p["p_loss"]) if bud and float(p["p_loss"]) > 0 else None
        return p
    out = one(0)
    out.update({"tier": c0.get("tier"), "k_half": c0.get("k_half"), "grid": c0.get("grid"), "k": parts[0]["plan"].get("k")})
    out["restarts"] = [{q: one(k)[q] for q in ("outer", "inner", "rho")} for k in range(1, len(act))]
    out["replans"] = parts[-1]["ch"][parts[-1]["last"]].get("replans")
    return out


def plan_match(plans: List[dict]) -> dict:
    diff = {k: sorted({str(p[k]) for p in plans}) for k in PLAN_EXACT if len({p[k] for p in plans}) > 1}
    sh = [p["outer_share"] for p in plans]
    if len({s is None for s in sh}) > 1 or (sh[0] is not None and max(sh) - min(sh) > OUTER_SHARE_TOL):
        diff["outer_share"] = [str(s) for s in sh]
    return {"match": not diff, "different": diff, "plan": {k: plans[0][k] for k in PLAN_EXACT + ("outer_share",)}}


# =================================================================================================
# D2 (b): C-rescale bookkeeping
# =================================================================================================
_ROT = ((16, 42, 12, 31), (16, 32, 24, 21))
_M64 = (1 << 64) - 1


def threefry_block(key0: int, key1: int, c0: np.ndarray, c1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ThreeFry-2x64, 20 rounds, vectorized over the counters (written from the published algorithm)."""
    u = np.uint64
    ks = (key0, key1, (0x1bd11bdaa9fc1a22 ^ key0 ^ key1) & _M64)
    with np.errstate(over="ignore"):
        x0, x1 = c0.astype(u) + u(ks[0]), c1.astype(u) + u(ks[1])
        for g in range(5):
            for r in _ROT[g % 2]:
                x0 = x0 + x1
                x1 = ((x1 << u(r)) | (x1 >> u(64 - r))) ^ x0
            x0 = x0 + u(ks[(g + 1) % 3])
            x1 = x1 + u((ks[(g + 2) % 3] + g + 1) & _M64)
    return x0, x1


def barostat_normals(seed: int, steps: np.ndarray) -> np.ndarray:
    """The two float32 normal deviates of each pressure-coupling step (GROMACS polar method, barostat random domain)."""
    key1 = 0x6000 | (63 << 57)
    n = len(steps)
    out, todo, c1 = np.zeros((n, 2)), np.arange(n), 0
    f = np.float32
    while todo.size:
        b0, b1 = threefry_block(seed & _M64, key1, steps[todo].astype(np.uint64), np.full(todo.size, c1, np.uint64))
        q = []
        for b in (b0, b1):
            r = b.astype(f) / f(18446744073709551616.0)
            r[r == f(1)] = f(0)
            q.append(f(2) * r + f(-1))
        s = q[0] * q[0] + q[1] * q[1]
        ok = ~((s > f(1)) | (s == f(0)))
        sd = s[ok].astype(np.float64)
        m = np.sqrt(-2.0 * np.log(sd) / sd).astype(f)
        out[todo[ok]] = np.stack([q[0][ok] * m, q[1][ok] * m], axis=1).astype(np.float64)
        todo, c1 = todo[~ok], c1 + 1
        need(c1 < 200, "barostat random numbers: rejection loop did not end")
    return out


def coupling_prm(prm: dict) -> dict:
    """Parameters as the TPR stores them: float32, except the time step."""
    f = lambda v: float(np.float32(v))  # noqa: E731
    pc = str(prm["pcoupltype"]).lower()
    need(pc.startswith("iso") or pc.startswith("semi"), f"pcoupltype {pc!r} unsupported")
    comp, ref = [f(v) for v in prm["compress"]], [f(v) for v in prm["ref_p"]]
    need(comp[0] == comp[1] and ref[0] == ref[1] and len({f(v) for v in prm["ref_t"]}) == 1, "C-rescale: x/y or group parameters differ")
    need(pc.startswith("semi") or (len(set(comp)) == 1 and len(set(ref)) == 1), "isotropic C-rescale needs equal diagonal parameters")
    return {"iso": pc.startswith("iso"), "compress": comp, "ref_p": ref, "ref_t": f(prm["ref_t"][0]), "tau_p": f(prm["tau-p"]),
            "nst": int(prm["nstpcouple"]), "dt": float(prm["dt"])}


def crescale_fp64(prm: dict, seed: int, steps: np.ndarray, a: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Box scaling factors (n, 3) and barostat work of the C-rescale events at the recorded states; written from the equations."""
    q = coupling_prm(prm)
    need(bool(np.all(steps % q["nst"] == 0)), "a recorded row is not a pressure-coupling step")
    g = barostat_normals(seed, steps)
    kT, h, V = BOLTZ * q["ref_t"], q["nst"] * q["dt"] / q["tau_p"], a["Lx"] * a["Ly"] * a["Lz"]
    f = [c * h for c in q["compress"]]
    if q["iso"]:
        P = (a["pxx"] + a["pyy"] + a["pzz"]) / 3.0
        ln = np.repeat((-f[0] * (q["ref_p"][0] - P) / 3.0 + np.sqrt(2.0 * kT * f[0] * PRESFAC / V) * g[:, 0] / 3.0)[:, None], 3, axis=1)
    else:
        pxy = 0.5 * (a["pxx"] + a["pyy"])
        xy = -f[0] * (q["ref_p"][0] - pxy) / 3.0 + np.sqrt(4.0 * kT * f[0] * PRESFAC / (3.0 * V)) / 2.0 * g[:, 0]
        z = -f[2] * (q["ref_p"][2] - a["pzz"]) / 3.0 + np.sqrt(2.0 * kT * f[2] * PRESFAC / (3.0 * V)) * g[:, 1]
        ln = np.stack([xy, xy, z], axis=1)
    return np.exp(ln), -2.0 * np.sum(np.expm1(ln) * np.stack([a["vxx"], a["vyy"], a["vzz"]], axis=1), axis=1)


def crescale_engine(prm: dict, seed: int, steps: np.ndarray, a: Dict[str, np.ndarray], tmp: Path) -> np.ndarray:
    """The same events through the engine's own coupling header, compiled for the host. Columns: mu_x, mu_y, mu_z, W of the cached
    path (the one the kernels run), then the same four of the reference path."""
    exe = tmp / "cresc_event"
    if not exe.exists():
        for f in ("cresc_event.cpp", "neon_coupling_kernels.cuh"):
            p = find(f)
            need(sha256(p) == PINS[f], f"{f} is not the pinned file")
            shutil.copyfile(p, tmp / f)
        subprocess.run(["g++", "-O2", "-ffp-contract=off", "-std=c++17", "-Wall", "-I", str(tmp), str(tmp / "cresc_event.cpp"), "-o", str(exe)],
                       check=True, capture_output=True, text=True)
    q = coupling_prm(prm)
    head = [int(q["iso"]), seed, q["nst"], q["dt"].hex(), q["tau_p"].hex(), q["ref_t"].hex()] + [v.hex() for v in q["compress"] + q["ref_p"]]
    keys = ("Lx", "Ly", "Lz", "pxx", "pyy", "pzz", "vxx", "vyy", "vzz")
    body = "\n".join(" ".join([str(s)] + [float(a[k][i]).hex() for k in keys]) for i, s in enumerate(steps.tolist()))
    r = subprocess.run([str(exe)], input=" ".join(map(str, head)) + "\n" + body + "\n", text=True, capture_output=True, check=True)
    w = np.array([[float.fromhex(v) for v in ln.split()] for ln in r.stdout.splitlines()])
    need(w.shape == (len(steps), 8), "engine coupling header: wrong number of results")
    return w


def score_bookkeeping(o, run: dict, ctx: dict) -> dict:
    """8.11.2 (b) for one NPT run, on every recorded pressure-coupling event."""
    a, st, prm = run["a"], run["steps"], run["prm"]
    mu, W = crescale_fp64(prm, run["seed"], st, a)
    host = crescale_engine(prm, run["seed"], st, a, ctx["cache"])
    dW = np.abs(host[:, (3, 7)] - W[:, None])           # both engine paths are held to the limit
    V = a["Lx"] * a["Ly"] * a["Lz"]
    dP = np.abs(a["pressure"] - 2.0 * PRESFAC * (a["kinetic"] - a["vxx"] - a["vyy"] - a["vzz"]) / (3.0 * V))
    R2 = theil_sen(run["t"], a["total"] + a["therm"] - a["jump"])
    w0 = float(a["baros"][0] - W[0])
    need(abs(w0) <= WORK0_TOL, f"{run['name']}: the engine's step-0 barostat work differs from the recomputed value by {w0:.3g} kJ/mol; "
                              "the seed or the coupling parameters in the manifest are not those of the run")
    out = {"work": {"pass": bool(dW.max() <= W_TOL), "events": int(len(st)), "max_abs_dW": float(dW.max()), "limit": W_TOL,
                    "max_abs_dmu": float(max(np.abs(host[:, :3] - mu).max(), np.abs(host[:, 4:7] - mu).max()))},
           "pressure_identity": {"pass": bool(dP.max() <= P_ID_TOL), "max_abs_dP_bar": float(dP.max()), "limit": P_ID_TOL},
           "slope_identity": {"pass": abs(R2 - run["R"]) <= SLOPE_TOL, "R": run["R"], "R_total_plus_therm": R2, "difference": R2 - run["R"], "limit": SLOPE_TOL},
           "reported": {"device_work_step0_minus_fp64": w0, "warning_scale_events": int(np.sum(np.any(np.abs(mu - 1.0) > 0.01, axis=1))),
                        "max_abs_energy_closure": float(np.abs(a["conserved"] - a["total"] - a["therm"] - a["baros"]).max())}}
    out["pass"] = all(out[k]["pass"] for k in ("work", "pressure_identity", "slope_identity"))
    return out


# =================================================================================================
# D2 (c): oracle frames
# =================================================================================================
def engine_energy_limits(o, r: dict) -> Dict[str, Tuple[float, float]]:
    """term -> (FP64 target, tolerance): the engine-mode energy rule of the sealed oracle's compare(), as a function."""
    pme = "target" in r
    Es, Et = r["edge"]["E_stock"], r["edge"]["E_target"]
    base = lambda k: o.C_REL * o.U32 * r["Eabs"][k] + r["Eround"][k]  # noqa: E731
    out = {}
    need(set(r["energies"]) <= set(o.EDR_TERMS), f"oracle terms without an energy-file name: {sorted(set(r['energies']) - set(o.EDR_TERMS))}")
    for t, want in r["energies"].items():
        tol = o.K_SAFE * base(t) + o.E_FLOOR
        if t == "Coul. recip.":
            want = want + r["info"]["ewald"]["truncation_beyond_rc"]
            tol += o.ENGINE_EWALD_EREL * r["Eabs"][t] + Es.get("Coulomb (SR)", 0.0) + Et.get("Coulomb", 0.0)
        elif t in ("LJ (SR)", "Coulomb (SR)"):
            tol += Es.get(t, 0.0)
        out[t] = (float(want), float(tol))
    want = r["target"]["Potential_exact_ewald"] - r["info"]["ewald"]["shift_sum"] if pme else r["Potential"]
    out["Potential"] = (float(want), float(o.K_SAFE * sum(base(k) for k in r["Eabs"]) + o.E_FLOOR + Et.get("LJ (SR)", 0.0) + Et.get("Coulomb", 0.0)))
    return out


def score_frame(o, run: dict, part: dict, fr, sysm, step: int) -> dict:
    """One checkpoint state against the oracle; `part` is the segment that wrote the checkpoint."""
    row = part["sc"][step]
    v = {k: float.fromhex(row[k]) for k in SC_KEYS}
    nst = int(run["prm"]["nsttcouple"])
    need(nst > 1 and (step + nst - 1) % nst != 0, f"{run['name']}: step {step} needs velocity scaling; the half-step rule does not hold there")
    box = np.asarray(fr.box, np.float64)
    need(not np.any(box - np.diag(np.diag(box))), "oracle frames need a rectangular box")
    need(all(np.float32(v[k]) == np.float32(box[i, i]) for i, k in enumerate(("Lx", "Ly", "Lz"))),
         f"{run['name']}: the frame at step {step} has another box than the printed row")
    x, vel = np.asarray(fr.x, np.float64), np.asarray(fr.v, np.float64)
    r, z = o.evaluate(sysm, x, box, {"stock_acc": False})
    pme = "target" in r
    F = z["F_target_total"] if pme else z["F"]
    Xi = np.array(r["target"]["virial_exact_ewald"] if pme else r["virial"])
    c = C.pressure(o, sysm, x, vel, F, Xi, box, run["dt"])
    need(c["info"].get("max_rel_dev", 0.0) <= SOLVER_MAX_DEV, f"{run['name']}: constraint solver deviation {c['info']}")
    want = engine_energy_limits(o, r)
    k = int(np.flatnonzero(np.rint(run["edr"]["time"] / run["dt"]).astype(np.int64) == step)[0])
    direct = {"LJ (SR)": "lj", "Coulomb (SR)": "sr", "Coul. recip.": "recip", "Potential": "potential"}
    terms = {}
    for t, (w, tol) in want.items():
        need(t in run["edr"], f"{run['name']}: the energy file lacks {t}")
        got = {"energy_file": float(run["edr"][t][k])}
        if t in direct:
            got["printed_row"] = v[direct[t]]
        terms[t] = {"oracle": w, "tol": tol, "diff": {s: g - w for s, g in got.items()}, "pass": all(abs(g - w) <= tol for g in got.values())}
    for t in o.EDR_TERMS:
        if t not in want and t in run["edr"]:
            terms[t] = {"oracle": None, "got": float(run["edr"][t][k]), "pass": abs(float(run["edr"][t][k])) < 1e-6}
    dP = float(v["pressure"] - c["P"])
    out = {"step": step, "pressure": {"pass": abs(dP) <= P_ORACLE_TOL, "engine": v["pressure"], "oracle": float(c["P"]), "diff_bar": dP, "limit": P_ORACLE_TOL,
                                      "diff_without_constraint_virial": float(v["pressure"] - c["P_without_constraints"])},
           "energies": terms, "energies_pass": all(t["pass"] for t in terms.values()),
           "reported": {"d_kinetic": float(v["kinetic"] - c["kinetic"]), "constraints": int(c["info"]["n_constraints"]), "electrostatics": "exact Ewald" if pme else "RF",
                        "d_virial_diag": [v[q] - float(c["vir_total"][i, i]) for i, q in enumerate(("vxx", "vyy", "vzz"))],
                        "solver": c["info"]}}
    out["pass"] = bool(out["pressure"]["pass"] and out["energies_pass"])
    return out


def score_frames(o, leg: dict, run: dict, ctx: dict, idd: str) -> dict:
    res = ctx["res"]
    nseg = ctx.get("segments_selftest") or SEGMENTS.get(idd, 4)
    need(run["N"] % nseg == 0 and len(run["parts"]) == nseg, f"{run['name']}: {len(run['parts'])} segments, {nseg} are planned for {idd}")
    want = [run["N"] * (k + 1) // nseg for k in range(nseg)]
    need([p["last"] for p in run["parts"]] == want, f"{run['name']}: segments end at {[p['last'] for p in run['parts']]}, planned {want}")
    fr = {int(f["step"]): f for f in leg.get("frames", [])}
    need(sorted(fr) == want and len(fr) == len(leg.get("frames", [])), f"{run['name']}: oracle frames at {sorted(fr)}, planned {want}")
    sysm = system(o, res(leg["dump"]), res(leg["top"]))
    rows = [score_frame(o, run, p, J.frame_at(o, res(fr[s]["trr"]), s, ("x", "v", "box")), sysm, s) for p, s in zip(run["parts"], want)]
    return {"pass": all(r["pass"] for r in rows), "frames": rows, "max_abs_dP_bar": max(abs(r["pressure"]["diff_bar"]) for r in rows)}


# =================================================================================================
# D2: rows
# =================================================================================================
def mean_se(v: List[float]) -> Tuple[float, float]:
    w = np.asarray(v, np.float64)
    need(len(w) >= REPLICAS, f"{len(w)} replicas; {REPLICAS} are required")
    return float(w.mean()), float(w.std(ddof=1) / math.sqrt(len(w)))


def check_replicas(runs: List[dict], what: str, min_ps: float) -> None:
    need(len({r["seed"] for r in runs}) == len(runs), f"{what}: replicas must have different ld-seeds")
    h = [s for r in runs for s in r["sha256"]]
    need(len(set(h)) == len(h), f"{what}: the same output is used for two replicas")
    need(len({r["N"] for r in runs}) == 1, f"{what}: replicas have different lengths")
    need(all(r["span_ps"] >= min_ps and len(r["t"]) >= J.DRIFT_MIN_ROWS for r in runs), f"{what}: every run needs {min_ps:g} ps and {J.DRIFT_MIN_ROWS} rows")


def dense_c11(tool, run: dict) -> dict:
    p = J.predict_rate(tool, {"t": run["t"], "cols": run["cols"]}, run["prm"])
    a = run["a"]
    Rb = theil_sen(run["t"], a["conserved"] - a["jump"])
    dense = int(run["prm"]["nstcalcenergy"]) == int(run["prm"]["nstpcouple"])
    ok = abs(Rb - p["R_pred"]) <= J.BOOKKEEPING_REL * abs(p["R_pred"])
    return {"gated": dense, "pass": bool(ok or not dense), "within_25_percent": bool(ok), "R_pred": p["R_pred"], "R_conserved_minus_jump": Rb}


def verdict(value: float, se: float, limit: float) -> str:
    return "UNDECIDABLE" if DRIFT_V2_K * se > limit else "PASS" if abs(value) <= limit else "FAIL"


def decide_nvt(R: List[float], more: List[float], n: int) -> dict:
    """G-3.1 v2 from the slopes; `more` (three extra NVT replicas) counts only if the first three were undecidable."""
    lim = LIM31 * n / 1000.0
    m, se = mean_se(R)
    out = {"limit": lim, "first": {"mean_R": m, "se": se, "status": verdict(m, se, lim)}, "extension": "none"}
    if out["first"]["status"] == "UNDECIDABLE" and more:
        need(len(more) == REPLICAS, f"an extension is exactly {REPLICAS} more replicas")
        m, se = mean_se(list(R) + list(more))
        out["extension"] = "nvt (final)"
    elif more:
        out["extension"] = "nvt runs given but not used here: the first result was decidable and stands"
    st = verdict(m, se, lim)
    out.update({"mean_R": m, "se": se, "per_1000": m * 1000.0 / n, "status": st, "pass": st == "PASS"})
    return out


def decide_npt(R_npt: List[float], R_nvt: List[float], more: Dict[str, List[float]], n: int) -> dict:
    """G-3.2 v2 (a): the same rule on the NPT - NVT difference; only the noisier kind of run is extended, once."""
    lim = LIM32 * n / 1000.0

    def delta(p, v):
        (a, sa), (b, sb) = mean_se(p), mean_se(v)
        return a - b, math.hypot(sa, sb), {"npt": sa, "nvt": sb}
    d, se, parts = delta(R_npt, R_nvt)
    noisy = max(parts, key=parts.get)
    out = {"limit": lim, "first": {"delta_R": d, "se": se, "se_npt": parts["npt"], "se_nvt": parts["nvt"], "status": verdict(d, se, lim)},
           "extension": "none", "noisier": noisy}
    if out["first"]["status"] == "UNDECIDABLE" and more.get(noisy):
        need(len(more[noisy]) == REPLICAS, f"an extension is exactly {REPLICAS} more replicas")
        d, se, _ = delta(list(R_npt) + (list(more["npt"]) if noisy == "npt" else []), list(R_nvt) + (list(more["nvt"]) if noisy == "nvt" else []))
        out["extension"] = f"{noisy} (final)"
    elif any(more.values()):
        out["extension"] = "runs given but not used here: decidable, or not of the noisier kind"
    st = verdict(d, se, lim)
    out.update({"delta_R": d, "se": se, "per_1000": d * 1000.0 / n, "status": st, "pass": st == "PASS"})
    return out


TIER_OF = {"rf": "rf", "pme-direct": "direct", "pme-spme": "spme"}


def score_drift_v2(o, d: dict, ctx: dict, tool) -> List[dict]:
    """One (system, model): the G-3.1 v2 row (NVT) and the G-3.2 v2 row (NPT)."""
    idd, model = d["id"], d["model"]
    tag = f"{idd}/{model}"
    ext = d.get("extension") or {}
    need(model in TIER_OF, f"{tag}: model must be one of {sorted(TIER_OF)}")
    need(set(ext) <= {"npt", "nvt"} and all(len(v) == REPLICAS for v in ext.values()), f"{tag}: an extension is {REPLICAS} more npt and/or nvt runs")
    need(len(d["npt"]) == len(d["nvt"]) == REPLICAS, f"{tag}: {REPLICAS} NPT and {REPLICAS} NVT runs are required")
    runs = {k: [merged_run(o, g, ctx, k == "npt") for g in d[k]] for k in ("npt", "nvt")}
    more = {k: [merged_run(o, g, ctx, k == "npt") for g in ext.get(k, [])] for k in ("npt", "nvt")}
    allr = {k: runs[k] + more[k] for k in runs}
    every = allr["npt"] + allr["nvt"]
    check_replicas(allr["npt"], f"{tag} NPT", ctx.get("npt_min_ps_selftest") or NPT_MIN_PS)
    check_replicas(allr["nvt"], f"{tag} NVT", ctx.get("nvt_min_ps_selftest") or NVT_MIN_PS)
    need(all(len(r["parts"]) == 1 for r in allr["nvt"]), f"{tag}: NVT runs have one segment")
    need(len({(r["prm"]["dt"], r["prm"]["natoms"]) for r in every}) == 1, f"{tag}: time steps or atom counts differ")
    n = every[0]["prm"]["natoms"]                   # the limits scale with this number
    tiers = sorted({str(r["plan"]["tier"]) for r in every})
    need(tiers == [TIER_OF[model]], f"{tag}: the engine used tier {tiers}")
    summary = lambda rs: [{"run": r["name"], "R": r["R"], "seed": r["seed"], "span_ps": r["span_ps"], "rows": len(r["t"]), "segments": len(r["parts"]),  # noqa: E731
                           "seams": r["seams"], "plans_after_restart": r["plan"]["restarts"], "outputs_sha256": r["sha256"]} for r in rs]
    R = {k: [r["R"] for r in runs[k]] for k in runs}
    Rm = {k: [r["R"] for r in more[k]] for k in more}
    A31, A32 = decide_nvt(R["nvt"], Rm["nvt"], n), decide_npt(R["npt"], R["nvt"], Rm, n)
    pm = plan_match([r["plan"] for r in every])
    B = [dict(score_bookkeeping(o, r, ctx), run=r["name"]) for r in allr["npt"]]
    F = [dict(score_frames(o, g, r, ctx, idd), run=r["name"]) for g, r in zip(list(d["npt"]) + list(ext.get("npt", [])), allr["npt"])]
    c11 = [dict(dense_c11(tool, r), run=r["name"]) for r in allr["npt"]]
    hard = all(q["pass"] for q in B + F + c11)
    base = {"id": idd, "model": model, "natoms": n, "rule": "section 8.11.2", "list_plan": pm}
    st31 = A31["status"] if pm["match"] else "INVALID"
    st32 = "INVALID" if not pm["match"] else "FAIL" if not hard else A32["status"]
    return [dict(base, tag=f"drift2-{idd}-{model}-nvt", gate="G-3.1v2", ensemble="nvt", a_mean_slope=A31, runs=summary(allr["nvt"]),
                 status=st31, **{"pass": st31 == "PASS"}),
            dict(base, tag=f"drift2-{idd}-{model}-npt", gate="G-3.2v2", ensemble="npt", a_increment=A32, b_bookkeeping=B, c_frames=F,
                 C11_reported=c11, runs=summary(allr["npt"]), status=st32, **{"pass": st32 == "PASS"})]


# =================================================================================================
# D4: live-vs-guard binding
# =================================================================================================
def score_binding(o, osha: str, b: dict, ctx: dict) -> dict:
    """b: id, mode, tier, dump, top; step0 {live, guard} run folders on the probe TPR; ordinary {live [3 TRR], guard [TRR ...]}: the
    final state (x, box from the checkpoint) after BIND_STEPS steps of the production TPR without any test hook."""
    res = ctx["res"]
    tag = f"binding-{b['id']}-{b['mode']}-{b['tier']}"
    dump, top = J.arm_dump_top(b, ctx)
    fl, fg = (J.frame_at(o, res(b["step0"][k]) / "traj.trr", 0, ("x", "f", "box")) for k in ("live", "guard"))
    need(J.xbox_hash(fl) == J.xbox_hash(fg), f"{tag}: the step-0 runs start from different x/box")
    odir, _ = J.oracle_eval(o, osha, dump, top, res(b["step0"]["live"]) / "traj.trr", 0, ctx["cache"])
    L = J.limit_parts(o, odir, "engine")["L"]
    q = norms(fg.f.astype(np.float64) - fl.f.astype(np.float64)) / L
    lines = [J.charge_line(J.read_out(res(b["step0"][k])), 0) for k in ("live", "guard")]
    need(all(lines), f"{tag}: no unique step-0 GMX5X_CHARGE line")
    differ = sorted(k for k in set(lines[0]) | set(lines[1]) if lines[0].get(k) != lines[1].get(k) and k != "baros_integral")
    dW = abs(float(lines[0]["baros_integral"]) - float(lines[1]["baros_integral"]))      # follows the round-off of the step-0 pressure
    s0 = {"pass": bool(q.max() < J.G05_FRACTION and not differ and dW <= WORK0_TOL), "max_dF_over_limit": float(q.max()), "limit": J.G05_FRACTION,
          "charge_fields_that_differ": differ, "d_baros_integral": dW, "d_baros_limit": WORK0_TOL}
    live, guard = ([res(p) for p in b["ordinary"][k]] for k in ("live", "guard"))
    need(len(live) == BIND_LIVE and len(guard) >= 1, f"{tag}: {BIND_LIVE} live runs and at least one guard run are required")
    need(len({str(p.resolve()) for p in live + guard}) == len(live) + len(guard), f"{tag}: the same file is listed twice")
    fr = [J.frame_at(o, p, BIND_STEPS, ("x", "box")) for p in live + guard]
    x = [f.x.astype(np.float64) for f in fr]
    box = fr[0].box.astype(np.float64)
    env = max(J.rmsd_min_image(x[i], x[j], box) for i in range(BIND_LIVE) for j in range(i + 1, BIND_LIVE))
    floor = U32F * float(np.diag(box).max())
    rows = []
    for k in range(BIND_LIVE, len(fr)):
        d = float(np.mean([J.rmsd_min_image(x[k], x[i], box) for i in range(BIND_LIVE)]))
        rows.append({"rms_dx_nm": d, "ratio": d / max(env, floor), "pass": d <= BIND_K * max(env, floor),
                     "max_box_difference_nm": float(np.abs(fr[k].box.astype(np.float64) - box).max())})
    o1 = {"pass": all(r["pass"] for r in rows), "steps": BIND_STEPS, "live_envelope_nm": env, "floor_nm": floor, "limit_ratio": BIND_K, "guard": rows}
    return {"tag": tag, "id": b["id"], "mode": b["mode"], "tier": b["tier"], "gpu": b.get("gpu"), "kind": "binding", "step0": s0, "ordinary": o1,
            "pass": bool(s0["pass"] and o1["pass"])}


# =================================================================================================
# D5: coverage
# =================================================================================================
CENSUS_ARMS, CENSUS_REFUSALS = 114, 6            # the 38 fixtures of the sealed census
N11_TIERS = ("rf", "direct", "spme")


def expected_arms(ctx: dict, phase: dict, added: tuple) -> Tuple[set, set]:
    """The sealed census (without the added fixtures, wherever their probes are kept)."""
    if not phase["census"]:
        return set(), set()
    need(ctx["stock_g0"] is not None, "manifest needs stock.g0")
    pos, ref = J.g0_expected(ctx)
    pos = set(pos) - set(added)
    need(len(pos) == CENSUS_ARMS and len(ref) == CENSUS_REFUSALS,
         f"stock.g0 gives {len(pos)} arms and {len(ref)} refusals; the sealed census has {CENSUS_ARMS} and {CENSUS_REFUSALS}")
    return pos, set(ref)


def _passed(items: List[dict], kind: str, keys: Tuple[str, ...]) -> set:
    return {tuple(i.get(k) for k in keys) for i in items if i.get("kind") == kind and i.get("pass")}


def census_g0(items: List[dict], ctx: dict, gpus: List[str], phase: dict) -> List[str]:
    pos, ref = expected_arms(ctx, phase, phase["g0"])
    got, gone = _passed(items, "positive", ("id", "mode", "tier", "gpu")), _passed(items, "refusal", ("id", "mode", "gpu"))
    return ([f"G-0 {'/'.join(k)}@{g}" for g in gpus for k in sorted(pos) + list(phase["g0"]) if (*k, g) not in got]
            + [f"G-0 refusal {'/'.join(k)}@{g}" for g in gpus for k in sorted(ref) if (*k, g) not in gone])


def census_g1(items: List[dict], ctx: dict, gpus: List[str], phase: dict) -> List[str]:
    pos, _ = expected_arms(ctx, phase, phase["g0"])
    got = _passed(items, "positive", ("id", "mode", "tier", "gpu"))
    miss = [f"G-1 {'/'.join(k)}@{g}" for g in gpus for k in sorted(pos) + list(phase["g1"]) if (*k, g) not in got]
    if phase["census"]:
        miss += [f"control {m}" for m in J.control_coverage(items, gpus)["missing_or_undetected"] if not m.startswith("N11-")]
        n11 = {("N11", tier_of(i), i.get("gpu")) for i in items if i.get("kind") == "control" and i.get("name") == "N11" and i.get("pass")}
        miss += [f"control N11-{t}@{g}" for g in gpus for t in N11_TIERS if ("N11", t, g) not in n11]
    return miss


def control_tag(c: dict) -> str:
    return "-".join(str(q) for q in ("control", c.get("name"), c.get("mode"), c.get("tier"), c.get("gpu")) if q)


def score_control(o, osha: str, c: dict, ctx: dict) -> dict:
    """The sealed control scoring. The tier joins the row and its tag, because the sealed tag is the same for both PME runs of N11."""
    r = J.score_control(o, osha, c, ctx)
    return dict(r, tier=c.get("tier"), tag=control_tag(c))


def tier_of(i: dict) -> Optional[str]:
    return i.get("tier") or (i.get("telemetry") or {}).get("arm_tier")


def listed_twice(items: List[dict]) -> List[str]:
    """Rows that appear more than once; controls are told apart by tier as well, whichever of the two scoring functions made them."""
    keys = [(str(i.get("tag")), tier_of(i) if i.get("kind") == "control" else None) for i in items]
    return sorted({k[0] for k in keys if keys.count(k) > 1})


def census_binding(items: List[dict], phase: dict) -> List[str]:
    got = {(i.get("id"), i.get("mode"), i.get("tier")) for i in items if i.get("kind") == "binding" and i.get("pass")}
    return [f"binding {'/'.join(k)}" for k in phase["binding"] if k not in got]


def census_g2(items: List[dict], phase: dict) -> List[str]:
    ok = [i for i in items if i.get("pass")]
    miss = list(J.g2_coverage(ok)["missing"]) if phase["g2_census"] else []
    return miss + [f"{a}-{m}-N{N}-{'r1' if r else 'noR1'}" for a, m, N, r in phase["g2"]
                   if not any((i.get("id"), i.get("mode"), i.get("N"), i.get("r1")) == (a, m, N, r) for i in ok)]


def census_g3(items: List[dict], phase: dict) -> List[str]:
    ok = [i for i in items if i.get("pass")]
    miss = []
    if phase["g3_census"]:                         # the v1.5 census without the retired charged drift rows (8.11.2)
        retired = tuple(f"drift {i}/" for i in CORE)
        miss += [m for m in J.g3_coverage(items)["missing"] if not m.startswith(retired)]
    zero = {i.get("frozen_engine") for i in ok if i.get("gate") == "G-3.6" and "thermo" in i and "bitwise" in i}
    miss += [f"zero-regression {z}" for z in phase["zero"] if z not in zero]
    old = {(i.get("id"), i.get("model"), i.get("ensemble")) for i in ok if i.get("gate") in ("G-3.1", "G-3.2") and i.get("gated")}
    miss += [f"drift {'/'.join(k)}" for k in phase["drift_v15"] if k not in old]
    new = [(i.get("id"), i.get("model"), i.get("ensemble")) for i in ok if i.get("gate") in ("G-3.1v2", "G-3.2v2")]
    for idd, models in phase["drift_v2"].items():
        for mdl in models:
            for ens in ("nvt", "npt"):
                if not any(a == idd and fnmatch.fnmatch(str(b), mdl) and c == ens for a, b, c in new):
                    miss.append(f"drift v2 {idd}/{mdl}/{ens}")
    return miss


# =================================================================================================
# Runner
# =================================================================================================
def load_manifest(path: Path) -> Tuple[dict, dict]:
    m = json.loads(Path(path).read_text())
    need(m.get("schema") == SCHEMA, f"manifest schema must be {SCHEMA!r} (data collected under section 8.11), not {m.get('schema')!r}")
    need(m.get("phase") in PHASES, f"manifest phase must be one of {sorted(PHASES)}")
    need(isinstance(m.get("gpus"), list) and m["gpus"], "manifest needs gpus")
    need(bool((m.get("engine") or {}).get("library_sha256")), "manifest needs engine.library_sha256 (the certified library)")
    base = Path(path).resolve().parent

    def res(p):
        q = Path(p)
        return q if q.is_absolute() else (base / q)
    st = m.get("stock", {})
    return m, {"res": res, "stock_g0": res(st["g0"]) if st.get("g0") else None, "stock_nodd": res(st["no_dd"]) if st.get("no_dd") else None,
               "fixtures": res(st["fixtures"]) if st.get("fixtures") else None,
               "counter_bits": sum(int(b, 16) for b in m.get("counter_bits", ["0x40000"]))}


_TASKS: List[List[tuple]] = []
MANY = "_items"                                  # marks a result that stands for several items; no receipt field may use this name


def _work(k: int) -> List[List[dict]]:
    out = []
    for fn, base, args in _TASKS[k]:
        r = J.safe(fn, base, *args)
        out.append(r[MANY] if MANY in r else [r])
    return out


def run_tasks(tasks: List[tuple], jobs: int):
    """tasks: (group key, function, fallback item, args). Results in task order; every group runs in one process."""
    groups: Dict[object, List[int]] = {}
    for i, q in enumerate(tasks):
        groups.setdefault(q[0], []).append(i)
    _TASKS[:] = [[tasks[i][1:] for i in g] for g in groups.values()]
    done: Dict[int, List[dict]] = {}
    if jobs <= 1:
        res = map(_work, range(len(_TASKS)))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        ex = ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork"))
        res = ex.map(_work, range(len(_TASKS)))
    for g, rows in zip(groups.values(), res):
        done.update(zip(g, rows))
    if jobs > 1:
        ex.shutdown()
    return [r for i in range(len(tasks)) for r in done[i]]


def run_gate(gate: str, a) -> int:
    o, osha = J.load_module(Path(a.oracle) if a.oracle else find("opus_v73_oracle.py"), J.ORACLE_SHA_SEALED, "opus_v73_oracle")
    m, ctx = load_manifest(Path(a.manifest))
    phase, gpus = PHASES[m["phase"]], list(m["gpus"])
    tmp = None if a.cache else Path(tempfile.mkdtemp(prefix="opus_v73_scorer16_"))
    ctx["cache"] = Path(a.cache) if a.cache else tmp
    ctx["cache"].mkdir(parents=True, exist_ok=True)
    prov = {"scorer": VERSION, "scorer_sha256": sha256(__file__), "pins": PINS, "overrides": OVERRIDES, "oracle_sha256": osha, "phase": m["phase"],
            "manifest_sha256": sha256(a.manifest), "engine": m["engine"], "gpus": gpus, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    items: List[dict] = []
    body: dict = {}

    def score(tasks):
        for it in run_tasks(tasks, a.jobs):
            items.append(it)
            print(json.dumps({k: it[k] for k in ("tag", "pass", "status", "error", "exception") if k in it}), flush=True)
    probe = lambda q: (q.get("id"), q.get("mode"))  # noqa: E731
    try:
        if gate == "g0":
            arms = (J.expand_g0_roots(m["g0_roots"], ctx) if m.get("g0_roots") else []) + list(m.get("g0", []))
            score([(probe(q), J.score_g0_arm, {"tag": J.arm_tag(q), "id": q.get("id"), "mode": q.get("mode")}, (o, osha, q, ctx)) for q in arms])
            miss = census_g0(items, ctx, gpus, phase)
        elif gate == "g1":
            g1 = m.get("g1") or {}
            ctx["largest"] = set(g1.get("largest", []))
            need(bool(ctx["largest"]), "g1.largest must name the largest fixture(s) for the G-1.4 headroom check")
            arms = (J.expand_g1_roots(g1["roots"], ctx) if g1.get("roots") else []) + list(g1.get("arms", []))
            score([(probe(q), J.score_g1_arm, {"tag": J.arm_tag(q), "id": q.get("id"), "mode": q.get("mode")}, (o, q, ctx)) for q in arms]
                  + [("controls", score_control, {"tag": control_tag(q), "name": q.get("name"), "mode": q.get("mode"), "tier": q.get("tier"),
                                                  "gpu": q.get("gpu"), "kind": "control"}, (o, osha, q, ctx))
                     for q in g1.get("controls", [])])
            miss = census_g1(items, ctx, gpus, phase)
        elif gate == "binding":
            score([(probe(q), score_binding, {"tag": f"binding-{q.get('id')}-{q.get('mode')}-{q.get('tier')}", "id": q.get("id"), "kind": "binding"},
                    (o, osha, q, ctx)) for q in m.get("binding", [])])
            miss = census_binding(items, phase)
        elif gate == "g2":
            arms = list(m.get("g2", []))
            score([(k, score_g2_arm_v2, {"tag": f"{q.get('id')}-{q.get('mode')}-N{q.get('N')}-{'r1' if q.get('r1') else 'noR1'}", "id": q.get("id"),
                                         "mode": q.get("mode")}, (o, q, ctx)) for k, q in enumerate(arms)])
            miss = census_g2(items, phase)
            if arms:
                body["G-2.3"] = fam = J.g23_family(arms, items)
                if phase["g2_census"]:             # phase 0A has no no-R1 seams, so its family is reported only
                    items.append({k: fam[k] for k in ("tag", "kind", "rule", "verdict", "pass", "p_family", "p_power")})
                    print(json.dumps({k: fam[k] for k in ("tag", "verdict", "pass")}), flush=True)
        elif gate == "g3":
            tool, tsha = J.load_module(find("opus_vals6_drift_decomp.py"), J.DRIFT_TOOL_SHA, "opus_vals6_drift_decomp")
            prov["drift_tool_sha256"] = tsha
            g3 = m.get("g3") or {}
            need(not any(q.get("id") in CORE for q in g3.get("drift", [])), f"section 8.11.2 retired the v1.5 drift rows of {CORE}; use g3.drift_v2")
            wrap = lambda *q: {MANY: score_drift_v2(*q)}  # noqa: E731
            tasks = [(("drift2", k), wrap, {"tag": f"drift2-{q.get('id')}-{q.get('model', '')}", "id": q.get("id")}, (o, q, ctx, tool))
                     for k, q in enumerate(g3.get("drift_v2", []))]
            tasks += [(("drift", k), J.score_drift, {"tag": f"drift-{q.get('id')}-{q.get('model', '')}"}, (o, q, ctx, tool)) for k, q in enumerate(g3.get("drift", []))]
            for key, fn in (("starts", J.score_start), ("cross", J.score_cross), ("sanity", J.score_sanity), ("zero_regression", J.score_zero_regression)):
                tasks += [((key, k), fn, {"tag": f"{key}-{q.get('id')}-{q.get('model', q.get('pair', ''))}"}, (o, q, ctx)) for k, q in enumerate(g3.get(key, []))]
            score(tasks)
            miss = census_g3(items, phase)
        else:
            raise ScoreError(f"unknown gate {gate}")
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    dup = listed_twice(items)
    allp = bool(items) and all(i.get("pass") for i in items) and not dup
    body["coverage"] = {"complete": not miss, "n_missing": len(miss), "missing": miss, "listed_twice": dup}
    summ = {"gate": gate, "n": len(items), "n_pass": sum(1 for i in items if i.get("pass")), "all_pass": allp, "complete": not miss, "gate_pass": allp and not miss, **prov}
    p = J.write_receipt(Path(a.out), f"{gate}_receipt.json", {"summary": summ, "items": items, "body": body})
    print(json.dumps({k: summ[k] for k in ("gate", "phase", "n", "n_pass", "all_pass", "complete", "gate_pass")}), "->", p.name)
    if miss:
        print("missing:", "; ".join(miss[:12]) + (f"; ... {len(miss) - 12} more" if len(miss) > 12 else ""))
    return 0 if summ["gate_pass"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oracle")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for g in ("g0", "g1", "binding", "g2", "g3"):
        p = sub.add_parser(g)
        p.add_argument("--manifest", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--cache")
        p.add_argument("--jobs", type=int, default=4, help="processes (each holds up to about 1 GB)")
    a = ap.parse_args(argv)
    try:
        return run_gate(a.cmd, a)
    except ScoreError as ex:
        print(f"ERROR: {ex}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
