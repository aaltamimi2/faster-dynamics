#!/usr/bin/env python3
"""OPUS V73 independent FP64 step-0 oracle (charged RF, exact Ewald/PME, Martini 3 bonded).

Owner: OPUS (Track 1). Pure NumPy/SciPy; no GROMACS code is linked or imported. Inputs:
  * the stock `gmx dump -s` text of the (probe) TPR: topology, exclusions, force-field tables,
    inputrec (coordinates are NEVER taken from the dump: it prints 6 digits);
  * the self-contained `system.top`, used only to recover exact float32 bonded parameters,
    because `gmx dump` prints harmonic parameters with %12.5e (GROMOS-96 cos(theta0) included);
  * one TRR frame (binary float32 x, v, f, box), normally step 0 of the nst[xvf]out=1 probe.

Physics (all FP64 on the exact float32 inputs; kJ/mol, nm, e):
  LJ (SR)        c12/r^12 - c6/r^6 - (c12/rc^12 - c6/rc^6), non-excluded pairs, r < rvdw
  RF (Coulomb)   non-excluded r<rc: kqq (1/r + krf r^2 - crf); excluded r<rc: kqq (krf r^2 - crf);
                 excluded r>=rc: 0; self -1/2 epsfac crf sum q^2 (all booked in Coulomb (SR))
  Ewald target   exact Ewald sum of the stock-parity Hamiltonian: an excluded pair interacts
                 like a non-excluded pair once r >= rc (NEON ruling 2026-12-20 17:23, item 2);
                 two independent splittings, converged to ~1e-12; tin-foil; net charge flagged
  Stock split    Coulomb (SR) and Coul. recip. as stock reports them (beta from the float
                 calc_ewaldcoeff_q emulation, potential shift erfc(beta rc)/rc), plus an FP64
                 smooth-PME emulation on the stock grid/order for stock comparisons
  Bonded         BONDS, ANGLES, G96ANGLES (cos theta0 as grompp stores it), PDIHS (type 1/9),
                 IDIHS; VSITE3OUT construction check and force spreading (virial dxdf term);
                 constraints only checked (rmsd), never forced
  Virial         Xi = -1/2 sum r_ij (x) F_ij per term (+ Ewald reciprocal analytic tensor,
                 + vsite non-linear spreading correction); P_vir = -2/V Xi presfac

Every force/energy/virial also carries an FP32 error bound (abs-sum S_i of contributions and a
first-order coordinate-rounding term R_i), so stock/engine comparisons use derived per-atom limits.

CLI
  selftest                         analytic, Madelung, finite-difference and alpha-independence tests
  eval    --dump D --trr T [--top S] --out DIR [--frame 0] [--spme]
  compare --oracle DIR --trr T --energy-xvg E --label L --out J [--frame 0]
Exit codes: 0 PASS/OK, 1 FAIL, 2 usage or input error (fail closed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import erf, erfc
from scipy.spatial import cKDTree

VERSION = "opus_v73_oracle 1.1 (2026-12-20)"

# ---- GROMACS math/units.h (2021+, CODATA 2018) ---------------------------------------------------
EPS0_SI = 8.8541878128e-12
E_CHARGE = 1.602176634e-19
AVOGADRO = 6.02214076e23
AMU = 1.66053906660e-27
EPSILON0 = (EPS0_SI * 1e-9 * 1e3) / (E_CHARGE * E_CHARGE * AVOGADRO)
ONE_4PI_EPS0 = 1.0 / (4.0 * math.pi * EPSILON0)          # 138.93545764438196
PRESFAC = 1.0 / (1e5 * 1e-9 * 1e-12 * 1e-12 / AMU)        # 16.605390666 bar per kJ/mol/nm^3
DEG2RAD = math.pi / 180.0
SQRT_PI = math.sqrt(math.pi)
U32 = 2.0 ** -24                                          # float32 unit roundoff

# ---- pre-registered comparison constants (notes/opus_v73_validation_spec.md, G-0) -----------------
C_REL = 32.0       # relative-operation factor on abs-sums (gamma-form, float32)
K_SAFE = 4.0       # safety factor on every derived bound
F_FLOOR = 1e-5     # kJ/mol/nm absolute floor per atom
E_FLOOR = 1e-6     # kJ/mol absolute floor per energy term
SPME_FREL = 1e-4   # float32 SPME (stock CPU) relative floor on |F_recip_i| and |E_recip|
SPME_EREL = 2e-6   # stock recip energy after emulating its float32 sequential accumulation
ENGINE_EWALD_FREL = 1e-4   # V73 sparse/charged Ewald: per-atom floor on |F_coul_target_i| (<= stock SPME error)
ENGINE_EWALD_EREL = 2e-6   # V73 Ewald energy tolerance on the Coulomb abs-sum (C04 plan tol 1e-6, x2)
EDGE_K = 4.0       # cutoff-edge window = EDGE_K * delta_coord (pairs that float32 can put on either side)
STOCK_ACC_K = 2.0  # stock Coulomb(SR) float32-accumulation emulation: tol += STOCK_ACC_K * spread over orders


class OracleError(RuntimeError):
    """Raised on any input that does not have the exact expected layout (fail closed)."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise OracleError(msg)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def f32(v) -> float:
    return float(np.float32(v))


# =================================================================================================
# Readers: XDR/TRR, `gmx dump -s` text, xvg  (adapted from OPUS gmx5x_gate_io, S3-9 V71.5 gates)
# =================================================================================================
class XdrReader:
    def __init__(self, data: bytes):
        self.b, self.p = data, 0

    def remaining(self) -> int:
        return len(self.b) - self.p

    def _need(self, n: int) -> None:
        if self.p + n > len(self.b):
            raise OracleError(f"XDR read past end at byte {self.p} (+{n})")

    def int(self) -> int:
        self._need(4)
        v = struct.unpack_from(">i", self.b, self.p)[0]
        self.p += 4
        return v

    def real(self, size: int) -> float:
        self._need(size)
        v = struct.unpack_from(">f" if size == 4 else ">d", self.b, self.p)[0]
        self.p += size
        return v

    def reals(self, n: int, size: int) -> np.ndarray:
        self._need(n * size)
        arr = np.frombuffer(self.b, dtype=">f4" if size == 4 else ">f8", count=n, offset=self.p)
        self.p += n * size
        return arr.astype(np.float32 if size == 4 else np.float64)

    def gmx_string(self) -> str:
        slen = self.int()
        n = self.int()
        require(0 <= n < (1 << 20) and slen == n + 1, "bad GROMACS string in XDR")
        self._need((n + 3) // 4 * 4)
        s = self.b[self.p:self.p + n].decode("ascii")
        self.p += (n + 3) // 4 * 4
        return s


@dataclass
class TrrFrame:
    step: int
    time: float
    natoms: int
    precision: int
    box: Optional[np.ndarray]
    x: Optional[np.ndarray]
    v: Optional[np.ndarray]
    f: Optional[np.ndarray]


def read_trr(path) -> List[TrrFrame]:
    r = XdrReader(Path(path).read_bytes())
    frames: List[TrrFrame] = []
    while r.remaining() > 0:
        require(r.int() == 1993, "TRR magic != 1993")
        require(r.gmx_string() == "GMX_trn_file", "TRR version string")
        (ir_s, e_s, box_s, vir_s, pres_s, top_s, sym_s, x_s, v_s, f_s, natoms) = (r.int() for _ in range(11))
        require(ir_s == 0 and e_s == 0 and top_s == 0 and sym_s == 0 and natoms > 0, "unsupported TRR layout")
        fs = (box_s // 9) if box_s else ((x_s or v_s or f_s) // (natoms * 3))
        require(fs in (4, 8), f"TRR real size {fs}")
        for nm, size, expect in (("box", box_s, 9 * fs), ("vir", vir_s, 9 * fs), ("pres", pres_s, 9 * fs),
                                 ("x", x_s, natoms * 3 * fs), ("v", v_s, natoms * 3 * fs), ("f", f_s, natoms * 3 * fs)):
            require(size in (0, expect), f"TRR {nm}_size {size}")
        step = r.int()
        r.int()
        t = r.real(fs)
        r.real(fs)
        box = r.reals(9, fs).reshape(3, 3) if box_s else None
        if vir_s:
            r.reals(9, fs)
        if pres_s:
            r.reals(9, fs)
        x = r.reals(natoms * 3, fs).reshape(natoms, 3) if x_s else None
        v = r.reals(natoms * 3, fs).reshape(natoms, 3) if v_s else None
        f = r.reals(natoms * 3, fs).reshape(natoms, 3) if f_s else None
        frames.append(TrrFrame(step, t, natoms, fs, box, x, v, f))
    return frames


_KV = re.compile(r"^ {3}(?P<key>[A-Za-z][\w\-\.\(\)\[\] ]*?)\s*=\s*(?P<val>.*?)\s*$")
_MAT_TITLE = re.compile(r"^ {3}(?P<key>[A-Za-z][\w\-]*) \(3x3\):\s*$")
_ATOM_NUM = re.compile(
    r"^\s*atom\[\s*(?P<i>\d+)\]=\{type=\s*(?P<type>-?\d+), typeB=\s*(?P<typeB>-?\d+), "
    r"ptype=\s*(?P<ptype>\w+), m=\s*(?P<m>\S+), q=\s*(?P<q>\S+), mB=\s*(?P<mB>\S+), "
    r"qB=\s*(?P<qB>\S+), resind=\s*(?P<resind>-?\d+), atomnumber=\s*(?P<anum>-?\d+)\}\s*$")
_ATOM_NAME = re.compile(r'^\s*atom\[\s*(?P<i>\d+)\]=\{name="(?P<name>[^"]*)"\}\s*$')
_TYPE_NAME = re.compile(r'^\s*type\[\s*(?P<i>\d+)\]=\{name="(?P<name>[^"]*)",nameB="(?P<nameB>[^"]*)"\}\s*$')
_RES_NAME = re.compile(r'^\s*residue\[\s*(?P<i>\d+)\]=\{name="(?P<name>[^"]*)", nr=\s*(?P<nr>-?\d+), ic=\'(?P<ic>.)\'\}\s*$')
_FUNCTYPE = re.compile(r"^\s*functype\[(?P<i>\d+)\]=(?P<name>[A-Z0-9_]+)(?:, (?P<rest>.*))?$")
_ILIST_ROW = re.compile(r"^\s*(?P<k>\d+) type=(?P<t>\d+) \((?P<name>[A-Z0-9_]+)\)(?P<atoms>(?:\s+\d+)+)\s*$")


@dataclass
class MolType:
    name: str
    atoms: List[dict] = field(default_factory=list)
    atom_names: List[str] = field(default_factory=list)
    excls: List[List[int]] = field(default_factory=list)
    ilists: Dict[str, List[Tuple[int, str, List[int]]]] = field(default_factory=dict)


@dataclass
class TprDump:
    inputrec: Dict[str, str]
    natoms: int
    molblocks: List[Tuple[int, str, int]]
    atnr: int
    functypes: List[Tuple[str, Dict[str, str]]]
    moltypes: List[MolType]


def parse_tpr_dump(text: str) -> TprDump:
    lines = text.splitlines()
    n = len(lines)
    require(n > 2 and lines[1].strip() == "inputrec:", "dump: missing inputrec")
    i = 2
    inputrec: Dict[str, str] = {}
    while i < n and lines[i].strip() != "header:":
        if _MAT_TITLE.match(lines[i]):
            i += 4
            continue
        m = _KV.match(lines[i])
        if m and not lines[i].startswith("    "):
            inputrec.setdefault(m.group("key").strip(), m.group("val"))
        i += 1
    require(i < n, "dump: missing header")
    i += 1
    header = {}
    while i < n and lines[i].startswith("   ") and "=" in lines[i]:
        k, _, v = lines[i].strip().partition("=")
        header[k.strip()] = v.strip()
        i += 1
    natoms = int(header.get("natoms", "-1"))
    require(natoms > 0, "dump: header natoms")
    molblocks, functypes, moltypes = [], [], []
    atnr = -1
    while i < n:
        line = lines[i]
        s = line.strip()
        m = re.match(r"^ {3}molblock \((\d+)\):$", line)
        if m:
            mm = re.match(r'^\s*moltype\s*=\s*(\d+) "([^"]*)"\s*$', lines[i + 1])
            nm = re.match(r"^\s*#molecules\s*=\s*(\d+)\s*$", lines[i + 2])
            require(mm is not None and nm is not None, "dump: bad molblock")
            molblocks.append((int(mm.group(1)), mm.group(2), int(nm.group(1))))
            i += 3
            continue
        if s == "ffparams:":
            i += 1
            while i < n and lines[i].startswith("      "):
                t = lines[i].strip()
                if t.startswith("atnr="):
                    atnr = int(t.split("=")[1])
                elif t.startswith("functype["):
                    fm = _FUNCTYPE.match(t)
                    require(fm is not None and int(fm.group("i")) == len(functypes), f"dump: functype {t[:60]}")
                    params = {}
                    for part in re.finditer(r"(\w[\w\[\]]*)=\s*([^,]+)", fm.group("rest") or ""):
                        params[part.group(1)] = part.group(2).strip()
                    functypes.append((fm.group("name"), params))
                i += 1
            continue
        m = re.match(r"^ {3}moltype \((\d+)\):$", line)
        if m:
            require(int(m.group(1)) == len(moltypes), "dump: moltypes out of order")
            i, mt = _parse_moltype(lines, i + 1)
            moltypes.append(mt)
            continue
        if re.match(r"^x \(\d+x3\):", line):
            break
        i += 1
    require(atnr > 0 and len(functypes) >= atnr * atnr, "dump: ffparams")
    total = sum(nmol * len(moltypes[mi].atoms) for (mi, _nm, nmol) in molblocks)
    require(total == natoms, f"dump: molblocks expand to {total} != {natoms}")
    return TprDump(inputrec, natoms, molblocks, atnr, functypes, moltypes)


def _parse_moltype(lines: List[str], i: int) -> Tuple[int, MolType]:
    n = len(lines)
    m = re.match(r'^ {6}name="([^"]*)"\s*$', lines[i])
    require(m is not None, "dump: moltype name")
    mt = MolType(name=m.group(1))
    i += 1
    require(lines[i].strip() == "atoms:", "dump: moltype atoms")
    i += 1
    m = re.match(r"^\s*atom \((\d+)\):$", lines[i])
    require(m is not None, "dump: atom block")
    na = int(m.group(1))
    i += 1
    for k in range(na):
        am = _ATOM_NUM.match(lines[i])
        require(am is not None and int(am.group("i")) == k, f"dump: atom line {lines[i][:80]}")
        mt.atoms.append({kk: am.group(kk) for kk in ("type", "typeB", "ptype", "m", "q", "mB", "qB")})
        i += 1
    m = re.match(r"^\s*atom \((\d+)\):$", lines[i])
    require(m is not None and int(m.group(1)) == na, "dump: atom names")
    i += 1
    for k in range(na):
        am = _ATOM_NAME.match(lines[i])
        require(am is not None, "dump: atom name line")
        mt.atom_names.append(am.group("name"))
        i += 1
    m = re.match(r"^\s*type \((\d+)\):$", lines[i])
    require(m is not None, "dump: type names")
    i += 1 + int(m.group(1))
    m = re.match(r"^\s*residue \((\d+)\):$", lines[i])
    require(m is not None, "dump: residues")
    i += 1 + int(m.group(1))
    require(lines[i].strip() == "excls:", "dump: excls")
    i += 1
    nl = int(re.match(r"^\s*numLists=(\d+)\s*$", lines[i]).group(1))
    i += 1
    ne = int(re.match(r"^\s*numElements=(\d+)\s*$", lines[i]).group(1))
    i += 1
    for k in range(nl):
        head = re.match(r"^excls\[(\d+)\](?:\[num=(\d+)\])?=\{(.*)$", lines[i].strip())
        require(head is not None and int(head.group(1)) == k, "dump: excls line")
        body = head.group(3)
        i += 1
        while not body.rstrip().endswith("}"):
            body += " " + lines[i].strip()
            i += 1
        vals = [int(t) for t in body.rstrip()[:-1].replace(",", " ").split()]
        mt.excls.append(vals)
    require(nl == na and sum(len(v) for v in mt.excls) == ne, "dump: excls counts")
    while i < n:
        line = lines[i]
        if not line.startswith("      ") or re.match(r"^ {3}\S", line):
            break
        hm = re.match(r"^ {6}(?P<long>\S.*?):\s*$", line)
        require(hm is not None, f"dump: moltype line {line[:80]}")
        i += 1
        nr = int(re.match(r"^\s*nr: (\d+)\s*$", lines[i]).group(1))
        i += 1
        rows = []
        if nr > 0:
            require(lines[i].strip() == "iatoms:", "dump: iatoms")
            i += 1
            cnt = 0
            while cnt < nr:
                rm = _ILIST_ROW.match(lines[i])
                require(rm is not None, f"dump: iatoms row {lines[i][:80]}")
                atoms = [int(t) for t in rm.group("atoms").split()]
                rows.append((int(rm.group("t")), rm.group("name"), atoms))
                cnt += 1 + len(atoms)
                i += 1
            require(cnt == nr, "dump: ilist count")
        mt.ilists[hm.group("long")] = rows
    return i, mt


def parse_xvg(text: str) -> Dict[str, List[float]]:
    legends: Dict[int, str] = {}
    rows: List[List[float]] = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@"):
            m = re.match(r'^@\s+s(\d+)\s+legend\s+"(.*)"\s*$', line)
            if m:
                legends[int(m.group(1))] = m.group(2)
            continue
        rows.append([float(t) for t in line.split()])
    names = [legends[k] for k in sorted(legends)]
    require(names and sorted(legends) == list(range(len(names))), "xvg: legends missing (do not use -xvg none)")
    out = {"time": [r[0] for r in rows]}
    for k, nm in enumerate(names):
        out[nm] = [r[k + 1] for r in rows]
    return out


# =================================================================================================
# Topology literals (exact float32 parameters)
# =================================================================================================
_SECTION_KIND = {"bonds": {1: "BONDS", 2: "G96BONDS"}, "angles": {1: "ANGLES", 2: "G96ANGLES"},
                 "dihedrals": {1: "PDIHS", 9: "PDIHS", 2: "IDIHS", 4: "PIDIHS"},
                 "constraints": {1: "CONSTR", 2: "CONSTRNC"}, "virtual_sites3": {4: "VSITE3OUT"}}
_NATOMS = {"bonds": 2, "angles": 3, "dihedrals": 4, "constraints": 2, "virtual_sites3": 4}


def parse_top_literals(path) -> Dict[str, dict]:
    """moleculetype name -> {'q': [...], 'rows': {(kind, atoms0): [param lists in order]}}."""
    mols: Dict[str, dict] = {}
    cur = None
    sec = None
    expect_name = False
    for raw in Path(path).read_text().splitlines():
        s = raw.split(";", 1)[0].strip()
        if not s:
            continue
        require(not s.startswith("#include"), "top: #include is not supported (need a self-contained top)")
        if s.startswith("#"):
            raise OracleError(f"top: preprocessor line not supported: {s[:40]}")
        m = re.match(r"^\[\s*(\S+)\s*\]$", s)
        if m:
            sec = m.group(1)
            expect_name = sec == "moleculetype"
            continue
        f = s.split()
        if expect_name:
            cur = {"q": [], "rows": {}}
            require(f[0] not in mols, f"top: duplicate moleculetype {f[0]}")
            mols[f[0]] = cur
            expect_name = False
            continue
        if cur is None:
            continue
        if sec == "atoms":
            require(int(f[0]) == len(cur["q"]) + 1, "top: atoms out of order")
            cur["q"].append(f[6] if len(f) > 6 else None)
        elif sec in _SECTION_KIND:
            na = _NATOMS[sec]
            funct = int(f[na])
            kind = _SECTION_KIND[sec].get(funct)
            require(kind is not None, f"top: unsupported funct {funct} in [{sec}]")
            atoms = tuple(int(t) - 1 for t in f[:na])
            cur["rows"].setdefault((kind, atoms), []).append(f[na + 1:])
    return mols


# =================================================================================================
# System
# =================================================================================================
SUPPORTED = {"BONDS", "ANGLES", "G96ANGLES", "PDIHS", "IDIHS", "CONSTR", "VSITE3OUT"}
IGNORED_LONG = {"LJ (SR)", "Coulomb (SR)", "RF excl.", "Disper. corr.", "Buck.ham (SR)"}


@dataclass
class System:
    natoms: int
    types: np.ndarray
    q: np.ndarray
    mass: np.ndarray
    vsite_mask: np.ndarray
    c6: np.ndarray
    c12: np.ndarray
    excl: np.ndarray                      # (n,2) i<j global
    terms: Dict[str, dict]
    ir: dict
    provenance: dict


def _ir_get(ir: Dict[str, str], *names, default=None):
    for nm in names:
        if nm in ir:
            return ir[nm]
    return default


def interaction_settings(ir: Dict[str, str]) -> dict:
    ct = _ir_get(ir, "coulombtype", "coulomb-type", default="")
    vt = _ir_get(ir, "vdwtype", "vdw-type", default="Cut-off")
    out = {
        "coulombtype": ct,
        "coulomb_modifier": _ir_get(ir, "coulomb-modifier", default="Potential-shift"),
        "vdw_modifier": _ir_get(ir, "vdw-modifier", default="Potential-shift"),
        "vdwtype": vt,
        "rcoulomb": f32(float(_ir_get(ir, "rcoulomb"))),
        "rvdw": f32(float(_ir_get(ir, "rvdw"))),
        "epsilon_r": f32(float(_ir_get(ir, "epsilon-r", "epsilon_r", default="1"))),
        "epsilon_rf": f32(float(_ir_get(ir, "epsilon-rf", "epsilon_rf", default="0"))),
        "ewald_rtol": f32(float(_ir_get(ir, "ewald-rtol", default="1e-5"))),
        "pme_order": int(_ir_get(ir, "pme-order", default="4")),
        "nk": [int(_ir_get(ir, k, default="0")) for k in ("fourier-nx", "fourier-ny", "fourier-nz")],
        "ewald_geometry": _ir_get(ir, "ewald-geometry", default="3d"),
        "epsilon_surface": float(_ir_get(ir, "epsilon-surface", default="0")),
        "dispcorr": _ir_get(ir, "DispCorr", "dispcorr", default="No"),
        "pbc": _ir_get(ir, "pbc", default="xyz"),
    }
    require(out["pbc"].lower() == "xyz", "only pbc=xyz is supported")
    require(out["dispcorr"].lower() == "no", "DispCorr must be No (Martini)")
    require(out["vdwtype"].lower().startswith("cut"), "only cut-off LJ is supported")
    require(out["vdw_modifier"] in ("Potential-shift", "Potential-shift-Verlet", "None"),
            f"unsupported vdw-modifier {out['vdw_modifier']}")
    require(abs(out["rcoulomb"] - out["rvdw"]) < 1e-7, "rcoulomb != rvdw is not supported")
    if ct in ("PME", "Ewald"):
        require(out["ewald_geometry"].lower() == "3d" and out["epsilon_surface"] == 0.0,
                "only tin-foil 3d Ewald is supported")
    else:
        require(ct in ("Reaction-Field", "Cut-off"), f"unsupported coulombtype {ct}")
    return out


def calc_ewaldcoeff_q_float(rc: float, rtol: float) -> float:
    """GROMACS ewald_utils.cpp calc_ewaldcoeff_q() in float32 (`real`)."""
    fl = np.float32
    rc32, rtol32, beta = fl(rc), fl(rtol), fl(5.0)
    i = 0
    while True:
        i += 1
        beta = fl(beta * fl(2.0))
        if not fl(erfc(np.float64(fl(beta * rc32)))) > rtol32:
            break
    low, high = fl(0.0), beta
    for _ in range(i + 60):
        beta = fl((low + high) / fl(2.0))
        if fl(erfc(np.float64(fl(beta * rc32)))) > rtol32:
            low = beta
        else:
            high = beta
    return float(beta)


def coulomb_constants(s: dict) -> dict:
    """FP64 constants from float32 inputs, plus the float32 stock values for reporting."""
    rc, er, erf_ = s["rcoulomb"], s["epsilon_r"], s["epsilon_rf"]
    epsfac64 = ONE_4PI_EPS0 / er
    epsfac32 = f32(f32(ONE_4PI_EPS0) / np.float32(er))
    if erf_ == 0.0 or math.isinf(erf_):   # mdp 0 means infinity; gmx dump prints 'inf'
        krf = 1.0 / (2.0 * rc ** 3)
    else:
        krf = (erf_ - er) / (2.0 * erf_ + er) / rc ** 3
    crf = 1.0 / rc + krf * rc * rc
    out = {"epsfac": epsfac64, "epsfac_f32": epsfac32, "krf": krf, "crf": crf,
           "krf_f32": f32(krf), "crf_f32": f32(crf)}
    if s["coulombtype"] in ("PME", "Ewald"):
        beta = calc_ewaldcoeff_q_float(rc, s["ewald_rtol"])
        out["beta"] = beta
        out["ewald_shift"] = erfc(beta * rc) / rc if s["coulomb_modifier"] != "None" else 0.0
    return out


def _check_param(lit: float, dump_txt: Optional[str], rel: float, what: str) -> None:
    if dump_txt is None:
        return
    d = float(dump_txt)
    require(abs(lit - d) <= rel * max(abs(d), 1e-30) + 1e-12, f"{what}: topology literal {lit!r} != dump {d!r}")


def build_system(d: TprDump, top: Optional[Dict[str, dict]] = None) -> System:
    s = interaction_settings(d.inputrec)
    atnr = d.atnr
    c6 = np.zeros((atnr, atnr))
    c12 = np.zeros((atnr, atnr))
    for a in range(atnr):
        for b in range(atnr):
            nm, p = d.functypes[a * atnr + b]
            require(nm == "LJ_SR", "only LJ_SR nonbonded parameters are supported")
            c6[a, b], c12[a, b] = f32(p["c6"]), f32(p["c12"])
    types, qs, ms, vs = [], [], [], []
    excl = []
    T: Dict[str, Dict[str, list]] = {k: {"atoms": [], "p": []} for k in SUPPORTED}
    prov = {"param_source_top": 0, "param_source_dump": 0, "unsupported": []}
    offset = 0
    for (mi, _nm, nmol) in d.molblocks:
        mt = d.moltypes[mi]
        na = len(mt.atoms)
        lit = top.get(mt.name) if top is not None else None
        require(top is None or lit is not None, f"top: moleculetype {mt.name} missing")
        # charges (dump %12.5e; prefer the exact literal)
        qmol = []
        for k, a in enumerate(mt.atoms):
            require(a["type"] == a["typeB"] and a["q"] == a["qB"] and a["m"] == a["mB"], "B-state topologies unsupported")
            if lit is not None and lit["q"][k] is not None:
                qv = f32(float(lit["q"][k]))
                _check_param(qv, a["q"], 6e-6, f"{mt.name} atom {k} charge")
            else:
                qv = f32(float(a["q"]))
            qmol.append(qv)
        # molecule-local interaction rows with exact parameters
        local: Dict[str, List[Tuple[List[int], list]]] = {k: [] for k in SUPPORTED}
        consumed: Dict[tuple, int] = {}
        for longname, rows in mt.ilists.items():
            for (t, short, atoms) in rows:
                if short not in SUPPORTED:
                    if longname not in IGNORED_LONG:
                        prov["unsupported"].append(f"{mt.name}:{longname}/{short}")
                    continue
                nm, p = d.functypes[t]
                require(nm == short, f"ilist type {t} is {nm}, row says {short}")
                key = (short, tuple(atoms))
                litrow = None
                if lit is not None:
                    cand = lit["rows"].get(key)
                    if cand is not None:
                        k = consumed.get(key, 0)
                        if k < len(cand) and len(cand[k]) > 0:
                            litrow = cand[k]
                        consumed[key] = k + 1
                local[short].append((atoms, _params(short, p, litrow, prov, mt.name)))
        require(not prov["unsupported"], f"unsupported interactions: {sorted(set(prov['unsupported']))}")
        for _ in range(nmol):
            for k, a in enumerate(mt.atoms):
                types.append(int(a["type"]))
                qs.append(qmol[k])
                ms.append(f32(float(a["m"])))
                vs.append(a["ptype"] == "VSite")
            for k, lst in enumerate(mt.excls):
                for j in lst:
                    if j > k:
                        excl.append((offset + k, offset + j))
            for short, rows in local.items():
                for atoms, prm in rows:
                    T[short]["atoms"].append([offset + a for a in atoms])
                    T[short]["p"].append(prm)
            offset += na
    require(offset == d.natoms, "expansion atom count mismatch")
    terms = {}
    for short, dd in T.items():
        if not dd["atoms"]:
            continue
        terms[short] = {"atoms": np.array(dd["atoms"], dtype=np.int64),
                        "p": np.array(dd["p"], dtype=np.float64)}
    sysm = System(natoms=d.natoms, types=np.array(types, dtype=np.int64), q=np.array(qs), mass=np.array(ms),
                  vsite_mask=np.array(vs, dtype=bool), c6=c6, c12=c12,
                  excl=np.array(sorted(set(excl)), dtype=np.int64).reshape(-1, 2), terms=terms, ir=s,
                  provenance=prov)
    return sysm


def _params(short: str, p: Dict[str, str], lit: Optional[list], prov: dict, mol: str) -> list:
    """Return the exact float32 parameters used by stock kernels, as FP64 numbers."""
    H = 6e-6   # %12.5e relative half-width (with margin)
    P = 6e-9   # %15.8e
    if short == "BONDS":
        b0, kb = (f32(float(lit[0])), f32(float(lit[1]))) if lit else (f32(p["b0A"]), f32(p["cbA"]))
        if lit:
            _check_param(b0, p["b0A"], H, f"{mol} bond b0")
            _check_param(kb, p["cbA"], H, f"{mol} bond kb")
        require(p["b0A"] == p["b0B"] and p["cbA"] == p["cbB"], "perturbed bond")
        prov["param_source_top" if lit else "param_source_dump"] += 1
        return [b0, kb]
    if short == "ANGLES":
        th, k = (f32(float(lit[0])), f32(float(lit[1]))) if lit else (f32(p["thA"]), f32(p["ctA"]))
        if lit:
            _check_param(th, p["thA"], H, f"{mol} angle theta0")
            _check_param(k, p["ctA"], H, f"{mol} angle k")
        prov["param_source_top" if lit else "param_source_dump"] += 1
        return [th, k]
    if short == "G96ANGLES":
        # convparm.cpp: harmonic.rA = cos(old[0]*DEG2RAD) (old[] is real); stored as real
        if lit:
            c0 = f32(math.cos(f32(float(lit[0])) * DEG2RAD))
            k = f32(float(lit[1]))
            _check_param(c0, p["thA"], H, f"{mol} G96 cos(theta0)")
            _check_param(k, p["ctA"], H, f"{mol} G96 k")
        else:
            c0, k = f32(p["thA"]), f32(p["ctA"])
        prov["param_source_top" if lit else "param_source_dump"] += 1
        return [c0, k]
    if short == "PDIHS":
        ph, cp, mult = f32(p["phiA"]), f32(p["cpA"]), int(p["mult"])
        if lit:
            _check_param(f32(float(lit[0])), p["phiA"], P, f"{mol} pdih phi")
            _check_param(f32(float(lit[1])), p["cpA"], P, f"{mol} pdih k")
        prov["param_source_dump"] += 1
        return [ph, cp, float(mult)]
    if short == "IDIHS":
        xi, k = (f32(float(lit[0])), f32(float(lit[1]))) if lit else (f32(p["xiA"]), f32(p["cxA"]))
        if lit:
            _check_param(xi, p["xiA"], H, f"{mol} idih xi0")
            _check_param(k, p["cxA"], H, f"{mol} idih k")
        prov["param_source_top" if lit else "param_source_dump"] += 1
        return [xi, k]
    if short == "CONSTR":
        return [f32(p["dA"])]
    if short == "VSITE3OUT":
        return [f32(p["a"]), f32(p["b"]), f32(p["c"])]
    raise OracleError(f"no parameter rule for {short}")


# =================================================================================================
# Accumulator with FP32 error bookkeeping
# =================================================================================================
class Acc:
    """Forces, per-term energies/virials and float32 error bounds.

    S_i     sum over contributions of |f| on atom i      (gamma-form roundoff of sums)
    R_i     sum over contributions of ||J|| * delta      (first-order coordinate rounding)
    Eabs    sum |u| per term; Eround sum |f| r-norm * delta per term; virb per term (scalar)
    """

    def __init__(self, n: int, delta: float):
        self.n, self.delta = n, delta
        self.F = np.zeros((n, 3))
        self.S = np.zeros(n)
        self.R = np.zeros(n)
        self.E: Dict[str, float] = {}
        self.Eabs: Dict[str, float] = {}
        self.Eround: Dict[str, float] = {}
        self.vir: Dict[str, np.ndarray] = {}
        self.virb: Dict[str, float] = {}
        self.Fterm: Dict[str, np.ndarray] = {}
        # cutoff-edge allowance (pairs with |r - rc| < EDGE_K * delta may be classified either way):
        # per-atom force jump and per-term |energy jump|, for the stock split and the exact target
        self.Fedge_stock = np.zeros(n)
        self.Fedge_target = np.zeros(n)
        self.Eedge_stock: Dict[str, float] = {}
        self.Eedge_target: Dict[str, float] = {}

    def _bin(self, idx, w):
        return np.bincount(idx, weights=w, minlength=self.n)

    def energy(self, term: str, e: float, eabs: float = 0.0, eround: float = 0.0):
        self.E[term] = self.E.get(term, 0.0) + float(e)
        self.Eabs[term] = self.Eabs.get(term, 0.0) + float(eabs)
        self.Eround[term] = self.Eround.get(term, 0.0) + float(eround)
        self.vir.setdefault(term, np.zeros((3, 3)))
        self.virb.setdefault(term, 0.0)

    def pairs(self, term: str, i, j, d, u, g, jn):
        """Radial pair contributions: F_i = g d, F_j = -g d, d = x_i - x_j (min image)."""
        if len(i) == 0:
            self.energy(term, 0.0)
            return
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        f = g[:, None] * d
        Ft = self.Fterm.setdefault(term, np.zeros((self.n, 3)))
        for c in range(3):
            add = self._bin(i, f[:, c]) - self._bin(j, f[:, c])
            self.F[:, c] += add
            Ft[:, c] += add
        fm = np.abs(g) * r
        self.S += self._bin(i, fm) + self._bin(j, fm)
        rd = np.abs(jn) * self.delta
        self.R += self._bin(i, rd) + self._bin(j, rd)
        self.energy(term, np.sum(u), np.sum(np.abs(u)), np.sum(fm) * self.delta)
        self.vir[term] += -0.5 * np.einsum("p,pa,pb->ab", g, d, d)
        self.virb[term] += 0.5 * float(np.sum(C_REL * U32 * np.abs(g) * r * r + (np.abs(jn) + 2 * np.abs(g)) * self.delta * r))

    def multi(self, term: str, atoms: np.ndarray, forces: np.ndarray, rel: np.ndarray, u, jn):
        """General k-body term: atoms (n,k), forces (n,k,3), rel (n,k,3) positions relative to a
        reference atom of the term (min-image chain), u (n,), jn (n,) stiffness bound."""
        k = atoms.shape[1]
        Ft = self.Fterm.setdefault(term, np.zeros((self.n, 3)))
        fm = np.sqrt(np.einsum("nka,nka->nk", forces, forces))
        for a in range(k):
            for c in range(3):
                add = self._bin(atoms[:, a], forces[:, a, c])
                self.F[:, c] += add
                Ft[:, c] += add
            self.S += self._bin(atoms[:, a], fm[:, a])
            self.R += self._bin(atoms[:, a], np.abs(jn) * self.delta * k)
        relnorm = np.sqrt(np.einsum("nka,nka->nk", rel, rel))
        self.energy(term, np.sum(u), np.sum(np.abs(u)), float(np.sum(fm) * self.delta))
        self.vir[term] += -0.5 * np.einsum("nka,nkb->ab", rel, forces)
        self.virb[term] += 0.5 * float(np.sum(fm * (C_REL * U32 * relnorm + 2 * self.delta)) + np.sum(np.abs(jn)) * self.delta * float(np.max(relnorm, initial=0.0)) * k)

    def dense(self, term: str, F: np.ndarray, E: float, vir: np.ndarray, eabs: float, Fabs: np.ndarray, virb: float):
        """Dense (reciprocal-space) contribution on all atoms."""
        self.F += F
        Ft = self.Fterm.setdefault(term, np.zeros((self.n, 3)))
        Ft += F
        self.S += Fabs
        self.energy(term, E, eabs, 0.0)
        self.vir[term] += vir
        self.virb[term] += virb


# =================================================================================================
# Geometry helpers
# =================================================================================================
def is_rect(box: np.ndarray) -> bool:
    return bool(np.all(box[~np.eye(3, dtype=bool)] == 0.0))


def min_image(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    if is_rect(box):
        L = np.diag(box)
        return d - L * np.round(d / L)
    Hinv = np.linalg.inv(box)
    s = d @ Hinv
    s -= np.round(s)
    return s @ box


def pairs_within(x: np.ndarray, box: np.ndarray, rc: float, idx: Optional[np.ndarray] = None,
                 edge: float = 0.0, edge_out: Optional[dict] = None):
    """All pairs (i<j, global indices) with r < rc; returns i, j, d = x_i - x_j, r2, n_edge.

    With edge > 0 the pairs with |r - rc| < edge (both sides of the cutoff: float32 engines and
    stock can classify them either way) are counted and, if edge_out is given, returned there as
    global i, j, r.  Without edge, n_edge counts |r2 - rc2| < 8 u rc2 (legacy diagnostic only)."""
    sub = x if idx is None else x[idx]
    n = len(sub)
    if edge_out is not None:
        edge_out.update(i=np.zeros(0, np.int64), j=np.zeros(0, np.int64), r=np.zeros(0))
    if n < 2:
        z = np.zeros(0, dtype=np.int64)
        return z, z, np.zeros((0, 3)), np.zeros(0), 0
    if is_rect(box):
        L = np.diag(box).astype(np.float64)
        require(rc + edge < 0.5 * L.min(), "cutoff >= half the shortest box edge")
        w = np.mod(sub, L)
        w[w >= L] -= L[np.nonzero(w >= L)[1]]
        tree = cKDTree(w, boxsize=L)
        P = tree.query_pairs(r=(rc + edge) * (1 + 1e-9) + 1e-12, output_type="ndarray")
        a, b = P[:, 0].astype(np.int64), P[:, 1].astype(np.int64)
    else:
        require(n <= 4000, "triclinic pair search is test-only (n <= 4000)")
        a, b = np.triu_indices(n, 1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    d = min_image(sub[lo] - sub[hi], box)
    r2 = np.einsum("ij,ij->i", d, d)
    if edge > 0.0:
        rr = np.sqrt(r2)
        em = np.abs(rr - rc) < edge
        amb = int(np.sum(em))
        if edge_out is not None:
            ei, ej = lo[em], hi[em]
            if idx is not None:
                ei, ej = idx[ei], idx[ej]
            edge_out.update(i=ei, j=ej, r=rr[em])
    else:
        amb = int(np.sum(np.abs(r2 - rc * rc) < 8 * U32 * rc * rc))
    keep = r2 < rc * rc
    lo, hi, d, r2 = lo[keep], hi[keep], d[keep], r2[keep]
    if idx is not None:
        lo, hi = idx[lo], idx[hi]
    return lo, hi, d, r2, amb


def pair_keys(i, j, n):
    return np.minimum(i, j) * n + np.maximum(i, j)


def in_sorted(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if len(sorted_keys) == 0 or len(keys) == 0:
        return np.zeros(len(keys), dtype=bool)
    pos = np.searchsorted(sorted_keys, keys)
    pos[pos >= len(sorted_keys)] = len(sorted_keys) - 1
    return sorted_keys[pos] == keys


def coord_delta(x: np.ndarray, box: np.ndarray, rc: float) -> float:
    """First-order float32 rounding bound on a displacement vector (shift add + subtract)."""
    big = float(np.max(np.abs(x))) + float(np.max(np.abs(box)))
    return math.sqrt(3.0) * U32 * (big + rc)


# =================================================================================================
# Nonbonded: LJ + RF / Ewald short-range (stock reporting)
# =================================================================================================
def _cutoff_edge(acc: Acc, sysm: System, cc: dict, eo: dict, ekeys: np.ndarray, info: dict) -> None:
    """Allowance for pairs within EDGE_K*delta of the cutoff (stock computes d = (x_i + shift) - x_j
    in float32, so |r - rc| below the coordinate-rounding bound can fall on either side).
    Adds the pair's force magnitude at rc to both atoms and |V(rc-)| to the term tolerance."""
    s = sysm.ir
    rc = s["rcoulomb"]
    n = sysm.natoms
    i, j = eo["i"], eo["j"]
    info["cutoff_edge_pairs"] = int(len(i))
    if len(i) == 0:
        return
    ex = in_sorted(pair_keys(i, j, n), ekeys)
    # LJ (non-excluded), evaluated at rc
    m = ~ex
    c6, c12 = sysm.c6[sysm.types[i], sysm.types[j]], sysm.c12[sysm.types[i], sysm.types[j]]
    sh6 = sh12 = 0.0
    if s["vdw_modifier"] != "None":
        sh6, sh12 = -1.0 / rc ** 6, -1.0 / rc ** 12
    f_lj = np.where(m, np.abs(12.0 * c12 / rc ** 13 - 6.0 * c6 / rc ** 7), 0.0)
    e_lj = np.where(m, np.abs(c12 * (rc ** -12 + sh12) - c6 * (rc ** -6 + sh6)), 0.0)
    # Coulomb
    kqq = np.abs(cc["epsfac"] * sysm.q[i] * sysm.q[j])
    ct = s["coulombtype"]
    require(ct in ("Reaction-Field", "PME", "Ewald"), f"coulombtype {ct!r} is not a V73 target")
    if ct == "Reaction-Field":
        krf, crf = cc["krf"], cc["crf"]
        f_cs = np.where(ex, 2.0 * kqq * krf * rc, kqq * np.abs(1.0 / rc ** 2 - 2.0 * krf * rc))
        e_cs = np.where(ex, kqq * np.abs(krf * rc * rc - crf), kqq * np.abs(1.0 / rc + krf * rc * rc - crf))
        f_ct, e_ct = f_cs, e_cs
    else:
        beta, sh = cc["beta"], cc["ewald_shift"]
        xb = beta * rc
        gauss = 2.0 * beta / SQRT_PI * math.exp(-xb * xb)
        f_cs = np.where(ex, kqq * abs(gauss / rc - math.erf(xb) / rc ** 2),
                        kqq * (math.erfc(xb) / rc ** 2 + gauss / rc))
        e_cs = np.where(ex, kqq * math.erf(xb) / rc, kqq * abs(math.erfc(xb) / rc - sh))
        # exact target (stock-parity rule): an excluded pair flips between "removed" and "full kqq/r"
        f_ct = np.where(ex, kqq / rc ** 2, 0.0)
        e_ct = np.where(ex, kqq / rc, 0.0)
    fs, ft = f_lj + f_cs, f_lj + f_ct
    acc.Fedge_stock += np.bincount(i, weights=fs, minlength=n) + np.bincount(j, weights=fs, minlength=n)
    acc.Fedge_target += np.bincount(i, weights=ft, minlength=n) + np.bincount(j, weights=ft, minlength=n)
    for d_, k, v in ((acc.Eedge_stock, "LJ (SR)", e_lj), (acc.Eedge_stock, "Coulomb (SR)", e_cs),
                     (acc.Eedge_target, "LJ (SR)", e_lj), (acc.Eedge_target, "Coulomb", e_ct)):
        d_[k] = d_.get(k, 0.0) + float(np.sum(v))
    info["cutoff_edge_excluded_charged"] = int(np.sum(ex & (kqq > 0)))


STOCK_ACC_COLS = (0.5, 0.7, 1.0)   # nm, approximate nbnxm column widths for the emulated i-cluster order


def stock_coulomb_sr_f32(sysm: System, x: np.ndarray, box: np.ndarray, cc: dict) -> Optional[dict]:
    """Emulate the stock CPU nbnxm Coulomb (SR) energy accumulation (main simd_kernel.h:357-376,
    simd_energy_accumulator.h:185-233): ONE float32 accumulator (single thread, one energy group);
    per i-cluster of 4 spatially sorted atoms, first -facel*qi*qi*selfE for each of its atoms, then
    the float32 SIMD-reduced pair partial of that i-cluster.  The stock order is approximated
    (columns STOCK_ACC_COLS wide, z-sorted, 4 atoms per cluster, half list owned by the lower
    cluster); the spread over those orders enters the tolerance.  This is a stock-reporting
    artefact (systematic, up to ~1e-4 relative on 1e5-atom gemini boxes); V73 accumulates in FP64."""
    s = sysm.ir
    q = sysm.q
    ch = np.where(q != 0.0)[0]
    if len(ch) == 0:
        return None
    if not is_rect(box):
        return None          # no emulation: the stock comparison keeps the stricter FP64 tolerance
    rc = s["rcoulomb"]
    n = sysm.natoms
    i, j, d, r2, _ = pairs_within(x, box, rc, idx=ch)
    r = np.sqrt(r2)
    ekeys = np.sort(pair_keys(sysm.excl[:, 0], sysm.excl[:, 1], n)) if len(sysm.excl) else np.zeros(0, np.int64)
    ex = in_sorted(pair_keys(i, j, n), ekeys)
    kqq = cc["epsfac"] * q[i] * q[j]
    ct = s["coulombtype"]
    if ct == "Reaction-Field":
        krf, crf = cc["krf"], cc["crf"]
        e = np.where(ex, kqq * (krf * r * r - crf), kqq * (1.0 / r + krf * r * r - crf))
        vself = f32(f32(0.5) * f32(cc["crf_f32"]))
        self64 = -0.5 * cc["epsfac"] * crf * q * q
    elif ct in ("PME", "Ewald"):
        beta, sh = cc["beta"], cc["ewald_shift"]
        e = np.where(ex, -kqq * erf(beta * r) / r, kqq * (erfc(beta * r) / r - sh))
        vself = f32(float(f32(f32(0.5) * f32(beta))) * (2.0 / SQRT_PI))   # 0.5_real*ewaldCoeff*M_2_SQRTPI
        self64 = -cc["epsfac"] * beta / SQRT_PI * q * q
    else:
        raise OracleError(f"coulombtype {ct!r} is not a V73 target")
    qf = q.astype(np.float32)
    self32 = ((np.float32(-cc["epsfac_f32"]) * qf) * qf) * np.float32(vself)
    L = np.diag(box).astype(np.float64)
    w = np.mod(x, L)
    emul = []
    for col in STOCK_ACC_COLS:
        cx = np.floor(w[:, 0] / col).astype(np.int64)
        cy = np.floor(w[:, 1] / col).astype(np.int64)
        order = np.lexsort((w[:, 2], cy, cx))
        rank = np.empty(n, np.int64)
        rank[order] = np.arange(n)
        clus = rank // 4
        ncl = int(clus.max()) + 1
        part = np.bincount(np.minimum(clus[i], clus[j]), weights=e, minlength=ncl).astype(np.float32)
        chs = ch[np.argsort(rank[ch], kind="stable")]
        cl_of = clus[chs]
        a32 = np.float32(0.0)
        p = 0
        for c in np.unique(cl_of):
            while p < len(chs) and cl_of[p] == c:
                a32 = np.float32(a32 + self32[chs[p]])
                p += 1
            a32 = np.float32(a32 + part[c])
        emul.append(float(a32))
    fp64 = float(np.sum(e)) + float(np.sum(self64))
    return {"fp64": fp64, "emulated": emul, "cols_nm": list(STOCK_ACC_COLS),
            "median": float(np.median(emul)), "spread": float(max(emul) - min(emul)),
            "bias_median_minus_fp64": float(np.median(emul)) - fp64, "pairs": int(len(e))}


def tpr_dump_coords(text: str, natoms: int) -> np.ndarray:
    """x block of `gmx dump -s` (printed %12.5e = 6 significant digits; exact for .gro-born inputs)."""
    i0 = text.find("\nx (")
    require(i0 >= 0, "dump has no x block")
    j0 = text.find("\nv (", i0)
    rows = re.findall(r"x\[\s*\d+\]=\{\s*([-+\d.eE]+),\s*([-+\d.eE]+),\s*([-+\d.eE]+)\}",
                      text[i0: j0 if j0 > 0 else len(text)])
    require(len(rows) == natoms, f"dump x block has {len(rows)} rows, expected {natoms}")
    return np.array(rows, dtype=np.float64).astype(np.float32).astype(np.float64)


def stale_vsite_nb_coords(sysm: System, x_trr: np.ndarray, box: np.ndarray, x_tpr: np.ndarray) -> Tuple[np.ndarray, dict]:
    """Stock CPU-PME runs use single-rank DD (runner.cpp:1106-1111). With continuation=yes, step 0
    keeps the nbnxm grid coordinates of the initial DD partition, i.e. the TPR (unconstructed)
    vsite positions, while bonded terms, spreading and the TRR use constructed vsites.  Returns the
    coordinates the stock non-bonded kernel saw: TRR x with vsites replaced by TPR x (same image).
    Fails closed unless every real atom of the TRR equals its TPR coordinate modulo the lattice."""
    vm = sysm.vsite_mask.astype(bool)
    require(vm.any(), "stale-vsite emulation requested without vsites")
    require(np.all(sysm.q[vm] == 0.0), "stale-vsite emulation with charged vsites is not implemented")
    require(is_rect(box), "stale-vsite emulation needs a rectangular box")
    L = np.diag(box).astype(np.float64)
    sh = np.round((x_trr - x_tpr) / L) * L
    real = ~vm
    wrapped = (x_tpr + sh).astype(np.float32).astype(np.float64)
    dev_real = float(np.max(np.abs(wrapped[real] - x_trr[real]))) if real.any() else 0.0
    require(dev_real <= 4.0 * U32 * (float(np.max(np.abs(x_trr))) + float(L.max())),
            f"TPR dump coordinates do not reproduce the TRR real atoms (max dev {dev_real:.3e}); "
            "the 6-digit dump is not exact for this input")
    xnb = x_trr.copy()
    xnb[vm] = wrapped[vm]
    return xnb, {"vsites": int(vm.sum()), "real_atom_dev_max": dev_real,
                 "vsite_tpr_vs_constructed_max_nm": float(np.max(np.linalg.norm(xnb[vm] - x_trr[vm], axis=1)))}


def nonbonded(acc: Acc, sysm: System, x: np.ndarray, box: np.ndarray, cc: dict, info: dict) -> None:
    s = sysm.ir
    rc = s["rcoulomb"]
    n = sysm.natoms
    require(abs(s["rvdw"] - rc) <= 1e-7 * rc, "rvdw != rcoulomb is not supported (one pair list)")
    edge = EDGE_K * acc.delta
    eo: dict = {}
    i, j, d, r2, amb = pairs_within(x, box, rc, edge=edge, edge_out=eo)
    info["pairs_within_rc"] = int(len(i))
    info["pairs_fp32_ambiguous"] = amb
    info["cutoff_edge_width_nm"] = edge
    ekeys = np.sort(pair_keys(sysm.excl[:, 0], sysm.excl[:, 1], n)) if len(sysm.excl) else np.zeros(0, np.int64)
    _cutoff_edge(acc, sysm, cc, eo, ekeys, info)
    ex = in_sorted(pair_keys(i, j, n), ekeys)
    r = np.sqrt(r2)
    # ---- LJ, potential shift ----
    m = ~ex
    ti, tj = sysm.types[i[m]], sysm.types[j[m]]
    c6, c12 = sysm.c6[ti, tj], sysm.c12[ti, tj]
    rr = r[m]
    ir2 = 1.0 / (rr * rr)
    ir6 = ir2 ** 3
    ir12 = ir6 * ir6
    sh6 = sh12 = 0.0
    if s["vdw_modifier"] != "None":
        rv = s["rvdw"]
        sh6, sh12 = -1.0 / rv ** 6, -1.0 / rv ** 12
    u = c12 * (ir12 + sh12) - c6 * (ir6 + sh6)
    g = (12.0 * c12 * ir12 - 6.0 * c6 * ir6) * ir2
    jn = np.maximum(np.abs(g), np.abs((-156.0 * c12 * ir12 + 42.0 * c6 * ir6) * ir2))
    acc.pairs("LJ (SR)", i[m], j[m], d[m], u, g, jn)
    # ---- Coulomb ----
    q = sysm.q
    qq = q[i] * q[j]
    ch = qq != 0.0
    kqq = cc["epsfac"] * qq
    ct = s["coulombtype"]
    if ct in ("Reaction-Field",):
        krf, crf = cc["krf"], cc["crf"]
        a = ch & ~ex
        rr = r[a]
        uu = kqq[a] * (1.0 / rr + krf * rr * rr - crf)
        gg = kqq[a] * (1.0 / rr ** 3 - 2.0 * krf)
        jj = np.maximum(np.abs(gg), np.abs(kqq[a] * (-2.0 / rr ** 3 - 2.0 * krf)))
        acc.pairs("Coulomb (SR)", i[a], j[a], d[a], uu, gg, jj)
        b = ch & ex
        rr = r[b]
        uu = kqq[b] * (krf * rr * rr - crf)
        gg = kqq[b] * (-2.0 * krf) * np.ones_like(rr)
        acc.pairs("Coulomb (SR)", i[b], j[b], d[b], uu, gg, np.abs(gg))
        eself = -0.5 * cc["epsfac"] * crf * float(np.sum(q * q))
        acc.energy("Coulomb (SR)", eself, abs(eself), 0.0)
        info["rf_excluded_pairs_lt_rc"] = int(np.sum(b))
        info["coulomb_self"] = eself
    elif ct == "Cut-off":
        raise OracleError("plain cut-off Coulomb is not a V73 target")
    # PME/Ewald short-range is handled in ewald() (needs the charged subset and the excluded list)


# =================================================================================================
# Exact Ewald (charged subset) + stock split + FP64 SPME emulation
# =================================================================================================
def _blocked_real(xc, qc, box, alpha, rcut, keys_eff, ke, want_f=True):
    """sum over charged pairs (i<j, r<rcut, NOT effectively excluded) ke qq erfc(a r)/r."""
    M = len(qc)
    E = 0.0
    F = np.zeros((M, 3))
    vir = np.zeros((3, 3))
    Fabs = np.zeros(M)
    Eabs = 0.0
    B = max(1, int(2_000_000 // max(M, 1)))
    ar = np.arange(M)
    for i0 in range(0, M, B):
        i1 = min(M, i0 + B)
        d = xc[i0:i1, None, :] - xc[None, :, :]
        d = min_image(d.reshape(-1, 3), box).reshape(i1 - i0, M, 3)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        mask = (ar[None, :] > ar[i0:i1, None]) & (r2 < rcut * rcut)
        I, J = np.nonzero(mask)
        if len(I) == 0:
            continue
        dd = d[I, J]
        rr = np.sqrt(r2[I, J])
        I = I + i0
        if len(keys_eff):
            keep = ~in_sorted(I * M + J, keys_eff)
            I, J, dd, rr = I[keep], J[keep], dd[keep], rr[keep]
        kq = ke * qc[I] * qc[J]
        x_ = alpha * rr
        ec = erfc(x_)
        u = kq * ec / rr
        E += float(np.sum(u))
        Eabs += float(np.sum(np.abs(u)))
        if want_f:
            g = kq * (ec / rr ** 3 + (2 * alpha / SQRT_PI) * np.exp(-x_ * x_) / rr ** 2)
            f = g[:, None] * dd
            for c in range(3):
                F[:, c] += np.bincount(I, f[:, c], M) - np.bincount(J, f[:, c], M)
            fm = np.abs(g) * rr
            Fabs += np.bincount(I, fm, M) + np.bincount(J, fm, M)
            vir += -0.5 * np.einsum("p,pa,pb->ab", g, dd, dd)
    return E, F, vir, Eabs, Fabs


def _excl_corr(xc, qc, box, alpha, pairs_eff, ke):
    """-sum over effectively excluded pairs ke qq erf(a r)/r (all r < rc by definition)."""
    M = len(qc)
    if len(pairs_eff) == 0:
        return 0.0, np.zeros((M, 3)), np.zeros((3, 3)), 0.0, np.zeros(M)
    I, J = pairs_eff[:, 0], pairs_eff[:, 1]
    dd = min_image(xc[I] - xc[J], box)
    rr = np.sqrt(np.einsum("ij,ij->i", dd, dd))
    kq = ke * qc[I] * qc[J]
    x_ = alpha * rr
    u = -kq * erf(x_) / rr
    g = kq * ((2 * alpha / SQRT_PI) * np.exp(-x_ * x_) / rr ** 2 - erf(x_) / rr ** 3)
    f = g[:, None] * dd
    F = np.zeros((M, 3))
    for c in range(3):
        F[:, c] += np.bincount(I, f[:, c], M) - np.bincount(J, f[:, c], M)
    fm = np.abs(g) * rr
    return (float(np.sum(u)), F, -0.5 * np.einsum("p,pa,pb->ab", g, dd, dd), float(np.sum(np.abs(u))),
            np.bincount(I, fm, M) + np.bincount(J, fm, M))


def kset(box: np.ndarray, mmax: float) -> np.ndarray:
    Hinv = np.linalg.inv(box)
    nb = [int(math.floor(mmax * np.linalg.norm(box[a]))) + 1 for a in range(3)]
    g = np.stack(np.meshgrid(*[np.arange(-b, b + 1) for b in nb], indexing="ij"), -1).reshape(-1, 3)
    half = (g[:, 2] > 0) | ((g[:, 2] == 0) & (g[:, 1] > 0)) | ((g[:, 2] == 0) & (g[:, 1] == 0) & (g[:, 0] > 0))
    g = g[half]
    m = g @ Hinv.T
    keep = np.einsum("ij,ij->i", m, m) <= mmax * mmax
    return g[keep]


def recip_exact(xc, qc, box, alpha, nset, ke, want_f=True):
    """Half-space Ewald reciprocal sum: E = ke/(pi V) sum_half G |S|^2, analytic F and virial."""
    M = len(qc)
    Hinv = np.linalg.inv(box)
    V = abs(np.linalg.det(box))
    s = xc @ Hinv
    m_all = nset @ Hinv.T
    m2_all = np.einsum("ij,ij->i", m_all, m_all)
    G = np.exp(-(math.pi ** 2) * m2_all / alpha ** 2) / m2_all
    pref = ke / (math.pi * V)
    nb = np.abs(nset).max(axis=0)
    tabs = [np.exp(2j * math.pi * np.outer(np.arange(-nb[a], nb[a] + 1), s[:, a])) for a in range(3)]
    E = 0.0
    F = np.zeros((M, 3))
    vir = np.zeros((3, 3))
    kc = max(8, int(1_500_000 // max(M, 1)))
    for c0 in range(0, len(nset), kc):
        n = nset[c0:c0 + kc]
        ph = tabs[0][n[:, 0] + nb[0]] * tabs[1][n[:, 1] + nb[1]] * tabs[2][n[:, 2] + nb[2]]
        S = ph @ qc
        S2 = S.real ** 2 + S.imag ** 2
        Ek = pref * G[c0:c0 + kc] * S2
        m, m2 = m_all[c0:c0 + kc], m2_all[c0:c0 + kc]
        E += float(Ek.sum())
        w = Ek * (1.0 / m2 + math.pi ** 2 / alpha ** 2)
        vir += -0.5 * Ek.sum() * np.eye(3) + np.einsum("k,ka,kb->ab", w, m, m)
        if want_f:
            im = S.real[:, None] * ph.imag - S.imag[:, None] * ph.real
            F += (4.0 * ke / V) * qc[:, None] * ((G[c0:c0 + kc, None] * m).T @ im).T
    return E, F, vir


def ewald_target(xc, qc, box, pairs_eff, keys_eff, ke, alpha=None, want_f=True):
    """Exact Ewald energy/forces/virial of the charged subset, tin-foil, own splitting."""
    Lh = 0.5 * min(np.linalg.norm(box[a]) for a in range(3)) if is_rect(box) else 0.45 * min(abs(np.linalg.det(box)) / np.linalg.norm(np.cross(box[(a + 1) % 3], box[(a + 2) % 3])) for a in range(3))
    rcut = Lh * (1 - 1e-9)
    if alpha is None:
        alpha = 5.8 / rcut
    mmax = 5.8 * alpha / math.pi
    nset = kset(box, mmax)
    Er, Fr, Vr, Ear, Far = _blocked_real(xc, qc, box, alpha, rcut, keys_eff, ke, want_f)
    Ex, Fx, Vx, Eax, Fax = _excl_corr(xc, qc, box, alpha, pairs_eff, ke)
    Ek, Fk, Vk = recip_exact(xc, qc, box, alpha, nset, ke, want_f)
    Es = -ke * alpha / SQRT_PI * float(np.sum(qc * qc))
    Q = float(np.sum(qc))
    V = abs(np.linalg.det(box))
    En = -ke * math.pi * Q * Q / (2.0 * V * alpha * alpha)
    return {"E": Er + Ex + Ek + Es + En, "F": Fr + Fx + Fk, "vir": Vr + Vx + Vk - 0.5 * En * np.eye(3),
            "alpha": alpha, "rcut": rcut, "nk": int(len(nset)), "E_net": En, "Q": Q,
            "Eabs": Ear + Eax + abs(Ek) + abs(Es), "Fabs": Far + Fax + np.sqrt(np.einsum("ij,ij->i", Fk, Fk))}


def bspline(w, p):
    w = np.asarray(w, dtype=np.float64)[..., None]
    j = np.arange(p)
    x = w + j
    Mv = np.where(j == 0, w, np.where(j == 1, 1.0 - w, 0.0))
    dM = None
    for nn in range(3, p + 1):
        Ms = np.concatenate([np.zeros_like(Mv[..., :1]), Mv[..., :-1]], axis=-1)
        if nn == p:
            dM = Mv - Ms
        Mv = (x * Mv + (nn - x) * Ms) / (nn - 1)
    return Mv, dM


def _card(xv: float, p: int) -> float:
    if p == 2:
        return max(0.0, 1.0 - abs(xv - 1.0))
    return (xv * _card(xv, p - 1) + (p - xv) * _card(xv - 1.0, p - 1)) / (p - 1)


def bspline_moduli(K: int, p: int) -> np.ndarray:
    Mint = np.array([_card(k + 1.0, p) for k in range(p - 1)])
    mm = np.arange(K)
    arg = 2 * math.pi * np.outer(mm, np.arange(p - 1)) / K
    sc = (Mint[None, :] * np.cos(arg)).sum(1)
    ss = (Mint[None, :] * np.sin(arg)).sum(1)
    mod = sc * sc + ss * ss
    for i in range(K):
        if mod[i] < 1e-7:
            mod[i] = 0.5 * (mod[(i - 1) % K] + mod[(i + 1) % K])
    return mod


def spme(xc, qc, box, beta, grid, order, ke):
    """FP64 smooth PME with GROMACS conventions (pme_solve/pme_spread); returns E, F, vir."""
    M = len(qc)
    K = np.array(grid)
    Hinv = np.linalg.inv(box)
    V = abs(np.linalg.det(box))
    sfr = (xc @ Hinv) % 1.0
    u = sfr * K
    base = np.floor(u).astype(np.int64)
    w = u - base
    th, dth = bspline(w, order)
    idx = [(base[:, a, None] - np.arange(order)[None, :]) % K[a] for a in range(3)]
    flat = ((idx[0][:, :, None, None] * K[1] + idx[1][:, None, :, None]) * K[2] + idx[2][:, None, None, :])
    wq = qc[:, None, None, None] * th[:, 0, :, None, None] * th[:, 1, None, :, None] * th[:, 2, None, None, :]
    Qg = np.zeros(int(np.prod(K)))
    np.add.at(Qg, flat.reshape(-1), wq.reshape(-1))
    Qg = Qg.reshape(K)
    Fq = np.fft.fftn(Qg)
    nfreq = [np.fft.fftfreq(K[a], 1.0 / K[a]) for a in range(3)]
    bmod = [bspline_moduli(K[a], order) for a in range(3)]
    E = 0.0
    vir = np.zeros((3, 3))
    W = np.zeros(K)
    ny, nz = np.meshgrid(nfreq[1], nfreq[2], indexing="ij")
    for ix in range(K[0]):
        nvec = np.stack([np.full_like(ny, nfreq[0][ix]), ny, nz], -1)
        m = nvec @ Hinv.T
        m2 = np.einsum("...a,...a->...", m, m)
        with np.errstate(divide="ignore", invalid="ignore"):
            Wp = np.exp(-(math.pi ** 2) * m2 / beta ** 2) / (m2 * bmod[0][ix] * bmod[1][:, None] * bmod[2][None, :])
        if ix == 0:
            Wp[0, 0] = 0.0
        W[ix] = Wp
        Em = (ke / (2 * math.pi * V)) * Wp * (Fq[ix].real ** 2 + Fq[ix].imag ** 2)
        E += float(Em.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            wv = np.where(m2 > 0, Em * (1.0 / m2 + math.pi ** 2 / beta ** 2), 0.0)
        vir += -0.5 * Em.sum() * np.eye(3) + np.einsum("yz,yza,yzb->ab", wv, m, m)
    phi = (ke / (math.pi * V)) * Qg.size * np.fft.ifftn(W * Fq).real
    # Stock CPU energy (pme_solve.cpp solve_pme_yzx, one thread): every term
    # ets2 = corner_fac * eterm * 2|F|^2 is added to ONE float32 accumulator in y-major,
    # then z (half-complex, 0..nz/2), then x order; energy_q = 0.5 * energy. Small
    # high-|m| terms are rounded away, so stock is systematically low by ~1e-4 relative.
    nzh = K[2] // 2 + 1
    Wt = np.transpose(W[:, :, :nzh], (1, 2, 0))                 # (ky, kz, kx)
    F2 = np.transpose(Fq[:, :, :nzh].real ** 2 + Fq[:, :, :nzh].imag ** 2, (1, 2, 0))
    corner = np.ones(nzh)
    corner[0] = 0.5
    if (K[2] + 1) // 2 < nzh:
        corner[(K[2] + 1) // 2] = 0.5
    ets2 = (corner[None, :, None] * (ke / (math.pi * V)) * Wt * 2.0 * F2).astype(np.float32).reshape(-1)
    E_f32seq = float(np.float32(0.5) * np.cumsum(ets2, dtype=np.float32)[-1])
    spme.last_E_f32seq = E_f32seq
    dudx = K[None, :] * Hinv
    gq = phi.reshape(-1)[flat.reshape(M, -1)].reshape(M, order, order, order)
    tx, ty, tz = th[:, 0], th[:, 1], th[:, 2]
    dx, dy, dz = dth[:, 0], dth[:, 1], dth[:, 2]
    du = np.stack([np.einsum("ijkl,ij,ik,il->i", gq, dx, ty, tz),
                   np.einsum("ijkl,ij,ik,il->i", gq, tx, dy, tz),
                   np.einsum("ijkl,ij,ik,il->i", gq, tx, ty, dz)], -1)
    F = -qc[:, None] * (du @ dudx.T)
    return E, F, vir


def ewald(acc: Acc, sysm: System, x: np.ndarray, box: np.ndarray, cc: dict, info: dict, opts: dict) -> dict:
    """Exact target + stock split. Books 'Coulomb (SR)' and 'Coul. recip.' as stock reports them
    (recip = exact pure-reciprocal sum at stock beta) into acc; returns extra arrays."""
    s = sysm.ir
    rc = s["rcoulomb"]
    ke = cc["epsfac"]
    beta, sh = cc["beta"], cc["ewald_shift"]
    n = sysm.natoms
    ch = np.nonzero(sysm.q != 0.0)[0]
    M = len(ch)
    info["charged_sites"] = int(M)
    loc = -np.ones(n, dtype=np.int64)
    loc[ch] = np.arange(M)
    xc, qc = x[ch].astype(np.float64), sysm.q[ch]
    # topology-excluded charged pairs, split at rc (stock parity)
    if len(sysm.excl):
        e = sysm.excl
        both = (loc[e[:, 0]] >= 0) & (loc[e[:, 1]] >= 0)
        pe = np.stack([loc[e[both, 0]], loc[e[both, 1]]], 1)
        pe = np.stack([pe.min(1), pe.max(1)], 1)
    else:
        pe = np.zeros((0, 2), dtype=np.int64)
    if len(pe):
        de = min_image(xc[pe[:, 0]] - xc[pe[:, 1]], box)
        re_ = np.sqrt(np.einsum("ij,ij->i", de, de))
        eff = re_ < rc
    else:
        eff = np.zeros(0, dtype=bool)
    pairs_eff = pe[eff]
    keys_eff = np.sort(pairs_eff[:, 0] * M + pairs_eff[:, 1]) if len(pairs_eff) else np.zeros(0, np.int64)
    info["charged_excluded_pairs"] = int(len(pe))
    info["charged_excluded_pairs_ge_rc"] = int(np.sum(~eff)) if len(pe) else 0
    info["charged_excluded_max_r"] = float(re_.max()) if len(pe) else 0.0
    Q = float(np.sum(qc))
    info["net_charge"] = Q
    require(abs(Q) < 1e-5 or opts.get("allow_net_charge"), f"net charge {Q} (stock adds a background term; V73 refuses)")
    # exact target at two splittings
    tA = ewald_target(xc, qc, box, pairs_eff, keys_eff, ke)
    tB = ewald_target(xc, qc, box, pairs_eff, keys_eff, ke, alpha=1.25 * tA["alpha"])
    dE = abs(tA["E"] - tB["E"])
    dF = float(np.max(np.abs(tA["F"] - tB["F"]))) if M else 0.0
    info["ewald_alpha"] = [tA["alpha"], tB["alpha"]]
    info["ewald_nk"] = [tA["nk"], tB["nk"]]
    info["ewald_split_dE"] = dE
    info["ewald_split_dFmax"] = dF
    Fscale = float(np.max(np.abs(tA["F"]))) if M else 0.0
    require(dE <= 1e-9 * max(tA["Eabs"], 1.0) and dF <= 1e-8 * max(Fscale, 1.0),
            f"exact Ewald splittings disagree: dE {dE:.3e} dF {dF:.3e}")
    # stock-beta pieces over pairs within r_beta (erfc(beta r)/r < 1e-16 beyond)
    rb = min(6.3 / beta, 0.499 * min(np.linalg.norm(box[a]) for a in range(3)))
    I, J, dd, r2, _ = pairs_within(xc, box, rb)
    rr = np.sqrt(r2)
    exk = in_sorted(I * M + J, keys_eff)   # effective exclusions (r < rc)
    kq = ke * qc[I] * qc[J]
    xb = beta * rr
    ec = erfc(xb)
    gauss = (2 * beta / SQRT_PI) * np.exp(-xb * xb)
    inter = ~exk
    lt = rr < rc
    # SR_emul pieces (pairs r < rc, interacting, with shift) and (effective excluded)
    a = inter & lt
    b = exk
    t_ = inter & ~lt
    u_sr = np.concatenate([kq[a] * (ec[a] / rr[a] - sh), -kq[b] * erf(xb[b]) / rr[b]])
    g_sr = np.concatenate([kq[a] * (ec[a] / rr[a] ** 3 + gauss[a] / rr[a] ** 2),
                           kq[b] * (gauss[b] / rr[b] ** 2 - erf(xb[b]) / rr[b] ** 3)])
    i_sr = np.concatenate([I[a], I[b]])
    j_sr = np.concatenate([J[a], J[b]])
    d_sr = np.concatenate([dd[a], dd[b]])
    eself_b = -ke * beta / SQRT_PI * float(np.sum(qc * qc))
    shift_sum = float(np.sum(kq[a]) * sh)
    trunc = float(np.sum(kq[t_] * ec[t_] / rr[t_]))
    g_t = kq[t_] * (ec[t_] / rr[t_] ** 3 + gauss[t_] / rr[t_] ** 2)
    # SR emul into acc (global indices). Stiffness: transverse |g|, longitudinal |g + r g'|
    A_a, B_a = ec[a] / rr[a] ** 3, gauss[a] / rr[a] ** 2
    jn_a = np.abs(kq[a]) * np.maximum(A_a + B_a, 2 * (A_a + B_a + (beta * rr[a]) ** 2 * B_a))
    B_b, E3_b = gauss[b] / rr[b] ** 2, erf(xb[b]) / rr[b] ** 3
    jn_b = np.abs(kq[b]) * np.maximum(np.abs(B_b - E3_b), np.abs(-2 * B_b - 2 * (beta * rr[b]) ** 2 * B_b + 2 * E3_b))
    acc.pairs("Coulomb (SR)", ch[i_sr], ch[j_sr], d_sr, u_sr, g_sr, np.concatenate([jn_a, jn_b]))
    acc.energy("Coulomb (SR)", eself_b, abs(eself_b), 0.0)
    # SRfull(beta) = SR_emul + shift_sum + trunc (no-shift, all r); recip_emul = target - SRfull
    E_srfull = float(np.sum(u_sr)) + eself_b + shift_sum + trunc
    F_srfull = np.zeros((M, 3))
    for c in range(3):
        fs = g_sr * d_sr[:, c]
        F_srfull[:, c] += np.bincount(i_sr, fs, M) - np.bincount(j_sr, fs, M)
        ft = g_t * dd[t_, c]
        F_srfull[:, c] += np.bincount(I[t_], ft, M) - np.bincount(J[t_], ft, M)
    vir_srfull = -0.5 * np.einsum("p,pa,pb->ab", g_sr, d_sr, d_sr) - 0.5 * np.einsum("p,pa,pb->ab", g_t, dd[t_], dd[t_])
    E_rec = tA["E"] - E_srfull
    F_rec = tA["F"] - F_srfull
    vir_rec = tA["vir"] - vir_srfull
    Fg = np.zeros((n, 3))
    Fg[ch] = F_rec
    Fabs = np.zeros(n)
    Fabs[ch] = np.sqrt(np.einsum("ij,ij->i", F_rec, F_rec)) + tA["Fabs"]
    acc.dense("Coul. recip.", Fg, E_rec, vir_rec, abs(E_rec) + tA["Eabs"], Fabs, C_REL * U32 * float(np.sum(np.abs(vir_rec))))
    info["ewald"] = {"beta": beta, "ewald_shift": sh, "shift_sum": shift_sum, "truncation_beyond_rc": trunc,
                     "E_target_exact": tA["E"], "E_target_minus_shift": tA["E"] - shift_sum,
                     "E_stock_split_total": tA["E"] - shift_sum - trunc, "E_self_beta": eself_b,
                     "E_recip_exact_beta": E_rec}
    out = {"F_target": np.zeros((n, 3))}
    out["F_target"][ch] = tA["F"]
    out["vir_target"] = tA["vir"]
    if opts.get("spme"):
        nk = s["nk"]
        require(all(k > 0 for k in nk), "SPME emulation needs fourier-nx/ny/nz in the dump")
        Es, Fs, Vs = spme(xc, qc, box, beta, nk, s["pme_order"], ke)
        Es32 = spme.last_E_f32seq
        info["spme"] = {"grid": nk, "order": s["pme_order"], "E": Es, "E_f32_sequential": Es32,
                        "E_minus_exact_recip": Es - E_rec,
                        "F_rms_minus_exact": float(np.sqrt(np.mean(np.sum((Fs - F_rec) ** 2, 1)))) if M else 0.0,
                        "F_rms_exact_recip": float(np.sqrt(np.mean(np.sum(F_rec ** 2, 1)))) if M else 0.0}
        out["F_spme_minus_exact"] = np.zeros((n, 3))
        out["F_spme_minus_exact"][ch] = Fs - F_rec
        out["E_spme_minus_exact"] = Es - E_rec
        out["E_spme_f32seq_minus_exact"] = Es32 - E_rec
        out["vir_spme_minus_exact"] = Vs - vir_rec
    return out


# =================================================================================================
# Bonded terms and virtual sites
# =================================================================================================
def _angle_geom(x, box, at):
    rij = min_image(x[at[:, 0]] - x[at[:, 1]], box)
    rkj = min_image(x[at[:, 2]] - x[at[:, 1]], box)
    nij = np.sqrt(np.einsum("ij,ij->i", rij, rij))
    nkj = np.sqrt(np.einsum("ij,ij->i", rkj, rkj))
    cos = np.einsum("ij,ij->i", rij, rkj) / (nij * nkj)
    sin = np.linalg.norm(np.cross(rij, rkj), axis=1) / (nij * nkj)
    th = np.arctan2(sin, cos)
    return rij, rkj, nij, nkj, cos, sin, th


def _angle_forces(rij, rkj, nij, nkj, cos, dVdcos):
    """F from V(cos theta): F_i = -dV/dcos * dcos/dx_i, F_k likewise, F_j = -(F_i + F_k)."""
    ui = rij / nij[:, None]
    uk = rkj / nkj[:, None]
    dci = (uk - cos[:, None] * ui) / nij[:, None]
    dck = (ui - cos[:, None] * uk) / nkj[:, None]
    fi = -dVdcos[:, None] * dci
    fk = -dVdcos[:, None] * dck
    return fi, -(fi + fk), fk


def bonded(acc: Acc, sysm: System, x: np.ndarray, box: np.ndarray, info: dict) -> None:
    T = sysm.terms
    if "BONDS" in T:
        at, p = T["BONDS"]["atoms"], T["BONDS"]["p"]
        d = min_image(x[at[:, 0]] - x[at[:, 1]], box)
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        b0, kb = p[:, 0], p[:, 1]
        u = 0.5 * kb * (r - b0) ** 2
        g = -kb * (r - b0) / r
        jn = np.maximum(np.abs(g), kb)
        acc.pairs("Bond", at[:, 0], at[:, 1], d, u, g, jn)
    for name, term in (("ANGLES", "Angle"), ("G96ANGLES", "G96Angle")):
        if name not in T:
            continue
        at, p = T[name]["atoms"], T[name]["p"]
        rij, rkj, nij, nkj, cos, sin, th = _angle_geom(x, box, at)
        k = p[:, 1]
        if name == "ANGLES":
            th0 = p[:, 0] * DEG2RAD
            u = 0.5 * k * (th - th0) ** 2
            dVdth = k * (th - th0)
            with np.errstate(divide="ignore", invalid="ignore"):
                dVdcos = np.where(sin > 1e-12, -dVdth / sin, 0.0)
            require(np.all(sin > 1e-6) or np.all(np.abs(dVdth[sin <= 1e-6]) < 1e-9), "collinear harmonic angle")
            jn = (k * (1 + 2 * np.abs(th - th0))) / np.minimum(nij, nkj) ** 2
        else:
            c0 = p[:, 0]
            u = 0.5 * k * (cos - c0) ** 2
            dVdcos = k * (cos - c0)
            jn = (k * (1 + 2 * np.abs(cos - c0))) / np.minimum(nij, nkj) ** 2
        fi, fj, fk = _angle_forces(rij, rkj, nij, nkj, cos, dVdcos)
        forces = np.stack([fi, fj, fk], 1)
        rel = np.stack([rij, np.zeros_like(rij), rkj], 1)
        acc.multi(term, at, forces, rel, u, jn)
    for name, term in (("PDIHS", "Proper Dih."), ("IDIHS", "Improper Dih.")):
        if name not in T:
            continue
        at, p = T[name]["atoms"], T[name]["p"]
        rij = min_image(x[at[:, 0]] - x[at[:, 1]], box)
        rkj = min_image(x[at[:, 2]] - x[at[:, 1]], box)
        rkl = min_image(x[at[:, 2]] - x[at[:, 3]], box)
        mv = np.cross(rij, rkj)
        nv = np.cross(rkj, rkl)
        mm = np.einsum("ij,ij->i", mv, mv)
        nn = np.einsum("ij,ij->i", nv, nv)
        require(np.all(mm > 1e-20) and np.all(nn > 1e-20), "degenerate dihedral")
        cphi = np.einsum("ij,ij->i", mv, nv) / np.sqrt(mm * nn)
        sphi = np.linalg.norm(np.cross(mv, nv), axis=1) / np.sqrt(mm * nn)
        phi = np.arctan2(sphi, cphi)
        phi = np.where(np.einsum("ij,ij->i", rij, nv) < 0.0, -phi, phi)
        if name == "PDIHS":
            phis, kd, mult = p[:, 0] * DEG2RAD, p[:, 1], p[:, 2]
            u = kd * (1.0 + np.cos(mult * phi - phis))
            ddphi = -kd * mult * np.sin(mult * phi - phis)
            k2 = kd * mult * mult
        else:
            xi0, kd = p[:, 0] * DEG2RAD, p[:, 1]
            dp = phi - xi0
            dp = dp - 2 * math.pi * np.floor((dp + math.pi) / (2 * math.pi))
            u = 0.5 * kd * dp * dp
            ddphi = kd * dp
            k2 = kd * (1 + np.abs(dp))
        nrkj2 = np.einsum("ij,ij->i", rkj, rkj)
        nrkj = np.sqrt(nrkj2)
        fi = (-ddphi * nrkj / mm)[:, None] * mv
        fl = (ddphi * nrkj / nn)[:, None] * nv
        pp = np.einsum("ij,ij->i", rij, rkj) / nrkj2
        qq = np.einsum("ij,ij->i", rkl, rkj) / nrkj2
        svec = pp[:, None] * fi - qq[:, None] * fl
        fj = fi - svec
        fk = fl + svec
        forces = np.stack([fi, -fj, -fk, fl], 1)
        rel = np.stack([rij, np.zeros_like(rij), rkj, rkj - rkl], 1)
        s1 = np.sqrt(mm) / (np.linalg.norm(rij, axis=1) * nrkj)
        s2 = np.sqrt(nn) / (np.linalg.norm(rkl, axis=1) * nrkj)
        rmin = np.minimum(np.minimum(np.linalg.norm(rij, axis=1), nrkj), np.linalg.norm(rkl, axis=1))
        jn = (k2 + np.abs(ddphi)) / (rmin ** 2 * np.minimum(s1, s2) ** 2)
        acc.multi(term, at, forces, rel, u, jn)
    if "CONSTR" in T:
        at, p = T["CONSTR"]["atoms"], T["CONSTR"]["p"]
        d = min_image(x[at[:, 0]] - x[at[:, 1]], box)
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        dev = (r - p[:, 0]) / p[:, 0]
        info["constraint_rel_rmsd"] = float(np.sqrt(np.mean(dev * dev)))
        info["constraint_rel_max"] = float(np.max(np.abs(dev)))
        info["n_constraints"] = int(len(at))


def vsite3out_positions(x, box, at, p):
    xi = x[at[:, 1]]
    xij = min_image(x[at[:, 2]] - xi, box)
    xik = min_image(x[at[:, 3]] - xi, box)
    return xi + p[:, 0:1] * xij + p[:, 1:2] * xik + p[:, 2:3] * np.cross(xij, xik), xij, xik


def vsites(acc: Acc, sysm: System, x: np.ndarray, box: np.ndarray, info: dict, extra_forces: List[np.ndarray]) -> None:
    """Spread vsite forces (spread_vsite3OUT) and add the non-linear virial correction (dxdf)."""
    if "VSITE3OUT" not in sysm.terms:
        return
    at, p = sysm.terms["VSITE3OUT"]["atoms"], sysm.terms["VSITE3OUT"]["p"]
    require(not sysm.vsite_mask.astype(bool)[at[:, 1:]].any(), "vsites constructed from vsites are not supported")
    require(len(np.unique(at[:, 0])) == len(at), "a vsite is constructed twice")
    xv, xij, xik = vsite3out_positions(x, box, at, p)
    dv = min_image(x[at[:, 0]] - xv, box)
    info["vsite_construct_maxdev"] = float(np.max(np.abs(dv)))
    info["n_vsites"] = int(len(at))
    for F in [acc.F] + extra_forces + list(acc.Fterm.values()):
        fv = F[at[:, 0]].copy()
        fj = p[:, 0:1] * fv + p[:, 2:3] * np.cross(xik, fv)
        fk = p[:, 1:2] * fv + p[:, 2:3] * np.cross(fv, xij)
        if F is acc.F:
            xiv = min_image(xv - x[at[:, 1]], box)
            dxdf = np.einsum("na,nb->ab", -xiv, fv) + np.einsum("na,nb->ab", xij, fj) + np.einsum("na,nb->ab", xik, fk)
            acc.vir.setdefault("vsite_spread", np.zeros((3, 3)))
            acc.vir["vsite_spread"] += -0.5 * dxdf
            acc.virb["vsite_spread"] = acc.virb.get("vsite_spread", 0.0) + float(np.sum(np.abs(fv))) * (C_REL * U32 * 1.0 + acc.delta) * 3
            acc.E.setdefault("vsite_spread", 0.0)
            acc.Eabs.setdefault("vsite_spread", 0.0)
            acc.Eround.setdefault("vsite_spread", 0.0)
            # bound bookkeeping moves with the force, per row:
            # |fj| <= (|a| + |c||xik|)|fv|, |fk| <= (|b| + |c||xij|)|fv|, |fi| <= |fv| + |fj| + |fk|
            wj = np.abs(p[:, 0]) + np.abs(p[:, 2]) * np.linalg.norm(xik, axis=1)
            wk = np.abs(p[:, 1]) + np.abs(p[:, 2]) * np.linalg.norm(xij, axis=1)
            wi = 1.0 + wj + wk
            for arr_ in (acc.S, acc.R, acc.Fedge_stock, acc.Fedge_target):
                v_ = arr_[at[:, 0]].copy()
                np.add.at(arr_, at[:, 1], v_ * wi)
                np.add.at(arr_, at[:, 2], v_ * wj)
                np.add.at(arr_, at[:, 3], v_ * wk)
                arr_[at[:, 0]] = 0.0
        for c in range(3):
            np.add.at(F[:, c], at[:, 1], fv[:, c] - fj[:, c] - fk[:, c])
            np.add.at(F[:, c], at[:, 2], fj[:, c])
            np.add.at(F[:, c], at[:, 3], fk[:, c])
        F[at[:, 0]] = 0.0


# =================================================================================================
# Evaluation
# =================================================================================================
EDR_TERMS = ["Bond", "Angle", "G96Angle", "Proper Dih.", "Improper Dih.", "LJ (SR)", "Coulomb (SR)", "Coul. recip."]


def evaluate(sysm: System, x: np.ndarray, box: np.ndarray, opts: Optional[dict] = None):
    opts = opts or {}
    x = np.asarray(x, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    require(x.shape == (sysm.natoms, 3), "coordinate count mismatch")
    cc = coulomb_constants(sysm.ir)
    rc = sysm.ir["rcoulomb"]
    # x_nb: coordinates the non-bonded kernel sees (differs from x only for the stock DD step-0
    # stale-vsite emulation, stock self-test mode; engines are always judged with x_nb = x)
    xnb = x if opts.get("nb_x") is None else np.asarray(opts["nb_x"], dtype=np.float64)
    require(xnb.shape == x.shape, "nb_x shape mismatch")
    if xnb is not x:
        vm = sysm.vsite_mask.astype(bool)
        require(np.array_equal(xnb[~vm], x[~vm]) and np.all(sysm.q[vm] == 0.0),
                "nb_x may differ from x only at neutral vsites")
    acc = Acc(sysm.natoms, max(coord_delta(x, box, rc), coord_delta(xnb, box, rc)))
    info: Dict[str, object] = {"constants": cc, "delta_coord": acc.delta, "nb_x_override": xnb is not x}
    nonbonded(acc, sysm, xnb, box, cc, info)
    extra = {}
    if sysm.ir["coulombtype"] in ("PME", "Ewald"):
        extra = ewald(acc, sysm, xnb, box, cc, info, opts)
    stock_acc = stock_coulomb_sr_f32(sysm, xnb, box, cc) if opts.get("stock_acc", True) else None
    if stock_acc is not None:
        e_sr = acc.E.get("Coulomb (SR)", 0.0)
        require(abs(stock_acc["fp64"] - e_sr) <= 1e-9 * max(acc.Eabs.get("Coulomb (SR)", 0.0), 1.0),
                f"stock-accumulation emulation FP64 sum {stock_acc['fp64']!r} != Coulomb (SR) {e_sr!r}")
    bonded(acc, sysm, x, box, info)
    spread_list = [v for k, v in extra.items() if k.startswith("F_")]
    vsites(acc, sysm, x, box, info, spread_list)
    if "vir_target" in extra:
        # target virial: same non-Coulomb terms + exact Ewald (stock-parity Hamiltonian)
        pass
    vir_total = sum(acc.vir.values())
    V = abs(np.linalg.det(box))
    E = {k: v for k, v in acc.E.items() if k != "vsite_spread"}
    epot = float(sum(E.values()))
    res = {
        "energies": E, "Potential": epot, "Eabs": acc.Eabs, "Eround": acc.Eround,
        "virial": vir_total.tolist(), "virial_terms": {k: v.tolist() for k, v in acc.vir.items()},
        "virial_bound": float(sum(acc.virb.values())), "volume": V,
        "pressure_virial_part_bar": (-2.0 / V * vir_total * PRESFAC).tolist(), "info": info,
        "edge": {"E_stock": dict(acc.Eedge_stock), "E_target": dict(acc.Eedge_target)},
    }
    if stock_acc is not None:
        res["stock_f32"] = {"Coulomb (SR)": stock_acc}
    if "vir_target" in extra:
        vt = vir_total - acc.vir.get("Coulomb (SR)", 0) - acc.vir.get("Coul. recip.", 0) + extra["vir_target"]
        res["target"] = {"Potential_exact_ewald": epot - E.get("Coulomb (SR)", 0.0) - E.get("Coul. recip.", 0.0) + info["ewald"]["E_target_exact"],
                         "virial_exact_ewald": vt.tolist()}
        if "E_spme_minus_exact" in extra:
            res["stock_spme"] = {"Coul. recip.": E["Coul. recip."] + extra["E_spme_f32seq_minus_exact"],
                                 "Coul. recip. fp64_sum": E["Coul. recip."] + extra["E_spme_minus_exact"],
                                 "virial": (vir_total + extra["vir_spme_minus_exact"]).tolist()}
    arrays = {"F": acc.F, "S": acc.S, "R": acc.R, "Fedge_stock": acc.Fedge_stock, "Fedge_target": acc.Fedge_target}
    if "Coul. recip." in acc.Fterm:
        arrays["F_recip"] = acc.Fterm["Coul. recip."]
    for k, v in extra.items():
        if k.startswith("F_"):
            arrays[k] = v
    if "F_target" in arrays:
        # target forces = total stock-split forces - (SR + recip stock split) + exact Ewald
        Fc = acc.Fterm.get("Coulomb (SR)", 0) + acc.Fterm.get("Coul. recip.", 0)
        arrays["F_target_total"] = acc.F - Fc + arrays["F_target"]
    return res, arrays


# =================================================================================================
# Self-tests
# =================================================================================================
def _fake_system(n_mol=12, seed=1, coul="Reaction-Field", eps_rf=0.0, box=(4.3, 3.9, 3.6), with_vsite=True,
                 qscale=1.0, long_excl=False):
    """Small synthetic Martini-like system: charged 6-bead 'gemini' chains, CHOL-like vsite triads
    (constraint + 3out vsite) and solvent, placed by rejection sampling (no contact < 0.36 nm)."""
    rng = np.random.default_rng(seed)
    L = np.array(box, dtype=np.float64)
    boxm = np.diag(L)
    placed: List[np.ndarray] = []

    def free(p, skip=()):
        if not placed:
            return True
        P = np.array(placed)
        d = min_image(P - p, boxm)
        r = np.sqrt(np.einsum("ij,ij->i", d, d))
        if skip:
            r[list(skip)] = 9.0
        return bool(np.all(r > 0.36))

    def place(p, skip=()):
        for _ in range(4000):
            if free(p, skip):
                return p
            p = p + rng.normal(scale=0.2, size=3)
        raise OracleError("synthetic placement failed")

    xs, types, qs, ms, vs = [], [], [], [], []
    excl = []
    T = {k: {"atoms": [], "p": []} for k in SUPPORTED}
    off = 0
    for mol in range(n_mol):
        start = place(rng.uniform(0, L))
        placed.append(start)
        chain = [start]
        for k in range(5):
            for _ in range(4000):
                dirv = rng.normal(size=3)
                dirv /= np.linalg.norm(dirv)
                cand = chain[-1] + 0.47 * dirv
                if free(cand, skip=(len(placed) - 1,)):
                    break
            else:
                raise OracleError("synthetic chain growth failed")
            chain.append(cand)
            placed.append(cand)
        qv = [qscale * c for c in (1.0, 0.0, -1.0, 0.0, 1.0, -1.0)]
        for k in range(6):
            xs.append(chain[k])
            types.append(k % 3)
            qs.append(f32(qv[k]))
            ms.append(72.0)
            vs.append(False)
        for k in range(5):
            T["BONDS"]["atoms"].append([off + k, off + k + 1])
            T["BONDS"]["p"].append([f32(0.47), 6000.0])
        for k in range(4):
            nm = "ANGLES" if k % 2 == 0 else "G96ANGLES"
            T[nm]["atoms"].append([off + k, off + k + 1, off + k + 2])
            T[nm]["p"].append([f32(120.0), 25.0] if k % 2 == 0 else [f32(math.cos(f32(150.0) * DEG2RAD)), 28.0])
        T["PDIHS"]["atoms"].append([off, off + 1, off + 2, off + 3])
        T["PDIHS"]["p"].append([f32(180.0), 1.5, 2.0])
        T["IDIHS"]["atoms"].append([off + 1, off + 2, off + 3, off + 4])
        T["IDIHS"]["p"].append([f32(10.0), 50.0])
        nrexcl = 3 if long_excl else 1
        for a in range(6):
            for b in range(a + 1, min(6, a + nrexcl + 1)):
                excl.append((off + a, off + b))
        off += 6
        if with_vsite:
            c0 = place(rng.uniform(0, L))
            u1 = rng.normal(size=3)
            u1 /= np.linalg.norm(u1)
            u2 = np.cross(u1, rng.normal(size=3))
            u2 /= np.linalg.norm(u2)
            tri = [c0, c0 + 0.40 * u1, c0 + 0.40 * (0.5 * u1 + 0.866 * u2)]
            for k in range(3):
                if k:
                    tri[k] = place(tri[k], skip=tuple(range(len(placed) - k, len(placed))))
                placed.append(tri[k])
                xs.append(tri[k])
                types.append(1)
                qs.append(0.0)
                ms.append(72.0)
                vs.append(False)
            xs.append(np.zeros(3))
            types.append(2)
            qs.append(f32(0.5 * qscale) if mol % 2 == 0 else f32(-0.5 * qscale))
            ms.append(0.0)
            vs.append(True)
            T["VSITE3OUT"]["atoms"].append([off + 3, off, off + 1, off + 2])
            T["VSITE3OUT"]["p"].append([f32(0.3), f32(0.25), f32(1.7)])
            T["CONSTR"]["atoms"].append([off, off + 1])
            T["CONSTR"]["p"].append([0.4])
            for a in range(4):
                for b in range(a + 1, 4):
                    excl.append((off + a, off + b))
            off += 4
    for k in range(4 * n_mol):
        pnt = place(rng.uniform(0, L))
        placed.append(pnt)
        xs.append(pnt)
        types.append(2)
        qs.append(0.0)
        ms.append(72.0)
        vs.append(False)
    x = np.array(xs)
    natoms = len(x)
    c6 = np.array([[0.15, 0.12, 0.10], [0.12, 0.11, 0.09], [0.10, 0.09, 0.08]]) * 1e-1
    c12 = c6 * (0.47 ** 6)
    ir = {"coulombtype": coul, "coulomb_modifier": "Potential-shift", "vdw_modifier": "Potential-shift",
          "vdwtype": "Cut-off", "rcoulomb": f32(1.1), "rvdw": f32(1.1), "epsilon_r": f32(15.0),
          "epsilon_rf": f32(eps_rf), "ewald_rtol": f32(1e-5), "pme_order": 4, "nk": [36, 32, 30],
          "ewald_geometry": "3d", "epsilon_surface": 0.0, "dispcorr": "No", "pbc": "xyz"}
    terms = {k: {"atoms": np.array(v["atoms"], dtype=np.int64), "p": np.array(v["p"], dtype=np.float64)}
             for k, v in T.items() if v["atoms"]}
    sysm = System(natoms, np.array(types), np.array(qs), np.array(ms), np.array(vs), c6, c12,
                  np.array(sorted(set(excl)), dtype=np.int64).reshape(-1, 2), terms, ir, {})
    if with_vsite:
        at, p = terms["VSITE3OUT"]["atoms"], terms["VSITE3OUT"]["p"]
        x[at[:, 0]] = vsite3out_positions(x, boxm, at, p)[0]
    return sysm, np.mod(x, L), boxm


def _energy_only(sysm, x, box, opts=None):
    if "VSITE3OUT" in sysm.terms:
        at, p = sysm.terms["VSITE3OUT"]["atoms"], sysm.terms["VSITE3OUT"]["p"]
        x = x.copy()
        x[at[:, 0]] = vsite3out_positions(x, box, at, p)[0]
    res, arr = evaluate(sysm, x, box, opts)
    return res, arr


def _fd_check(sysm, x, box, label, nsamp=24, h=1e-5, seed=7, opts=None, report=None):
    res, arr = _energy_only(sysm, x, box, opts)
    F = arr["F"]
    rng = np.random.default_rng(seed)
    movable = np.nonzero(~sysm.vsite_mask)[0]
    worst = 0.0
    for _ in range(nsamp):
        a = int(rng.choice(movable))
        c = int(rng.integers(3))
        xp = x.copy()
        xm = x.copy()
        xp[a, c] += h
        xm[a, c] -= h
        ep = _energy_only(sysm, xp, box, opts)[0]["Potential"]
        em = _energy_only(sysm, xm, box, opts)[0]["Potential"]
        fd = -(ep - em) / (2 * h)
        err = abs(fd - F[a, c]) / max(1.0, abs(F[a, c]))
        worst = max(worst, err)
    # virial by strain (row-vector convention: x' = x (I + eps), Xi = 1/2 dE/deps)
    vir = np.array(res["virial"])
    vworst = 0.0
    hs = 1e-6
    for (aa, bb) in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
        e = np.zeros((3, 3))
        e[aa, bb] = e[bb, aa] = hs
        A = np.eye(3) + e
        ep = _energy_only(sysm, x @ A, box @ A, opts)[0]["Potential"]
        A = np.eye(3) - e
        em = _energy_only(sysm, x @ A, box @ A, opts)[0]["Potential"]
        dEde = (ep - em) / (2 * hs)
        want = 0.5 * dEde if aa == bb else 0.25 * dEde
        got = vir[aa, bb] if aa == bb else 0.5 * (vir[aa, bb] + vir[bb, aa])
        vworst = max(vworst, abs(want - got) / max(1.0, abs(got)))
    ok = worst < 2e-5 and vworst < 2e-5
    if report is not None:
        report.append({"test": f"fd_{label}", "force_rel_err_max": worst, "virial_rel_err_max": vworst, "pass": ok})
    return ok


def _nacl(nx, ny, nz, d=0.5):
    pts, qs = [], []
    for i in range(2 * nx):
        for j in range(2 * ny):
            for k in range(2 * nz):
                pts.append((i * d, j * d, k * d))
                qs.append(1.0 if (i + j + k) % 2 == 0 else -1.0)
    return np.array(pts) + 0.01, np.array(qs), np.diag([2 * nx * d, 2 * ny * d, 2 * nz * d])


def selftest() -> Tuple[bool, list]:
    rep: list = []
    ok = True
    # 1. constants
    s = {"rcoulomb": f32(1.1), "epsilon_r": f32(15.0), "epsilon_rf": 0.0, "coulombtype": "Reaction-Field"}
    cc = coulomb_constants(s)
    good = (abs(cc["krf"] - 0.37565737602432531) < 1e-15 and abs(cc["crf"] - 1.3636363340803421) < 1e-14
            and cc["epsfac_f32"] == f32(9.2623634338378906))
    rep.append({"test": "rf_constants", "krf": cc["krf"], "crf": cc["crf"], "epsfac_f32": cc["epsfac_f32"], "pass": good})
    ok &= good
    beta = calc_ewaldcoeff_q_float(f32(1.1), f32(1e-5))
    good = abs(beta - 2.8394665718) < 2e-6
    rep.append({"test": "stock_beta_float", "beta": beta, "pass": good})
    ok &= good
    # 2. RF two-body analytic (incl. excluded and beyond-rc excluded)
    for excl_flag, r0 in ((False, 0.63), (True, 0.63), (True, 1.25), (False, 1.25)):
        sysm, _, _ = _fake_system(1, with_vsite=False)
        box = np.diag([6.0, 6.0, 6.0])
        sysm = System(2, np.array([0, 0]), np.array([1.0, -2.0]), np.array([72.0, 72.0]), np.array([False, False]),
                      np.zeros((1, 1)), np.zeros((1, 1)), np.array([[0, 1]]) if excl_flag else np.zeros((0, 2), np.int64),
                      {}, dict(sysm.ir), {})
        x = np.array([[1.0, 1.0, 1.0], [1.0 + r0, 1.0, 1.0]])
        res, arr = evaluate(sysm, x, box)
        kqq = cc["epsfac"] * (-2.0)
        if r0 < 1.1:
            want = kqq * ((0.0 if excl_flag else 1.0 / r0) + cc["krf"] * r0 * r0 - cc["crf"])
            fwant = kqq * ((0.0 if excl_flag else 1.0 / r0 ** 3) - 2 * cc["krf"]) * (-r0)
        else:
            want, fwant = 0.0, 0.0
        want += -0.5 * cc["epsfac"] * cc["crf"] * 5.0
        e = res["energies"]["Coulomb (SR)"]
        good = abs(e - want) < 1e-11 and abs(arr["F"][0, 0] - fwant) < 1e-10 and abs(arr["F"][1, 0] + fwant) < 1e-10
        rep.append({"test": f"rf_two_body_excl{int(excl_flag)}_r{r0}", "E": e, "want": want, "pass": good})
        ok &= good
    # 3. Madelung, cubic and orthorhombic supercells of rock salt (exact Ewald target)
    for dims in ((3, 3, 3), (3, 3, 2), (4, 3, 2)):
        x, q, box = _nacl(*dims)
        t = ewald_target(x, q, box, np.zeros((0, 2), np.int64), np.zeros(0, np.int64), 1.0)
        per_ion = t["E"] / len(q)
        want = -1.747564594633182 / 0.5 / 2.0
        vir = t["vir"]
        good = (abs(per_ion - want) < 1e-10 * abs(want) and float(np.max(np.abs(t["F"]))) < 1e-9
                and np.allclose(np.diag(vir), -t["E"] / 6.0, rtol=1e-9, atol=1e-9)
                and abs(vir[0, 1]) < 1e-9 * abs(t["E"]))
        rep.append({"test": f"madelung_{dims}", "E_per_ion": per_ion, "want": want, "vir_diag": np.diag(vir).tolist(),
                    "minus_E_over_6": -t["E"] / 6.0, "pass": good})
        ok &= good
    # 4. finite differences: RF (eps_rf 0 and 80), PME stock split, gemini q up to 4
    for label, kw in (("rf_inf", dict(coul="Reaction-Field")), ("rf_80", dict(coul="Reaction-Field", eps_rf=80.0)),
                      ("rf_q4", dict(coul="Reaction-Field", qscale=4.0)),
                      ("pme", dict(coul="PME")), ("pme_q3_nrexcl3", dict(coul="PME", qscale=3.0, long_excl=True))):
        sysm, x, box = _fake_system(10, seed=3, **kw)
        ok &= _fd_check(sysm, x, box, label, report=rep)
    # 5. alpha independence + stock-parity exclusion beyond rc (PME): target with a long excluded pair
    sysm, x, box = _fake_system(8, seed=11, coul="PME", long_excl=True, qscale=2.0)
    res, arr = evaluate(sysm, x, box)
    info = res["info"]
    good = info["ewald_split_dE"] < 1e-8 and info["charged_excluded_pairs_ge_rc"] >= 0
    rep.append({"test": "ewald_alpha_independence", "dE": info["ewald_split_dE"], "dFmax": info["ewald_split_dFmax"],
                "excl_ge_rc": info["charged_excluded_pairs_ge_rc"], "pass": good})
    ok &= good
    # 5b. excluded pair beyond rc must equal the same system without that exclusion (stock parity)
    ch = np.nonzero(sysm.q != 0)[0]
    d_all = min_image(x[sysm.excl[:, 0]] - x[sysm.excl[:, 1]], box)
    r_all = np.sqrt(np.einsum("ij,ij->i", d_all, d_all))
    longp = (r_all >= 1.1) & (sysm.q[sysm.excl[:, 0]] != 0) & (sysm.q[sysm.excl[:, 1]] != 0)
    if np.any(longp):
        s2 = System(**{**sysm.__dict__, "excl": sysm.excl[~longp]})
        res2, arr2 = evaluate(s2, x, box)
        dE = abs(res2["info"]["ewald"]["E_target_exact"] - info["ewald"]["E_target_exact"])
        good = dE < 1e-9 * max(1.0, abs(info["ewald"]["E_target_exact"]))
        rep.append({"test": "pme_excl_beyond_rc_is_interacting", "n_long": int(np.sum(longp)), "dE": dE, "pass": good})
        ok &= good
    else:
        rep.append({"test": "pme_excl_beyond_rc_is_interacting", "n_long": 0, "pass": False, "note": "fixture had no long pair"})
        ok = False
    # 6. SPME emulation converges to the exact reciprocal sum (fine grid, order 8) and is ~1e-3 at stock
    sysm, x, box = _fake_system(8, seed=5, coul="PME")
    ch = np.nonzero(sysm.q != 0)[0]
    xc, qc = x[ch], sysm.q[ch]
    beta = calc_ewaldcoeff_q_float(f32(1.1), f32(1e-5))
    nset = kset(box, 6.2 * beta / math.pi)
    Ee, Fe, Ve = recip_exact(xc, qc, box, beta, nset, 1.0)
    Ef, Ff, Vf = spme(xc, qc, box, beta, [96, 90, 84], 8, 1.0)
    Es, Fs, Vs = spme(xc, qc, box, beta, [36, 32, 30], 4, 1.0)
    fine = abs(Ef - Ee) / abs(Ee)
    fineF = float(np.sqrt(np.mean(np.sum((Ff - Fe) ** 2, 1)) / np.mean(np.sum(Fe ** 2, 1))))
    stock = abs(Es - Ee) / abs(Ee)
    stockF = float(np.sqrt(np.mean(np.sum((Fs - Fe) ** 2, 1)) / np.mean(np.sum(Fe ** 2, 1))))
    vfine = float(np.max(np.abs(Vf - Ve)) / np.max(np.abs(Ve)))
    good = fine < 1e-7 and fineF < 1e-6 and vfine < 1e-6 and stockF < 5e-2
    rep.append({"test": "spme_convergence", "fine_rel_E": fine, "fine_rel_F": fineF, "fine_rel_vir": vfine,
                "stock_rel_E": stock, "stock_rel_F": stockF, "pass": good})
    ok &= good
    # 7. dihedral sign convention (IUPAC) against the Blondel-Karplus formula
    rng = np.random.default_rng(9)
    P = rng.normal(size=(200, 4, 3))
    b1, b2, b3 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 1], P[:, 3] - P[:, 2]
    bk = np.arctan2(np.linalg.norm(b2, axis=1) * np.einsum("ij,ij->i", b1, np.cross(b2, b3)),
                    np.einsum("ij,ij->i", np.cross(b1, b2), np.cross(b2, b3)))
    rij, rkj, rkl = P[:, 0] - P[:, 1], P[:, 2] - P[:, 1], P[:, 2] - P[:, 3]
    mv, nv = np.cross(rij, rkj), np.cross(rkj, rkl)
    phi = np.arctan2(np.linalg.norm(np.cross(mv, nv), axis=1), np.einsum("ij,ij->i", mv, nv))
    phi = np.where(np.einsum("ij,ij->i", rij, nv) < 0, -phi, phi)
    good = float(np.max(np.abs(np.angle(np.exp(1j * (phi - bk)))))) < 1e-12
    rep.append({"test": "dihedral_iupac_sign", "pass": good})
    ok &= good
    # 8. cutoff-edge allowance: a pair at rc - 1e-8 must be covered if flipped outside (LJ pair and
    #    excluded charged pair, RF and PME); negative control at rc - 1e-3 gets no allowance
    base_sys, _, _ = _fake_system(1, with_vsite=False)
    c6w, c12w = 0.2005, 2.162e-3          # Martini-3-W-like
    for coul in ("Reaction-Field", "PME"):
        for gap in (1e-8, 1e-3):
            ir = dict(base_sys.ir)
            ir["coulombtype"] = coul
            if coul == "PME":
                ir.update({"ewald_rtol": f32(1e-5), "nk": [48, 48, 48], "pme_order": 4})
            rc_ = ir["rcoulomb"]
            box = np.diag([5.0, 5.0, 5.0])
            # atoms 0,1: LJ pair (neutral); atoms 2,3: excluded charged pair (+1,-1); both at r = rc - gap
            sysm = System(4, np.array([0, 0, 0, 0]), np.array([0.0, 0.0, 1.0, -1.0]), np.full(4, 72.0),
                          np.zeros(4, bool), np.array([[c6w]]), np.array([[c12w]]), np.array([[2, 3]]), {}, ir, {})
            r0 = rc_ - gap
            x = np.array([[0.5, 0.5, 0.5], [0.5 + r0, 0.5, 0.5], [0.5, 3.0, 3.0], [0.5 + r0, 3.0, 3.0]])
            try:
                res, arr = evaluate(sysm, x, box, {"spme": False, "allow_net_charge": False})
                ccx = coulomb_constants(ir)
                f_lj = abs(12 * c12w / rc_ ** 13 - 6 * c6w / rc_ ** 7)
                kq = ccx["epsfac"]
                if coul == "Reaction-Field":
                    f_ex = 2 * kq * ccx["krf"] * rc_
                else:
                    xb = ccx["beta"] * rc_
                    f_ex = kq * abs(2 * ccx["beta"] / SQRT_PI * math.exp(-xb * xb) / rc_ - math.erf(xb) / rc_ ** 2)
                Fe = arr["Fedge_stock"]
                if gap < 1e-6:
                    good = (res["info"]["cutoff_edge_pairs"] == 2 and Fe[0] >= 0.999 * f_lj and Fe[1] >= 0.999 * f_lj
                            and Fe[2] >= 0.999 * f_ex and Fe[3] >= 0.999 * f_ex
                            and res["edge"]["E_stock"].get("Coulomb (SR)", 0.0) > 0.0)
                else:
                    good = res["info"]["cutoff_edge_pairs"] == 0 and float(np.max(Fe)) == 0.0
                rep.append({"test": f"cutoff_edge_{coul}_gap{gap:g}", "Fedge": Fe.tolist(), "f_lj": f_lj, "f_ex": f_ex,
                            "pass": bool(good)})
            except OracleError as ex:
                good = False
                rep.append({"test": f"cutoff_edge_{coul}_gap{gap:g}", "error": str(ex), "pass": False})
            ok &= good
    # 9. stock float32 accumulation emulation: equals a direct float32 sum in the emulated order,
    #    and its FP64 sum equals the oracle Coulomb (SR) term
    sysm, x, box = _fake_system(14, seed=4, qscale=2.0)
    res, arr = evaluate(sysm, x, box)
    sa = res["stock_f32"]["Coulomb (SR)"]
    good = abs(sa["fp64"] - res["energies"]["Coulomb (SR)"]) <= 1e-9 * max(res["Eabs"]["Coulomb (SR)"], 1.0)
    # direct re-implementation for the first column width
    cc_ = coulomb_constants(sysm.ir)
    q = sysm.q
    ch = np.where(q != 0)[0]
    i, j, d, r2, _ = pairs_within(x, box, sysm.ir["rcoulomb"], idx=ch)
    r = np.sqrt(r2)
    ekeys = np.sort(pair_keys(sysm.excl[:, 0], sysm.excl[:, 1], sysm.natoms))
    exm = in_sorted(pair_keys(i, j, sysm.natoms), ekeys)
    kqq = cc_["epsfac"] * q[i] * q[j]
    e = np.where(exm, kqq * (cc_["krf"] * r * r - cc_["crf"]), kqq * (1 / r + cc_["krf"] * r * r - cc_["crf"]))
    L = np.diag(box)
    w = np.mod(x, L)
    order = np.lexsort((w[:, 2], np.floor(w[:, 1] / STOCK_ACC_COLS[0]), np.floor(w[:, 0] / STOCK_ACC_COLS[0])))
    rank = np.empty(sysm.natoms, np.int64)
    rank[order] = np.arange(sysm.natoms)
    cl = rank // 4
    seq = []
    for c in sorted(set(cl[ch].tolist())):
        for a_ in sorted(ch[cl[ch] == c].tolist(), key=lambda t: rank[t]):
            seq.append(np.float32(np.float32(np.float32(-cc_["epsfac_f32"]) * np.float32(q[a_])) * np.float32(q[a_]))
                       * np.float32(f32(0.5) * f32(cc_["crf_f32"])))
        own = (np.minimum(cl[i], cl[j]) == c)
        seq.append(np.float32(np.sum(e[own])))
    direct = np.float32(0.0)
    for v in seq:
        direct = np.float32(direct + v)
    good &= float(direct) == sa["emulated"][0]
    rep.append({"test": "stock_acc_emulation_vs_direct", "emulated": sa["emulated"], "direct": float(direct),
                "fp64": sa["fp64"], "pass": bool(good)})
    ok &= good
    # 10. nb_x override guard: only neutral vsites may move
    sysm, x, box = _fake_system(10, seed=5, with_vsite=True)
    vm = sysm.vsite_mask.astype(bool)
    xbad = x.copy()
    xbad[np.where(~vm)[0][0]] += 1e-3
    try:
        evaluate(sysm, x, box, {"nb_x": xbad})
        good = False
    except OracleError:
        good = True
    xok = x.copy()
    xok[vm] += 1e-4
    if np.all(sysm.q[vm] == 0.0):
        res2, arr2 = evaluate(sysm, x, box, {"nb_x": xok})
        res1, arr1 = evaluate(sysm, x, box)
        good &= bool(res2["info"]["nb_x_override"]) and float(np.max(np.abs(arr2["F"] - arr1["F"]))) > 0.0
    rep.append({"test": "nb_x_override_guard", "pass": bool(good)})
    ok &= good
    return bool(ok), rep


# =================================================================================================
# Comparison (stock or engine step-0 output vs the oracle)
# =================================================================================================
def load_energies(path: Path) -> Dict[str, List[float]]:
    """Named step-0 energies: legend-labelled xvg, or a JSON with an 'energies' name->value dict."""
    if path.suffix == ".json":
        d = json.loads(path.read_text())
        require("energies" in d and isinstance(d["energies"], dict), "energy JSON without an 'energies' dict")
        return {k: [float(v)] for k, v in d["energies"].items()}
    return parse_xvg(path.read_text())


def compare(oracle_dir: Path, trr: Path, xvg: Optional[Path], label: str, frame: int = 0, mode: str = "stock") -> dict:
    res = json.loads((oracle_dir / "oracle_receipt.json").read_text())
    F_or = np.load(oracle_dir / "F.npy")
    S = np.load(oracle_dir / "S.npy")
    R = np.load(oracle_dir / "R.npy")
    frames = read_trr(trr)
    fr = [f for f in frames if f.step == frame]
    require(len(fr) == 1 and fr[0].f is not None, f"TRR has no unique step {frame} frame with forces")
    fr = fr[0]
    pme = "stock_spme" in res or "target" in res
    Fcmp = F_or.copy()
    extraS = np.zeros_like(S)
    if pme and mode == "stock":
        require((oracle_dir / "F_spme_minus_exact.npy").exists(), "stock PME comparison needs eval --spme")
        dsp = np.load(oracle_dir / "F_spme_minus_exact.npy")
        Fcmp = F_or + dsp
        Fr = np.load(oracle_dir / "F_recip.npy")
        extraS = SPME_FREL * np.sqrt(np.einsum("ij,ij->i", Fr, Fr))
    elif pme and mode == "engine":
        Fcmp = np.load(oracle_dir / "F_target_total.npy")
        Ft = np.load(oracle_dir / "F_target.npy")
        extraS = ENGINE_EWALD_FREL * np.sqrt(np.einsum("ij,ij->i", Ft, Ft))
    # cutoff-edge allowance (stock split vs exact target)
    edge_f = oracle_dir / ("Fedge_stock.npy" if mode == "stock" else "Fedge_target.npy")
    require(edge_f.exists(), f"oracle dir lacks {edge_f.name} (re-run eval with oracle >= 1.1)")
    Fedge = np.load(edge_f)
    extraS = extraS + Fedge
    Ee = res.get("edge", {})
    Es, Et = Ee.get("E_stock", {}), Ee.get("E_target", {})
    sacc = res.get("stock_f32", {}).get("Coulomb (SR)") if mode == "stock" else None
    dF = np.sqrt(np.sum((fr.f.astype(np.float64) - Fcmp) ** 2, axis=1))
    lim = K_SAFE * (C_REL * U32 * S + R) + extraS + F_FLOOR
    ratio = dF / lim
    out = {"label": label, "mode": mode, "natoms": int(len(dF)),
           "stock_emulation": {"spme_f32_energy": bool(pme and mode == "stock"),
                               "coulomb_sr_f32_accumulation": sacc is not None,
                               "dd_step0_stale_nb_vsites": res.get("stock_emulation", {}).get("dd_step0_stale_nb_vsites")},
           "edge": {"pairs": res["info"].get("cutoff_edge_pairs"), "width_nm": res["info"].get("cutoff_edge_width_nm"),
                    "atoms_with_allowance": int(np.sum(Fedge > 0)), "max_atom_allowance": float(Fedge.max()) if len(Fedge) else 0.0},
           "force": {
        "max_abs_dF": float(dF.max()), "rms_dF": float(np.sqrt(np.mean(dF ** 2))),
        "rms_F": float(np.sqrt(np.mean(np.sum(Fcmp ** 2, 1)))), "max_ratio": float(ratio.max()),
        "argmax": int(ratio.argmax()), "n_over_limit": int(np.sum(ratio > 1.0)), "rms_ratio": float(np.sqrt(np.mean(ratio ** 2)))}}
    passed = out["force"]["n_over_limit"] == 0
    if xvg is not None:
        e = load_energies(xvg)
        k0 = 0
        terms = {}
        for t in EDR_TERMS + ["Potential"]:
            fp64 = None
            if t == "Potential":
                want = res["Potential"]
                if pme and mode == "stock":
                    want += res["stock_spme"]["Coul. recip."] - res["energies"]["Coul. recip."]
                if pme and mode == "engine":
                    want = res["target"]["Potential_exact_ewald"] - res["info"]["ewald"]["shift_sum"]
                tol = K_SAFE * sum(C_REL * U32 * res["Eabs"][k] + res["Eround"][k] for k in res["Eabs"]) + E_FLOOR
                if mode == "stock":
                    tol += Es.get("LJ (SR)", 0.0) + Es.get("Coulomb (SR)", 0.0)
                    if sacc is not None:
                        fp64 = want
                        want += sacc["median"] - res["energies"]["Coulomb (SR)"]
                        tol += STOCK_ACC_K * sacc["spread"]
                else:
                    tol += Et.get("LJ (SR)", 0.0) + Et.get("Coulomb", 0.0)
            else:
                if t not in res["energies"]:
                    if t in e:
                        terms[t] = {"stock": e[t][k0], "oracle": None, "pass": abs(e[t][k0]) < 1e-6}
                        passed &= terms[t]["pass"]
                    continue
                want = res["energies"][t]
                if t == "Coul. recip." and mode == "stock":
                    want = res["stock_spme"]["Coul. recip."]
                if t == "Coul. recip." and mode == "engine":
                    want += res["info"]["ewald"]["truncation_beyond_rc"]   # V73 does not truncate at rc
                tol = K_SAFE * (C_REL * U32 * res["Eabs"][t] + res["Eround"][t]) + E_FLOOR
                if t == "Coul. recip.":
                    tol += SPME_EREL * abs(want) if mode == "stock" else ENGINE_EWALD_EREL * res["Eabs"][t]
                if mode == "stock":
                    tol += Es.get(t, 0.0)
                    if t == "Coulomb (SR)" and sacc is not None:
                        fp64 = want
                        want = sacc["median"]
                        tol += STOCK_ACC_K * sacc["spread"]
                else:
                    tol += {"LJ (SR)": Es.get("LJ (SR)", 0.0), "Coulomb (SR)": Es.get("Coulomb (SR)", 0.0),
                            "Coul. recip.": Es.get("Coulomb (SR)", 0.0) + Et.get("Coulomb", 0.0)}.get(t, 0.0)
            require(t in e, f"energy term {t!r} missing from xvg")
            got = e[t][k0]
            terms[t] = {"got": got, "oracle": want, "diff": got - want, "tol": tol, "pass": abs(got - want) <= tol}
            if fp64 is not None:
                terms[t]["oracle_fp64"] = fp64
                terms[t]["diff_vs_fp64"] = got - fp64
            passed &= terms[t]["pass"]
        vir_or = np.array(res["virial"])
        names = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"]
        vt = {}
        if all(f"Vir-{nm}" in e for nm in names):
            constrained = res["info"].get("n_constraints", 0) > 0
            vb = K_SAFE * res["virial_bound"] + 1e-4
            for a in range(3):
                for b in range(3):
                    nm = names[3 * a + b]
                    got = e[f"Vir-{nm}"][k0]
                    want = vir_or[a, b]
                    if pme and mode == "stock":
                        want += np.array(res["stock_spme"]["virial"])[a, b] - vir_or[a, b]
                        vbb = vb + SPME_FREL * abs(np.array(res["virial_terms"]["Coul. recip."])[a, b])
                    else:
                        vbb = vb
                    vt[nm] = {"got": got, "oracle": want, "diff": got - want, "tol": vbb,
                              "pass": (abs(got - want) <= vbb) or constrained, "gated": not constrained}
                    passed &= vt[nm]["pass"]
        out["energies"] = terms
        out["virial"] = vt
    out["pass"] = bool(passed)
    return out


# =================================================================================================
# CLI
# =================================================================================================
def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def cmd_eval(a) -> int:
    t0 = time.time()
    dump_text = Path(a.dump).read_text()
    d = parse_tpr_dump(dump_text)
    top = parse_top_literals(a.top) if a.top else None
    sysm = build_system(d, top)
    frames = read_trr(a.trr)
    fr = [f for f in frames if f.step == a.frame]
    require(len(fr) == 1 and fr[0].x is not None and fr[0].box is not None, f"TRR: no unique step {a.frame} frame with x/box")
    fr = fr[0]
    opts = {"spme": a.spme, "allow_net_charge": a.allow_net_charge}
    stale = None
    if getattr(a, "stale_nb_vsites", False):
        xnb, stale = stale_vsite_nb_coords(sysm, fr.x.astype(np.float64), fr.box.astype(np.float64),
                                           tpr_dump_coords(dump_text, sysm.natoms))
        opts["nb_x"] = xnb
    res, arr = evaluate(sysm, fr.x, fr.box, opts)
    if stale is not None:
        stale["reason"] = getattr(a, "stale_reason", "requested")
        res["stock_emulation"] = {"dd_step0_stale_nb_vsites": stale}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in arr.items():
        np.save(out / f"{k}.npy", v)
    res["provenance"] = {"oracle": VERSION, "oracle_sha256": sha256_file(__file__),
                         "dump_sha256": hashlib.sha256(dump_text.encode()).hexdigest(),
                         "trr_sha256": sha256_file(a.trr), "top_sha256": sha256_file(a.top) if a.top else None,
                         "frame": a.frame, "natoms": sysm.natoms, "params": sysm.provenance,
                         "seconds": round(time.time() - t0, 2)}
    (out / "oracle_receipt.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=_json_default))
    sums = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(out.glob("*")) if p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(sums)
    print(json.dumps({"Potential": res["Potential"], "energies": res["energies"], "seconds": res["provenance"]["seconds"]},
                     indent=1, default=_json_default))
    return 0


def cmd_batch(a) -> int:
    """Evaluate + compare every {ID}/{mode} probe under --g0 against stock (G-0 oracle self-test)."""
    g0, fx, out, arrays = Path(a.g0), Path(a.fixtures), Path(a.out), Path(a.arrays)
    out.mkdir(parents=True, exist_ok=True)
    arrays.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    rows = []
    for idd in sorted(p.name for p in g0.iterdir() if p.is_dir()):
        if only and idd not in only:
            continue
        for mode_dir in sorted(p for p in (g0 / idd).iterdir() if p.is_dir()):
            tag = f"{idd}-{mode_dir.name}"
            t0 = time.time()
            row = {"tag": tag}
            try:
                dump_txt = (mode_dir / "probe.dump").read_text()
                log_txt = (mode_dir / "md.log").read_text() if (mode_dir / "md.log").exists() else ""
                dd = "Initializing Domain Decomposition on" in log_txt
                cont = re.search(r"^\s*continuation\s*=\s*true\s*$", dump_txt, re.M) is not None
                has_vs = re.search(r"ptype=\s*VSite", dump_txt) is not None
                stale = dd and cont and has_vs
                ns = argparse.Namespace(dump=str(mode_dir / "probe.dump"), trr=str(mode_dir / "traj.trr"),
                                        top=str(fx / idd / "system.top"), out=str(arrays / tag), frame=0,
                                        spme=True, allow_net_charge=False, stale_nb_vsites=stale,
                                        stale_reason="md.log: single-rank DD; continuation=true; vsites present")
                row["stock_dd_stale_vsites"] = stale
                import contextlib, io
                with contextlib.redirect_stdout(io.StringIO()):
                    cmd_eval(ns)
                r = compare(arrays / tag, mode_dir / "traj.trr", mode_dir / "proof.json", tag, 0, "stock")
                rec = json.loads((arrays / tag / "oracle_receipt.json").read_text())
                r["oracle_info"] = {k: rec["info"].get(k) for k in (
                    "pairs_within_rc", "pairs_fp32_ambiguous", "cutoff_edge_pairs", "cutoff_edge_width_nm",
                    "cutoff_edge_excluded_charged", "nb_x_override", "charged_sites", "charged_excluded_pairs",
                    "charged_excluded_pairs_ge_rc", "charged_excluded_max_r", "rf_excluded_pairs_lt_rc",
                    "vsite_construct_maxdev", "constraint_rel_max", "n_constraints", "n_vsites", "delta_coord",
                    "ewald_split_dE", "ewald_split_dFmax", "spme", "ewald")}
                r["oracle_provenance"] = rec["provenance"]
                r["seconds"] = round(time.time() - t0, 1)
                (out / f"{tag}.json").write_text(json.dumps(r, indent=1, sort_keys=True, default=_json_default))
                row.update({"pass": r["pass"], "max_ratio": r["force"]["max_ratio"], "n_over": r["force"]["n_over_limit"],
                            "max_dF": r["force"]["max_abs_dF"], "rms_dF": r["force"]["rms_dF"],
                            "worst_E": max(((abs(v["diff"]) / v["tol"]) if v.get("tol") else 0.0, k)
                                           for k, v in r.get("energies", {}).items() if "diff" in v),
                            "worst_vir": max(((abs(v["diff"]) / v["tol"]), k) for k, v in r.get("virial", {}).items())
                            if r.get("virial") else None, "seconds": r["seconds"]})
            except OracleError as ex:
                row.update({"pass": False, "error": str(ex)})
            rows.append(row)
            print(json.dumps(row, default=_json_default), flush=True)
    summ = {"oracle": VERSION, "oracle_sha256": sha256_file(__file__), "n": len(rows),
            "n_pass": sum(1 for r_ in rows if r_.get("pass")), "rows": rows}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True, default=_json_default))
    return 0 if summ["n_pass"] == summ["n"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    e = sub.add_parser("eval")
    e.add_argument("--dump", required=True)
    e.add_argument("--trr", required=True)
    e.add_argument("--top")
    e.add_argument("--out", required=True)
    e.add_argument("--frame", type=int, default=0)
    e.add_argument("--spme", action="store_true")
    e.add_argument("--allow-net-charge", action="store_true")
    e.add_argument("--stale-nb-vsites", action="store_true",
                   help="stock self-test only: emulate the CPU-PME single-rank-DD step-0 non-bonded vsite "
                        "coordinates (TPR, unconstructed); requires continuation=yes probes and neutral vsites")
    c = sub.add_parser("compare")
    c.add_argument("--oracle", required=True)
    c.add_argument("--trr", required=True)
    c.add_argument("--energy-xvg")
    c.add_argument("--label", required=True)
    c.add_argument("--mode", choices=("stock", "engine"), default="stock")
    c.add_argument("--frame", type=int, default=0)
    c.add_argument("--out", required=True)
    b = sub.add_parser("batch")
    b.add_argument("--g0", required=True)
    b.add_argument("--fixtures", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--arrays", required=True)
    b.add_argument("--only")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "selftest":
            ok, rep = selftest()
            print(json.dumps({"pass": ok, "tests": rep}, indent=1, default=_json_default))
            return 0 if ok else 1
        if a.cmd == "eval":
            return cmd_eval(a)
        if a.cmd == "batch":
            return cmd_batch(a)
        if a.cmd == "compare":
            r = compare(Path(a.oracle), Path(a.trr), Path(a.energy_xvg) if a.energy_xvg else None, a.label, a.frame, a.mode)
            Path(a.out).write_text(json.dumps(r, indent=1, sort_keys=True, default=_json_default))
            print(json.dumps({"label": r["label"], "pass": r["pass"], "force": r["force"]}, indent=1))
            return 0 if r["pass"] else 1
    except OracleError as ex:
        print(f"ORACLE-ERROR: {ex}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
