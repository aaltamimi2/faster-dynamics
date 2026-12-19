#!/usr/bin/env python3
"""[OPUS] S3-4-OPUS-02 task 1: bit-level RCA of the slot22b step-7 U32 restart seam (offline, read-only).

C04-D compile state (g++ -E -dM on astra_pairlist.cuh, default GMX5X_LIST_V70): GMX5X_NATIVE_U32,
GMX5X_FRACTIONAL_UPDATE and GMX5X_PACK_AT_POST are defined; GMX5X_PACK_U32_FP64 and GMX5X_PACK_U32_MAGIC32 are
not. Every U32 write is therefore the FP32 compensated 16/16 split (FracPackScale::packCoord rintf branch ==
packU32GhostKernel); every U32 -> x read is float(U) * (float(L) * 2^-32).

  A  exact FP32 emulation (TwoSum-corrected FMA) of that packer, of the unpacker and of ASTRA's FP64 oracle
     (astra_c04_seam.pack): NS-frame oracle disagreement and the water U32 -> FP32 -> U32 round trip.
  B  System C selected-type FP32 Cartesian shadow vs native U32 integration over steps 0..6 with the receipt
     box chain (C-rescale after the updates of steps 0 and 5, nstpcouple 5): float mu on the shadow, double mu
     on the box, U32 unchanged by C-rescale.
  C  FP64 Martini-3 LJ + harmonic-bond response of System C to the emulated seam: dF, dVir, dP (step 7 and 8).
Usage: opus_slot22b_seam_rca.py BENCH_DIR SEAM_DIR OUT_JSON [--seeds 6]
"""
import argparse
import hashlib
import json
import struct
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

F32, F64 = np.float32, np.float64
TWO32 = 2 ** 32
DT = F32(0.02)
PRESFAC = 16.6054  # kJ/mol/nm^3 -> bar
RC = 1.1


def h2d(h):
    return struct.unpack(">d", bytes.fromhex(h))[0]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- exact FP32 arithmetic
def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def round_sum_f32(s, e):
    """Correctly rounded float32 of the exact value s + e, s = fl64(s + e)."""
    s, e = np.asarray(s, F64), np.asarray(e, F64)
    f = s.astype(F32)
    d = s - f.astype(F64)
    g = np.nextafter(f, np.where(d > 0, F32(np.inf), F32(-np.inf))).astype(F32)
    mid = (f.astype(F64) + g.astype(F64)) * 0.5
    tie = (d != 0) & (s == mid) & (e != 0)
    toward = np.sign(e) == np.sign(g.astype(F64) - f.astype(F64))
    return np.where(tie & toward, g, f).astype(F32)


def mul_rn(a, b):  # __fmul_rn: the FP64 product of two FP32 values is exact
    return (np.asarray(a, F32).astype(F64) * np.asarray(b, F32).astype(F64)).astype(F32)


def fma_rn(a, b, c):  # __fmaf_rn
    p = np.asarray(a, F32).astype(F64) * np.asarray(b, F32).astype(F64)
    return round_sum_f32(*two_sum(p, np.asarray(c, F32).astype(F64)))


def add_rn(a, b):  # __fadd_rn
    return round_sum_f32(*two_sum(np.asarray(a, F32).astype(F64), np.asarray(b, F32).astype(F64)))


def f32_of_fraction(q):
    if q == 0:
        return F32(0.0)
    sgn, q = (-1, -q) if q < 0 else (1, q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    t = q * Fraction(2) ** (23 - e)
    n, r = divmod(t.numerator, t.denominator)
    if 2 * r > t.denominator or (2 * r == t.denominator and n % 2):
        n += 1
    return F32(sgn * float(Fraction(n) * Fraction(2) ** (e - 23)))


def recip_split(bf):
    """r = __frcp_rn(bf), lo = __fmul_rn(__fmaf_rn(-r, bf, 1), r) (exact rational evaluation)."""
    bf = F32(bf)
    r = f32_of_fraction(1 / Fraction(float(bf)))
    lo = mul_rn(f32_of_fraction(1 - Fraction(float(r)) * Fraction(float(bf))), r)
    return r, lo


def pack_scalars(bf):
    r, lo = recip_split(bf)
    h = mul_rn(r, F32(TWO32))
    return h, mul_rn(lo, F32(TWO32)), mul_rn(h, F32(2.0 ** -16))


def pack_kernel(x, sc):
    """FracPackScale::packCoord / packU32GhostKernel, rintf 16/16 branch (C04-D default)."""
    h, l, s16 = sc
    x = np.asarray(x, F32)
    tf = np.rint(mul_rn(x, s16)).astype(F32)
    rem = fma_rn(x, l, fma_rn(x, h, mul_rn(tf, F32(-65536.0))))
    out = (tf.astype(np.int64) << 16) + np.rint(rem).astype(np.int64)
    return (out & 0xFFFFFFFF).astype(np.uint32)


def pack_oracle(x, box64):
    """astra_c04_seam.pack: rint(double(x) * 2^32 / double(float(box)))."""
    inv = float(TWO32) / np.asarray(box64, "<f4").astype("<f8")
    return np.rint(np.asarray(x, "<f4").astype("<f8") * inv).astype("<i8").astype("<u4")


def unpack_kernel(u, bf, wrap):
    """unpackU32ToXKernel: float(U) * (float(L) * 2^-32); NS branch wraps strictly into [0, L)."""
    bf = F32(bf)
    w = mul_rn(np.asarray(u, np.uint32).astype(F64).astype(F32), mul_rn(bf, F32(2.0 ** -32)))
    if wrap:
        w = np.where((w >= bf) | ~(w >= 0), F32(0.0), w).astype(F32)
    return w


def put_in_box(x, bf):
    """astra_md_gpu.cu putInBox: while (u < 0) u += l; while (u >= l) u -= l (FP32)."""
    x, bf = np.asarray(x, F32).copy(), F32(bf)
    for _ in range(4):
        x = np.where(x < 0, add_rn(x, bf), x).astype(F32)
    for _ in range(4):
        x = np.where(x >= bf, add_rn(x, -bf), x).astype(F32)
    return x


def dts(bf):
    """Native U32 step scale: fmaf(dt, lo*2^32, (dt*r)*2^32) from the pre-scale box."""
    r, lo = recip_split(bf)
    return fma_rn(DT, mul_rn(lo, F32(TWO32)), mul_rn(mul_rn(DT, r), F32(TWO32)))


def sdiff(a, b):
    d = (np.asarray(a, np.uint32).astype(np.int64) - np.asarray(b, np.uint32).astype(np.int64)) % TWO32
    return np.where(d >= 2 ** 31, d - TWO32, d)


def stats(d):
    d = np.asarray(d, F64).ravel()
    return dict(n=int(d.size), nonzero=int(np.count_nonzero(d)), peak=float(np.abs(d).max()),
                rms=float(np.sqrt(np.mean(d * d))))


# ----------------------------------------------------------------------------- System C model
def strip(line):
    return line.split(";")[0].strip()


def read_sections(path):
    sec, out = None, {}
    for raw in Path(path).read_text().splitlines():
        line = strip(raw)
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            sec = line.strip("[] ").lower()
            out.setdefault(sec, []).append([])
            continue
        if sec:
            out[sec][-1].append(line.split())
    return out


def load_system_c(bench):
    ff = read_sections(bench / "ff/martini_v3.0.0.itp")
    lj = {}
    for t in ff["nonbond_params"][0]:
        lj[(t[0], t[1])] = lj[(t[1], t[0])] = (float(t[3]), float(t[4]))
    surf = read_sections(bench / "surf/SURF762.itp")
    nrexcl = int(surf["moleculetype"][0][0][1])
    atoms = surf["atoms"][0]
    s_types = [a[1] for a in atoms]
    s_mass = [float(a[7]) for a in atoms]
    bonds = [(int(b[0]) - 1, int(b[1]) - 1, float(b[3]), float(b[4])) for b in surf["bonds"][0] if b[2] == "1"]
    counts = {}
    for t in read_sections(bench / "system.top")["molecules"][0]:
        counts[t[0]] = int(t[1])
    ns, ncl, nw = counts["762"], counts["CL"], counts["W"]
    per = len(s_types)
    types = s_types * ns + ["TQ5"] * ncl + ["W"] * nw
    mass = np.array(s_mass * ns + [35.453] * ncl + [72.0] * nw, F64)
    sel = np.zeros(len(types), bool)
    sel[: ns * per + ncl] = True  # header mask 63 = every non-water type slot
    bond_list = [(m * per + i, m * per + j, b0, kb) for m in range(ns) for i, j, b0, kb in bonds]
    # nrexcl-graph exclusions inside each surfactant
    adj = [[] for _ in range(per)]
    for i, j, _, _ in bonds:
        adj[i].append(j)
        adj[j].append(i)
    loc = set()
    for i in range(per):
        dist, front = {i: 0}, [i]
        for _ in range(nrexcl):
            front = [b for a in front for b in adj[a] if b not in dist and not dist.update({b: 1})]
        loc.update((min(i, j), max(i, j)) for j in dist if j != i)
    excl = {(m * per + i, m * per + j) for m in range(ns) for i, j in loc}
    lines = (bench / "prod.gro").read_text().splitlines()
    n = int(lines[1])
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])] for l in lines[2:2 + n]], F64)
    vel = np.array([[float(l[44:52]), float(l[52:60]), float(l[60:68])] for l in lines[2:2 + n]], F64)
    box = float(lines[2 + n].split()[0])
    assert n == len(types), (n, len(types))
    tnames = sorted(set(types))
    tid = np.array([tnames.index(t) for t in types])
    sig = np.array([[lj[(a, b)][0] for b in tnames] for a in tnames])
    eps = np.array([[lj[(a, b)][1] for b in tnames] for a in tnames])
    return dict(n=n, xyz=xyz, vel=vel, box=box, tid=tid, sig=sig, eps=eps, mass=mass, sel=sel,
                bonds=np.array(bond_list), excl=excl, nrexcl=nrexcl)


class Pairs:
    def __init__(self, sysc, x, box):
        tree = cKDTree(np.mod(x, box), boxsize=box)
        p = tree.query_pairs(RC + 0.05, output_type="ndarray")
        key = p[:, 0].astype(np.int64) * sysc["n"] + p[:, 1]
        ex = np.array(sorted(a * sysc["n"] + b for a, b in sysc["excl"]), np.int64)
        p = p[~np.isin(key, ex)]
        self.i, self.j, self.box = p[:, 0], p[:, 1], box
        ti, tj = sysc["tid"][self.i], sysc["tid"][self.j]
        self.s6 = sysc["sig"][ti, tj] ** 6
        self.e4 = 4.0 * sysc["eps"][ti, tj]
        b = sysc["bonds"]
        self.bi, self.bj, self.b0, self.kb = b[:, 0].astype(int), b[:, 1].astype(int), b[:, 2], b[:, 3]

    def forces(self, x):
        """FP64 LJ (cut 1.1 nm, force unshifted as with Potential-shift) + harmonic bonds; virial -1/2 sum r F."""
        n = len(x)
        d = x[self.i] - x[self.j]
        d -= self.box * np.rint(d / self.box)
        r2 = np.einsum("ij,ij->i", d, d)
        inside = r2 < RC * RC
        ir2 = np.where(inside, 1.0 / r2, 0.0)
        ir6 = self.s6 * ir2 ** 3
        fs = self.e4 * ir6 * (12.0 * ir6 - 6.0) * ir2  # F_i = fs * d
        fij = fs[:, None] * d
        f = np.zeros((n, 3))
        for a in range(3):
            f[:, a] += np.bincount(self.i, fij[:, a], n) - np.bincount(self.j, fij[:, a], n)
        vir = -0.5 * np.einsum("pa,pb->ab", d, fij)
        db = x[self.bi] - x[self.bj]
        db -= self.box * np.rint(db / self.box)
        rb = np.sqrt(np.einsum("ij,ij->i", db, db))
        fb = (-self.kb * (rb - self.b0) / rb)[:, None] * db
        for a in range(3):
            f[:, a] += np.bincount(self.bi, fb[:, a], n) - np.bincount(self.bj, fb[:, a], n)
        vir += -0.5 * np.einsum("pa,pb->ab", db, fb)
        return f, vir, int(inside.sum())


# ----------------------------------------------------------------------------- parts
def part_a(name, box64, x_like, seed):
    """NS-frame oracle disagreement and the water round trip for one box."""
    bf = F32(box64)
    sc = pack_scalars(bf)
    x = put_in_box(np.asarray(x_like, F32), bf)
    u0 = pack_kernel(x, sc)
    # NS-frame oracle disagreement on generic NS-form coordinates x = unpack(U), U uniform (four frames).
    # (Lattice-valued .gro coordinates, 0.001 nm, under-sample near-ties by ~2x and are not used here.)
    counts, peak = [], 0
    for k in range(4):
        u = np.random.default_rng(1000 * seed + k).integers(0, TWO32, x.size, dtype=np.uint64).astype(np.uint32)
        x_ns = unpack_kernel(u, bf, wrap=True)  # what every NS step materializes before re-packing
        mis = sdiff(pack_oracle(x_ns, box64), pack_kernel(x_ns, sc))
        counts.append(int(np.count_nonzero(mis)))
        peak = max(peak, int(np.abs(mis).max()))
    rng = np.random.default_rng(seed)
    u_mid = ((u0.astype(np.int64) + rng.integers(-2 ** 23, 2 ** 23, u0.shape)) % TWO32).astype(np.uint32)
    w = unpack_kernel(u_mid, bf, wrap=False)  # continuous branch, k = 0
    rt = sdiff(pack_kernel(put_in_box(w, bf), sc), u_mid)
    # analytic bound: half-ulp of float(U) for U >= 2^31 (128) + half-ulp of x at the top binade, in ticks
    top = 2.0 ** np.floor(np.log2(float(bf)))
    bound = 128.0 + 0.5 * float(np.spacing(F32(top))) * TWO32 / float(bf)
    h, l, s16 = sc
    return dict(system=name, box_fp64=box64, box_fp32=float(bf),
                scalars=dict(sHi=float(h).hex(), sLo=float(l).hex(), sHi16=float(s16).hex()),
                ns_oracle_vs_kernel=dict(n=int(x.size), nonzero_per_frame=counts, peak=peak,
                                         rate=float(np.mean(counts) / x.size)),
                water_round_trip=stats(rt), round_trip_bound_ticks=bound), rt


def part_b(sysc, f64, seed, jitter):
    """Selected-type shadow vs native U32, steps 0..6, constant force; returns drift ticks (n_sel, 3)."""
    sel = sysc["sel"]
    L0, L1, L6 = 21.998029708862305, 22.001548299399783, 22.00168296693552
    rng = np.random.default_rng(seed)
    x0 = sysc["xyz"][sel] + (rng.uniform(-jitter, jitter, (sel.sum(), 3)) if jitter else 0.0)
    s = put_in_box(np.asarray(x0, F32), F32(L0))
    u = pack_kernel(s, pack_scalars(F32(L0))).astype(np.int64)
    v = np.asarray(sysc["vel"][sel], F32)
    f = np.asarray(f64[sel], F32)
    imdt = mul_rn(np.asarray(1.0 / sysc["mass"][sel], F32)[:, None], DT)
    box, mus = L0, []
    for n in range(7):
        v = fma_rn(f, imdt, v)
        u = (u + np.rint(mul_rn(v, dts(F32(box)))).astype(np.int64)) % TWO32
        s = fma_rn(v, DT, s)
        if n in (0, 5):
            new = L1 if n == 0 else L6
            mu_d = new / box
            mu_f = F32(mu_d)
            s = mul_rn(s, mu_f)
            mus.append(dict(after_step=n, mu_double=mu_d, mu_float=float(mu_f),
                            rel=float(mu_f) / mu_d - 1.0))
            box = new
    u7 = u.astype(np.uint32)
    drift = sdiff(pack_kernel(put_in_box(s, F32(L6)), pack_scalars(F32(L6))), u7)
    oracle = sdiff(pack_oracle(s, L6), u7)
    eps_sys = mus[0]["mu_float"] * mus[1]["mu_float"] * float(F32(L0)) / float(F32(L6)) - 1.0
    return drift, oracle, mus, eps_sys, np.asarray(x0, F64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", type=Path)
    ap.add_argument("seam", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", type=int, default=6)
    a = ap.parse_args()
    seams = {k: json.loads((a.seam / f"{k}.json").read_text()) for k in ("C-seam7", "C-seam50", "F2-seam7", "F2-seam50")}
    terms8 = json.loads((a.seam / "C-terms8.json").read_text())["terms"]
    out = dict(inputs={p.name: sha(p) for p in [a.bench / "prod.gro", a.bench / "system.top",
                                                 a.bench / "surf/SURF762.itp", a.bench / "ff/martini_v3.0.0.itp"]}
               | {f"{k}.json": sha(a.seam / f"{k}.json") for k in seams} | {"C-terms8.json": sha(a.seam / "C-terms8.json")})
    sysc = load_system_c(a.bench)
    # ---- Part A
    boxes = {"C@7": h2d(seams["C-seam7"]["frames"]["prefix"]["7"]["box_bits"][0]),
             "C@50": h2d(seams["C-seam50"]["frames"]["prefix"]["50"]["box_bits"][0]),
             "F2@7": h2d(seams["F2-seam7"]["frames"]["prefix"]["7"]["box_bits"][0]),
             "F2@50": h2d(seams["F2-seam50"]["frames"]["prefix"]["50"]["box_bits"][0])}
    pa = {}
    f2_n = seams["F2-seam7"]["prefix_vs_resume"]["pos_u32"]["all"]["n"] // 3
    for k, b in boxes.items():
        if k.startswith("C"):
            xl = sysc["xyz"] * (b / sysc["box"])
        else:
            xl = np.random.default_rng(7).uniform(0.0, b, (f2_n, 3))
        res, rt = part_a(k, b, xl, seed=11)
        if k == "C@7":
            res["water_round_trip"] = stats(rt[~sysc["sel"]])
        pa[k] = res
    out["part_a"] = pa
    out["part_a_observed"] = {
        "C ns frames (resumed 7 / 50)": [seams["C-seam7"]["frames"]["resumed"]["7"]["repack"]["all"],
                                          seams["C-seam50"]["frames"]["prefix"]["50"]["repack"]["all"]],
        "F2 ns frames (resumed 7 / 50)": [seams["F2-seam7"]["frames"]["resumed"]["7"]["repack"]["all"],
                                           seams["F2-seam50"]["frames"]["prefix"]["50"]["repack"]["all"]],
        "C packed_only step 7": seams["C-seam7"]["prefix_vs_resume"]["pos_u32"]["packed_only"],
        "F2 packed_only step 7": seams["F2-seam7"]["prefix_vs_resume"]["pos_u32"]["packed_only"]}
    # ---- forces at the TPR frame
    x = np.mod(sysc["xyz"], sysc["box"])
    pairs = Pairs(sysc, x, sysc["box"])
    f0, vir0, npair = pairs.forces(x)
    out["model"] = dict(atoms=sysc["n"], selected=int(sysc["sel"].sum()), lj_pairs_within_rc=npair,
                        bonds=len(pairs.bi), nrexcl=sysc["nrexcl"], vir0=vir0.tolist(),
                        omitted="Coulomb (eps_r 15, 1156 charges), angles, k-space; all far softer than LJ contacts")
    # ---- single repulsive contact scales (W-W, sigma 0.47 nm, eps 4.65 kJ/mol) for the observed peaks
    def lj_d(r, sg, ep):
        s6 = (sg / r) ** 6
        u1 = -24.0 * ep / r * (2.0 * s6 * s6 - s6)                  # U'
        u2 = 24.0 * ep / r ** 2 * (26.0 * s6 * s6 - 7.0 * s6)       # U''
        return u1, u2
    sg, ep = 0.47, 4.65
    peaks = {"C selected 1258 ticks": 1258 * float(F32(boxes["C@7"])) / TWO32,
             "C packed 314 ticks": 314 * float(F32(boxes["C@7"])) / TWO32}
    contact = []
    for r in (0.47, 0.45, 0.43, 0.41, 0.39, 0.37):
        u1, u2 = lj_d(r, sg, ep)
        # radial shift d of one partner: dF = U'' d ; pair virial Xi_rr = -1/2 r F_r = 1/2 r U'  ->  dXi = 1/2 (U' + r U'') d
        contact.append(dict(r=r, U1=u1, U2=u2, **{f"dF[{k}]": u2 * d for k, d in peaks.items()},
                            **{f"dXi_rr[{k}]": 0.5 * (u1 + r * u2) * d for k, d in peaks.items()}))
    dmin = x[pairs.i] - x[pairs.j]
    dmin -= sysc["box"] * np.rint(dmin / sysc["box"])
    rr = np.sqrt(np.einsum("ij,ij->i", dmin, dmin))
    sgp = pairs.s6 ** (1.0 / 6.0)
    epp = pairs.e4 / 4.0
    _, k2 = lj_d(rr, sgp, epp)
    kmax = int(np.argmax(np.where(rr < RC, k2, -np.inf)))
    out["contact_scales"] = dict(ww=contact, frame_min_pair_nm=float(rr.min()), frame_max_U2=float(k2[kmax]),
                                 frame_max_U2_r=float(rr[kmax]), pairs_U2_gt_1e5=int(np.sum((rr < RC) & (k2 > 1e5))),
                                 pairs_U2_gt_3e4=int(np.sum((rr < RC) & (k2 > 3e4))))
    print("contact", json.dumps(out["contact_scales"], indent=1), flush=True)
    # ---- Parts B + C
    seeds = []
    vol = float(sysc["box"]) ** 3
    for s in range(a.seeds):
        drift, oracle, mus, eps_sys, _ = part_b(sysc, f0, seed=100 + s, jitter=0.0 if s == 0 else 2e-3)
        rt = part_a("C@7", boxes["C@7"], sysc["xyz"] * (boxes["C@7"] / sysc["box"]), seed=200 + s)[1]
        ticks = np.where(sysc["sel"][:, None], 0, rt).astype(F64)
        ticks[sysc["sel"]] = drift
        dx7 = ticks * (float(F32(boxes["C@7"])) / TWO32)
        f7, vir7, _ = pairs.forces(x + dx7)
        df7 = f7 - f0
        dx8 = dx7 + df7 / sysc["mass"][:, None] * float(DT) ** 2
        f8, vir8, _ = pairs.forces(x + dx8)
        dvir7, dvir8 = vir7 - vir0, vir8 - vir0
        seeds.append(dict(
            seed=s, selected_drift=stats(drift), selected_oracle=stats(oracle), mu=mus, eps_sys=eps_sys,
            all_ticks=stats(ticks), packed_ticks=stats(ticks[~sysc["sel"]]),
            df7=dict(all=stats(df7), packed_only=stats(df7[~sysc["sel"]]), shadow_integrated=stats(df7[sysc["sel"]])),
            dv8_peak=float(np.abs(df7 / sysc["mass"][:, None] * float(DT)).max()),
            dvir7=dvir7.tolist(), dvir8=dvir8.tolist(),
            dpres8_bar=(-2.0 / vol * PRESFAC * dvir8).tolist()))
        print("seed", s, "drift", seeds[-1]["selected_drift"], "dF7", seeds[-1]["df7"]["all"],
              "dVir8 off", [round(dvir8[0, 1], 4), round(dvir8[0, 2], 4), round(dvir8[1, 2], 4)],
              "diag", [round(dvir8[k, k], 4) for k in range(3)], flush=True)
    out["part_b_c"] = seeds
    comp = [("XX", 0, 0), ("YY", 1, 1), ("ZZ", 2, 2), ("XY", 0, 1), ("XZ", 0, 2), ("YZ", 1, 2)]
    summary = {}
    for nm, i, j in comp:
        vals = np.array([sd["dvir8"][i][j] for sd in seeds])
        summary[nm] = dict(model_sd=float(np.sqrt(np.mean(vals ** 2))), model_values=vals.tolist(),
                           observed_step8=terms8[f"Vir-{nm}"]["delta"], tolerance=terms8[f"Vir-{nm}"]["tolerance"])
    out["dvir8_summary"] = summary
    obs = seams["C-seam7"]["prefix_vs_resume"]
    out["observed_step7"] = dict(pos_u32=obs["pos_u32"], force=obs["force"],
                                 repack_prefix=seams["C-seam7"]["frames"]["prefix"]["7"]["repack"],
                                 restart_step8_velocity=seams["C-seam7"]["restart"]["8"]["velocity"],
                                 repeat_step8_force=seams["C-seam7"]["repeat"]["8"]["force"])
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(part_a={k: dict(ns=v["ns_oracle_vs_kernel"], rt=v["water_round_trip"],
                                          bound=v["round_trip_bound_ticks"]) for k, v in pa.items()},
                          dvir8=summary), indent=1))


if __name__ == "__main__":
    main()
