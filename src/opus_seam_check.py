#!/usr/bin/env python3
"""Seam audit: the V71.2 makeKeys subcell bug and the V71.3 fix (bcbe3416). Host-only, numpy, deterministic.

Run from the repo root (about 5 s):
    python3 -I src/opus_seam_check.py

Models the FP32 device arithmetic of astra_device_list.cu under IEEE round-to-nearest. That is what the native
objects compile to: -O3, no fast-math. PTX uses rcp.rn.f32 / div.rn.f32 and keeps the floor and sub as separate
instructions (see src/opus_seam_ptx_probe.cu and .work/astra/s2a/v713b/device.ptx).
    inv = RN(1/L)                                              Box::Box
    t   = RN(x * inv)                                          makeKeys
    V71.2 subcell = min(floor(RN(RN(t - floor t) * 32n)), 32n - 1)
    V71.3 subcell = min(floor(RN(t * 32n)), 32n - 1)               canonical 0 <= x < L (else the V71.2 form)
    V71.2 g = floor(RN(RN(L * ratio) / r))
    V71.3 g = max(2 ratio, floor(RN(RN(L * ratio) / rEff))),       rEff = RN(r + max(1e-4, RN(L * 2^-19)))
Sections
  1  The B_water_32768 culprit (DIAG-02): t == 1.0f; V71.2 puts it in cell 0, V71.3 in the last cell.
  2  Binade structure: a seam float exists only for L with mantissa >= ~1.562.
  3  No canonical x gives t > 1.
  4  V71.3 subcell equals V71.2 except at t == 1 (where 0 becomes 32n - 1).
  5  Per system: search path, P(seam float) over the observed box range (exhaustive), the expected seam events
     per search step (3N P ulp/L), and the V71.3 cellDimension windows. Flagship A x/y gives 8.5e-5 per NS step,
     about 8.5 per 50 ns at nstlist 25. That matches NEON's 8.76. On findFour these events lose no pairs.
"""
import numpy as np

f32 = np.float32
ONE = f32(1.0)


def seam_floats(L, depth=8):
    """Canonical floats just below L whose t = RN(x * RN(1/L)) rounds to 1.0f."""
    L = f32(L)
    inv = ONE / L
    out, x = [], L
    for k in range(1, depth + 1):
        x = np.nextafter(x, f32(0))
        if x * inv >= ONE:
            out.append((k, x))
    return out


def subcell_old(t, n):
    return min(int(np.floor(f32(f32(t - f32(np.floor(t))) * f32(32 * n)))), 32 * n - 1)


def subcell_new(t, x, L, n):
    frac = t if (x >= f32(0) and x < L) else f32(t - f32(np.floor(t)))
    return min(int(np.floor(f32(frac * f32(32 * n)))), 32 * n - 1)


def g_old(L, r, ratio):
    L, r = f32(L), f32(r)
    if not (L > f32(2) * r and L < f32(512) * r):
        return 0
    return int(np.floor(f32(f32(L * f32(ratio)) / r)))


def g_new(L, r, ratio):
    L, r = f32(L), f32(r)
    if not (L > f32(2) * r and L < f32(512) * r):
        return 0
    r_eff = f32(r + max(f32(1e-4), f32(L * f32(2.0 ** -19))))
    return max(2 * ratio, int(np.floor(f32(f32(L * f32(ratio)) / r_eff))))


def has_seam(Ls):
    """Exact, vectorized: only x = nextafter(L, 0) can round to t == 1 (RN is monotone)."""
    Ls = np.asarray(Ls, dtype=f32)
    return np.nextafter(Ls, f32(0)) * (ONE / Ls) >= ONE


def floats_between(lo, hi):
    """Every float32 value in [lo, hi] (positive, ascending)."""
    return np.arange(bits(lo), bits(hi) + 1, dtype=np.uint64).astype(np.uint32).view(np.float32)


def bits(v):
    return int(np.array(f32(v)).view(np.uint32))


def unbits(b):
    return np.uint32(b).view(np.float32)


def first_at_least(fn, k, lo, hi):
    """Smallest float32 L in [lo, hi] with fn(L) >= k (fn non-decreasing), else None."""
    a, b = bits(lo), bits(hi)
    if fn(unbits(b)) < k:
        return None
    while a < b:
        m = (a + b) // 2
        if fn(unbits(m)) >= k:
            b = m
        else:
            a = m + 1
    return unbits(a)


def windows(r, ratio, lo, hi):
    """Box-length intervals in [lo, hi] where V71.3 g = V71.2 g - 1."""
    out = []
    for k in range(max(2 * ratio + 1, g_old(lo, r, ratio)), g_old(hi, r, ratio) + 1):
        start = first_at_least(lambda L: g_old(L, r, ratio), k, lo, hi)
        if start is None:
            continue
        stop = first_at_least(lambda L: g_new(L, r, ratio), k, start, hi)
        stop = f32(hi) if stop is None else stop
        if stop > start:
            out.append((k, float(start), float(stop)))
    return out


# ---------------------------------------------------------------------------------------------------------------
print("1. DIAG-02 culprit")
Ly, y = f32(15.834171295166016), f32(15.8341703414917)
t = y * (ONE / Ly)
n = g_old(Ly, 1.841, 2)
print(f"   Ly {float(Ly)!r} y {float(y)!r} y==nextafter(Ly,0) {y == np.nextafter(Ly, f32(0))} t {float(t)!r} t==1 {t == ONE}")
print(f"   ny V71.2 {n} V71.3 {g_new(Ly, 1.841, 2)};  V71.2 subcell {subcell_old(t, n)} -> cell {subcell_old(t, n) >> 5};"
      f"  V71.3 subcell {subcell_new(t, y, Ly, n)} -> cell {subcell_new(t, y, Ly, n) >> 5}")

print("2. Binade structure (exhaustive over every float32 L in each binade)")
rng = np.random.default_rng(20261218)
for e in range(1, 6):
    Ls = floats_between(f32(2.0 ** e), np.nextafter(f32(2.0 ** (e + 1)), f32(0)))
    has = has_seam(Ls)
    m_min = float(Ls[has].min()) / 2.0 ** e
    print(f"   L in [{2 ** e:2d},{2 ** (e + 1):2d}) nm: P(seam float) {has.mean():.4f}; smallest mantissa with one {m_min:.6f}"
          f" -> band [{m_min * 2 ** e:.5f}, {2 ** (e + 1)})")

print("3. Canonical x with t > 1")
bad = 0
for L in rng.uniform(2, 60, 20000).astype(f32):
    bad += np.nextafter(L, f32(0)) * (ONE / L) > ONE
print(f"   found {bad} in 20000 random L in [2, 60] nm")

print("4. V71.3 subcell versus V71.2")
mismatch = seam_hits = checked = 0
for L in rng.uniform(2, 60, 4000).astype(f32):
    n = max(4, g_new(L, 1.841, 2))
    inv = ONE / L
    xs = [f32(0), f32(-0.0)] + [x for _, x in seam_floats(L)] + list((rng.random(16) * L).astype(f32))
    for x in xs:
        if not (x >= f32(0) and x < L):
            continue
        t = f32(x * inv)
        old, new = subcell_old(t, n), subcell_new(t, x, L, n)
        checked += 1
        if t == ONE:
            seam_hits += 1
            mismatch += not (old == 0 and new == 32 * n - 1)
        else:
            mismatch += old != new
    for x in (f32(-0.3) * L, L, f32(1.5) * L, -L, np.nextafter(f32(2) * L, f32(0))):
        t = f32(x * inv)
        checked += 1
        mismatch += subcell_old(t, n) != subcell_new(t, x, L, n)
print(f"   {checked} inputs, {seam_hits} seam floats (all V71.2 cell 0 -> V71.3 last subcell), unexpected differences {mismatch}")

print("5. Systems: search path, P(seam float) over the box range, V71.3 cellDimension windows (g -> g-1)")
# Box ranges from local receipts: results/public_v70/paired_physics_{A,B}.json and results/astra_gpu/v2025.6/A/
# thermo_a48p4.json (replicate means, widened by +/-0.1 nm), and results/astra_s2/v71-04/fixtures/summary.json
# (step 0 together with mid avg +/- 4 rmsd). Outer radius and cells come from the GMX5X_NATIVE lines.
# Flagship B's outer is not in the local logs, so it is bracketed at 1.841 and 1.849.
SYSTEMS = [
    # name, natoms, cells, outer, axis, lo, hi
    ("A flagship", 5259, 1, 1.41100001, "x/y", 6.809, 7.038),
    ("A flagship", 5259, 1, 1.41100001, "z", 11.120, 11.406),
    ("B flagship o1.841", 67566, 2, 1.84100008, "xyz", 19.958, 20.159),
    ("B flagship o1.849", 67566, 2, 1.84899998, "xyz", 19.958, 20.159),
    ("C flagship", 90483, 2, 1.84899998, "xyz", 21.898, 22.098),
    ("A_2x2", 21036, 1, 1.41100001, "x/y", 13.743, 13.928),
    ("A_2x2", 21036, 1, 1.41100001, "z", 11.123, 11.416),
    ("A_3x2", 31554, 1, 1.41100001, "x", 20.650, 20.871),
    ("A_3x2", 31554, 1, 1.41100001, "z", 11.151, 11.380),
    ("A_3x3", 47331, 1, 1.41100001, "x/y", 20.635, 20.836),
    ("A_3x3", 47331, 1, 1.41100001, "z", 11.192, 11.398),
    ("B_water_9k", 9261, 2, 1.84100008, "xyz", 10.357, 10.420),
    ("B_water_32768", 32768, 2, 1.84100008, "xyz", 15.734, 15.934),
    ("B_water_125k", 125000, 2, 1.84100008, "xyz", 24.725, 24.749),
    ("B_surf_short_C4", 17576, 2, 1.84000003, "xyz", 12.832, 12.897),
    ("B_surf_long_C16", 35937, 2, 1.84100008, "xyz", 16.277, 16.337),
    ("B_surf_branched_3size", 32768, 2, 1.84800005, "xyz", 14.859, 15.797),
]
for name, natoms, cells, outer, axis, lo, hi in SYSTEMS:
    path = "uniformStrips" if (cells == 2 and natoms >= 32768) else "findFour<2,2,0>"
    p_seam = float(has_seam(floats_between(f32(lo), f32(hi))).mean())
    dims = {"xyz": 3, "x/y": 2}.get(axis, 1)
    mid = f32(0.5 * (lo + hi))
    hits_ns = dims * natoms * p_seam * float(np.spacing(mid)) / float(mid)  # uniform density at the box edge
    near = windows(outer, cells, f32(lo - 1.0), f32(hi + 1.0))
    inside = [w for w in near if w[2] > lo and w[1] < hi]
    if inside:
        note = "CROSSES " + ", ".join(f"[{a:.4f},{b:.4f}) g {k}->{k - 1}" for k, a, b in inside)
    elif near:
        k, a, b = min(near, key=lambda w: min(abs(w[1] - lo), abs(w[1] - hi), abs(w[2] - lo), abs(w[2] - hi)))
        note = f"no window; nearest [{a:.4f},{b:.4f}) at {min(abs(a - hi), abs(b - lo)):.3f} nm"
    else:
        note = "no window within 1 nm"
    exposed = "EXPOSED" if (p_seam > 0 and path == "uniformStrips") else ("robust path" if p_seam > 0 else "immune")
    print(f"   {name:22s} {axis:3s} n={natoms:6d} cells={cells} {path:15s} L [{lo:7.3f},{hi:7.3f}]"
          f" g {g_old(f32(lo), outer, cells)}..{g_old(f32(hi), outer, cells)}"
          f" P(seam) {p_seam:.3f} hits/NS {hits_ns:.1e} {exposed:11s} | {note}")
