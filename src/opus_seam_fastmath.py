#!/usr/bin/env python3
"""What the no-fast-math build guard protects: seam exposure if Box's 1.0f/L were approximate.

Run from the repo root (about 5 s):
    python3 -I src/opus_seam_fastmath.py

The production objects compute inv = RN(1/L): PTX rcp.rn.f32, enforced by src/astra_s2_build.sh, which rejects
use_fast_math. With -use_fast_math the reciprocal becomes rcp.approx.ftz.f32 (error <= 1 ulp). This models inv as
RN(1/L), RN + 1 ulp and RN - 1 ulp, and reports the fraction of box lengths near each size for which some
canonical x < L maps to t = RN(x * inv) == 1.0f. Those are the box lengths on which V71.2 keys a seam atom into
cell 0. Under RN, the B and C sizes are immune. Under RN + 1 ulp, most of their box lengths would be exposed.
"""
import numpy as np

f32 = np.float32
rng = np.random.default_rng(7)


def n_seam(L, inv, depth=4):
    c, x = 0, L
    for _ in range(depth):
        x = np.nextafter(x, f32(0))
        c += x * inv >= f32(1.0)
    return c


print("size (L +/- 0.5%)        P(seam) inv=RN | inv=RN+1ulp | inv=RN-1ulp")
for name, L0 in (("A x/y 6.92", 6.92), ("A z 11.26", 11.26), ("fixture 15.834", 15.834), ("B 20.058", 20.058),
                 ("C 21.998", 21.998), ("B_water_125k 24.74", 24.74), ("~26", 26.0)):
    Ls = (L0 * (1 + 0.01 * (rng.random(3000) - 0.5))).astype(f32)
    p = []
    for mode in (0, 1, -1):
        hits = 0
        for L in Ls:
            inv = f32(1.0) / L
            if mode == 1:
                inv = np.nextafter(inv, f32(1))
            elif mode == -1:
                inv = np.nextafter(inv, f32(0))
            hits += n_seam(L, inv) > 0
        p.append(hits / len(Ls))
    print(f"{name:24s} {p[0]:14.3f} | {p[1]:11.3f} | {p[2]:11.3f}")
