"""Random numbers of GROMACS' v-rescale thermostat and C-rescale barostat: ThreeFry-2x64-20, uniform, normal and gamma distributions in single precision."""
import ctypes
import math

import numpy as np

f32 = np.float32
M64 = (1 << 64) - 1
THERMOSTAT, BAROSTAT = 0x5000, 0x6000
_logf = ctypes.CDLL("libm.so.6").logf
_logf.restype, _logf.argtypes = ctypes.c_float, [ctypes.c_float]


class ThreeFry:
    """Salmon et al. 2011. The top 64 bits of counter word 1 count blocks, the top bits of key word 1 hold the number of these bits minus one."""
    ROT = (16, 42, 12, 31, 16, 32, 24, 21)

    def __init__(self, seed, domain):
        self.k = [seed & M64, (domain & ((1 << 57) - 1)) | (63 << 57)]
        self.restart(0)

    @staticmethod
    def block(key, ctr):
        ks = [key[0], key[1], 0x1BD11BDAA9FC1A22 ^ key[0] ^ key[1]]
        a, b = (ctr[0] + ks[0]) & M64, (ctr[1] + ks[1]) & M64
        for r in range(20):
            a = (a + b) & M64
            s = ThreeFry.ROT[r % 8]
            b = (((b << s) | (b >> (64 - s))) & M64) ^ a
            if r % 4 == 3:
                q = (r + 1) // 4
                a = (a + ks[q % 3]) & M64
                b = (b + ks[(q + 1) % 3] + q) & M64
        return a, b

    def restart(self, step):
        self.c = [step & M64, 0]
        self.b, self.i = self.block(self.k, self.c), 0

    def __call__(self):
        if self.i == 2:
            self.c[1] = (self.c[1] + 1) & M64
            self.b, self.i = self.block(self.k, self.c), 0
        self.i += 1
        return self.b[self.i - 1]


def uniform(rng, a, b):
    r = f32(rng()) / f32(18446744073709551616.0)
    return (f32(0) if r == f32(1) else r) * (f32(b) - f32(a)) + f32(a)


class Normal:
    """Polar method; the second number is kept for the next call."""

    def __init__(self):
        self.saved = None

    def __call__(self, rng):
        if self.saved is not None:
            v, self.saved = self.saved, None
            return v
        while True:
            u, v = uniform(rng, -1, 1), uniform(rng, -1, 1)
            s = u * u + v * v
            if not (s > f32(1) or s == f32(0)):
                break
        t = f32(math.sqrt(-2.0 * float(_logf(float(s))) / float(s)))
        self.saved = v * t
        return u * t


def _gamma(rng, alpha):
    """Marsaglia and Tsang, shape > 1, scale 1."""
    a = f32(alpha)
    if not a > f32(1):
        raise ValueError("a temperature group needs more than three degrees of freedom")
    nd = Normal()
    d = a - f32(1) / f32(3)
    c = f32(1) / f32(3) * (f32(1) / np.sqrt(d))
    while True:
        while True:
            x = nd(rng)
            v = f32(1) + c * x
            if v > f32(0):
                break
        v = v * v * v
        u = uniform(rng, np.finfo(np.float32).tiny, 1)
        y = x * x
        if u < f32(1) - f32(0.0331) * y * y or f32(_logf(float(u))) < f32(0.5) * y + d * (f32(1) - v + f32(_logf(float(v)))):
            return d * v


def thermostat(nrdf, step, seed):
    """R1 and the sum of nrdf - 1 squared normal numbers."""
    rng, nd = ThreeFry(seed, THERMOSTAT), Normal()
    rng.restart(step)
    r1 = nd(rng)
    return float(r1), 2.0 * float(_gamma(rng, f32(0.5 * float(f32(nrdf) - f32(1)))))


def barostat(step, seed, n):
    rng, nd = ThreeFry(seed, BAROSTAT), Normal()
    rng.restart(step)
    return [float(nd(rng)) for _ in range(n)]
