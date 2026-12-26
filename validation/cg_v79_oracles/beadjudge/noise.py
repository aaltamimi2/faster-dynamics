"""Random numbers of GROMACS' v-rescale thermostat and C-rescale barostat: ThreeFry-2x64-20, uniform, normal and gamma distributions, in single precision as every
program on a GPU draws them, or in double precision (real = np.float64) as a GROMACS built that way does."""
import ctypes
import math

import numpy as np

f32 = np.float32
M64 = (1 << 64) - 1
THERMOSTAT, BAROSTAT = 0x5000, 0x6000
_logf = ctypes.CDLL("libm.so.6").logf
_logf.restype, _logf.argtypes = ctypes.c_float, [ctypes.c_float]


def _log(v):
    return f32(_logf(float(v))) if isinstance(v, f32) else math.log(v)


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


def uniform(rng, a, b, real=f32):
    r = real(rng()) / real(18446744073709551616.0)
    return (real(0) if r == real(1) else r) * (real(b) - real(a)) + real(a)


class Normal:
    """Polar method; the second number is kept for the next call."""

    def __init__(self, real=f32):
        self.saved, self.real = None, real

    def __call__(self, rng):
        real = self.real
        if self.saved is not None:
            v, self.saved = self.saved, None
            return v
        while True:
            u, v = uniform(rng, -1, 1, real), uniform(rng, -1, 1, real)
            s = u * u + v * v
            if not (s > real(1) or s == real(0)):
                break
        t = real(math.sqrt(-2.0 * float(_log(s)) / float(s)))
        self.saved = v * t
        return u * t


def _gamma(rng, alpha, real):
    """Marsaglia and Tsang, shape > 1, scale 1."""
    a = real(alpha)
    if not a > real(1):
        raise ValueError("a temperature group needs more than three degrees of freedom")
    nd = Normal(real)
    d = a - real(1) / real(3)
    c = real(1) / real(3) * (real(1) / np.sqrt(d))
    while True:
        while True:
            x = nd(rng)
            v = real(1) + c * x
            if v > real(0):
                break
        v = v * v * v
        u = uniform(rng, np.finfo(real).tiny, 1, real)
        y = x * x
        if u < real(1) - real(0.0331) * y * y or _log(u) < real(0.5) * y + d * (real(1) - v + _log(v)):
            return d * v


def thermostat(nrdf, step, seed, real=f32):
    """R1 and the sum of nrdf - 1 squared normal numbers."""
    rng, nd = ThreeFry(seed, THERMOSTAT), Normal(real)
    rng.restart(step)
    r1, n = nd(rng), real(nrdf) - real(1)
    if n < real(2) + real(0.0001):                                 # so few that GROMACS adds up single numbers, and it takes only whole numbers of them
        return float(r1), float(sum((real(g * g) for g in (nd(rng) for _ in range(round(float(n))))), real(0)))
    return float(r1), 2.0 * float(_gamma(rng, real(0.5 * float(real(nrdf) - real(1))), real))


def barostat(step, seed, n, real=f32):
    rng, nd = ThreeFry(seed, BAROSTAT), Normal(real)
    rng.restart(step)
    return [float(nd(rng)) for _ in range(n)]
