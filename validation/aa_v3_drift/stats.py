"""Averages with errors, slopes and the decision rule of the spec (docs/aa_verification_spec.md, 7.1)."""
import math
import numpy as np

KB, PRESFAC = 0.00831446261815324, 16.6053906717                          # kJ/mol/K; bar per kJ/mol/nm3


def ineff(y):
    """statistical inefficiency g: n / g independent values (autocorrelation summed until it first drops below zero)"""
    y = np.asarray(y, float) - np.mean(y); n = len(y); v = np.dot(y, y) / n
    if v == 0 or n < 8: return 1.0
    m = 1 << (2 * n - 1).bit_length(); f = np.fft.rfft(y, m); c = np.fft.irfft(f * np.conj(f), m)[:n] / np.arange(n, 0, -1) / v; neg = np.flatnonzero(c <= 0); k = int(neg[0]) if len(neg) else n
    return max(1.0, 1 + 2 * float(np.sum((1 - np.arange(1, k) / n) * c[1:k])))


def mean(y):
    """mean, standard error from 10 blocks, True if every block is at least 5 correlation lengths long"""
    y = np.asarray(y, float); n = len(y)
    if n < 20: return float(y.mean()), float(y.std(ddof=1) / math.sqrt(max(n, 1))) if n > 1 else math.inf, False
    b = y[: n // 10 * 10].reshape(10, -1).mean(1); g = ineff(y); se = max(float(b.std(ddof=1) / math.sqrt(10)), float(y.std(ddof=1) * math.sqrt(g / n)))
    return float(y.mean()), se, bool(n // 10 >= 5 * g)


def slope(t, y):
    t = np.asarray(t, float) - np.mean(t); y = np.asarray(y, float); return float(np.dot(t, y - y.mean()) / np.dot(t, t))


def slope_error(t, y, blocks=10):
    if len(t) < 3 * blocks: return math.inf
    b = [slope(t[k], y[k]) for k in np.array_split(np.arange(len(t)), blocks)]; return float(np.std(b, ddof=1) / math.sqrt(blocks))


def verdict(d, se, limit, enough=True):
    """PASS if |d| + 2 se <= limit, FAIL if |d| - 2 se > limit, else OPEN"""
    if not math.isfinite(d): return "FAIL"
    if abs(d) - 2 * se > limit: return "FAIL"
    return "PASS" if enough and abs(d) + 2 * se <= limit else "OPEN"
