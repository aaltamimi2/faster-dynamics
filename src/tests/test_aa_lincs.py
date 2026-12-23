"""aa_lincs.cuh (VERA, K6): host LINCS vs LYRA's FP64 oracle (lincs_gmx, constraint_virial) on DDAO-like solutes.

The device works star by star (one heavy atom and its hydrogens per thread). Its solver is a host function too, and
every run() below checks that it gives the reference step bit for bit.
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import aa_fp64_oracle as oracle  # noqa: E402

L = 6.0
DT = 0.002
MC, MN, MO, MH = 12.011, 14.007, 15.999, 1.008
DCH, DNH, DOH = 0.109, 0.101, 0.096


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    out = tmp_path_factory.mktemp("bin") / "aa_lincs_host"
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(out),
                        str(SRC / "tests" / "aa_lincs_host_test.cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def molecule(rng, n_heavy=12):
    """Zig-zag heavy chain with CH3/CH2/NH/OH hydrogens on tetrahedral-like directions; constraints exact (FP64)."""
    heavy = [(MC, 3, DCH)] + [(MC, 2, DCH)] * (n_heavy - 4) + [(MN, 1, DNH), (MO, 1, DOH), (MC, 3, DCH)]
    x, m, cons = [], [], []
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)
    for k, (mh, nh, d) in enumerate(heavy):
        c = np.array([1.0 + 0.126 * k, 3.0 + 0.044 * (k % 2), 3.0]) + rng.normal(0, 0.002, 3)
        hi = len(x)
        x.append(c), m.append(mh)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        for h in range(nh):
            x.append(c + d * (tet[h] @ q.T)), m.append(MH)
            cons.append((hi, len(x) - 1, d))
    return np.array(x), np.array(m), cons


def state(rng, x, m):
    v = rng.normal(size=x.shape) * np.sqrt(2.494 / m)[:, None]
    f = rng.normal(0, 600.0, size=x.shape)
    return v, f


def run(exe, x, v, f, m, cons, *, lam=1.0, tc=0):
    x32, v32, f32 = (np.asarray(a, np.float32) for a in (x, v, f))
    im32 = np.array([np.float32(1.0 / np.float64(np.float32(mm))) for mm in m], np.float32)
    m32 = np.asarray(m, np.float32)
    lines = [f"{len(x)} {len(cons)} {np.float32(DT)!r} {np.float32(lam)!r} {tc} {L} {L} {L}".replace("np.float32(", "")
             .replace(")", "")]
    for a in range(len(x)):
        vals = [*x32[a], *v32[a], *f32[a], im32[a], m32[a]]
        lines.append(" ".join(repr(float(val)) for val in vals))
    for i, j, d in cons:
        lines.append(f"{i} {j} {float(np.float32(d))!r}")
    p = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
    out = {"rc": p.returncode, "err": p.stderr, "topo": {}, "x": {}, "v": {}, "lam": {}}
    for ln in p.stdout.splitlines():
        t = ln.split()
        if t[0] == "TOPO":
            out["topo"][int(t[1])] = [(int(s.split(":")[0]), float(s.split(":")[1])) for s in t[3:]]
        elif t[0] in ("X", "V"):
            out[t[0].lower()][int(t[1])] = np.array([float(s) for s in t[2:5]])
        elif t[0] == "LAMBDA":
            out["lam"][int(t[1])] = float(t[2])
        elif t[0] == "VIRABI":
            out["vir"] = np.array([float(s) for s in t[1:7]])
        elif t[0] == "DEV":
            out["dev"] = [float(s) for s in t[1:5]]
        elif t[0] == "WARN":
            out["warn"] = int(t[1])
        elif t[0] == "STAR":
            out["star"] = {"n": int(t[1]), "differ": int(t[2]), "warn": int(t[3]), "vir": np.array([float(s) for s in t[4:]])}
        elif t[0] == "STARREFUSED":
            out["star_refused"] = ln
    n = len(x)
    if p.returncode == 0:
        out["x"] = np.array([out["x"][a] for a in range(n)])
        out["v"] = np.array([out["v"][a] for a in range(n)])
        out["lam"] = np.array([out["lam"][c] for c in range(len(cons))])
        if "star" in out:
            assert out["star"]["differ"] == 0 and out["star"]["warn"] == out["warn"], out["star"]
            if np.isfinite(out["vir"]).all():
                assert np.max(np.abs(out["star"]["vir"] - out["vir"])) <= 1e-13 * np.max(np.abs(out["vir"])) + 1e-300
    out["in"] = (x32.astype(np.float64), v32.astype(np.float64), f32.astype(np.float64),
                 im32.astype(np.float64), m32.astype(np.float64))
    return out


def reference(res, cons):
    x0, v, f, im, m = res["in"]
    vh = v + f * (im * DT)[:, None]
    xu = x0 + vh * DT
    ci = np.array([c[0] for c in cons]), np.array([c[1] for c in cons])
    d = np.array([float(np.float32(c[2])) for c in cons])
    H = np.diag([L, L, L])
    xn, dx, mlam, r, rms, mx = oracle.lincs_gmx(x0, xu, 1.0 / im, ci[0], ci[1], d, H, 4, 1)
    S = {"molid": np.zeros(len(x0), np.int64), "mass": 1.0 / im}
    vir = oracle.constraint_virial(S, x0, dx, H, DT)
    return {"x": xn, "dx": dx, "lam": mlam, "rms": rms, "max": mx, "vh": vh, "xu": xu,
            "vir6": np.array([vir[0, 0], vir[1, 1], vir[2, 2], vir[0, 1], vir[0, 2], vir[1, 2]])}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_lincs_matches_fp64_oracle(exe, seed):
    rng = np.random.default_rng(seed)
    x, m, cons = molecule(rng)
    v, f = state(rng, x, m)
    res = run(exe, x, v, f, m, cons)
    assert res["rc"] == 0, res["err"]
    assert res["star"]["n"] == 12  # one star per heavy atom, all atoms covered
    ref = reference(res, cons)
    # positions after LINCS (float vs FP64 of the same algorithm)
    assert np.max(np.abs(res["x"] - ref["x"])) < 2e-6
    # multipliers (mass-scaled, both stages summed)
    assert np.max(np.abs(res["lam"] - ref["lam"])) < 1e-4 * np.max(np.abs(ref["lam"])) + 1e-9
    # LINCS accuracy: the same truncation as the FP64 emulation, plus the float floor
    assert res["dev"][2] <= ref["rms"] + 3e-6 and res["dev"][3] <= ref["max"] + 6e-6
    assert res["dev"][1] < 5e-6  # the float32 start state satisfies the constraints to storage precision
    # velocities from the multiplier equal the position correction / dt (stock: not the dx/dt form, same physics)
    dv = res["v"] - ref["vh"]
    assert np.max(np.abs(dv * DT - (res["x"] - ref["xu"]))) < 2e-6
    # constraint virial in ABI order vs the oracle's -1/2 sum x (x) m dx / dt^2
    scale = np.max(np.abs(ref["vir6"]))
    assert np.max(np.abs(res["vir"] - ref["vir6"])) < 2e-3 * scale
    swapped = ref["vir6"][[0, 1, 2, 5, 4, 3]]  # negative control: xy <-> yz
    assert np.max(np.abs(res["vir"] - swapped)) > 1e-2 * scale


def test_coupling_order_and_mass_factors_match_stock_rule(exe):
    rng = np.random.default_rng(7)
    x, m, cons = molecule(rng, n_heavy=6)
    v, f = state(rng, x, m)
    res = run(exe, x, v, f, m, cons)
    assert res["rc"] == 0, res["err"]
    im = res["in"][3]
    blc = 1.0 / np.sqrt(np.array([im[i] + im[j] for i, j, _ in cons]))
    for b, (i, j, _) in enumerate(cons):
        want = []
        for side, center in enumerate((i, j)):
            for c, (p, q, _) in enumerate(cons):  # constraint order = adjacency order
                if c == b or center not in (p, q):
                    continue
                same = (center == p) == (side == 0)  # shared atom in the same slot of both constraints
                want.append((c, (-1.0 if same else 1.0) * im[center] * blc[b] * blc[c]))
        got = res["topo"][b]
        assert [g[0] for g in got] == [w[0] for w in want], b
        assert np.allclose([g[1] for g in got], [w[1] for w in want], rtol=2e-6, atol=0), b


def test_lincs_warning_matches_stock_warnangle_and_non_finite(exe):
    """NOVA 0308: stock calc_dist_iter warns when 2 len^2 - |dx|^2 < cos^2(30 deg) len^2 after the first projection
    (a tangential step s > len/2 for one X-H bond); a non-finite atom counts too; ordinary steps never warn."""
    rng = np.random.default_rng(21)
    x, m, cons = molecule(rng, n_heavy=5)
    v, f = state(rng, x, m)
    assert run(exe, x, v, f, m, cons)["warn"] == 0
    i, j, d = cons[0]
    bond = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
    tang = np.cross(bond, [0.0, 0.0, 1.0])
    tang /= np.linalg.norm(tang)
    still = np.zeros_like(v)
    # s/len per step: 0.73 (warns), 0.44 (cos^2 30 = 0.75 says no; an unsquared cos 0.866 would warn), 0.09 (no);
    # a radians cos^2(30) = 0.024 would not warn at 0.73
    for speed, want in ((40.0, 1), (24.0, 0), (5.0, 0)):
        vv = still.copy()
        vv[j] = speed * tang
        r = run(exe, x, vv, np.zeros_like(f), m, cons)
        assert r["rc"] == 0 and r["warn"] == want, (speed, r["warn"])
    vb, fb = v.copy(), f.copy()  # iostream cannot read nan/inf: v += f*im*dt overflows to inf instead
    vb[j, 0] = fb[j, 0] = 3.4e38
    r = run(exe, x, vb, fb, m, cons)
    assert r["rc"] == 0 and not np.isfinite(r["x"][j]).all()
    assert r["warn"] >= 2  # the non-finite value spreads over the coupled group: heavy atom + its hydrogens


def test_lambda_scales_before_the_kick(exe):
    rng = np.random.default_rng(9)
    x, m, cons = molecule(rng, n_heavy=5)
    v, f = state(rng, x, m)
    a = run(exe, x, v, f, m, cons, lam=0.97, tc=1)
    b = run(exe, x, v * 0.97, f, m, cons, lam=1.0, tc=0)
    assert a["rc"] == 0 and b["rc"] == 0
    assert np.max(np.abs(a["x"] - b["x"])) < 2e-6 and np.max(np.abs(a["v"] - b["v"])) < 1e-4


def test_any_number_of_molecules_and_all_star_shapes(exe):
    """300 solutes of mixed size in one system (no 32-constraint / 256-atom limit), with constraints written either way
    round and in shuffled order, plus CH4 / NH4+ (4 partners) and atoms without constraints."""
    rng = np.random.default_rng(31)
    xs, ms, cons, n = [], [], [], 0
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)
    for k in range(300):
        if k % 3 == 0:  # XH4
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            c = rng.uniform(0, L, 3)
            x, m = np.vstack([c, c + DCH * tet @ q.T]), np.array([MC] + [MH] * 4)
            local = [(0, h, DCH) for h in range(1, 5)]
        elif k % 3 == 1:
            x, m, local = molecule(rng, n_heavy=int(rng.integers(5, 14)))
            x = x + rng.uniform(-3, 3, 3)
        else:  # an ion or a united atom: no constraint
            x, m, local = rng.uniform(0, L, (1, 3)), np.array([35.45]), []
        cons += [(n + i, n + j, d) if rng.random() < 0.5 else (n + j, n + i, d) for i, j, d in local]
        xs.append(x), ms.append(m)
        n += len(x)
    cons = [cons[k] for k in rng.permutation(len(cons))]
    x, m = np.vstack(xs), np.concatenate(ms)
    assert n > 1000 and len(cons) > 1000
    v, f = state(rng, x, m)
    res = run(exe, x, v, f, m, cons)
    assert res["rc"] == 0, res["err"]
    assert res["star"]["differ"] == 0 and res["warn"] == 0
    ref = reference(res, cons)
    assert np.max(np.abs(res["x"] - ref["x"])) < 3e-6


def test_device_table_refuses_everything_but_stars(exe):
    x = np.array([[1.0, 1.0, 1.0], [1.1, 1.0, 1.0], [1.05, 1.08, 1.0]])
    m = np.array([MC, MH, MH])
    v, f = np.zeros_like(x), np.zeros_like(x)
    tri = [(0, 1, 0.1), (0, 2, 0.1), (1, 2, 0.1)]
    res = run(exe, x, v, f, m, tri)
    assert res["rc"] == 3 and "triangle" in res["err"]
    ok = run(exe, x, v, f, m, tri[:2])
    assert ok["rc"] == 0 and ok["star"]["n"] == 1  # negative control: the same atoms without the closing constraint
    n = 34
    xs = np.array([[1.0 + 0.1 * k, 1.0, 1.0] for k in range(n)])
    chain = [(k, k + 1, 0.1) for k in range(n - 1)]  # constraints = all-bonds
    res = run(exe, xs, np.zeros_like(xs), np.zeros_like(xs), np.full(n, MC), chain)
    assert res["rc"] == 0 and "star" not in res and "h-bonds" in res["star_refused"]
    hub = np.vstack([[2.0, 2.0, 2.0], 2.0 + 0.1 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1.0]])])
    res = run(exe, hub, np.zeros_like(hub), np.zeros_like(hub), np.array([MC] + [MH] * 5), [(0, k, 0.1) for k in range(1, 6)])
    assert res["rc"] == 0 and "star" not in res and "more than 4" in res["star_refused"]
