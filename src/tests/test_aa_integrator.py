"""Host tests for src/aa_integrator.cuh (VERA K5): the stock-replica leap-frog + SETTLE water step, compiled with
g++ (no GPU), against LYRA's FP64 oracle (settle_analytic) and an independently written constraint virial.
Run: python3 -m pytest -q src/tests/test_aa_integrator.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import aa_fp64_oracle as orc  # noqa: E402

M_O, M_H, D_OH, D_HH = 16.0, 1.008, 0.09572, 0.15139  # tip3p-AA.itp values (float in the topology)
DT, L = 0.002, 6.0


@pytest.fixture(scope="module")
def host_bin(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    out = tmp_path_factory.mktemp("bin") / "aa_int_host"
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(out),
                        str(SRC / "tests" / "aa_integrator_host_test.cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def ideal_waters(n, rng):
    """Exact TIP3P geometry (FP64), random orientation, O inside the box away from the faces."""
    h = np.sqrt(D_OH ** 2 - (D_HH / 2) ** 2)
    body = np.array([[0.0, 0.0, 0.0], [D_HH / 2, -h, 0.0], [-D_HH / 2, -h, 0.0]])
    out = np.empty((n, 3, 3))
    for w in range(n):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        out[w] = body @ q.T + rng.uniform(0.5, L - 0.5, size=3)
    return out


def run_host(host_bin, x, v, f, lam=1.0, scale=False):
    n = x.shape[0]
    lines = [f"{n} {M_O} {M_H} {D_OH} {D_HH} {DT} {lam} {int(scale)} {L}"]
    for w in range(n):
        for a in range(3):
            lines.append(" ".join(f"{t:.9e}" for t in (*x[w, a], *v[w, a], *f[w, a])))
    r = subprocess.run([str(host_bin)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    rows = r.stdout.splitlines()
    params = [float(t) for t in rows[0].split()[1:]]
    data = np.array([[float(t) for t in ln.split()] for ln in rows[1:1 + 3 * n]]).reshape(n, 3, 6)
    vir = np.array([float(t) for t in rows[1 + 3 * n].split()[1:]])
    run_host.abi = np.array([float(t) for t in rows[2 + 3 * n].split()[1:]])  # ABI order (xx, yy, zz, xy, xz, yz)
    run_host.warn = [int(t) for t in rows[3 + 3 * n].split()[2:]]  # waters that raised a constraint warning
    return params, data[..., :3], data[..., 3:], vir


def test_settle_warns_where_stock_cannot_settle_or_output_is_not_finite(host_bin):
    """NOVA 0308 / LYRA 0304 constraint_warnings: CPU settle.cpp flags tmp2 <= almost_zero (the GPU kernel only
    clamps); a non-finite output warns too; an ordinary water and a sub-threshold out-of-plane kick do not."""
    rng = np.random.default_rng(5)
    x = ideal_waters(4, rng)
    v, f = np.zeros_like(x), np.zeros_like(x)
    for w, speed in ((1, 100.0), (2, 10.0)):  # O pushed off the plane by 0.2 nm (sinphi ~3.4) and 0.02 nm (~0.34)
        nrm = np.cross(x[w, 1] - x[w, 0], x[w, 2] - x[w, 0])
        v[w, 0] = speed * nrm / np.linalg.norm(nrm)
    f[3, 1, 0] = np.nan
    _, xo, vo, _ = run_host(host_bin, x, v, f)
    assert run_host.warn == [1, 3]
    assert np.isfinite(xo[:3]).all() and np.isfinite(vo[:3]).all() and not np.isfinite(xo[3]).all()
    _, _, _, _ = run_host(host_bin, ideal_waters(64, np.random.default_rng(6)), np.zeros((64, 3, 3)),
                          np.random.default_rng(7).normal(0, 500.0, size=(64, 3, 3)))
    assert run_host.warn == []


@pytest.mark.parametrize("target", [5000.0, -5000.0])
def test_crescale_step_scales_the_float_box_like_stock_and_matches_the_lab_barostat(host_bin, target):
    """M2 NPT: every step saves lastbox; a doPC step gives the lab's stock-exact mu and integral, the float box
    mu*L (stock crescale_pscale in real) with invBox 1/L' and the double bookkeeping synced to it."""
    L = 6.0
    r = subprocess.run([str(host_bin), "pcouple", str(L), str(target)], capture_output=True, text=True, check=True)
    rows = {ln.split()[0]: ln.split()[1:] for ln in r.stdout.splitlines()}
    assert rows["NOPC"] == ["0", "6", "6"]  # no barostat step: lastbox = box, nothing scaled
    ch, mu, last, box, inv, vol, baros, csbox = (float(t) for t in rows["PC"])
    lab_mu, lab_box, lab_baros, lab_pres = (float(t) for t in rows["LAB"])
    assert ch == 1 and mu == lab_mu and baros == lab_baros and last == L
    assert abs(lab_pres - target) < 1e-6 * abs(target)  # the virial was built for this pressure
    f32 = np.float32  # %.9g round-trips float32: compare as float32
    mu, box, inv, vol = f32(mu), f32(box), f32(inv), f32(vol)
    assert box == f32(mu * f32(L)) and csbox == float(box) and abs(lab_box - float(box)) < 1e-6
    assert inv == f32(1.0) / box and vol == f32(box * box) * box
    assert (mu > 1.0) == (target > 1.0)  # compressed (P >> ref) expands, stretched contracts
    ch2, last2, box2 = (float(t) for t in rows["NOPC2"])
    assert ch2 == 0 and last2 == float(box) and f32(box2) == box  # the next step's lastbox is the scaled box


def test_settle_params_mirror_stock(host_bin):
    """Stock settleParameters: double arithmetic from float inputs, except dOH*dOH (a float product)."""
    f32 = np.float32
    mO, mH, dOH, dHH = f32(M_O), f32(M_H), f32(D_OH), f32(D_HH)
    wohh = float(mO) + 2.0 * float(mH)
    rc = float(dHH) / 2.0
    hh = np.sqrt(float(f32(dOH * dOH)) - rc * rc)
    ra = 2.0 * float(mH) * hh / wohh
    want = [f32(float(mH) / wohh), f32(ra), f32(hh - ra), f32(rc), f32(1.0 / float(dHH))]
    x = ideal_waters(1, np.random.default_rng(1))
    params, *_ = run_host(host_bin, x, np.zeros_like(x), np.zeros_like(x))
    assert [f32(p) for p in params] == want


@pytest.mark.parametrize("seed", [7, 11])
def test_water_step_matches_fp64_oracle(host_bin, seed):
    rng = np.random.default_rng(seed)
    n = 400
    x0 = ideal_waters(n, rng).astype(np.float32).astype(np.float64)  # float32 inputs, as on the device
    v = rng.normal(scale=0.6, size=x0.shape).astype(np.float32).astype(np.float64)  # ~300 K scale, nm/ps
    f = rng.normal(scale=800.0, size=x0.shape).astype(np.float32).astype(np.float64)  # kJ/mol/nm
    params, xh, vh, virh = run_host(host_bin, x0, v, f)
    m = np.array([M_O, M_H, M_H])
    # FP64 reference: same leap-frog, the oracle's analytic SETTLE, v from the position change
    xu = x0 + DT * (v + DT * f / m[None, :, None])
    xc = orc.settle_analytic(x0, xu, M_O, M_H, D_OH, D_HH)
    vc = (xc - x0) / DT
    # 1. positions agree to float rounding of ~6 nm coordinates (ULP 4.8e-7)
    assert np.abs(xh - xc).max() < 2e-6
    # 2. constraint accuracy is at the float-storage floor: compare with the FP64 exact solution rounded to
    #    float32 (absolute coordinates of 0.5-5.5 nm round by up to 2.4e-7 nm, i.e. ~5e-6 of an O-H bond),
    #    and stay inside LYRA's T5 cap (1e-5)
    def devs(xx):
        doh = np.linalg.norm(xx[:, 1:] - xx[:, :1], axis=2) / D_OH - 1
        dhh = np.linalg.norm(xx[:, 1] - xx[:, 2], axis=1) / D_HH - 1
        return np.abs(np.concatenate([doh.ravel(), dhh]))
    dev_h, dev_floor = devs(xh), devs(xc.astype(np.float32).astype(np.float64))
    assert dev_h.max() < 1e-5 and dev_h.mean() < 1.5 * dev_floor.mean() + 2e-7, (dev_h.max(), dev_floor.max())
    # 3a. velocities vs FP64 physics: stock's v = v' + dx/dt inherits the float rounding of x' (<= 2.4e-7 nm at
    #     these coordinates) divided by dt, i.e. up to ~1e-4 nm/ps per component; that is stock's own floor
    assert np.linalg.norm(vh - vc) / np.linalg.norm(vc) < 2e-4
    # 3b. sharper: a stock-faithful reference that rounds v' and x' exactly as the device does (float32 FMA),
    #     then applies the exact SETTLE; what is left is SETTLE's own float arithmetic on the small corrections
    f32 = np.float32
    imdt = (np.array([f32(1.0 / M_O), f32(1.0 / M_H), f32(1.0 / M_H)], dtype=f32) * f32(DT)).astype(np.float64)
    fma32 = lambda a, b, c: (a * b + c).astype(f32).astype(np.float64)  # exact product, one rounding
    vp = fma32(f, imdt[None, :, None], v)
    xp = fma32(vp, float(f32(DT)), x0)
    xcB = orc.settle_analytic(x0, xp, M_O, M_H, D_OH, D_HH)
    vB = vp + (xcB - xp) / float(f32(DT))
    assert np.linalg.norm(vh - vB) / np.linalg.norm(vB) < 1e-5
    assert np.abs(xh - xcB).max() < 1e-6
    # 4. constraint virial: Xi_c = -1/2 sum_i (x_i - x_O,ref) (x) m_i dx_i / dt^2, components xx,xy,xz,yy,yz,zz
    dxc = xc - xu
    rel = x0 - x0[:, :1]
    full = -0.5 * np.einsum("wia,wib->ab", rel, m[None, :, None] * dxc) / DT ** 2
    want = np.array([full[0, 0], full[0, 1], full[0, 2], full[1, 1], full[1, 2], full[2, 2]])
    assert np.abs(virh - want).max() < 2e-3 * np.abs(want).max(), (virh, want)
    want_abi = np.array([full[0, 0], full[1, 1], full[2, 2], full[0, 1], full[0, 2], full[1, 2]])
    assert np.abs(run_host.abi - want_abi).max() < 2e-3 * np.abs(want_abi).max(), (run_host.abi, want_abi)
    assert not np.allclose(run_host.abi, virh)  # the ABI order really differs from SETTLE's (negative control)
    # 5. COM of each water is conserved by the constraint step (sum m dx = 0)
    com_shift = np.einsum("i,wia->wa", m, xh - (x0 + DT * vh)) / m.sum()
    assert np.abs(com_shift).max() < 2e-6


def test_lambda_scales_velocity_before_the_kick(host_bin):
    rng = np.random.default_rng(3)
    x0 = ideal_waters(50, rng).astype(np.float32).astype(np.float64)
    v = rng.normal(scale=0.6, size=x0.shape).astype(np.float32).astype(np.float64)
    f = rng.normal(scale=800.0, size=x0.shape).astype(np.float32).astype(np.float64)
    lam = 0.98
    _, xh, vh, _ = run_host(host_bin, x0, v, f, lam=lam, scale=True)
    m = np.array([M_O, M_H, M_H])
    xu = x0 + DT * (lam * v + DT * f / m[None, :, None])  # stock: v = lambda*v, then v += f*im*dt
    xc = orc.settle_analytic(x0, xu, M_O, M_H, D_OH, D_HH)
    assert np.abs(xh - xc).max() < 2e-6
    xwrong = orc.settle_analytic(x0, x0 + DT * lam * (v + DT * f / m[None, :, None]), M_O, M_H, D_OH, D_HH)
    assert np.abs(xh - xwrong).max() > 1e-5  # negative control: lambda applied after the kick is distinguishable


def test_step_schedule_table_matches_stock_md_cpp_flags(host_bin):
    """W7018/DDAO md.mdp: nstcalcenergy 1000, nstenergy 5000, nstlog 5000, nsttcouple 10, nstcomm 100, nstlist 100
    (nstglobalcomm = gcd(1000, 10, 100) = 10). Rows are step_rel 0..nsteps (mdrun -nsteps N runs N + 1 steps)."""
    r = subprocess.run([str(host_bin), "flags", "1000", "1000", "5000", "5000", "10", "100", "100"],
                       capture_output=True, text=True, check=True)
    rows = [tuple(int(t) for t in ln.split()) for ln in r.stdout.splitlines()]
    assert len(rows) == 1001
    tc, ke, cm, vir = (np.array([row[k] for row in rows]) for k in range(4))
    steps = np.arange(1001)
    assert list(np.flatnonzero(tc)[:4]) == [1, 11, 21, 31] and tc.sum() == 100  # lambda applied at s = 1 (mod 10)
    assert all(cm[s] == (s % 100 == 0) for s in steps)  # COM removal every nstcomm, incl. step 0
    # half-step KE: every global step (s % 10 == 0) and the step before it (needHalfStepKE)
    assert all(ke[s] == (s % 10 == 0 or (s + 1) % 10 == 0) for s in steps)
    # virial on energy steps only (no barostat): step 0, 1000 (nstcalcenergy + last step)
    assert list(np.flatnonzero(vir)) == [0, 1000]
