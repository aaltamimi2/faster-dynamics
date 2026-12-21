"""aa_lincs_fp64_device_test.cu (VERA, LINCS v2 per LYRA 0657 s5): the host-emulation build is of record, the build guard
refuses a plain host compile, and the FP64 replay (the anchor every device quantity is judged against) equals LYRA's
lincs_gmx + constraint_virial for the same float32 inputs.

The device build itself is compiled and run on the VM only (never on this machine's GPU).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "tests"))
import aa_fp64_oracle as oracle  # noqa: E402
from test_aa_lincs import DT, L, molecule, state  # noqa: E402  (the v1 DDAO-like solutes)

CU = SRC / "tests" / "aa_lincs_fp64_device_test.cu"


@pytest.fixture(scope="module")
def emu(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    out = tmp_path_factory.mktemp("bin") / "lincs_v2_emu"
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-DAA_LINCS_V2_HOST_EMU",
                        f"-I{SRC}", "-o", str(out), str(CU)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def test_host_emulation_is_of_record(emu):
    p = subprocess.run([str(emu)], capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
    assert rows and all(r["backend"] == "host-emulation" for r in rows)
    cases = [r for r in rows if "case" in r and "control" not in r]
    controls = {r["control"]: r for r in rows if "control" in r}
    assert [c["case"] for c in cases] == [11, 12, 13, 14, 15]
    for c in cases:
        assert c["pass"] is True and c["pbc_ok"] is True, c
        assert (c["pbc_crossings"] > 0) == (c["xoff"] > 0), c  # case 15 must really cross x = L (4.6 crossed nothing)
        for q in ("x", "v", "vir"):
            assert c[q]["e_dev"] <= c[q]["limit"], (c["case"], q, c[q])
            # LYRA 0839 (ii) anchor sanity: the host mirror agrees with the replay to within the derived floor, so the
            # max(4 e_host, floor) branch can never be inflated by a mirror defect (here e_dev == e_host by build)
            assert c[q]["e_host"] <= c[q]["floor"], (c["case"], q, c[q])
    assert set(controls) == {"N-a len0x1.001", "N-b lambda1", "N-c ke_skip_atom"}
    for name, c in controls.items():  # every negative control must fail by at least 2x (LYRA 0657 s5)
        assert c["fails_by_2x"] is True and c["weakest_factor"] >= 2.0, (name, c)
    assert rows[-1] == {"backend": "host-emulation", "summary": True, "cases_pass": True, "of_record": True, "pass": True}


def test_a_plain_host_build_is_refused():
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    r = subprocess.run(["g++", "-std=c++17", "-x", "c++", f"-I{SRC}", "-fsyntax-only", str(CU)], capture_output=True,
                       text=True)
    assert r.returncode != 0 and "define AA_LINCS_V2_HOST_EMU" in r.stderr


def replay(emu, x, v, f, m, cons, *, lam=1.0, tc=0):
    x32, v32, f32 = (np.asarray(a, np.float32) for a in (x, v, f))
    im32 = np.array([np.float32(1.0 / np.float64(np.float32(mm))) for mm in m], np.float32)
    m32 = np.asarray(m, np.float32)
    lines = [f"{len(x)} {len(cons)} {float(np.float32(DT))!r} {float(np.float32(lam))!r} {tc} {L} {L} {L}"]
    for a in range(len(x)):
        lines.append(" ".join(repr(float(val)) for val in (*x32[a], *v32[a], *f32[a], im32[a], m32[a])))
    for i, j, d in cons:
        lines.append(f"{i} {j} {float(np.float32(d))!r}")
    p = subprocess.run([str(emu), "--replay"], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    out = {"xu": {}, "x": {}, "v": {}, "lam": {}}
    for ln in p.stdout.splitlines():
        t = ln.split()
        if t[0] in ("XU", "X", "V"):
            out[t[0].lower()][int(t[1])] = np.array([float(s) for s in t[2:5]])
        elif t[0] == "LAMBDA":
            out["lam"][int(t[1])] = float(t[2])
        elif t[0] == "VIRABI":
            out["vir"] = np.array([float(s) for s in t[1:7]])
    n = len(x)
    for k in ("xu", "x", "v"):
        out[k] = np.array([out[k][a] for a in range(n)])
    out["lam"] = np.array([out["lam"][c] for c in range(len(cons))])
    out["in"] = tuple(a.astype(np.float64) for a in (x32, v32, f32, im32))
    return out


@pytest.mark.parametrize("seed,shift", [(1, 0.0), (2, 0.0), (3, 0.0), (4, 4.80)])
def test_the_fp64_replay_is_lyras_lincs_for_the_same_float32_inputs(emu, seed, shift):
    rng = np.random.default_rng(seed)
    x, m, cons = molecule(rng)
    if shift:  # wrapped across x = L like device case 15: the replay must use the minimum image
        x = x.copy()
        x[:, 0] += shift
        x[x[:, 0] >= L, 0] -= L
    v, f = state(rng, x, m)
    res = replay(emu, x, v, f, m, cons)
    x0, v0, f0, im = res["in"]
    h = np.float64(np.float32(DT))  # the engine's dt is float32: the replay runs on double(0.002f), never 0.002
    vh = v0 + f0 * (im * h)[:, None]  # leap-frog kick in double (lambda 1, no T-coupling)
    xu = x0 + vh * h
    ci = np.array([c[0] for c in cons])
    cj = np.array([c[1] for c in cons])
    d = np.array([float(np.float32(c[2])) for c in cons])
    H = np.diag([L, L, L])
    xn, dx, mlam, r, _rms, _mx = oracle.lincs_gmx(x0, xu, 1.0 / im, ci, cj, d, H, 4, 1)
    if shift:
        assert np.any(np.abs(x0[ci, 0] - x0[cj, 0]) > L / 2)  # at least one constraint really is split by x = L
    assert np.max(np.abs(res["xu"] - xu)) <= 1e-12
    assert np.max(np.abs(res["x"] - xn)) <= 1e-11  # the same algorithm in FP64: only summation order differs
    assert np.max(np.abs(res["lam"] - mlam)) <= 1e-9 * np.max(np.abs(mlam))
    # v from the multipliers (stock GPU form): v - vh = (x - xu) / h; with 0.002 in place of h it must fail
    assert np.max(np.abs((res["v"] - vh) * h - (res["x"] - xu))) <= 1e-12
    assert np.max(np.abs((res["v"] - vh) * DT - (res["x"] - xu))) > 1e-11
    six = lambda a: np.array([a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2], a[1, 2]])  # noqa: E731  (VIRABI order)
    # the replay's virial is stock's bllen form 1/(2h^2) sum_c len_c lambda_c r_c (x) r_c, here from LYRA's lambda, r
    gmx6 = six(0.5 / h**2 * np.einsum("c,c,ca,cb->ab", d, mlam, r, r))
    scale = np.max(np.abs(gmx6))
    assert np.max(np.abs(res["vir"] - gmx6)) <= 1e-10 * scale
    assert np.max(np.abs(res["vir"] - gmx6[[0, 1, 2, 5, 4, 3]])) > 1e-3 * scale  # negative control: xy <-> yz
    # LYRA's -1/2 sum x (x) m dx / dt^2 uses the old bond |d_old| r: it may differ only by |len - |d_old|| (derived)
    lyra6 = six(oracle.constraint_virial({"molid": np.zeros(len(x0), np.int64), "mass": 1.0 / im}, x0, dx, H, h))
    dold = np.linalg.norm(oracle.min_image(x0[ci] - x0[cj], H, np.linalg.inv(H)), axis=1)
    bound6 = six(0.5 / h**2 * np.einsum("c,ca,cb->ab", np.abs(dold - d) * np.abs(mlam), np.abs(r), np.abs(r)))
    assert np.all(np.abs(res["vir"] - lyra6) <= bound6 * (1 + 1e-6) + 1e-10 * scale)
