"""aa_energy_terms.hpp (VERA): GROMACS terms from engine energy records, recomputed independently in numpy.

Constants re-derived from GROMACS 2026 units.h definitions (CODATA 2018): k_B = 1.380649e-23 J/K,
N_A = 6.02214076e23, amu = 1.66053906660e-27 kg; presfac = 1 / (1e5 nano pico^2 / amu).
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1]
KB = 1.380649e-23 * 6.02214076e23 / 1e3
AMU = 1.66053906660e-27
PRESFAC = 1.0 / (1e5 * 1e-9 * 1e-12 * 1e-12 / AMU)
REQUIRED = ["step", "time", "Potential", "Kinetic En.", "Total Energy", "Conserved En.", "Temperature", "Pressure",
            "Pres-XX", "Pres-XY", "Vir-XX", "Vir-YZ", "Box-X", "Volume", "Density", "Constr. rmsd", "therm_integral",
            "baros_integral", "ndof", "overflow_flags", "Coulomb (SR)", "Coul. recip.", "Per. Imp. Dih."]


@pytest.fixture(scope="module")
def exe(tmp_path_factory):
    if not shutil.which("g++"):
        pytest.skip("g++ not available")
    out = tmp_path_factory.mktemp("bin") / "aa_terms_host"
    r = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(out),
                        str(SRC / "tests" / "aa_energy_terms_host_test.cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def records(rng, n=4):
    out = []
    for k in range(n):
        out.append(dict(step=1000 * k + (7 if k == 3 else 0), slots=rng.normal(0, 3e4, 12),
                        virF=rng.normal(0, 4e3, 6), virP=rng.normal(0, 2e3, 6), virC=rng.normal(0, 3e3, 6),
                        ekinh=np.abs(rng.normal(1.75e4, 300, 6)) * np.array([1, 1, 1, 0.01, 0.01, 0.01]),
                        ekinhOld=np.abs(rng.normal(1.75e4, 300, 6)) * np.array([1, 1, 1, 0.01, 0.01, 0.01]),
                        therm=rng.normal(0, 50) if k else 0.0, box=rng.uniform(5.9, 6.1, 3),
                        flags=k % 2))
    return out


def run(exe, params, recs):
    lines = ["params " + " ".join(repr(float(v)) for v in params)]
    for r in recs:
        vals = [r["step"], *r["slots"], *r["virF"], *r["virP"], *r["virC"], *r["ekinh"], *r["ekinhOld"],
                r["therm"], *r["box"], r["flags"]]
        lines.append(" ".join(repr(float(v)) if not isinstance(v, int) else str(v) for v in vals))
    p = subprocess.run([str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    rows = p.stdout.strip().splitlines()
    head = rows[0].split(",")
    return head, [dict(zip(head, ln.split(","))) for ln in rows[1:]]


def expected(r, nrdf, mass, dt, tinit, baros):
    ekin = 0.5 * (r["ekinh"] + r["ekinhOld"])
    vir = r["virF"] + r["virP"] + r["virC"]
    vol = float(np.prod(r["box"]))
    pres = (ekin - vir) * PRESFAC * 2.0 / vol
    s = r["slots"]
    e = {"time": tinit + dt * r["step"], "Potential": s.sum(), "Kinetic En.": ekin[:3].sum(),
         "Temperature": 2.0 * ekin[:3].sum() / (nrdf * KB), "Pressure": pres[:3].mean(),
         "Coulomb (SR)": s[1] + s[2] + s[10], "Coul. recip.": s[3] + s[11], "LJ (SR)": s[0],
         "Per. Imp. Dih.": s[9], "Volume": vol, "Density": mass * AMU / (vol * 1e-27)}
    e["Total Energy"] = e["Potential"] + e["Kinetic En."]
    e["Conserved En."] = e["Total Energy"] + r["therm"] + baros
    e["pV"] = vol * e["Pressure"] / PRESFAC
    e["Enthalpy"] = e["Total Energy"] + e["pV"]
    for i, nm in enumerate(("XX", "YY", "ZZ", "XY", "XZ", "YZ")):
        e[f"Pres-{nm}"] = pres[i]
        e[f"Vir-{nm}"] = vir[i]
    return e


def test_terms_match_independent_recompute(exe):
    rng = np.random.default_rng(11)
    recs = records(rng)
    params = (42105.0, 379275.912, 0.002, 0.0, 0.0)
    head, rows = run(exe, params, recs)
    assert len(rows) == len(recs)
    for r, row in zip(recs, rows):
        assert len(row) == len(head)
        assert int(row["step"]) == r["step"]
        assert int(row["overflow_flags"]) == r["flags"]
        assert float(row["ndof"]) == 42105.0
        for key, val in expected(r, *params).items():
            got = float(row[key])
            assert got == pytest.approx(val, rel=1e-12, abs=1e-9), key
        # 17 significant digits: the printed time is the exact double t = tinit + dt * step
        assert float(row["time"]) == 0.0 + 0.002 * r["step"]
        assert float(row["Constr. rmsd"]) == 0.0
    nve = rows[0]  # therm_integral 0 -> conserved == total
    assert float(nve["Conserved En."]) == float(nve["Total Energy"])


def test_header_has_spec_columns_and_negative_controls(exe):
    rng = np.random.default_rng(12)
    recs = records(rng, n=1)
    params = (42188.0, 380000.0, 0.002, 0.0, 12.5)
    head, rows = run(exe, params, recs)
    for col in REQUIRED:
        assert col in head, col
    assert len(set(head)) == len(head)
    r, row = recs[0], rows[0]
    e = expected(r, *params)
    assert float(row["Conserved En."]) == pytest.approx(e["Conserved En."], rel=1e-12)
    # negative controls: wrong virial order (xy <-> yz) and wrong sign (ekin + vir) are both detectable
    vir = r["virF"] + r["virP"] + r["virC"]
    ekin = 0.5 * (r["ekinh"] + r["ekinhOld"])
    fac = PRESFAC * 2.0 / float(np.prod(r["box"]))
    swapped = (ekin[3] - vir[5]) * fac
    plus = (ekin[0] + vir[0]) * fac
    assert abs(float(row["Pres-XY"]) - swapped) > 1e-6 * abs(swapped) + 1e-6
    assert abs(float(row["Pres-XX"]) - plus) > 1e-6 * abs(plus) + 1e-6
