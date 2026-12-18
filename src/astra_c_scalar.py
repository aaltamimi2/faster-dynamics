#!/usr/bin/env python3
"""Independent System C step-zero scalar, pressure and charged-peak checks.

Read only the original simulation outputs. Reconstruct both half-step kinetic
tensors from the locked initial state, the list-independent LJ/listed-force
reference and the converged electrostatic reference. No GPU or MD runs.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import re

import numpy as np
import astra_c_evidence as evidence
import astra_c_oracle as oracle
import astra_c_paired as paired
import astra_c_public as public
import neon_struct_metrics as sm
import verify_equiv as eq

SP = eq.SYSTEMS["C"]
GRO = eq.BENCH / SP.directory / SP.gro
CGL5 = "e51b16ff651f91953630bab1d2b957ee85aed5552c4a7e072d37f9c894f2dc3b"
BOLTZMANN = 1.380649e-23 * 6.02214076e23 / 1000.0
PRESFAC = 1.66053906660e-27 / (1.e5 * 1.e-9 * 1.e-24)
NDF = 3 * SP.atoms - 3


def checked_initial(fixture):
    """Read the private CGL5 export and cross-check the GRO reconstruction."""
    x, v, box = sm.read_gro(GRO)
    mass = sm.system_masses("C", len(x))
    eq.require(v is not None and x.shape == v.shape == (SP.atoms, 3), "Initial state missing")
    x, v, box, mass = [a.astype("<f4").astype("<f8") for a in (x, v, box, mass)]
    if fixture is None:
        return v, box, mass, None
    sha = eq.sha256(fixture)
    eq.require(sha == CGL5, "Expected exact CGL5 fixture")
    records = (oracle.REF / "fixtures.sha256").read_text().splitlines()
    eq.require(len(records) == 3 and {r.split()[1] for r in records} ==
               {f"build/c-ref/{v}.cgl" for v in paired.STEPS} and
               all(r.split()[0] == sha for r in records), "Fixture provenance mismatch")
    # CGL5 has a nine-int header, four LJ constants, 88 B per interaction,
    # then box, x, v, LJ coefficients, exclusions, TC, mass, scalars and q.
    with fixture.open("rb") as f:
        h = np.fromfile(f, "<i4", count=9).tolist()
        eq.require(h == [0x43474C35, SP.atoms, 7, 6, 8670, 0, 9248, 4, 1], "Unexpected CGL5 layout")
        n = h[1]
        f.seek(16 + h[6] * 88, 1)
        b = np.fromfile(f, "<f8", count=3)
        pos, vel = [np.fromfile(f, "<f4", count=n*4).reshape(n, 4)[:, :3].astype(float)
                    for _ in range(2)]
        f.seek(8*h[2]**2 + 4*(n+1+h[4]) + n, 1)
        m = np.fromfile(f, "<f4", count=n).astype(float)
        f.seek(32, 1)
        q = np.fromfile(f, "<f4", count=n)
        eq.require(q.shape == (n,) and f.read() == b"", "Truncated or excess fixture data")
    charges = np.loadtxt(oracle.FILES["charged"], skiprows=1)
    ids = np.flatnonzero(q)
    eq.require(np.array_equal(ids,charges[:,0]) and np.array_equal(q[ids],charges[:,1])
               and np.array_equal(m[ids],charges[:,5]), "Charge table differs")
    eq.require(np.array_equal(m,mass) and np.array_equal(b,box), "Mass or box mismatch")
    # GROMACS can replace a molecule by its periodic image.
    residual = pos - x
    residual -= np.rint(residual / box) * box
    dx = float(np.max(np.abs(residual)))
    dv = float(np.max(np.abs(vel - v)))
    eq.require(dx < 1e-5 and dv < 1e-6,"Unexpected initial positions or velocities")
    return vel, b, m, dict(sha256=sha, max_image_residual_nm=dx, max_v_diff_nm_ps=dv)


def kinetic(velocity, mass):
    """Use stable sums in this offline audit, independent of the installed BLAS."""
    tensor = np.empty((3, 3))
    for i in range(3):
        for j in range(i, 3):
            terms = mass * velocity[:, i] * velocity[:, j]
            tensor[i, j] = tensor[j, i] = .5 * math.fsum(terms)
    return tensor


def scalars(ref, velocity, box, mass):
    """No V-rescale is applied to the first kick. Report unscaled step zero."""
    force = ref["lj"].copy()
    force[ref["ids"]] += ref["force"]
    v0 = velocity
    v1 = v0 + (eq.DT / mass[:, None]) * force
    half = [kinetic(v, mass) for v in (v0, v1)]
    k = (half[0] + half[1]) * 0.5
    ekin = float(np.trace(k))
    volume = float(np.prod(box))
    p = (2.0 * PRESFAC / volume) * (k - ref["vir"])
    with oracle.FILES["listed"].open() as f:
        row, = [r for r in csv.DictReader(f, delimiter="\t") if r["mode"] == "float_images"]
    listed = {"Bond": float(row["bond"]), "Angle": float(row["angle"]), "LJ (SR)": float(row["lj"])}
    pot = sum(listed.values()) + ref["terms"][oracle.TOTAL]
    terms = dict(listed)
    terms.update({"Kinetic En.": ekin, "Potential": pot, "Total Energy": pot + ekin,
                  "Volume": volume, "Temperature": 2*ekin / (BOLTZMANN*NDF),
                  "Density": math.fsum(mass) * 1.66053906660 / volume,
                  "Pressure": float(np.trace(p)/3)})
    terms.update({"Box-"+k: float(a) for k,a in zip("XYZ",box)})
    terms.update({"Pres-"+v[-2:]:float(val) for v,val in zip(oracle.VIR,p.ravel())})
    terms.update(ref["terms"])
    return terms, dict(nrdf=NDF, ekin_minus=float(np.trace(half[0])), ekin_plus=float(np.trace(half[1])),
                       kinetic_tensor=k.tolist(), pressure_tensor=p.tolist())


def tolerance(term, ref):
    if term in ("Kinetic En.", "Temperature"):
        return 1.e-5 * abs(ref)
    if term == "Pressure" or term.startswith("Pres-"):
        return .05 + 5.e-5 * abs(ref)
    if term.startswith("Box-"):
        return 1.e-6
    return .005 + 2.e-5 * abs(ref)


def check(value, expected, limit):
    delta = float(value-expected)
    eq.require(math.isfinite(delta) and math.isfinite(limit) and limit >= 0., "Nonfinite comparison")
    return dict(value=float(value),reference=float(expected),delta=delta,limit=float(limit),ok=abs(delta)<=limit)


def one_version(version, ref, terms):
    gates = paired.roots(version)
    folder = public.TREE / version / "C"
    inp = eq.read_json(folder/"input/input.json")
    params = folder / "input/inputrec.txt"
    eq.require(eq.sha256(params)==inp["sha256"]["inputrec.txt"] and
               re.findall(r"^\s*nrdf:\s*([0-9.]+)\s*$",params.read_text(),re.M)==[str(NDF)],
               "Unexpected temperature degrees of freedom")
    path = folder / paired.TAG / "step0"
    row = evidence.checked_run(path, "step0", 0, inp["tpr_sha256"])
    for filename in ("energy.xvg","forces.f32"):
        eq.require(eq.sha256(path/filename) == row["sha256"][filename], "Unbound force or energy record")
    f = np.fromfile(path/"forces.f32","<f4").astype(float).reshape(SP.atoms,3)
    electro = f[ref["ids"]] - ref["lj"][ref["ids"]]
    charged = oracle.force_metrics(electro,ref["force"])
    delta = electro - ref["force"]
    squared = math.fsum((delta * delta).flat)
    charged["rel_l2"] = math.sqrt(squared / math.fsum((ref["force"] ** 2).flat))
    charged["rms_atom"] = math.sqrt(squared / len(delta))
    charged["mean_xyz"] = [math.fsum(column)/len(delta) for column in delta.T]
    peak = oracle.charged_peak_check(charged)
    xvg = eq.series(path/"energy.xvg", SP, 0)
    values = {name: float(arr[0]) for name,arr in xvg.items()}
    values[oracle.TOTAL] = values[oracle.SR]+values[oracle.REC]
    result = {k: check(values[k], expected, tolerance(k,expected)) for k,expected in terms.items()}
    # Keep the finite-beta reciprocal term as a separate diagnostic in addition
    # to the complementary term that adds back the shifted real-space tail.
    direct = ref["stock_analytic"]
    result["Coul_recip_exact_beta"] = check(values[oracle.REC], direct, tolerance(oracle.REC,direct))
    ratios = {}
    for label, data in gates.items():
        summary = data["continuum"]
        eq.require(summary["hashes"] == ref["sha256"], "Changed reference")
        against = summary["charged_candidate_minus_oracle"]
        for k in ("max_component","rel_l2","rms_atom"):
            eq.require(math.isclose(charged[k],against[k],rel_tol=1.e-10,abs_tol=1.e-12),
                       "Reconstructed charged error differs")
        stock = summary["charged_stock_minus_oracle"]
        ratios[label] = {k:charged[k]/stock[k] for k in ("max_component","rel_l2","rms_atom")}
        eq.require(max(ratios[label].values())<=.05,"Unexpected mesh-error fraction")
    return dict(tpr_sha256=row["tpr_sha256"],forces_sha256=row["sha256"]["forces.f32"],
                xvg_sha256=row["sha256"]["energy.xvg"],charged_peak=peak,
                charged_error_fractions=ratios,charged=charged,checks=result,
                ok=peak["ok"] and all(c["ok"] for c in result.values()))


def audit(fixture, versions):
    ref = oracle.read_reference(SP,eq.require,eq.sha256)
    v,b,m,bound = checked_initial(fixture)
    terms,diag = scalars(ref,v,b,m)
    records = {key:one_version(key,ref,terms) for key in versions}
    return dict(scope="Initial-state reconstruction only. Original velocity, FP64 forces and half-step average.",
                fixture=bound,mdp_sha256=SP.mdp_sha256,patch_sha256=paired.PATCH,lib_sha256=paired.LIB,
                oracle=ref["sha256"],initial=diag,versions=records,ok=all(d["ok"] for d in records.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",type=Path,help="Original build/c-ref/main.cgl")
    parser.add_argument("--preview",action="store_true",help="Read only the main gate and the input GRO")
    args=parser.parse_args()
    eq.require(args.preview or args.fixture,"Supply the verified fixture for a complete report")
    report=audit(args.fixture,["main"] if args.preview else paired.STEPS)
    for key,d in report["versions"].items():
        print(key,"ok",d["ok"],"charged peak",d["charged_peak"])
        for name,value in d["checks"].items():
            if not value["ok"] or name in ("Temperature","Kinetic En.","Pressure","Potential"):
                print(" ",name,value)
    if not args.preview:
        public.save(paired.TAG+"-step0-scalars.json",report)
    eq.require(report["ok"],"Failed step-zero comparison")
