#!/usr/bin/env python3
"""Writes reference.json: averages, errors and drifts of the stock runs that exist already.   make_reference.py VERA_PARITY_FOLDER POPC_EDR POPC_SHAPE_NPZ
  ddao, ddao4  VERA's stock GROMACS 2026.4 runs of 2026-12-23 (archive aa_v2_34cf70a/qual_archives/vera_w7018_ddao_parity_remaining.tar.gz); constant energy: the runs with
               PME every second step, as in this kit
  popc         public run by M. Lindstrom, GROMACS 2019.5, 500 ns, doi 10.5281/zenodo.6342104, CC-BY-4.0; the first 50 ns are left out"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_threads
import numpy as np
import gmxfiles, stats

TERMS = ("Temperature", "Potential", "Pressure", "Density", "Volume", "Bond", "Angle", "U-B", "Proper Dih.", "Improper Dih.", "Per. Imp. Dih.", "LJ-14", "Coulomb-14", "LJ (SR)", "Coulomb (SR)", "Coul. recip.")


def clean(s):
    k = np.concatenate([[True], np.diff(s["step"]) > 0]); return {n: (v[k] if n != "units" else v) for n, v in s.items()}


def averages(s, k):
    out = {}
    for n in TERMS:
        if n in s: m, se, ok = stats.mean(s[n][k]); out[n] = [m, se]
    return out


def main():
    vera, edr, shape = map(Path, sys.argv[1:4]); ref = {}
    for system, arm in (("ddao", "s2"), ("ddao4", "s4")):
        r = {}
        for ens in ("nve", "nvt", "npt"):
            d = vera / "runs" / f"ddao.{ens}.{arm}{'m' if ens == 'nve' else ''}"; s = clean(gmxfiles.edr(d / "leg.edr")); t = s["time"]; k = t >= (0 if ens == "nve" else 200); N = 21089; c = s["Total Energy" if ens == "nve" else "Conserved En."]; e = {"ps": float(t[-1]), "averages": averages(s, k), "drift": stats.slope(t[k], c[k]) / N}
            if ens == "nve": e["scatter"] = float(np.std(c - np.polyval(np.polyfit(t, c, 1), t))); q = json.loads((d / "leg.rdf.json").read_text()); e["g"] = q["g"]; e["n335"] = q["n335"]
            if ens == "npt": e["rest"] = rest(s, k, 4.5e-5, 5.0, N)
            r[ens] = e
        ref[system] = r
    s = gmxfiles.edr(edr); t = s["time"]; k = t >= 50000; a = averages(s, k); area = s["Box-X"] * s["Box-Y"] / 100
    for n, y in (("area", area), ("Box-Z", s["Box-Z"])): m, se, _ = stats.mean(y[k]); a[n] = [m, se]
    z = np.load(shape); sh = {n: [float(z[n].mean()), float(z[n].std(ddof=1) / np.sqrt(len(z[n])))] for n in ("area", "thickness")}
    sh |= {"order_names": [str(q) for q in z["names"]], "order": z["order"].mean(0).tolist(), "order_se": (z["order"].std(0, ddof=1) / np.sqrt(len(z["order"]))).tolist(), "density": z["density"].mean(0).tolist(), "density_se": (z["density"].std(0, ddof=1) / np.sqrt(len(z["density"]))).tolist()}
    pieces = {}                                                            # scatter of 20 ns pieces of the reference around its own mean: how often would an engine without any error miss a limit?
    for n, y in {**{q: s[q] for q in TERMS if q in s}, "area": area}.items(): b = y[k]; w = len(b) // 22; pieces[n] = (b[: 22 * w].reshape(22, w).mean(1) - b.mean()).tolist()
    q = np.std(pieces["area"], ddof=1) / z["area"].std(ddof=1)                # thickness and order follow the area (correlation -0.93, -0.71): their 20 ns averages scatter less than single frames by the same factor
    error = {n: float(np.std(b, ddof=1)) for n, b in pieces.items()} | {"thickness": float(q * z["thickness"].std(ddof=1)), "order": float(q * z["order"].mean(1).std(ddof=1))}
    ref["popc"] = {"npt": {"ps": float(t[-1]), "averages": a, "sigma": {"Volume": float(s["Volume"][k].std()), "area": float(area[k].std())}, "shape": sh, "pieces_20ns": pieces, "error_20ns": error}}
    # Izadi, Anandakrishnan, Onufriev, J. Phys. Chem. Lett. 5, 3863 (2014), table with the properties at 298 K and 1 bar (arXiv 1408.1679)
    ref["opc"] = {"npt": {"averages": {"Density": [997.0, 1.0]}}}; ref["tip4pew"] = {"npt": {"averages": {"Density": [995.0, 0.5]}}}
    (Path(__file__).resolve().parent / "reference.json").write_text(json.dumps(ref)); print({a: list(b) for a, b in ref.items()})


def rest(s, k, beta, tau, N):
    """drift of the conserved energy per atom without the part that C-rescale's first-order bookkeeping leaves behind (see score.py)"""
    from score import npt_drift
    return npt_drift(s, k, beta, tau, N, semi=False)


if __name__ == "__main__": main()
