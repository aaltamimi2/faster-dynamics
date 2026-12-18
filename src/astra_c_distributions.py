#!/usr/bin/env python3
"""Descriptive diagnostics for the captured C03 energy records, with no new acceptance tests.

Run at the experiment root. Loading the raw private records needs Python and NumPy.
No trajectory integration or decoding. Quantiles and empirical distances use
post-initial 0.5 ns snapshots. The 20 ps observations within a block cannot
be recovered individually from its sum and central sum of squares.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path.cwd()/"src"))
import astra_c_cohort as cohort
import astra_c_evidence as evidence
import astra_c_paired as proof
import astra_c_scalar as scalar
import neon_struct_metrics as sm
import verify_equiv as eq

SP = eq.SYSTEMS["C"]
NAMES = {
    "Bond", "Angle", "LJ (SR)", "Coulomb (SR)", "Coul. recip.", "Potential", "Kinetic En.",
    "Total Energy", "Conserved En.", "Temperature", "Pressure", "Box-X", "Box-Y", "Box-Z",
    "Volume", "Density", "pV", "Enthalpy", "#Surf*SurfTen", "T-System", "Lamb-System",
    *(f"{k}-{a}{b}" for k in ("Pres","Vir") for a in "XYZ" for b in "XYZ")
}
QUANTILES = (5,25,50,75,95)
LABELS_20 = {"fixed":"stock-probe", "tuned":"locked-default", "twin":"stock-tuned-twin",
             "outer":"stock-outer-fixed", "candidate":proof.TAG}
PAIRS_20 = (*cohort.PAIRS[:5], ("tuned","twin"), ("twin","candidate"))
FIELD = "Coupling residual"
SLOPES = ("Total Energy","Conserved En.",FIELD)


def intervals(x):
    """Endpoint slopes in kJ/(mol bead ns) of disjoint half-nanosecond segments."""
    x=np.asarray(x,dtype=float)
    eq.require(x.ndim==1 and x.size>1 and np.isfinite(x).all(),"Incomplete time series")
    return np.diff(x) / (SP.atoms * .5)


def empirical(stock, candidate):
    """Equal-weight empirical transport and maximum absolute CDF difference, ties included."""
    a,b = np.asarray(stock,dtype=float),np.asarray(candidate,dtype=float)
    eq.require(a.ndim == b.ndim == 1 and a.size == b.size and a.size > 0,
               "Incomparable empirical sample counts")
    eq.require(np.isfinite(a).all() and np.isfinite(b).all(), "Nonfinite observations")
    a,b=np.sort(a),np.sort(b)
    grid=np.unique(np.concatenate((a,b)))
    diff=a.searchsorted(grid,side="right")-b.searchsorted(grid,side="right")
    return {"mean_delta":float(np.mean(b-a)), "W1":float(np.mean(np.abs(a-b))),
            "CDF_sup":float(np.max(np.abs(diff))/a.size)}


def describe(samples):
    samples=np.asarray(samples,dtype=float)
    eq.require(samples.ndim==1 and samples.size>1 and np.isfinite(samples).all(),"Invalid distribution")
    q=np.percentile(samples, QUANTILES)
    return {"min":float(np.min(samples)), "max":float(np.max(samples)),
            "mean":float(np.mean(samples)), "sample_sd":float(np.std(samples,ddof=1)),
            **{f"q{k:02d}":float(v) for k,v in zip(QUANTILES,q)}}


def drift(values):
    """Keep initial endpoints for all slopes, expressed per bead per ns."""
    values=np.asarray(values,dtype=float)
    eq.require(values.ndim==1 and values.size>=3 and values.size%2==1 and np.isfinite(values).all(),
               "Expected two equal-length windows")
    def slope(x):
        t=.5*np.arange(len(x),dtype=float)
        t-=t.mean()
        return float(np.sum(t*(x-x.mean()))/(np.sum(t*t)*SP.atoms))
    return dict(ols=slope(values),first_half_ols=slope(values[:1+len(values)//2]),
                second_half_ols=slope(values[len(values)//2:]),
                endpoint=float(np.mean(intervals(values))))


def balances(e):
    """Residuals of scalar identities over the actual saved frames, including the initial frame."""
    v=e["Volume"]
    vir=sum(e["Vir-"+i+i] for i in "XYZ")
    pr=sum(e["Pres-"+i+i] for i in "XYZ")
    kinetic=e["Kinetic En."]
    mass=math.fsum(sm.system_masses("C",SP.atoms).astype(np.float32))
    diff={
        "potential_kJ_mol": e["Potential"]-e["Coul_tot"]-e["LJ (SR)"]-e["Bond"]-e["Angle"],
        "total_kJ_mol": e["Total Energy"]-e["Potential"]-kinetic,
        "temperature_K": e["Temperature"]-2*kinetic/(scalar.NDF*scalar.BOLTZMANN),
        "group_temperature_K": e["Temperature"]-e["T-System"],
        "box_lengths_nm": np.ptp([e["Box-"+ax] for ax in "XYZ"],axis=0),
        "density_kg_m3": e["Density"]-mass*1.66053906660/v,
        "volume_nm3": v-e["Box-X"]*e["Box-Y"]*e["Box-Z"],
        "pV_at_1bar_kJ_mol": e["pV"]-v/scalar.PRESFAC,
        "enthalpy_kJ_mol": e["Enthalpy"]-e["Total Energy"]-e["pV"],
        "pressure_trace_bar": e["Pressure"]-pr/3.,
        "pressure_from_virial_bar":e["Pressure"]-(2*scalar.PRESFAC/(3*v))*(kinetic-vir),
        "surface_term_bar_nm": e["#Surf*SurfTen"]-e["Box-Z"]*(e["Pres-ZZ"]-.5*(e["Pres-XX"]+e["Pres-YY"])),
    }
    for key,unit in (("Vir","kJ_mol"),("Pres","bar")):
        diff[key+"_antisymmetry_"+unit]=np.stack([e[key+"-"+a+b]-e[key+"-"+b+a]
                                                    for a,b in ("XY","XZ","YZ")])
    return {k:float(np.max(np.abs(x))) for k,x in diff.items()}


def read_run(label, steps, inp):
    path=evidence.BASE/label/"thermo"
    info=evidence.checked_run(path,"thermo",steps,inp["tpr_sha256"])
    h=info["sha256"]
    for k in ("energy.xvg","energy.dump","md.log"):
        eq.require(eq.sha256(path/k)==h[k],"Changed observation file")
    e=eq.series(path/"energy.xvg", SP, steps)
    eq.require(set(e)==NAMES and len(e)==39 and SP.energy_stride==25000 and eq.DT==.02 and
               int(inp["resolved"]["nstcalcenergy"])==1000, "Changed EDR schema or cadence")
    full,sd,n=eq.energy_moments(eq.Run(path,info,info["metrics"],e))
    eq.require(n==steps//1000 and len(e["Temperature"])==steps//25000+1, "Incomplete energy blocks")
    # The EDR contains only the marginal accumulators, not their cross-covariances.
    e["Coul_tot"]=e["Coulomb (SR)"]+e["Coul. recip."]
    e[FIELD]=e["Conserved En."]-e["Total Energy"]
    full["Coul_tot"]=full["Coulomb (SR)"]+full["Coul. recip."]
    full[FIELD]=full["Conserved En."]-full["Total Energy"]
    samples={k:v[1:] for k,v in e.items()}
    for key in SLOPES:
        samples[key+" rate"]=intervals(e[key])
    summary={k:describe(v) for k,v in samples.items()}
    for key,v in full.items():
        summary[key]["block_accumulated_mean"]=float(v.mean())
        if key in sd:
            summary[key]["block_accumulated_sd"]=sd[key]
    report=dict(label=label,lib_sha256=info["build"]["lib_sha256"],steps=steps,
                sha256={k:h[k] for k in ("energy.xvg","energy.dump","md.edr","md.log")},
                sampled_frames=len(e["Pressure"]),post_initial_frames=len(samples["Pressure"]),
                observations_in_block_sums=n,thermostat_nonunit_frames=int(np.sum(samples["Lamb-System"]!=1.)),
                residual_max_abs=balances(e),drift={k:drift(e[k]) for k in SLOPES},fields=summary)
    return report,samples


def assemble(ns, partial=False):
    eq.require(ns in (20,50),"Unknown campaign")
    inputs=evidence.input_state()
    build=evidence.build_id("c03")
    eq.require(build["lib_sha256"]==proof.LIB and build["patch_sha256"]==proof.PATCH and
               build["upstream"]==proof.UPSTREAM and int(inputs["resolved"]["ld-seed"])==810456,
               "Wrong System C input or patch")
    steps=ns*50000
    choice=LABELS_20 if ns==20 else {k:cohort.stem(k) for k in cohort.JOBS}
    pairs=PAIRS_20 if ns==20 else cohort.PAIRS
    trials={}
    raw={}
    for name,prefix in choice.items():
        label=prefix+"-"+str(steps)
        if partial and not (evidence.BASE/label/"thermo/energy.xvg").exists():
            continue
        if ns==50:
            cohort.verify_arm(name)
        row,raw[name]=read_run(label,steps,inputs)
        expected=proof.LIB if name.startswith("candidate") else inputs["stock"]["lib_sha256"]
        eq.require(row["lib_sha256"]==expected,"Mixed libraries")
        trials[name]=row
    comparisons={}
    for a,b in pairs:
        if partial and (a not in trials or b not in trials):
            continue
        comparisons[a+"_to_"+b]={key:empirical(raw[a][key],raw[b][key]) for key in sorted(raw[a])}
    return dict(ns=ns,runs=trials,comparisons=comparisons,tpr_sha256=inputs["tpr_sha256"],
                mdp_sha256=SP.mdp_sha256,seed=int(inputs["resolved"]["ld-seed"]),
                fields_measured=len(NAMES),xtc_used=False,complete=len(trials)==len(choice))


def report(partial):
    return dict(scope="Post-run descriptions. Correlated observations. No new gates or significance tests.",
                cadence_ps=dict(step=.02,observable=20.,frame=500.),patch_sha256=proof.PATCH,
                quantiles="Linear interpolation of sorted, equally weighted frames excluding step zero.",
                rates="kJ/(mol bead ns). OLS includes step zero. Interval rates use adjacent endpoints.",
                comparisons="Second minus first. W1 in field units. CDF_sup is dimensionless.",
                blocks="Marginal 20 ps sums and central sums of squares from rounded GROMACS dump output.",
                campaigns={str(ns):assemble(ns,partial) for ns in (20,50)})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview",action="store_true",help="Inspect partial series without writing")
    ap.add_argument("--out",type=Path,help="New report path")
    args=ap.parse_args()
    eq.require(not (args.preview and args.out), "No partial export")
    data=report(args.preview)
    encoded=json.dumps(data,allow_nan=False)
    eq.require(all(word not in encoded for word in ("GPU-","uuid","/home/","/workspace/","hostname","bus_id")),
               "Unexpected host information")
    for key,c in data["campaigns"].items():
        print(key,"ns",len(c["runs"]),"runs",len(c["comparisons"]),"comparisons")
        for name,r in c["runs"].items():
            print(name, "OLS", *(round(r["drift"][k]["ols"],7) for k in SLOPES),
                  "nonunit",r["thermostat_nonunit_frames"])
    if args.out:
        eq.write_json(args.out,data)


if __name__=="__main__":
    main()
