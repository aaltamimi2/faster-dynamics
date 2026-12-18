#!/usr/bin/env python3
"""Diagnose an initial divergence using the measured charged-bead force difference.

Undo each run's first isotropic C-rescale using the output box. The first
leapfrog kick has no V-rescale application. Position differences are computed
in the same pre-scaling box with periodic minimum images. This is diagnostic,
separate from the registered divergence assessment.
"""
import argparse
import re
from pathlib import Path
import tempfile
import numpy as np
import astra_c_oracle as oracle
import astra_c_sweep as sweep
import neon_struct_metrics as sm
import verify_equiv as eq


def fit(pred,actual):
    residual=actual-pred
    dot=np.sum(actual*pred)
    return dict(predicted_rms=float(np.sqrt(np.sum(pred*pred)/len(pred))),
                observed_rms=float(np.sqrt(np.sum(actual*actual)/len(pred))),
                residual_rms=float(np.sqrt(np.sum(residual*residual)/len(pred))),
                peak_residual=float(np.max(np.abs(residual))),
                mean_residual=residual.mean(axis=0).tolist(),
                regression_slope=float(dot/max(np.sum(pred*pred),1.e-30)),
                cosine=float(dot/max(np.linalg.norm(pred)*np.linalg.norm(actual),1.e-30)))


def evaluate(base,control,label):
    sp=eq.SYSTEMS["C"]
    expected=oracle.read_reference(sp,eq.require,eq.sha256)
    ions=expected["ids"]
    rows=np.loadtxt(oracle.FILES["charged"],skiprows=1)
    eq.require(np.array_equal(rows[:,0],ions),"Charge index mismatch")
    states=[]
    for name in (control,label):
        before=eq.load_run(base/name/"step0","step0")
        after=eq.load_run(base/name/"step1","step1")
        eq.same_configuration(before,after)
        cpt=sm.read_cpt_via_gmx(after.path/"md.cpt",eq.prepared(base/"input")["stock"]["gmx"])
        eq.require(cpt["step"]==1 and cpt["v"] is not None and cpt["x"].shape==(sp.atoms,3),"Missing step 1")
        force=eq.force_array(before.path,sp)
        box=np.array([before.energy["Box-"+k][0] for k in "XYZ"])
        mu=np.diag(cpt["box"])/box
        eq.require(np.allclose(mu,mu[0],rtol=1e-7) and .99<mu[0]<1.01,"Unexpected barostat scale")
        states.append((before,force[ions],np.asarray(cpt["v"][ions],float)*mu,
                       np.asarray(cpt["x"][ions],float)/mu,box))
    a,b=states
    eq.compatible(a[0],b[0])
    eq.require(np.allclose(a[4],b[4]),"Start box differs")
    dv=b[2]-a[2]
    dx=sm.min_image(b[3]-a[3],a[4])
    predicted=(b[1]-a[1])*eq.DT/rows[:,5,None]
    continuum=(expected["force"]+expected["lj"][ions]-a[1])*eq.DT/rows[:,5,None]
    result={}
    for kind,mask in (("all",rows[:,1]!=0),("chloride",rows[:,1]<0),("headgroup",rows[:,1]>0)):
        result[kind]=dict(n=int(np.count_nonzero(mask)),velocity=fit(predicted[mask],dv[mask]),
                          position=fit(eq.DT*predicted[mask],dx[mask]),
                          continuum_prediction_velocity=fit(continuum[mask],dv[mask]))
    return dict(scope="diagnostic only",control=control,candidate=label,tpr_sha256=a[0].meta["tpr_sha256"],
                groups=result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("--control",default="stock-probe")
    p.add_argument("--version",choices=sweep.VERSIONS,default="main")
    args=p.parse_args()
    eq.require(all(re.fullmatch(r"[a-zA-Z0-9_-]{1,48}",s) for s in [args.label,args.control]),"Invalid labels")
    base=sweep.TREE/args.version/"C"
    tempfile.tempdir=str(eq.ROOT/"results")
    result=evaluate(base,args.control,args.label)
    eq.write_json(base/args.label/"charged_impulse.json",result)
    print(result["groups"]["all"])
